# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Byte encoder, latent patch decoder and byte reconstruction network."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ..native.auto import NativePreTrainedModel
from ..native.llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    eager_attention_forward,
)
from .configuration import (
    BltConfig,
    BltGlobalTransformerConfig,
    BltLocalDecoderConfig,
    BltLocalEncoderConfig,
    BltPatcherConfig,
)


def _positions(x):
    return torch.arange(x.shape[1], device=x.device)[None, :]


def _causal(x, window=None, valid=None):
    pos = _positions(x)
    delta = pos[:, :, None] - pos[:, None, :]
    allowed = delta >= 0
    if window is not None:
        allowed &= delta < window
    if valid is not None:
        allowed = allowed & valid[:, None, :].bool()
    return _additive(allowed[:, None], x.dtype)


def _additive(allowed, dtype):
    return torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)


def _patch_ids(lengths, size):
    positions = torch.arange(size, device=lengths.device)
    return torch.searchsorted(
        lengths.cumsum(1).contiguous(), positions.expand(lengths.size(0), -1).contiguous(), right=True
    ).clamp_max(lengths.shape[1] - 1)


def _membership(ids, count, splits):
    index = torch.arange(count, device=ids.device).repeat_interleave(splits)
    return ids.unsqueeze(-1) == index


# The published hash tables are indexed by a signed 64-bit rolling polynomial,
# using one table per pair of hash function and byte n-gram size.
_PRIMES = (
    1000000007,
    5915587277,
    1500450271,
    3267000013,
    5754853343,
    4093082899,
    9576890767,
    3628273133,
    2860486313,
    5463458053,
    3367900313,
)


class _BltSelfAttention(LlamaAttention):
    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        def heads(proj):
            return proj(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        cos, sin = position_embeddings
        cos = cos[..., : self.head_dim // 2].unsqueeze(1)
        sin = sin[..., : self.head_dim // 2].unsqueeze(1)

        def rotate(x):
            a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

        query, key, value = rotate(heads(self.q_proj)), rotate(heads(self.k_proj)), heads(self.v_proj)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        out, weights = backend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return self.o_proj(out.flatten(-2)), weights


class _BltBlock(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = _BltSelfAttention(config, idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class _Backbone(NativePreTrainedModel):
    base_model_prefix = "model"
    _no_split_modules = ["_BltBlock", "_CrossAttention"]
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(_BltBlock(config, i) for i in range(config.num_hidden_layers))
        self.rotary_emb = LlamaRotaryEmbedding(config)


class _CrossAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.k_norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, context, mask):
        def heads(tensor):
            return tensor.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        key = self.k_norm(context)
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, _ = backend(
            self,
            heads(self.q_proj(self.q_norm(x))),
            heads(self.k_proj(key)),
            heads(self.v_proj(key)),
            mask,
            scaling=self.scaling,
            dropout=self.config.dropout if self.training else 0.0,
        )
        return x + self.o_proj(result.flatten(-2))


class BltPatcher(_Backbone):
    config_class = BltPatcherConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @staticmethod
    def patch_lengths_from_entropies(entropies, length, patch_size=None, threshold=None, max_patch_length=None):
        # The initial byte forms its own patch. Uncertainty after byte t begins
        # a new patch at t+1. Padding in the patch dimension has zero length.
        if length == 0:
            raise ValueError("BLT entropy patching needs at least one byte")
        if patch_size is None:
            return torch.ones_like(entropies, dtype=torch.long)
        if threshold is None:
            raise ValueError("BLT entropy patching requires patching_threshold")
        ends = entropies > threshold
        ends[:, 0] = True
        positions = torch.arange(1, length + 1, device=entropies.device)[None, :]
        if max_patch_length is not None:
            if max_patch_length < 1:
                raise ValueError("max_patch_length must be positive")
            # Split long patches from their most recent entropy boundary.
            previous = F.pad(torch.where(ends, positions, 0)[:, :-1], (1, 0)).cummax(-1).values
            ends |= (positions - previous).remainder(max_patch_length) == 0
            ends[:, -1] = True
        slots = ends.long().cumsum(1)
        count = int(slots[:, -1].max()) + (max_patch_length is None)
        boundaries = slots.new_full((ends.shape[0], count), length)
        rows, columns = ends.nonzero(as_tuple=True)
        boundaries[rows, slots[rows, columns] - 1] = columns + 1
        return boundaries.diff(dim=1, prepend=boundaries.new_zeros((ends.shape[0], 1)))

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        position_ids=None,
        attention_mask=None,
        patch_size=None,
        threshold=None,
        max_patch_length=None,
        **kwargs,
    ):
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        pos = _positions(x) if position_ids is None else position_ids
        rope = self.rotary_emb(x, pos)
        mask = _causal(x, self.config.sliding_window, attention_mask)
        for layer in self.layers:
            x = layer(x, position_embeddings=rope, attention_mask=mask)
        logits = self.lm_head(self.norm(x))
        logprob = logits.float().log_softmax(-1)
        entropy = -(logprob.exp() * logprob).sum(-1)
        return (
            entropy,
            self.patch_lengths_from_entropies(entropy, x.shape[1], patch_size, threshold, max_patch_length),
            logits,
        )


class BltLocalEncoder(_Backbone):
    config_class = BltLocalEncoderConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.patch_embedding_projection = nn.Linear(
            config.hidden_size, config.cross_attn_k * config.hidden_size, bias=False
        )
        count = config.num_hidden_layers if config.cross_attn_all_layers else 1
        self.cross_attn_layers = nn.ModuleList(_CrossAttention(config) for _ in range(count))
        self.post_init()

    def forward(
        self, inputs_embeds, attention_mask, position_ids, encoder_attention_mask, num_patches, patch_ids, **kwargs
    ):
        x = inputs_embeds
        rope = self.rotary_emb(x, position_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, attention_mask=attention_mask, position_embeddings=rope)
            if self.config.cross_attn_all_layers or i == len(self.layers) - 1:
                pooled = x.new_zeros(x.shape[0], num_patches, x.shape[-1])
                pooled.scatter_reduce_(1, patch_ids[:, :, None].expand_as(x), x, reduce="amax", include_self=False)
                patches = self.patch_embedding_projection(pooled).reshape(x.shape[0], -1, x.shape[-1])
                cross = self.cross_attn_layers[i if self.config.cross_attn_all_layers else 0]
                patches = patches + cross(patches, x, encoder_attention_mask)
        return x, patches


class BltGlobalTransformer(_Backbone):
    config_class = BltGlobalTransformerConfig

    def __init__(self, config):
        super().__init__(config)
        dim = config.encoder_cross_output_size
        self.token_embedding_projection = (
            nn.Linear(dim, config.hidden_size, bias=False) if dim and dim != config.hidden_size else nn.Identity()
        )
        self.post_init()

    def forward(self, inputs_embeds, attention_mask=None, position_ids=None, **kwargs):
        x = self.token_embedding_projection(inputs_embeds)
        rope = self.rotary_emb(x, _positions(x) if position_ids is None else position_ids)
        mask = _causal(x) if attention_mask is None else attention_mask
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_embeddings=rope)
        return x


class BltLocalDecoder(_Backbone):
    config_class = BltLocalDecoderConfig

    def __init__(self, config):
        super().__init__(config)
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.patch_embedding_projection = nn.Linear(
            config.hidden_size_global, config.cross_attn_k * config.hidden_size, bias=False
        )
        count = config.num_hidden_layers if config.cross_attn_all_layers else 1
        self.cross_attn_layers = nn.ModuleList(_CrossAttention(config) for _ in range(count))
        self.post_init()

    def forward(self, inputs_embeds, patch_embeds, attention_mask, position_ids, encoder_attention_mask, **kwargs):
        x = inputs_embeds
        rope = self.rotary_emb(x, position_ids)
        patches = self.patch_embedding_projection(patch_embeds).reshape(x.shape[0], -1, x.shape[-1])
        for i, layer in enumerate(self.layers):
            if self.config.cross_attn_all_layers or i == 0:
                cross = self.cross_attn_layers[i if self.config.cross_attn_all_layers else 0]
                x = x + cross(x, patches, encoder_attention_mask)
            x = layer(x, attention_mask=attention_mask, position_embeddings=rope)
        return self.norm(x)


class BltModel(NativePreTrainedModel):
    config_class = BltConfig
    base_model_prefix = "model"
    _no_split_modules = _Backbone._no_split_modules
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.local_encoder = BltLocalEncoder(config.encoder_config)
        self.global_transformer = BltGlobalTransformer(config.global_config)
        self.local_decoder = BltLocalDecoder(config.decoder_config)
        tables = config.encoder_hash_byte_group_nb_functions * len(config.encoder_hash_byte_group_size)
        self.encoder_hash_tok_embedding = nn.Embedding(
            tables * config.encoder_hash_byte_group_vocab, config.encoder_config.hidden_size
        )
        self.patcher = BltPatcher(config.patcher_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.local_encoder.embed_tokens

    def _byte_embeddings(self, ids):
        x = self.local_encoder.embed_tokens(ids)
        vocab = self.config.encoder_hash_byte_group_vocab
        sizes = self.config.encoder_hash_byte_group_size
        for f in range(self.config.encoder_hash_byte_group_nb_functions):
            prime = _PRIMES[f % len(_PRIMES)]
            for idx, n in enumerate(sizes):
                # The newest byte occupies the highest power. int64 overflow is
                # part of the checkpoint index format, before reduction by vocab.
                windows = F.pad(ids, (n - 1, 0)).unfold(1, n, 1)
                h = windows[..., -1]
                for j in range(n - 2, -1, -1):
                    h = h * prime + windows[..., j]
                x = x + self.encoder_hash_tok_embedding(h.remainder(vocab) + vocab * (f * len(sizes) + idx))
        return x

    def forward(
        self,
        input_ids=None,
        patch_lengths=None,
        attention_mask=None,
        position_ids=None,
        inputs_embeds=None,
        use_cache=None,
        cache=None,
        **kwargs,
    ):
        if cache is not None:
            raise ValueError("BLT generation uses the full byte prefix to recompute entropy patch boundaries")
        if input_ids is None:
            raise ValueError("BLT patching requires input byte IDs")
        x = self._byte_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if patch_lengths is None:
            # The entropy model has its own byte-length attention matrix. Bound
            # peak memory by running it in the checkpoint's patcher batch size.
            rows = []
            with torch.no_grad():
                for batch in input_ids.split(self.config.patching_batch_size):
                    _, lengths, _ = self.patcher(
                        batch,
                        patch_size=self.config.patch_size,
                        threshold=self.config.patching_threshold,
                        max_patch_length=self.config.max_patch_length,
                    )
                    rows.extend(lengths.unbind())
            patch_lengths = nn.utils.rnn.pad_sequence(rows, batch_first=True)
        patch_lengths = patch_lengths.to(x.device)
        count = patch_lengths.shape[1]
        ids = _patch_ids(patch_lengths, x.shape[1])
        decoder_ids = _patch_ids(patch_lengths[:, 1:], x.shape[1]) if count > 1 else torch.zeros_like(ids)
        pos = _positions(x) if position_ids is None else position_ids
        mask = _causal(x, self.config.local_attention_window_len, attention_mask)
        enc_mask = _additive(
            _membership(ids, count, self.config.encoder_config.cross_attn_k).transpose(1, 2)[:, None], x.dtype
        )
        encoded, patches = self.local_encoder(
            inputs_embeds=x,
            position_ids=pos,
            attention_mask=mask,
            encoder_attention_mask=enc_mask,
            patch_ids=ids,
            num_patches=count,
        )
        patches = patches.reshape(x.shape[0], count, -1)
        patches = self.global_transformer(
            inputs_embeds=patches, position_ids=_positions(patches), attention_mask=_causal(patches)
        )
        dec_mask = _additive(
            _membership(decoder_ids, count, self.config.decoder_config.cross_attn_k)[:, None], x.dtype
        )
        hidden = self.local_decoder(
            inputs_embeds=encoded,
            patch_embeds=patches,
            position_ids=pos,
            attention_mask=mask,
            encoder_attention_mask=dec_mask,
        )
        return BaseModelOutputWithPast(last_hidden_state=hidden)


class BltForCausalLM(NativePreTrainedModel, GenerationMixin):
    config_class = BltConfig
    base_model_prefix = "model"
    _no_split_modules = _Backbone._no_split_modules
    _supports_sdpa = True
    _tied_weights_keys = {"lm_head.weight": "model.local_encoder.embed_tokens.weight"}
    forward = LlamaForCausalLM.forward

    def prepare_inputs_for_generation(
        self, input_ids, next_sequence_length=None, attention_mask=None, position_ids=None, **kwargs
    ):
        # Appending a byte may split the final patch. Re-evaluate the complete
        # prefix so a stale global patch or byte n-gram cannot influence logits.
        if position_ids is not None and position_ids.shape[1] != input_ids.shape[1]:
            position_ids = None if attention_mask is None else attention_mask.long().cumsum(-1) - 1
        kwargs["use_cache"] = False
        return super().prepare_inputs_for_generation(
            input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs
        )

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def __init__(self, config):
        super().__init__(config)
        self.model = BltModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.decoder_config.hidden_size, config.vocab_size, bias=False)
        self.post_init()
