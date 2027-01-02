# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Byte encoder, latent patch decoder and byte reconstruction network."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.attention import normalize_empty_attn_queries
from gptqmodel_torch.blt_ops import (
    additive_mask as _additive,
)
from gptqmodel_torch.blt_ops import (
    byte_embeddings,
    entropy_patches,
    patch_lengths_from_entropies,
)
from gptqmodel_torch.blt_ops import (
    causal_mask as _causal,
)
from gptqmodel_torch.blt_ops import (
    patch_ids as _patch_ids,
)
from gptqmodel_torch.blt_ops import (
    patch_membership as _membership,
)
from gptqmodel_torch.blt_ops import (
    positions as _positions,
)
from gptqmodel_torch.cache_traits import MODEL_CACHE
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.nn import rotate_pairs
from gptqmodel_torch.text_traits import TextTraits

from ..native.auto import NativeModelBase
from ..native.llama.modeling_llama import (
    LlamaAttn,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    eager_attn_forward,
)
from ..runtime import BaseModelOutputWithPast, GenerationMixin, GradientCheckpointingLayer
from .configuration import (
    BltConfig,
    BltGlobalTransformerConfig,
    BltLocalDecoderConfig,
    BltLocalEncoderConfig,
    BltPatcherConfig,
)


class _BltSelfAttn(LlamaAttn):
    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, **kwargs):
        def heads(proj):
            return proj(hidden_states).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        cos, sin = position_embeddings
        cos = cos[..., : self.head_dim // 2].unsqueeze(1)
        sin = sin[..., : self.head_dim // 2].unsqueeze(1)

        query = rotate_pairs(heads(self.q), sin, cos)
        key = rotate_pairs(heads(self.k), sin, cos)
        value = heads(self.v)
        query, attention_mask = normalize_empty_attn_queries(query, attention_mask)
        backend = self.config.attention_plan.kernel or eager_attn_forward
        out, weights = backend(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
        )
        return self.out(out.flatten(-2)), weights


class _BltBlock(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = _BltSelfAttn(config, idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class _Backbone(NativeModelBase):
    base_model_prefix = "model"
    no_split_modules = ["_BltBlock", "_CrossAttn"]
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(_BltBlock(config, i) for i in range(config.layers_hidden))
        self.rotary_emb = LlamaRotaryEmbedding(config)


class _CrossAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.hidden_size // config.attn_heads
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.q = nn.Linear(config.hidden_size, config.attn_heads * self.head_dim, bias=False)
        self.k = nn.Linear(config.hidden_size, config.kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(config.hidden_size, config.kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(config.attn_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.k_norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, context, mask):
        def heads(tensor):
            return tensor.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        key = self.k_norm(context)
        query, mask = normalize_empty_attn_queries(heads(self.q(self.q_norm(x))), mask)
        backend = self.config.attention_plan.kernel or eager_attn_forward
        result, _ = backend(
            self,
            query,
            heads(self.k(key)),
            heads(self.v(key)),
            mask,
            scaling=self.scaling,
            dropout=self.config.dropout if self.training else 0.0,
        )
        return x + self.out(result.flatten(-2))


class BltPatcher(_Backbone):
    config_class = BltPatcherConfig

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    patch_lengths_from_entropies = staticmethod(patch_lengths_from_entropies)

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
        x = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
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
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.patch_embedding_projection = nn.Linear(
            config.hidden_size, config.cross_attn_k * config.hidden_size, bias=False
        )
        count = config.layers_hidden if config.cross_attn_all_layers else 1
        self.cross_attn_layers = nn.ModuleList(_CrossAttn(config) for _ in range(count))
        self.post_init()

    def forward(
        self, inputs_embeds, attention_mask, position_ids, encoder_attention_mask, num_patches, patch_ids, **kwargs
    ):
        x = F.dropout(inputs_embeds, p=self.config.dropout, training=self.training)
        rope = self.rotary_emb(x, position_ids)
        x = F.dropout(x, p=self.config.dropout, training=self.training)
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
        x = F.dropout(x, p=self.config.dropout, training=self.training)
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
        count = config.layers_hidden if config.cross_attn_all_layers else 1
        self.cross_attn_layers = nn.ModuleList(_CrossAttn(config) for _ in range(count))
        self.post_init()

    def forward(self, inputs_embeds, patch_embeds, attention_mask, position_ids, encoder_attention_mask, **kwargs):
        x = inputs_embeds
        rope = self.rotary_emb(x, position_ids)
        patches = self.patch_embedding_projection(patch_embeds).reshape(x.shape[0], -1, x.shape[-1])
        x = F.dropout(x, p=self.config.dropout, training=self.training)
        for i, layer in enumerate(self.layers):
            if self.config.cross_attn_all_layers or i == 0:
                cross = self.cross_attn_layers[i if self.config.cross_attn_all_layers else 0]
                x = x + cross(x, patches, encoder_attention_mask)
            x = layer(x, attention_mask=attention_mask, position_embeddings=rope)
        return self.norm(x)


class BltModel(NativeModelBase):
    config_class = BltConfig
    base_model_prefix = "model"
    no_split_modules = _Backbone.no_split_modules
    attn_features = SDPA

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
        return self.local_encoder.token_embedding

    def _byte_embeddings(self, ids):
        return byte_embeddings(
            ids, self.local_encoder.token_embedding, self.encoder_hash_tok_embedding,
            self.config.encoder_hash_byte_group_vocab, self.config.encoder_hash_byte_group_size,
            self.config.encoder_hash_byte_group_nb_functions,
        )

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
            patch_lengths = entropy_patches(
                self.patcher, input_ids, self.config.patching_batch_size, self.config.patch_size,
                self.config.patching_threshold, self.config.max_patch_length,
            )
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


class BltForCausalLM(NativeModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    cache_traits = MODEL_CACHE
    text_traits = TextTraits(replay_prefix=True, independent_prefix_replay=True)
    config_class = BltConfig
    base_model_prefix = "model"
    no_split_modules = _Backbone.no_split_modules
    attn_features = SDPA
    _tied_weights_keys = {"lm_head.weight": "model.local_encoder.token_embedding.weight"}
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

    def __init__(self, config):
        super().__init__(config)
        self.model = BltModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.decoder_config.hidden_size, config.vocab, bias=False)
        self.post_init()
