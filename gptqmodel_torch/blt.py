# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Byte Latent Transformer with a packed global patch transformer."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa, normalize_empty_attn_queries, repeat_kv
from .blt_ops import (
    additive_mask,
    byte_embeddings,
    causal_mask,
    entropy_patches,
    patch_ids,
    patch_lengths_from_entropies,
    patch_membership,
    positions,
)
from .dimensions import StandaloneConfigBoundary
from .dispatch import ContinuousDispatch
from .kv_policy import BatchingConfig
from .llama import _Attn, _Layer, _RMSNorm, _rotary
from .model_config import _positive_int, _rope_config, packed_group_size
from .nn import rotate_pairs
from .outputs import DecoderOutput


_PATCHER = {
    "hidden_size": 768, "layers_hidden": 14, "attn_heads": 12, "intermediate_size": 2048,
    "max_position_embeddings": 8192, "rope_theta": 10000.0, "sliding_window": 512,
}
_LOCAL = {
    "hidden_size": 1024, "layers_hidden": 1, "attn_heads": 16, "intermediate_size": 2730,
    "max_position_embeddings": 24576, "hidden_size_global": 2048, "cross_attn_k": 2, "cross_attn_all_layers": False,
}
_DECODER = _LOCAL | {"layers_hidden": 9, "intermediate_size": 2816, "cross_attn_all_layers": True}
_GLOBAL = {
    "hidden_size": 2048, "layers_hidden": 25, "attn_heads": 16, "intermediate_size": 5632,
    "max_position_embeddings": 4096,
}


def _component(config, name, defaults):
    given = config.get(name) or {}
    part = {"rope_theta": 500000.0, **defaults, **given, "model_type": "blt"}
    implementation = (
        given.get("_attn_implementation")
        or given.get("attn_implementation")
        or config.get("_attn_implementation")
        or config.get("attn_implementation")
        or "sdpa"
    )
    if implementation not in ("eager", "sdpa"):
        raise ValueError(f"BLT does not support attention implementation {implementation!r}")
    part["_attn_implementation"] = implementation
    part["rms_norm_eps"] = given.get("norm_eps", given.get("rms_norm_eps", 1e-5))
    part["vocab"] = given.get("vocab", config.get("vocab", 260))
    if part.get("hidden_act", "silu") != "silu":
        raise ValueError("BLT requires a SiLU feed-forward projection")
    return part


class _BltAttn(_Attn):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.scale = self.head_dim**-0.5
        self.attn_implementation = config.get("_attn_implementation", "sdpa")
        self.dropout = config.get("dropout", 0.0)

    def position_qk(self, query, key, rotations):
        cos, sin = rotations
        half = self.head_dim // 2
        return rotate_pairs(query, sin[..., :half], cos[..., :half]), rotate_pairs(key, sin[..., :half], cos[..., :half])

    def attend(self, query, key, value, mask):
        query, mask = normalize_empty_attn_queries(query, mask)
        dropout = self.dropout if self.training else 0.0
        if self.attn_implementation == "eager":
            context, _ = eager_gqa(
                query, key, value, mask, self.scale, self.kv_groups, dropout, self.training,
            )
            return context.transpose(1, 2)
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            is_causal=self.is_causal and mask is None and query.shape[2] > 1,
            scale=self.scale,
            dropout_p=dropout,
            enable_gqa=self.kv_groups != 1,
        )


class _Blocks(nn.Module):
    def __init__(self, config, group=None):
        super().__init__()
        self.dropout = config.get("dropout", 0.0)
        self.width = _positive_int(config["hidden_size"], "BLT hidden_size")
        self.attn_heads = _positive_int(config["attn_heads"], "BLT num_attention_heads")
        self.kv_heads = config.get("kv_heads")
        self.kv_heads = self.attn_heads if self.kv_heads is None else _positive_int(self.kv_heads, "BLT num_key_value_heads")
        self.head_dim = config.get("head_dim") or self.width // self.attn_heads
        if self.width % self.attn_heads or self.attn_heads % self.kv_heads or self.head_dim < 2 or self.head_dim % 2:
            raise ValueError("BLT requires evenly sized attention heads with paired rotary channels")
        self.rope = _rope_config(config)
        self.layers = nn.ModuleList(
            _Layer(config, i, self.attn_heads, self.kv_heads, self.head_dim, group, attn_class=_BltAttn)
            for i in range(_positive_int(config["layers_hidden"], "BLT num_hidden_layers"))
        )

    def rotations(self, inputs, position_ids):
        return _rotary(position_ids, self.head_dim, self.rope, inputs.dtype)

    def run(self, inputs, mask, position_ids):
        rotations = self.rotations(inputs, position_ids)
        for layer in self.layers:
            inputs = layer(inputs, rotations, mask, None)
        return inputs


class _CrossAttn(nn.Module):
    def __init__(self, width, heads, kv_heads, eps, *, dropout=0.0, attn_implementation="sdpa"):
        super().__init__()
        self.attn_implementation = attn_implementation
        self.dropout = dropout
        self.head_dim = width // heads
        self.kv_groups = heads // kv_heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, self.head_dim * kv_heads, bias=False)
        self.v = nn.Linear(width, self.head_dim * kv_heads, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.q_norm = _RMSNorm(width, eps)
        self.k_norm = _RMSNorm(width, eps)

    def forward(self, inputs, context, mask):
        def heads(tensor):
            return tensor.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        normalized = self.k_norm(context)
        query, mask = normalize_empty_attn_queries(heads(self.q(self.q_norm(inputs))), mask)
        key = heads(self.k(normalized))
        value = heads(self.v(normalized))
        dropout = self.dropout if self.training else 0.0
        if self.attn_implementation == "eager":
            context, _ = eager_gqa(
                query, key, value, mask, self.head_dim**-0.5, self.kv_groups, dropout, self.training,
            )
            attn = context.transpose(1, 2)
        else:
            attn = F.scaled_dot_product_attention(
                query, repeat_kv(key, self.kv_groups), repeat_kv(value, self.kv_groups),
                attn_mask=mask, dropout_p=dropout,
            )
        return inputs + self.out(attn.transpose(1, 2).flatten(-2))


class _Patcher(_Blocks):
    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config["vocab"], self.width)
        self.norm = _RMSNorm(self.width, config["rms_norm_eps"])
        self.lm_head = nn.Linear(self.width, config["vocab"], bias=False)
        self.window = config["sliding_window"]

    def forward(self, ids, *, patch_size, threshold, max_patch_length):
        hidden = self.token_embedding(ids)
        hidden = self.run(hidden, causal_mask(hidden, self.window), positions(hidden))
        logits = self.lm_head(self.norm(hidden))
        logprob = logits.float().log_softmax(-1)
        entropy = -(logprob.exp() * logprob).sum(-1)
        lengths = patch_lengths_from_entropies(entropy, ids.size(1), patch_size, threshold, max_patch_length)
        return entropy, lengths, logits


class _LocalBlocks(_Blocks):
    def __init__(self, config, input_width):
        super().__init__(config)
        self.cross_attn_k = _positive_int(config["cross_attn_k"], "BLT cross_attn_k")
        self.cross_all = bool(config["cross_attn_all_layers"])
        self.patch_embedding_projection = nn.Linear(input_width, self.cross_attn_k * self.width, bias=False)
        self.cross_attn_layers = nn.ModuleList(
            _CrossAttn(
                self.width,
                self.attn_heads,
                self.kv_heads,
                config["rms_norm_eps"],
                dropout=config.get("dropout", 0.0),
                attn_implementation=config.get("_attn_implementation", "sdpa"),
            )
            for _ in range(len(self.layers) if self.cross_all else 1)
        )

    def project_patches(self, patches):
        return self.patch_embedding_projection(patches).reshape(patches.size(0), -1, self.width)


class _LocalEncoder(_LocalBlocks):
    def __init__(self, config):
        super().__init__(config, config["hidden_size"])
        self.token_embedding = nn.Embedding(config["vocab"], self.width)

    def forward(self, inputs, mask, position_ids, cross_mask, groups, count):
        inputs = F.dropout(inputs, p=self.dropout, training=self.training)
        rotations = self.rotations(inputs, position_ids)
        inputs = F.dropout(inputs, p=self.dropout, training=self.training)
        for index, layer in enumerate(self.layers):
            inputs = layer(inputs, rotations, mask, None)
            if self.cross_all or index + 1 == len(self.layers):
                pooled = inputs.new_zeros(inputs.size(0), count, self.width)
                pooled.scatter_reduce_(1, groups.unsqueeze(-1).expand_as(inputs), inputs, reduce="amax", include_self=False)
                patches = self.project_patches(pooled)
                cross = self.cross_attn_layers[index if self.cross_all else 0]
                patches = patches + cross(patches, inputs, cross_mask)
        return inputs, patches.reshape(inputs.size(0), count, -1)


class _Global(_Blocks):
    def __init__(self, config, group):
        super().__init__(config, group)
        encoder_width = config.get("encoder_cross_output_size")
        self.token_embedding_projection = (
            nn.Linear(encoder_width, self.width, bias=False) if encoder_width and encoder_width != self.width else nn.Identity()
        )

    def forward(self, patches):
        hidden = self.token_embedding_projection(patches)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.run(hidden, causal_mask(hidden), positions(hidden))


class _LocalDecoder(_LocalBlocks):
    def __init__(self, config):
        super().__init__(config, config["hidden_size_global"])
        self.norm = _RMSNorm(self.width, config["rms_norm_eps"])

    def forward(self, inputs, patches, mask, position_ids, cross_mask):
        rotations = self.rotations(inputs, position_ids)
        patches = self.project_patches(patches)
        inputs = F.dropout(inputs, p=self.dropout, training=self.training)
        for index, layer in enumerate(self.layers):
            if self.cross_all or index == 0:
                cross = self.cross_attn_layers[index if self.cross_all else 0]
                inputs = inputs + cross(inputs, patches, cross_mask)
            inputs = layer(inputs, rotations, mask, None)
        return self.norm(inputs)


class _BltModel(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        encode = _component(config, "encoder_config", _LOCAL)
        decode = _component(config, "decoder_config", _DECODER)
        latent = _component(config, "global_config", _GLOBAL)
        latent["quantization_config"] = config.get("quantization_config")
        self.local_encoder = _LocalEncoder(encode)
        self.global_transformer = _Global(latent, group)
        self.local_decoder = _LocalDecoder(decode)
        if encode["hidden_size"] != decode["hidden_size"] or latent["hidden_size"] != decode["hidden_size_global"]:
            raise ValueError("BLT encoder, latent, and decoder projection sizes disagree")
        cross_width = self.local_encoder.width * self.local_encoder.cross_attn_k
        if cross_width != (latent.get("encoder_cross_output_size") or latent["hidden_size"]):
            raise ValueError("BLT encoder patch width does not match the global transformer")
        self.hash_vocab = _positive_int(config.get("encoder_hash_byte_group_vocab", 500002), "BLT hash vocabulary")
        self.hash_functions = _positive_int(config.get("encoder_hash_byte_group_nb_functions", 1), "BLT hash functions")
        sizes = config.get("encoder_hash_byte_group_size")
        self.hash_sizes = tuple(range(3, 9) if sizes is None else sizes)
        for size in self.hash_sizes:
            _positive_int(size, "BLT n-gram size")
        self.encoder_hash_tok_embedding = nn.Embedding(
            self.hash_functions * len(self.hash_sizes) * self.hash_vocab, self.local_encoder.width,
        )
        self.patcher = _Patcher(_component(config, "patcher_config", _PATCHER))
        self.patching_batch_size = _positive_int(config.get("patching_batch_size", 1), "BLT patching batch size")
        self.patch_size = config.get("patch_size", 4)
        self.threshold = config.get("patching_threshold", 1.335442066192627)
        self.max_patch_length = config.get("max_patch_length")
        self.window = config.get("local_attention_window_len", 512)

    def forward(self, ids, patch_lengths, attention_mask, position_ids, inputs_embeds):
        inputs = inputs_embeds
        if inputs is None:
            inputs = byte_embeddings(
                ids, self.local_encoder.token_embedding, self.encoder_hash_tok_embedding,
                self.hash_vocab, self.hash_sizes, self.hash_functions,
            )
        if patch_lengths is None:
            patch_lengths = entropy_patches(
                self.patcher, ids, self.patching_batch_size, self.patch_size, self.threshold, self.max_patch_length,
            )
        patch_lengths = patch_lengths.to(inputs.device)
        count = patch_lengths.size(1)
        encoder_ids = patch_ids(patch_lengths, ids.size(1))
        decoder_ids = patch_ids(patch_lengths[:, 1:], ids.size(1)) if count > 1 else torch.zeros_like(encoder_ids)
        position_ids = positions(inputs) if position_ids is None else position_ids
        mask = causal_mask(inputs, self.window, attention_mask)
        encoder_cross = patch_membership(encoder_ids, count, self.local_encoder.cross_attn_k).transpose(1, 2)
        decoder_cross = patch_membership(decoder_ids, count, self.local_decoder.cross_attn_k)
        inputs, patches = self.local_encoder(
            inputs, mask, position_ids, additive_mask(encoder_cross[:, None], inputs.dtype), encoder_ids, count,
        )
        patches = self.global_transformer(patches)
        return self.local_decoder(inputs, patches, mask, position_ids, additive_mask(decoder_cross[:, None], inputs.dtype))


class StandaloneBlt(nn.Module, metaclass=StandaloneConfigBoundary):
    family = "blt"
    tied_embedding_key = "model.local_encoder.token_embedding.weight"
    tied_head_key = "lm_head.weight"

    def __init__(self, config, *, dense=False):
        super().__init__()
        if config.get("model_type") != self.family or config.get("patching_mode", "entropy") != "entropy":
            raise ValueError("Expected a BLT checkpoint with entropy patches")
        self.config = dict(config)
        self.vocab_size = _positive_int(config.get("vocab", 260), "BLT vocabulary")
        self.model = _BltModel(config, None if dense else packed_group_size(config))
        self.lm_head = nn.Linear(self.model.local_decoder.width, self.vocab_size, bias=False)
        self.tied_weights = bool(config.get("tie_word_embeddings", False))
        if self.tied_weights:
            self.lm_head.weight = self.model.local_encoder.token_embedding.weight
        self.eval()

    @property
    def device(self):
        return self.model.local_encoder.token_embedding.weight.device

    @property
    def dtype(self):
        return self.model.local_encoder.token_embedding.weight.dtype

    def forward(
        self, input_ids, attention_mask=None, position_ids=None, cache=None, use_cache=False,
        *, patch_lengths=None, inputs_embeds=None,
    ):
        if cache is not None:
            raise ValueError("BLT must replay the complete byte prefix after each append")
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2 or not input_ids.size(0) or not input_ids.size(1):
            raise ValueError("BLT requires nonempty rows of byte IDs")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("BLT attention_mask must match the complete byte prefix")
        if patch_lengths is not None and (
            patch_lengths.ndim != 2 or patch_lengths.size(0) != input_ids.size(0) or not patch_lengths.size(1)
            or patch_lengths.dtype not in (torch.int32, torch.int64) or (patch_lengths < 0).any()
            or (patch_lengths.sum(-1) != input_ids.size(1)).any()
        ):
            raise ValueError("BLT patch lengths must cover each byte row")
        hidden = self.model(input_ids, patch_lengths, attention_mask, position_ids, inputs_embeds)
        return DecoderOutput(self.lm_head(hidden))

    def continuous_dispatch(self, **kwargs):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("BLT continuous dispatch requires an evaluation-mode CPU or CUDA model")
        return ContinuousDispatch(
            self, device=self.device, dtype=self.dtype, vocab_size=self.vocab_size,
            replay_prefix=True, independent_prefix_replay=True, **kwargs,
        )

    @torch.inference_mode()
    def generate_tokens(self, input_ids, *, max_new_tokens, eos_token_ids=()):
        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("BLT generate_tokens expects one byte row")
        dispatcher = self.continuous_dispatch(batching=BatchingConfig(max_batch_size=1))
        dispatcher.submit(0, input_ids[0].tolist(), max_new_tokens=max_new_tokens, eos_token_ids=eos_token_ids)
        tokens = []
        while True:
            [(_, token, done)] = dispatcher.step()
            tokens.append(token)
            if done:
                return input_ids.new_tensor([tokens])
