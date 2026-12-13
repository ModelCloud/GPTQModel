# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed ChatGLM decoder with checkpoint-native fused projections."""

from functools import partial

import torch
from torch import nn

from .llama import (
    _positive_float,
    _positive_int,
    _RMSNorm,
    _rotary,
    _StandaloneDecoder,
    packed_group_size,
    packed_linear,
)
from .llama_layers import FusedSwiGLU
from .native_dense import _InterleavedRotaryAttention


class _ChatGLMRMSNorm(_RMSNorm):
    def forward(self, hidden):
        # ChatGLM applies the learned gain in FP32 before rounding the output.
        return super().forward(hidden.float()).to(hidden.dtype)


class _ChatGLMAttention(_InterleavedRotaryAttention):
    output_projection_name = "out"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.index = index
        self.head_dim = head_dim
        self.scale = None
        self.repeats = heads // kv_heads
        self.grouped_qkv = config.get("multi_query_attention", False)
        width, q, kv = config["hidden_size"], heads * head_dim, kv_heads * head_dim
        self.fused_qkv_widths = (q, kv, kv)
        bias = config.get("add_bias_linear", False)
        self.fused_qkv = packed_linear(config, width, q + 2 * kv, group, bias or config.get("add_qkv_bias", False))
        self.out = packed_linear(config, q, width, group, bias)

    def project_heads(self, hidden):
        packed = self.fused_qkv(hidden)
        if self.grouped_qkv:
            projections = (value.unflatten(-1, (-1, self.head_dim)) for value in packed.split(self.fused_qkv_widths, dim=-1))
        else:
            projections = packed.unflatten(-1, (-1, 3 * self.head_dim)).chunk(3, dim=-1)
        return tuple(value.transpose(1, 2) for value in projections)


class _ChatGLMMLP(FusedSwiGLU):
    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["ffn_hidden_size"], bias=config.get("add_bias_linear", False),
            linear=partial(packed_linear, config, group_size=group),
        )


class _ChatGLMLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group, norm):
        super().__init__()
        width, eps = config["hidden_size"], config["layernorm_epsilon"]
        self.input_layernorm = norm(width, eps=eps)
        self.post_attention_layernorm = norm(width, eps=eps)
        self.self_attn = _ChatGLMAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _ChatGLMMLP(config, group)
        self.post_norm_residual = config.get("apply_residual_connection_post_layernorm", False)
        self.wide_residual = config.get("fp32_residual_connection", False)

    def residual(self, hidden, normalized):
        value = normalized if self.post_norm_residual else hidden
        return value.float() if self.wide_residual else value

    def forward(self, hidden, rotary, mask, cache):
        normalized = self.input_layernorm(hidden.to(self.input_layernorm.weight.dtype))
        hidden = self.residual(hidden, normalized) + self.self_attn(normalized, rotary, mask, cache)
        normalized = self.post_attention_layernorm(hidden.to(self.post_attention_layernorm.weight.dtype))
        return self.residual(hidden, normalized) + self.mlp(normalized)


class StandaloneChatGLM(_StandaloneDecoder):
    family = "chatglm"
    final_norm_name = "final_layernorm"
    tied_embedding_key = "transformer.embedding.token_embedding.weight"
    tied_head_key = "transformer.output_layer.weight"
    auxiliary_tensor_keys = ("transformer.rotary_pos_emb.inv_freq",)

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], ["ChatGLMModel"], ["ChatGLMForConditionalGeneration"],
        ):
            raise ValueError("Expected a ChatGLM decoder checkpoint")
        if config.get("position_encoding_2d") or "inner_hidden_size" in config:
            raise ValueError("Original ChatGLM1 checkpoints use a separate two-axis decoder")
        if config.get("vision_config") is not None or config.get("pre_seq_len") is not None or config.get("quantization_bit"):
            raise ValueError("Standalone ChatGLM requires text-only causal weights without prefix tuning or legacy quantization")
        layers = _positive_int(config.get("layers_hidden", 28), "layers_hidden")
        config = {
            "vocab": 65024, "hidden_size": 4096, "ffn_hidden_size": 13696, "kv_channels": 128,
            "attention_heads": 32, "seq_length": 2048, "layernorm_epsilon": 1e-5,
            **config,
        }
        for name in ("vocab", "hidden_size", "ffn_hidden_size", "attention_heads", "seq_length"):
            _positive_int(config[name], name)
        width, heads = config["hidden_size"], config["attention_heads"]
        head_dim = config["kv_channels"]
        self.head_dim = _positive_int(width // heads if head_dim is None else head_dim, "kv_channels")
        kv_heads = (
            _positive_int(config.get("multi_query_group_num", 1), "multi_query_group_num")
            if config.get("multi_query_attention") else heads
        )
        if self.head_dim % 4 or heads % kv_heads:
            raise ValueError("ChatGLM requires complete KV head groups and head dimensions divisible by four")
        self.rotary_width = self.head_dim // 2
        ratio = config.get("rope_ratio")
        ratio = 1.0 if ratio is None else _positive_float(ratio, "rope_ratio")
        self.rope = {"type": "default", "theta": _positive_float(10000 * ratio, "rotary base")}
        self.config = config
        self.layer_windows = (None,) * layers
        self.window = None
        self.mixed_windows = False
        group = packed_group_size(config)
        norm = _ChatGLMRMSNorm if config.get("rmsnorm", True) else nn.LayerNorm
        eps = _positive_float(config["layernorm_epsilon"], "layernorm_epsilon")
        self.transformer = nn.Module()
        self.transformer.embedding = nn.Module()
        self.transformer.embedding.token_embedding = nn.Embedding(self.config["vocab"], width)
        self.transformer.encoder = nn.Module()
        self.transformer.encoder.layers = nn.ModuleList(
            _ChatGLMLayer(config, i, heads, kv_heads, self.head_dim, group, norm) for i in range(layers)
        )
        self.transformer.encoder.final_layernorm = norm(width, eps=eps) if config.get("post_layer_norm", True) else nn.Identity()
        self.transformer.output_layer = nn.Linear(width, self.config["vocab"], bias=False)
        self.tie_weights()
        self.eval()

    @property
    def text_backbone(self):
        return self.transformer.encoder

    @property
    def token_embedding(self):
        return self.transformer.embedding.token_embedding

    @property
    def lm_head(self):
        return self.transformer.output_layer

    def prepare_embeddings(self, embeddings):
        return embeddings.float() if self.config.get("fp32_residual_connection") else embeddings

    def rotary_embeddings(self, position_ids, dtype):
        if self.config.get("fp32_residual_connection"):
            dtype = self.dtype
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)

    def run_layers(self, x, input_ids, rotations, masks, cache, **layer_inputs):
        return super().run_layers(x, input_ids, rotations, masks, cache, **layer_inputs).to(self.dtype)

    def padding_attention_mask(self, causal, padding, dtype):
        live = padding[:, None, None, :].bool()
        mask = causal & live
        if causal.size(-2) == causal.size(-1):
            # Released ChatGLM leaves padded query rows unmasked on prefill.
            mask = mask | ~live.transpose(-1, -2)
        return mask

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False,
        *, inputs_embeds=None, **layer_inputs,
    ):
        tokens = input_ids if input_ids is not None else inputs_embeds
        if tokens is not None and tokens.ndim >= 2:
            offset = cache.get_seq_length() if cache is not None else 0
            if offset + tokens.size(1) > self.config["seq_length"]:
                raise ValueError("ChatGLM input exceeds seq_length")
        return super().forward(
            input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds, **layer_inputs,
        )

    def normalize_checkpoint_index(self, index):
        from .checkpoint import rename_checkpoint_keys

        index = rename_checkpoint_keys(
            index,
            lambda name: name.replace(".mlp.dense_h_to_4h.", ".mlp.fused_gate_up.")
            .replace(".mlp.up.", ".mlp.fused_gate_up."),
            "ChatGLM",
        )
        # The original forward derives frequencies from config. Preserve the
        # serialized buffer for consumers of older checkpoint schemas.
        ref = index.refs.get(self.auxiliary_tensor_keys[0])
        if ref is not None and (ref.shape != (self.rotary_width // 2,) or ref.dtype not in (
            torch.float16, torch.bfloat16, torch.float32,
        )):
            raise ValueError("Invalid ChatGLM rotary frequency buffer")
        return index

    @staticmethod
    def checkpoint_export_key(name):
        """Publish the released fused SwiGLU input as ``dense_h_to_4h``."""
        return name.replace(".mlp.fused_gate_up.", ".mlp.dense_h_to_4h.")
