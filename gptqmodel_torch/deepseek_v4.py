# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed DeepSeek V4 causal decoding with local and compressed key/value streams."""

import pcre
import torch
from torch import nn

from . import deepseek_v4_ops as ops
from .checkpoint import CheckpointIndexView
from .compressed_cache import update_dense_compressed_states
from .deepseek_config import deepseek_v4_config
from .dispatch import DEFAULT_PREFIX_STATE_BYTES, ContinuousDispatch
from .llama import (
    _AppendCache,
    _rotary,
    _StandaloneDecoder,
    _window_mask,
    packed_group_size,
    packed_linear,
)
from .mixtral import apply_experts, normalize_expert_index
from .outputs import DecoderOutput


class _Rotary(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.width = cfg.qk_rope_head_dim
        self.recipes = cfg.rotary_recipes

    def forward(self, x, positions, kind):
        cos, sin = _rotary(positions, self.width, self.recipes[kind], x.dtype, interleaved=True)
        return cos.squeeze(1), sin.squeeze(1)


class _Indexer(ops.DeepseekV4Indexer):
    rotary_class = _Rotary


class _Compressor(ops.DeepseekV4Compressor):
    rotary_class = _Rotary
    indexer_class = _Indexer


class _Attention(ops.V4AttentionForward, nn.Module):
    def __init__(self, cfg, index, packed):
        super().__init__()
        self.config = cfg
        self.layer_idx = index
        self.layer_type = cfg.layer_types[index]
        self.rope_layer_type = "main" if self.layer_type == "sliding_attention" else "compress"
        self.num_heads, self.head_dim = cfg.attention_heads, cfg.head_dim
        self.num_key_value_groups = cfg.attention_heads
        self.scaling = cfg.head_dim**-0.5
        self.sinks = nn.Parameter(torch.zeros(self.num_heads))
        self.q_a_proj = packed(cfg.hidden_size, cfg.q_lora_rank, cfg.attention_bias)
        self.q_a_norm = ops.DeepseekV4RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps)
        self.q_b_proj = packed(cfg.q_lora_rank, self.num_heads * cfg.head_dim, False)
        self.q_b_norm = ops.DeepseekV4UnweightedRMSNorm(cfg.rms_norm_eps)
        self.kv_proj = packed(cfg.hidden_size, cfg.head_dim, cfg.attention_bias)
        self.kv_norm = ops.DeepseekV4RMSNorm(cfg.head_dim, cfg.rms_norm_eps)
        self.o_a_proj = ops.DeepseekV4GroupedLinear(cfg)
        self.o_b_proj = packed(cfg.o_groups * cfg.o_lora_rank, cfg.hidden_size, False)
        if self.layer_type != "sliding_attention":
            self.compressor = _Compressor(cfg, index)

    def get_attention(self):
        return ops.eager_attention_forward


class _Expert(ops.DeepseekV4MLP):
    def __init__(self, cfg, inner, packed):
        nn.Module.__init__(self)
        self.gate = packed(cfg.hidden_size, inner, cfg.mlp_bias)
        self.up = packed(cfg.hidden_size, inner, cfg.mlp_bias)
        self.down = packed(inner, cfg.hidden_size, cfg.mlp_bias)
        self.act_fn = ops.ACT2FN[cfg.hidden_act]
        self.limit = cfg.swiglu_limit


class _MoE(nn.Module):
    def __init__(self, cfg, index, packed):
        super().__init__()
        self.is_hash = cfg.mlp_layer_types[index] == "hash_moe"
        self.router = (ops.DeepseekV4HashRouter if self.is_hash else ops.DeepseekV4TopKRouter)(cfg)
        self.shared_experts = _Expert(cfg, cfg.moe_intermediate_size * cfg.n_shared_experts, packed)
        self.experts = nn.ModuleList(
            _Expert(cfg, cfg.moe_intermediate_size, packed) for _ in range(cfg.n_routed_experts)
        )

    def forward(self, hidden, input_ids):
        _, weights, ids = self.router(hidden, input_ids if self.is_hash else None)
        routed = apply_experts(hidden.flatten(0, 1), self.experts, ids, weights)
        return self.shared_experts(hidden) + routed.reshape_as(hidden)


class _Layer(ops.V4LayerForward, nn.Module):
    def __init__(self, cfg, index, packed):
        super().__init__()
        self.self_attn = _Attention(cfg, index, packed)
        self.mlp = _MoE(cfg, index, packed)
        self.input_layernorm = ops.DeepseekV4RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = ops.DeepseekV4RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn_hc = ops.DeepseekV4HyperConnection(cfg)
        self.ffn_hc = ops.DeepseekV4HyperConnection(cfg)


class _Cache(_AppendCache):
    def __init__(self, windows):
        super().__init__(windows)
        self.compressed = {}
        self.tails = {}

    def get_compression_tail(self, layer_idx, name):
        return self.tails.get((layer_idx, name))

    def update_compressed_states(self, states, layer_idx, counts, length, group_size, name, tail, groups):
        stream = layer_idx, name
        self.tails[stream] = tail
        history = update_dense_compressed_states(self.compressed.get(stream), states, counts, length, group_size)
        self.compressed[stream] = history
        return history


class StandaloneDeepseekV4(_StandaloneDecoder):
    family = "deepseek_v4"

    def __init__(self, config):
        nn.Module.__init__(self)
        cfg = deepseek_v4_config(config)
        settings = vars(cfg)
        depth = cfg.layers_hidden
        self.config = settings
        self.layer_windows = (cfg.sliding_window,) * depth
        self.window = cfg.sliding_window
        self.model = nn.Module()
        self.model.token_embedding = nn.Embedding(cfg.vocab, cfg.hidden_size)
        self.model.rotary_emb = _Rotary(cfg)
        self.model.hc_head = ops.DeepseekV4HyperHead(cfg)
        self.model.norm = ops.DeepseekV4RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        group = packed_group_size(settings)

        def packed(inputs, outputs, bias):
            return packed_linear(settings, inputs, outputs, group, bias)

        self.model.layers = nn.ModuleList(_Layer(cfg, i, packed) for i in range(depth))
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab, bias=False)
        self.keep_in_fp32 = {
            "fn",
            "base",
            "scale",
            "hc_fn",
            "hc_base",
            "hc_scale",
            "position_bias",
            "sinks",
            "e_score_correction_bias",
        }
        self.keep_in_fp32.update(
            name
            for name, _ in self.named_parameters()
            if ".compressor." in name
            and name.endswith(("kv_proj.weight", "gate.weight", "scorer.weights_proj.weight"))
        )
        self.keep_in_fp32.update(
            f"{name}.weight" for name, module in self.named_modules() if isinstance(module, ops.DeepseekV4RMSNorm)
        )
        self.tie_weights()
        self.eval()

    def normalize_checkpoint_index(self, index):
        refs = {}
        mtp_prefixes = tuple(f"mtp.{i}." for i in range(self.config.get("nextn_predict_layers", 1)))
        for name, ref in index.refs.items():
            if name.startswith(mtp_prefixes):
                continue
            name = name if name.startswith(("model.", "lm_head.")) else "model." + name
            name = {
                "model.embed.weight": "model.token_embedding.weight",
                "model.head.weight": "lm_head.weight",
                "model.hc_head_fn": "model.hc_head.hc_fn",
                "model.hc_head_base": "model.hc_head.hc_base",
                "model.hc_head_scale": "model.hc_head.hc_scale",
            }.get(name, name)
            name = pcre.sub(r"\.hc_(attn|ffn)_(fn|base|scale)$", r".\1_hc.\2", name)
            for src, dst in (
                (".attn_norm.", ".input_layernorm."),
                (".ffn_norm.", ".post_attention_layernorm."),
                (".attn.indexer.weights_proj.", ".self_attn.compressor.indexer.scorer.weights_proj."),
                (".attn.indexer.wq_b.", ".self_attn.compressor.indexer.q_b_proj."),
                (".attn.indexer.compressor.", ".self_attn.compressor.indexer."),
                (".attn.", ".self_attn."),
                (".ffn.", ".mlp."),
                (".attn_sink", ".sinks"),
                (".q_norm.", ".q_a_norm."),
                (".wq_a.", ".q_a_proj."),
                (".wq_b.", ".q_b_proj."),
                (".wo_a.", ".o_a_proj."),
                (".wo_b.", ".o_b_proj."),
                (".wkv.", ".kv_proj."),
                (".wgate.", ".gate."),
                (".ape", ".position_bias"),
                (".gate.bias", ".gate.e_score_correction_bias"),
                (".self_attn.norm.", ".self_attn.kv_norm."),
                (".compressor.norm.", ".compressor.kv_norm."),
                (".indexer.norm.", ".indexer.kv_norm."),
                (".w1.", ".gate."),
                (".w2.", ".down."),
                (".w3.", ".up."),
            ):
                name = name.replace(src, dst)
            # The released MoE router keeps the ``ffn.gate`` spelling; the
            # canonical runtime registers it under ``mlp.router``.
            name = name.replace(".mlp.gate.", ".mlp.router.")
            if name in refs:
                raise ValueError(f"Conflicting DeepSeek V4 checkpoint aliases for {name}")
            refs[name] = ref
        index = CheckpointIndexView(refs)
        return normalize_expert_index(
            index,
            self.config["n_routed_experts"],
            self.config["hidden_size"],
            self.config["moe_intermediate_size"],
            self.family,
        )

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False):
        x = self.embed(input_ids)
        if cache is None and use_cache:
            cache = _Cache(self.layer_windows)
        offset = cache.get_seq_length() if cache is not None else 0
        length = x.size(1)
        if attention_mask is None:
            attention_mask = input_ids.new_ones(x.size(0), offset + length)
        if attention_mask.ndim != 2:
            raise ValueError("DeepSeek V4 requires a 2-D padding mask")
        counts = nn.functional.pad(attention_mask.long().cumsum(-1), (1, 0))
        if position_ids is None:
            if any(kind != "sliding_attention" for kind in self.config["layer_types"]):
                position_ids = (counts[:, -length:] - 1).clamp_min(0)
            else:
                position_ids = (torch.arange(length, device=x.device) + offset).unsqueeze(0)
        allowed = _window_mask(attention_mask, cache, offset, length, self.window, x, 0)
        mask = {
            "sliding_attention": x.new_zeros(allowed.shape).masked_fill(~allowed, torch.finfo(x.dtype).min),
            "compression": counts,
        }
        angles = {kind: self.model.rotary_emb(x, position_ids, kind) for kind in self.model.rotary_emb.recipes}
        streams = x.unsqueeze(-2).expand(-1, -1, self.config["hc_mult"], -1)
        for layer in self.model.layers:
            streams = layer(
                streams,
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=position_ids,
                cache=cache,
                position_embeddings=angles,
            )
        return DecoderOutput(self.lm_head(self.model.norm(self.model.hc_head(streams))), cache)

    def continuous_dispatch(
        self, *, page_size=16, max_batch_size=8, max_prefix_pages=256, max_prefix_state_bytes=DEFAULT_PREFIX_STATE_BYTES,
    ):
        return ContinuousDispatch(
            self,
            device=self.device,
            dtype=self.dtype,
            vocab_size=self.config["vocab"],
            layer_count=len(self.layer_windows),
            layer_windows=self.layer_windows,
            model_masks=True,
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
            max_prefix_state_bytes=max_prefix_state_bytes,
        )
