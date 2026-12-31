# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ergo text decoding with normalized expert updates and gated residuals."""

from functools import partial

import torch
from torch import nn

from .activations import ACT2FN
from .ergo_checkpoint import is_native_ergo, normalize_ergo_index
from .ergo_ops import ErgoFP32Linear, ErgoResidualGate, ErgoRMSNorm, ergo_fp32_linear
from .llama import _Attn, _Layer, _positive_float, _positive_int, _rotary, _StandaloneDecoder, packed_linear
from .llama_layers import TwoProjectionMLP
from .mixtral import apply_experts, select_expert_scores
from .mx import E8M0Linear
from .nn import rotate_pairs


class _ErgoAttn(_Attn):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        if heads * head_dim != config["hidden_size"]:
            raise ValueError("Ergo query heads must span the hidden width")
        self.index = index
        self.head_dim = head_dim
        self.kv_groups = heads // kv_heads
        self.scale = None
        self.widths = tuple(n * head_dim for n in (heads, kv_heads, kv_heads))
        self.local = config["layer_types"][index] == "sliding_attention"
        self.global_scale = config.get("global_attention_scale")
        self.fused_qkv = packed_linear(config, config["hidden_size"], sum(self.widths), group, False)
        self.out = packed_linear(config, self.widths[0], config["hidden_size"], group, False)
        self.per_head_qk_norm = True
        self.q_norm = ErgoRMSNorm(head_dim, config["rms_norm_eps"])
        self.k_norm = ErgoRMSNorm(head_dim, config["rms_norm_eps"])

    def project_qkv(self, x):
        return self.fused_qkv(x).split(self.widths, dim=-1)

    def position_qk(self, q, k, rotations):
        if self.local:
            cos, sin = (table[..., ::2] for table in rotations)
            return rotate_pairs(q, sin, cos).to(q.dtype), rotate_pairs(k, sin, cos).to(k.dtype)
        if self.global_scale is not None:
            factor = self.global_scale**0.5
            return q * factor, k * factor
        return q, k


class _ErgoMLP(TwoProjectionMLP):
    def __init__(self, config, group, *, intermediate=None, normalized=False, native=False):
        width = config["hidden_size"]
        if intermediate is None:
            intermediate = config["first_dense_intermediate_size"]
        linear = E8M0Linear if native else partial(packed_linear, config, group_size=group)
        super().__init__(width, intermediate, bias=False, linear=linear)
        self.act_fn = ACT2FN["relu2"]
        self.norm = ErgoRMSNorm(width, config["rms_norm_eps"]) if normalized else nn.Identity()

    def forward(self, x):
        return self.norm(super().forward(x))


class _ErgoRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        count = config["experts"]
        self.top_k = config["experts_per_token"]
        self.scale = config["moe_routed_scaling_factor"]
        self.linear = ErgoFP32Linear(config["hidden_size"], count, bias=False, dtype=torch.float32)
        self.register_buffer("e_score_correction_bias", torch.empty(count, dtype=torch.float32))

    def forward(self, tokens):
        scores = self.linear(tokens).sigmoid()
        chosen, indices = select_expert_scores(scores, self.e_score_correction_bias, self.top_k, normalize=False)
        weights = chosen / (chosen.sum(dim=-1, keepdim=True) + 1e-20) * self.scale
        return weights.to(tokens.dtype).float(), indices


class _ErgoMoE(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        self.router = _ErgoRouter(config)
        self.experts = nn.ModuleList(
            _ErgoMLP(config, group, intermediate=config["moe_intermediate_size"], normalized=True,
                     native=is_native_ergo(config))
            for _ in range(config["experts"])
        )
        self.shared_experts = _ErgoMLP(config, group, intermediate=config["shared_intermediate_size"], normalized=True)

    def forward(self, x):
        tokens = x.flatten(0, 1)
        weights, indices = self.router(tokens)
        routed = apply_experts(tokens, self.experts, indices, weights, accumulation_dtype=torch.float32)
        return routed.to(x.dtype).reshape_as(x) + self.shared_experts(x)


class _ErgoLayer(_Layer):
    attn_class = _ErgoAttn
    norm_class = ErgoRMSNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        mlp_class = _ErgoMLP if config["mlp_layer_types"][index] == "dense" else _ErgoMoE
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=mlp_class)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.pre_feedforward_layernorm = ErgoRMSNorm(width, eps)
        self.post_feedforward_layernorm = ErgoRMSNorm(width, eps)
        self.attn_residual_gate = ErgoResidualGate(width)
        self.feedforward_residual_gate = ErgoResidualGate(width)

    def forward(self, x, rotations, mask, cache, *, activation_dtype):
        attended = self.self_attn(self.input_layernorm(x).to(activation_dtype), rotations, mask, cache)
        x = self.attn_residual_gate(self.post_attn_layernorm(attended.float()), x)
        update = self.mlp(self.pre_feedforward_layernorm(x).to(activation_dtype))
        return self.feedforward_residual_gate(self.post_feedforward_layernorm(update.float()), x)


class StandaloneErgo(_StandaloneDecoder):
    family = "ergo"
    layer_class = _ErgoLayer
    norm_class = ErgoRMSNorm
    activation_dtype_key = "lm_head.weight"

    def __init__(self, config):
        options = {
            "vocab": 262144, "hidden_size": 8192, "attn_heads": 64, "kv_heads": 8,
            "layers_hidden": 64, "dense_blocks": 1, "first_dense_intermediate_size": 32768,
            "moe_intermediate_size": 4096, "shared_intermediate_size": 8192, "experts": 256,
            "experts_per_token": 8, "moe_routed_scaling_factor": 8**0.5, "rms_norm_eps": 1e-12,
            "rope_theta": 1000000., "hidden_act": "relu2", "tie_word_embeddings": False, **config,
        }
        depth = _positive_int(options["layers_hidden"], "layers_hidden")
        count = _positive_int(options["experts"], "experts")
        top_k = _positive_int(options["experts_per_token"], "experts_per_token")
        stride = _positive_int(options.get("global_attention_every_n_layers", 4), "global_attention_every_n_layers")
        dense = options["dense_blocks"]
        if type(dense) is not int or not 0 <= dense <= depth:
            raise ValueError("Ergo num_dense_blocks must fit the decoder depth")
        if options.get("mlp_layer_types") is None:
            options["mlp_layer_types"] = ["dense" if i < dense else "sparse" for i in range(depth)]
        if options.get("layer_types") is None:
            options["layer_types"] = ["full_attention" if (i + 1) % stride == 0 else "sliding_attention" for i in range(depth)]
        local_window = options.get("local_attention_window", options.get("sliding_window", 512))
        if options.setdefault("sliding_window", local_window) != local_window:
            raise ValueError("Ergo local_attention_window and sliding_window disagree")
        rope = options.get("rope_parameters")
        if isinstance(rope, dict) and ("sliding_attention" in rope or "full_attention" in rope):
            if rope.get("full_attention") is not None:
                raise ValueError("Ergo full attention does not use rotary positions")
            options["rope_parameters"] = rope.get("sliding_attention")
        for field in ("first_dense_intermediate_size", "moe_intermediate_size", "shared_intermediate_size"):
            _positive_int(options[field], field)
        if options.get("global_attention_scale") is not None:
            _positive_float(options["global_attention_scale"], "global_attention_scale")
        _positive_float(options["moe_routed_scaling_factor"], "moe_routed_scaling_factor")
        mlps = options["mlp_layer_types"]
        if (
            not isinstance(mlps, list) or len(mlps) != depth or any(kind not in ("dense", "sparse") for kind in mlps)
            or top_k > count or options["hidden_act"] != "relu2"
            or options.get("moe_routing_method", "sigmoid_topk") != "sigmoid_topk"
            or options.get("moe_expert_output_rms_norm", True) is not True
            or any(options.get(k) for k in ("moe_latent_size", "attention_bias", "mlp_bias", "tie_word_embeddings"))
        ):
            raise ValueError("Expected Ergo squared ReLU, normalized sigmoid-routed experts, and bias-free projections")
        options.setdefault("intermediate_size", options["moe_intermediate_size"])
        self.has_native_packed_weights = self.dense_projections = is_native_ergo(options)
        super().__init__(options)
        self.keep_in_fp32 = {"model.token_embedding.weight", "e_score_correction_bias"} | {
            f"{name}.weight" for name, module in self.named_modules()
            if isinstance(module, (ErgoRMSNorm, ErgoResidualGate, ErgoFP32Linear))
        }

    @property
    def _runtime_weight(self):
        return self.lm_head.weight

    def prepare_embeddings(self, hidden):
        return hidden.float()

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.head_dim, self.rope, torch.float32, interleaved=True)

    def run_layers(self, x, input_ids, rotations, masks, cache, **layer_inputs):
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = layer(x, rotations, masks[window], cache, activation_dtype=self.dtype)
        return x

    def project_logits(self, hidden):
        return ergo_fp32_linear(hidden.to(self.dtype), self.lm_head.weight)

    @staticmethod
    def checkpoint_export_key(name):
        return name.replace(".attn_residual_gate.", ".attention_residual_gate.")

    def normalize_checkpoint_index(self, index):
        return normalize_ergo_index(index, self.config, native=self.has_native_packed_weights)
