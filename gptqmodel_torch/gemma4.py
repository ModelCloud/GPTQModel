# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 causal decoders with per-layer token inputs and shared attention KV."""

import math

import torch
from torch import nn

from .gemma import GemmaScaledRMSNorm as _Norm
from .gemma import _gemma_attention, _GemmaEmbedding, _GemmaMLP
from .gemma_config import gemma4_decoder_config, gemma4_layer_configs
from .llama import _StandaloneDecoder, packed_group_size, packed_linear
from .mixtral import apply_experts, normalize_expert_index
from .nn import apply_rotary, rotary_cos_sin, scaled_embedding_ids


def gemma4_rotary_embeddings(position_ids, widths, parameters, dtype):
    out = {}
    for kind, dim in widths.items():
        p = parameters[kind]
        freq = p["rope_theta"] ** (-torch.arange(0, dim, 2, device=position_ids.device, dtype=torch.float32) / dim)
        if p["rope_type"] == "proportional":
            freq[int(dim * p["partial_rotary_factor"]) // 2 :] = 0
        out[kind] = tuple(t.unsqueeze(1) for t in rotary_cos_sin(position_ids, freq, dtype))
    return out



class _Attention(nn.Module):
    def __init__(self, cfg, layer, index, kind, shared, source, group):
        super().__init__()
        self.index = index
        self.kind = kind
        self.shared = shared
        self.source = source
        width = cfg["hidden_size"]
        self.dim = layer["head_dim"]
        self.heads = layer["attention_heads"]
        kv = layer["key_value_heads"]
        self.repeats = self.heads // kv
        eps = cfg["rms_norm_eps"]
        bias = cfg["attention_bias"]
        self.q_proj = packed_linear(cfg, width, self.heads * self.dim, group, bias)
        self.q_norm = _Norm(self.dim, eps)
        if not shared:
            self.k_proj = packed_linear(cfg, width, kv * self.dim, group, bias)
            self.k_norm = _Norm(self.dim, eps)
            self.v_norm = _Norm(self.dim, eps, False)
            self.shared_kv_projection = kind == "full_attention" and cfg["attention_k_eq_v"]
            if not self.shared_kv_projection:
                self.v_proj = packed_linear(cfg, width, kv * self.dim, group, bias)
        self.o_proj = packed_linear(cfg, self.heads * self.dim, width, group, bias)

    def forward(self, x, rotation, mask, cache, shared_kv):
        shape = (*x.shape[:2], -1, self.dim)
        q = apply_rotary(self.q_norm(self.q_proj(x).reshape(shape)).transpose(1, 2), *rotation)
        if self.shared:
            k, v = shared_kv[self.kind]
        else:
            raw = self.k_proj(x).reshape(shape)
            v = raw if self.shared_kv_projection else self.v_proj(x).reshape(shape)
            k = apply_rotary(self.k_norm(raw).transpose(1, 2), *rotation)
            v = self.v_norm(v).transpose(1, 2)
            if cache is not None:
                k, v = cache.update(k, v, self.index)
            if self.source:
                shared_kv[self.kind] = (k, v)
        if self.repeats != 1:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)
        y = _gemma_attention(q, k, v, mask, 1.0)
        return self.o_proj(y.transpose(1, 2).reshape(*x.shape[:2], -1))


class _Router(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, experts = config["hidden_size"], config["experts"]
        self.norm = _Norm(width, config["rms_norm_eps"], False)
        self.proj = nn.Linear(width, experts, bias=False)
        self.scale = nn.Parameter(torch.ones(width))
        self.per_expert_scale = nn.Parameter(torch.ones(experts))
        self.width_scale = width ** -0.5
        self.top_k = config["top_k_experts"]

    def forward(self, tokens):
        logits = self.proj(self.norm(tokens) * self.scale * self.width_scale)
        probabilities = logits.softmax(-1, dtype=torch.float32)
        weights, experts = probabilities.topk(self.top_k)
        weights = (weights / weights.sum(-1, keepdim=True)) * self.per_expert_scale[experts]
        return experts, weights


class Gemma4FeedForwardLayer(nn.Module):
    """Preserve the dense and routed branch parameter names across Gemma 4 families."""

    def __init__(self, config, intermediate, group, *, routed):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.mlp = _GemmaMLP({**config, "intermediate_size": intermediate}, group)
        self.pre_feedforward_layernorm = _Norm(width, eps)
        self.post_feedforward_layernorm = _Norm(width, eps)
        if routed:
            self.router = _Router(config)
            expert = {**config, "intermediate_size": config["moe_intermediate_size"]}
            self.experts = nn.ModuleList(_GemmaMLP(expert, group) for _ in range(config["experts"]))
            self.pre_feedforward_layernorm_2 = _Norm(width, eps)
            self.post_feedforward_layernorm_1 = _Norm(width, eps)
            self.post_feedforward_layernorm_2 = _Norm(width, eps)

    def feed_forward(self, residual):
        dense = self.mlp(self.pre_feedforward_layernorm(residual))
        if hasattr(self, "experts"):
            tokens = residual.flatten(0, 1)
            experts, weights = self.router(tokens)
            mixed = apply_experts(self.pre_feedforward_layernorm_2(tokens), self.experts, experts, weights)
            dense = self.post_feedforward_layernorm_1(dense) + self.post_feedforward_layernorm_2(mixed.reshape_as(dense))
        return self.post_feedforward_layernorm(dense)


def normalize_gemma4_expert_index(index, config, family, layers):
    return normalize_expert_index(
        index, config.get("experts"), config["hidden_size"], config.get("moe_intermediate_size"),
        family, module="", layers=layers,
    )


class _Layer(Gemma4FeedForwardLayer):
    def __init__(self, cfg, layer, index, kind, shared, source, group, ple_width):
        intermediate = layer["intermediate_size"] * (2 if shared and cfg["use_double_wide_mlp"] else 1)
        super().__init__(cfg, intermediate, group, routed=cfg["enable_moe_block"])
        width, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.self_attn = _Attention(cfg, layer, index, kind, shared, source, group)
        self.input_layernorm = _Norm(width, eps)
        self.post_attention_layernorm = _Norm(width, eps)
        self.register_buffer("layer_scalar", torch.ones(1))
        if ple_width:
            self.per_layer_input_gate = packed_linear(cfg, width, ple_width, group, False)
            self.per_layer_projection = packed_linear(cfg, ple_width, width, group, False)
            self.post_per_layer_input_norm = _Norm(width, eps)

    def forward(self, x, rotation, mask, cache, shared_kv, per_layer):
        x = x + self.post_attention_layernorm(
            self.self_attn(self.input_layernorm(x), rotation, mask, cache, shared_kv)
        )
        x = x + self.feed_forward(x)
        if per_layer is not None:
            gate = self.mlp.act_fn(self.per_layer_input_gate(x))
            x = x + self.post_per_layer_input_norm(self.per_layer_projection(gate * per_layer))
        return x * self.layer_scalar


class StandaloneGemma4Text(_StandaloneDecoder):
    family = "gemma4_text"
    architecture = "Gemma4ForCausalLM"
    block_class = _Layer
    final_full_attention = True
    uses_per_layer_inputs = True
    has_language_head = True

    def __init__(self, config):
        nn.Module.__init__(self)
        cfg = gemma4_decoder_config(
            config, self.family, self.architecture,
            final_full_attention=self.final_full_attention,
        )
        schedule = cfg["layer_types"]
        layers, self.rotary_widths = gemma4_layer_configs(cfg)
        self.layer_windows = tuple(cfg["sliding_window"] if kind == "sliding_attention" else None for kind in schedule)
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
        self.config = cfg
        self.schedule = schedule
        width = cfg["hidden_size"]
        eps = cfg["rms_norm_eps"]
        group = packed_group_size(cfg)
        self.model = nn.Module()
        self.model.embed_tokens = _GemmaEmbedding(cfg["vocab"], width)
        self.ple_width = cfg["ple"].embed_dim if self.uses_per_layer_inputs else 0
        if self.ple_width:
            self.model.embed_tokens_per_layer = nn.Embedding(
                cfg["ple"].vocab, cfg["layers_hidden"] * self.ple_width
            )
            self.model.per_layer_model_projection = nn.Linear(width, cfg["layers_hidden"] * self.ple_width, bias=False)
            self.model.per_layer_projection_norm = _Norm(self.ple_width, eps)
        self.model.layers = nn.ModuleList(
            self.block_class(cfg, {**cfg, **layer}, index, kind, shared, source, group, self.ple_width)
            for index, (kind, layer, shared, source) in enumerate(layers)
        )
        self.rotary = cfg["rope_parameters"]
        self.model.norm = _Norm(width, eps)
        self.lm_head = nn.Linear(width, cfg["vocab"], bias=False) if self.has_language_head else nn.Identity()
        if self.has_language_head:
            self.tie_weights()
        self.eval()

    def normalize_checkpoint_index(self, index, *, layers="model.layers"):
        if not self.config["enable_moe_block"]:
            return index
        return normalize_gemma4_expert_index(index, self.config, "Gemma 4", layers)

    def rotary_embeddings(self, position_ids, dtype):
        return gemma4_rotary_embeddings(position_ids, self.rotary_widths, self.rotary, dtype)

    def lookup_per_layer_inputs(self, ids):
        terms = self.model.embed_tokens_per_layer(ids).unflatten(-1, (-1, self.ple_width))
        return terms * terms.new_tensor(math.sqrt(self.ple_width))

    def _per_layer_inputs(self, x, ids, terms):
        if terms is None:
            if ids is None:
                weight = self.model.embed_tokens.weight
                ids = scaled_embedding_ids(weight, math.sqrt(weight.size(1)), x)
            terms = self.lookup_per_layer_inputs(ids)
        elif terms.shape != (*x.shape[:2], len(self.model.layers), self.ple_width):
            raise ValueError("per_layer_inputs must match batch, sequence, layer count and per-layer input width")
        return (self.project_per_layer_inputs(x) + terms) * 2**-0.5

    def project_per_layer_inputs(self, x):
        projected = self.model.per_layer_model_projection(x) * self.config["hidden_size"] ** -0.5
        return self.model.per_layer_projection_norm(projected.unflatten(-1, (-1, self.ple_width)))

    def run_layers(self, x, input_ids, rotations, masks, cache, *, per_layer_inputs=None):
        if per_layer_inputs is not None and not self.ple_width:
            raise ValueError("This Gemma 4 decoder has no per-layer input embeddings")
        inputs = self._per_layer_inputs(x, input_ids, per_layer_inputs) if self.ple_width else None
        shared = {}
        for i, (layer, kind, window) in enumerate(zip(self.model.layers, self.schedule, self.layer_windows)):
            x = layer(x, rotations[kind], masks[window], cache, shared, None if inputs is None else inputs[:, :, i])
        return x

    def project_logits(self, hidden):
        logits = self.lm_head(hidden)
        cap = self.config["final_logit_softcapping"]
        return logits if cap is None else (logits / cap).tanh() * cap


class StandaloneGemma4UnifiedText(StandaloneGemma4Text):
    uses_per_layer_inputs = False
    family = "gemma4_unified_text"
    architecture = "Gemma4UnifiedForCausalLM"
