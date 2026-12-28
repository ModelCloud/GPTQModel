# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone IQuest-Q1 hybrid-attention MoE decoder."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .attention import repeat_kv
from .checkpoint import CheckpointIndexView
from .dimensions import model_dimensions
from .llama import _MLP, _StandaloneDecoder, packed_linear
from .llama_layers import Float32GainRMSNorm
from .model_config import _positive_float, _positive_int, attention_head_dim
from .model_nodes import describe_text_model
from .nn import apply_rotary_prefix, rotary_cos_sin
from .outputs import DecoderOutput


_LAYER_TYPES = ("full_attention", "sliding_attention")


def _iq_list(value, name, layers):
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list")
    values = list(value)
    for item in values:
        if type(item) is not int or not 0 <= item < layers:
            raise ValueError(f"{name} contains an invalid layer index {item!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicate layer indices")
    return values


def _iq_layer_types(config, layers):
    use_hybrid = config.get("use_hybrid_layers", True)
    if type(use_hybrid) is not bool:
        raise ValueError("use_hybrid_layers must be a boolean")
    if not use_hybrid:
        return ["full_attention"] * layers
    first = list(config.get("first_layers_types", ["full_attention"]))
    block = list(
        config.get(
            "hybrid_layers_types_block",
            [
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
            ],
        )
    )
    repeat = config.get("num_hybrid_layers_block", 21)
    if type(repeat) is not int or repeat < 0:
        raise ValueError("num_hybrid_layers_block must be a nonnegative integer")
    last = list(config.get("last_layers_types", ["full_attention"] * 3))
    values = first + block * repeat + last
    if len(values) != layers or any(kind not in _LAYER_TYPES for kind in values):
        raise ValueError("IQuest-Q1 hybrid layer schedule does not match num_hidden_layers")
    return values


def iquest_q1_config(config):
    """Validate a released IQuest-Q1 config and build standalone runtime fields."""
    config = model_dimensions(config)
    if config.get("model_type") != "iquest_q1":
        raise ValueError("StandaloneIQuestQ1 requires model_type='iquest_q1'")
    architectures = config.get("architectures")
    if architectures and architectures != ["IQuestQ1ForCausalLM"]:
        raise ValueError("StandaloneIQuestQ1 requires an IQuestQ1ForCausalLM checkpoint")
    if config.get("hidden_act", "silu") != "silu":
        raise ValueError("StandaloneIQuestQ1 requires SiLU")
    if config.get("attention_bias", False) or config.get("mlp_bias", False):
        raise ValueError("StandaloneIQuestQ1 requires bias-free projections")
    for name in ("attention_bias", "mlp_bias", "tie_word_embeddings"):
        if name in config and type(config[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    use_over_encoding = config.get("use_over_encoding", False)
    if type(use_over_encoding) is not bool:
        raise ValueError("use_over_encoding must be a boolean")
    if use_over_encoding:
        raise NotImplementedError("IQuest-Q1 over-encoding is not implemented")

    layers = _positive_int(config.get("layers_hidden"), "layers_hidden")
    hidden = _positive_int(config.get("hidden_size"), "hidden_size")
    heads = _positive_int(config.get("attention_heads"), "attention_heads")
    kv_heads = _positive_int(config.get("key_value_heads"), "key_value_heads")
    if heads % kv_heads:
        raise ValueError("attention_heads must be divisible by key_value_heads")
    head_dim = attention_head_dim(config.get("head_dim"), hidden, heads)
    if head_dim % 2:
        raise ValueError("head_dim must be even")
    expert_width = _positive_int(config.get("intermediate_size"), "intermediate_size")
    dense_width = _positive_int(config.get("dense_intermediate_size"), "dense_intermediate_size")
    experts = _positive_int(config.get("experts", config.get("local_experts")), "num_experts")
    top_k = _positive_int(config.get("experts_per_token"), "num_experts_per_tok")
    if top_k > experts:
        raise ValueError("num_experts_per_tok exceeds num_experts")
    config["local_experts"] = experts
    config["experts_per_token"] = top_k
    config["moe_intermediate_size"] = expert_width
    config["dense_intermediate_size"] = dense_width

    mlp_only = _iq_list(config.get("mlp_only_layers", [0]), "mlp_only_layers", layers)
    no_rope = _iq_list(config.get("no_rope_layers", []), "no_rope_layers", layers)
    config["mlp_only_layers"] = mlp_only
    config["no_rope_layers"] = no_rope

    use_sliding = config.get("use_sliding_window", True)
    if type(use_sliding) is not bool:
        raise ValueError("use_sliding_window must be a boolean")
    layer_types = _iq_layer_types(config, layers)
    if use_sliding:
        sliding_window = _positive_int(config.get("sliding_window", 4096), "sliding_window")
    else:
        sliding_window = None
        layer_types = ["full_attention"] * layers
    config["use_sliding_window"] = use_sliding
    config["sliding_window"] = sliding_window
    config["layer_types"] = layer_types

    enable_sink = config.get("enable_sink_attention", True)
    if type(enable_sink) is not bool:
        raise ValueError("enable_sink_attention must be a boolean")
    config["enable_sink_attention"] = enable_sink
    for name, default in (
        ("enable_lm_head_fp32", True),
        ("use_cache", True),
        ("fuse_sink_attention", True),
    ):
        value = config.get(name, default)
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        config[name] = value

    max_positions = _positive_int(
        config.get("max_position_embeddings", 524288), "max_position_embeddings"
    )
    config["max_position_embeddings"] = max_positions
    config["rms_norm_eps"] = _positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps")
    config["max_position_embeddings"] = max_positions

    rotary_dim = config.get("rotary_dim", 32)
    if rotary_dim is None:
        rotary_dim = head_dim
    rotary_dim = _positive_int(rotary_dim, "rotary_dim")
    if rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError("rotary_dim must be even and no larger than head_dim")
    config["rotary_dim"] = rotary_dim
    factor = rotary_dim / head_dim
    config["rotary_dim_fraction"] = factor

    raw = config.get("rope_parameters")
    if raw is None:
        raw = config.get("rope_scaling")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("rope_parameters must be a mapping")
    nested = any(key in _LAYER_TYPES for key in raw)
    specs = {}
    flat = {}
    if nested:
        for kind, spec in raw.items():
            if kind not in _LAYER_TYPES or not isinstance(spec, dict):
                raise ValueError("rope_parameters must map layer types to mappings")
            specs[kind] = dict(spec)
    else:
        flat = dict(raw)
    default_thetas = {
        "full_attention": _positive_float(config.get("rope_theta", 1000000.0), "rope_theta"),
        "sliding_attention": _positive_float(config.get("swa_rope_theta", 10000.0), "swa_rope_theta"),
    }
    rope_parameters = {}
    for kind in _LAYER_TYPES:
        spec = {**flat, **specs.get(kind, {})}
        rope_type = spec.get("rope_type", spec.get("type", "default"))
        if spec.get("type") is not None and spec.get("rope_type") is not None:
            if spec["type"] != spec["rope_type"]:
                raise ValueError("Conflicting RoPE type declarations")
        if rope_type != "default":
            raise ValueError("IQuest-Q1 supports only default RoPE")
        theta = _positive_float(spec.get("rope_theta", default_thetas[kind]), "rope_theta")
        partial = _positive_float(
            spec.get("partial_rotary_factor", factor), "partial_rotary_factor"
        )
        if partial > 1 or abs(partial - factor) > 1e-9:
            raise ValueError("partial_rotary_factor must match rotary_dim / head_dim")
        rope_parameters[kind] = {
            "rope_type": "default",
            "rope_theta": theta,
            "partial_rotary_factor": partial,
        }
    config["rope_parameters"] = rope_parameters

    config.setdefault("attn_out_scale", 1.0)
    config.setdefault("ffn_out_scale", 0.53881590608)
    config.setdefault("first_layer_attn_out_scale", 1.0)
    config.setdefault("first_layer_ffn_out_scale", 1.0)
    config.setdefault("logit_scale", 1.0)
    config.setdefault("softmax_scale", None)
    config.setdefault("embed_scale", 1.0)
    for name in (
        "attn_out_scale",
        "ffn_out_scale",
        "first_layer_attn_out_scale",
        "first_layer_ffn_out_scale",
        "logit_scale",
        "embed_scale",
    ):
        config[name] = _positive_float(config[name], name)
    softmax_scale = config.get("softmax_scale")
    if softmax_scale is not None:
        config["softmax_scale"] = _positive_float(softmax_scale, "softmax_scale")
    return config


def _resize_4d_mask(mask, batch, heads, queries, keys):
    if mask.ndim != 4:
        raise ValueError("4-D attention masks must have shape [batch, heads, query, key]")
    if mask.shape[0] not in (1, batch):
        raise ValueError(f"4-D attention mask batch {mask.shape[0]} does not match {batch}")
    if mask.shape[1] not in (1, heads):
        raise ValueError(f"4-D attention mask heads {mask.shape[1]} does not match {heads}")
    if mask.shape[2] not in (1, queries):
        raise ValueError(
            f"4-D attention mask query length {mask.shape[2]} does not match {queries}"
        )
    if mask.shape[3] not in (1, keys):
        raise ValueError(
            f"4-D attention mask key length {mask.shape[3]} does not match {keys}"
        )
    permitted = mask.bool() if mask.dtype == torch.bool else mask == 0
    if mask.shape[0] == 1:
        permitted = permitted.expand(batch, -1, -1, -1)
    if mask.shape[1] == 1:
        permitted = permitted.expand(-1, heads, -1, -1)
    if mask.shape[2] == 1:
        permitted = permitted.expand(-1, -1, queries, -1)
    if mask.shape[3] == 1:
        permitted = permitted.expand(-1, -1, -1, keys)
    return permitted


class _IQuestQ1Cache:
    def __init__(self):
        self.layers = {}
        self.seen = 0

    def get_seq_length(self, layer_idx=None):
        if layer_idx is not None:
            layer = self.layers.get(layer_idx)
            return 0 if layer is None else layer[0].shape[-2]
        return self.seen

    def update(self, key, value, layer_idx, positions):
        old = self.layers.get(layer_idx)
        if old is not None:
            key = torch.cat((old[0], key), dim=-2)
            value = torch.cat((old[1], value), dim=-2)
            positions = torch.cat((old[2], positions), dim=-1)
        self.layers[layer_idx] = (key, value, positions)
        if layer_idx == 0:
            self.seen += positions.shape[-1] - (old[2].shape[-1] if old is not None else 0)
        return key, value, positions

    def crop(self, tokens_to_remove):
        if not tokens_to_remove:
            return
        count = abs(tokens_to_remove)
        for layer_idx, (key, value, positions) in list(self.layers.items()):
            self.layers[layer_idx] = (
                key[:, :, :-count],
                value[:, :, :-count],
                positions[:, :-count],
            )
        self.seen = max(0, self.seen - count)

    def reset(self):
        self.layers.clear()
        self.seen = 0

    def batch_repeat_interleave(self, repeats):
        for layer_idx, (key, value, positions) in list(self.layers.items()):
            self.layers[layer_idx] = (
                key.repeat_interleave(repeats, dim=0),
                value.repeat_interleave(repeats, dim=0),
                positions.repeat_interleave(repeats, dim=0),
            )

    def batch_select_indices(self, indices):
        for layer_idx, (key, value, positions) in list(self.layers.items()):
            self.layers[layer_idx] = (
                key.index_select(0, indices),
                value.index_select(0, indices),
                positions.index_select(0, indices),
            )

    def reorder_cache(self, beam_idx):
        self.batch_select_indices(beam_idx)


class _IQuestQ1Attention(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.index = index
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.repeats = heads // kv_heads
        self.layer_type = config["layer_types"][index]
        self.window = (
            config["sliding_window"] if self.layer_type == "sliding_attention" else None
        )
        self.scale = (
            float(config["softmax_scale"])
            if config.get("softmax_scale") is not None
            else float(head_dim) ** -0.5
        )
        self.enable_sink = config["enable_sink_attention"]
        hidden = config["hidden_size"]
        eps = config.get("rms_norm_eps", 1e-6)
        self.q = packed_linear(config, hidden, heads * head_dim, group, False)
        self.k = packed_linear(config, hidden, kv_heads * head_dim, group, False)
        self.v = packed_linear(config, hidden, kv_heads * head_dim, group, False)
        self.out = packed_linear(config, heads * head_dim, hidden, group, False)
        self.q_norm = Float32GainRMSNorm(head_dim, eps)
        self.k_norm = Float32GainRMSNorm(head_dim, eps)
        if self.enable_sink:
            self.sink_key = nn.Parameter(torch.randn(kv_heads, head_dim) * 0.02)
        else:
            self.register_parameter("sink_key", None)

    def _sink_heads(self):
        head_ids = torch.arange(self.heads, device=self.sink_key.device)
        return self.sink_key[head_ids // self.repeats]

    def _allowed(
        self, query_positions, key_positions, mask, batch, queries, keys
    ):
        allowed = key_positions.unsqueeze(1) <= query_positions.unsqueeze(2)
        if self.window is not None:
            allowed = allowed & (
                query_positions.unsqueeze(2) - key_positions.unsqueeze(1) < self.window
            )
        allowed = allowed.unsqueeze(1).expand(batch, self.heads, queries, keys)
        if mask is None:
            return allowed
        if isinstance(mask, torch.Tensor) and mask.ndim == 2:
            if mask.shape != (batch, keys):
                raise ValueError(
                    "2-D attention_mask must have shape "
                    f"[{batch}, {keys}], got {tuple(mask.shape)}"
                )
            return allowed & mask.to(device=allowed.device).bool()[
                :, None, None, :
            ].expand_as(allowed)
        if isinstance(mask, torch.Tensor) and mask.ndim == 4:
            return allowed & _resize_4d_mask(
                mask.to(device=allowed.device), batch, self.heads, queries, keys
            )
        raise ValueError(
            "attention_mask must be a 2-D padding mask or a 4-D attention mask"
        )

    def forward(self, hidden, rotations, mask, cache, positions):
        batch, length, _ = hidden.shape
        q = self.q(hidden).view(batch, length, self.heads, self.head_dim)
        k = self.k(hidden).view(batch, length, self.kv_heads, self.head_dim)
        v = self.v(hidden).view(batch, length, self.kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if rotations is not None:
            cos, sin = rotations
            q = apply_rotary_prefix(q.float(), cos.unsqueeze(2), sin.unsqueeze(2)).to(q.dtype)
            k = apply_rotary_prefix(k.float(), cos.unsqueeze(2), sin.unsqueeze(2)).to(k.dtype)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if cache is not None:
            k, v, key_positions = cache.update(k, v, self.index, positions)
        else:
            key_positions = positions
        allowed = self._allowed(
            positions, key_positions, mask, batch, length, key_positions.shape[-1]
        )
        keys = repeat_kv(k, self.repeats)
        values = repeat_kv(v, self.repeats)
        scores = torch.matmul(q.float(), keys.float().transpose(-2, -1)) * self.scale
        masked_scores = scores.masked_fill(~allowed, float("-inf"))
        lse = torch.logsumexp(masked_scores, dim=-1)
        row_max = masked_scores.max(dim=-1, keepdim=True).values
        max_finite = torch.isfinite(row_max)
        safe_max = torch.where(max_finite, row_max, torch.zeros_like(row_max))
        probabilities = torch.exp(masked_scores - safe_max)
        probabilities = torch.where(
            max_finite, probabilities, torch.zeros_like(probabilities)
        )
        denominator = probabilities.sum(dim=-1, keepdim=True)
        safe_denominator = torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
        rounded_probabilities = probabilities.to(hidden.dtype).float()
        pre = torch.matmul(rounded_probabilities, values.float()) / safe_denominator
        pre = torch.where(denominator > 0, pre, torch.zeros_like(pre)).to(hidden.dtype)
        if self.enable_sink:
            sink = self._sink_heads().float()
            sink_logits = (
                (q.float() * sink.unsqueeze(0).unsqueeze(2)).sum(dim=-1) * self.scale
            )
            phi = torch.sigmoid(lse - sink_logits)
        else:
            phi = torch.ones_like(lse)
        context = (pre.float() * phi.unsqueeze(-1)).to(hidden.dtype)
        context = context.transpose(1, 2).reshape(batch, length, -1)
        return self.out(context)


class _IQuestQ1Expert(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        hidden = config["hidden_size"]
        width = config["moe_intermediate_size"]
        self.gate = packed_linear(config, hidden, width, group, False)
        self.up = packed_linear(config, hidden, width, group, False)
        self.down = packed_linear(config, width, hidden, group, False)

    def forward(self, x):
        gate = self.gate(x)
        up = self.up(x)
        act = F.silu(gate) * up
        down = self.down
        if isinstance(down, nn.Linear):
            return F.linear(act.float(), down.weight.float())
        return down(act).float()


class _IQuestQ1MoE(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count = config["local_experts"]
        self.top_k = config["experts_per_token"]
        self.hidden_size = config["hidden_size"]
        self.num_experts = count
        self.router = nn.Linear(self.hidden_size, count, bias=False)
        self.experts = nn.ModuleList(
            _IQuestQ1Expert(config, group) for _ in range(count)
        )

    def forward(self, hidden):
        logits = F.linear(hidden.float(), self.router.weight.float())
        order = torch.argsort(logits, dim=-1, descending=True, stable=True)
        top = order[:, : self.top_k]
        selected = logits.gather(-1, top)
        weights = torch.softmax(selected, dim=-1)
        flat = hidden.reshape(-1, self.hidden_size)
        tokens = flat.shape[0]
        selected_count = top.shape[-1]
        expert_ids, slots = top.flatten().sort(stable=True)
        experts = torch.arange(
            1, self.num_experts + 1, device=expert_ids.device
        )
        ends = torch.searchsorted(expert_ids, experts).tolist()
        flat_weights = weights.flatten()
        accumulation = torch.zeros(
            (tokens, self.hidden_size), dtype=torch.float32, device=flat.device
        )
        start = 0
        for expert_idx, end in enumerate(ends):
            if start == end:
                continue
            token_rows = slots[start:end] // selected_count
            expert_hidden = flat[token_rows]
            down = self.experts[expert_idx](expert_hidden)
            weight = flat_weights[slots[start:end]].float().unsqueeze(-1)
            weighted = (down * weight).to(hidden.dtype)
            accumulation.index_add_(0, token_rows, weighted.float())
            start = end
        return accumulation.to(hidden.dtype).reshape_as(hidden)


class _IQuestQ1Layer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.index = index
        self.layer_type = config["layer_types"][index]
        self.no_rope = index in config["no_rope_layers"]
        self.self_attn = _IQuestQ1Attention(
            config, index, heads, kv_heads, head_dim, group
        )
        eps = config.get("rms_norm_eps", 1e-6)
        width = config["hidden_size"]
        self.input_layernorm = Float32GainRMSNorm(width, eps)
        self.attn_out_norm = Float32GainRMSNorm(width, eps)
        self.post_attention_layernorm = Float32GainRMSNorm(width, eps)
        self.attn_scale = (
            config["first_layer_attn_out_scale"]
            if index == 0
            else config["attn_out_scale"]
        )
        self.ffn_scale = (
            config["first_layer_ffn_out_scale"]
            if index == 0
            else config["ffn_out_scale"]
        )
        if index in config["mlp_only_layers"]:
            dense_config = {**config, "intermediate_size": config["dense_intermediate_size"]}
            self.mlp = _MLP(dense_config, group)
        else:
            self.mlp = _IQuestQ1MoE(config, group)
        if index == 0:
            self.ffn_out_norm = Float32GainRMSNorm(width, config.get("rms_norm_eps", 1e-6))

    def forward(self, hidden, rotations, mask, cache):
        if isinstance(rotations, dict):
            positions = rotations["positions"]
            layer_rotations = None if self.no_rope else rotations[self.layer_type]
        else:
            positions = torch.arange(hidden.size(1), device=hidden.device)[None, :].expand(
                hidden.size(0), -1
            )
            layer_rotations = rotations
        attention_input = self.input_layernorm(hidden)
        attention = self.self_attn(
            attention_input, layer_rotations, mask, cache, positions
        )
        attention = self.attn_out_norm(attention) * self.attn_scale
        if self.index == 0:
            residual = hidden + attention
        else:
            residual = attention_input + attention
        ffn_input = self.post_attention_layernorm(residual)
        mlp = self.mlp(ffn_input)
        if self.index == 0:
            mlp = self.ffn_out_norm(mlp) * self.ffn_scale
        else:
            mlp = mlp * self.ffn_scale
        return residual + mlp


class StandaloneIQuestQ1(_StandaloneDecoder):
    family = "iquest_q1"
    layer_class = _IQuestQ1Layer
    norm_class = Float32GainRMSNorm
    cache_class = _IQuestQ1Cache

    def __init__(self, config):
        config = iquest_q1_config(config)
        self.dense_projections = config.get("quantization_config") is None
        super().__init__(config)
        self.max_positions = config["max_position_embeddings"]
        self.enable_lm_head_fp32 = config["enable_lm_head_fp32"]
        self.logit_scale = float(config["logit_scale"])
        self.attn_out_scale = float(config["attn_out_scale"])
        self.ffn_out_scale = float(config["ffn_out_scale"])
        self.first_attn_scale = float(config["first_layer_attn_out_scale"])
        self.first_ffn_scale = float(config["first_layer_ffn_out_scale"])
        self.softmax_scale = config["softmax_scale"]
        self.enable_sink = config["enable_sink_attention"]
        self.layer_types = tuple(config["layer_types"])
        self.no_rope_layers = frozenset(config["no_rope_layers"])
        self.rope_by_type = {}
        for kind in set(self.layer_types):
            window = self.layer_windows[self.layer_types.index(kind)]
            self.rope_by_type[kind] = self.rope[window]
        describe_text_model(self)

    def rotary_embeddings(self, position_ids, dtype):
        result = {"positions": position_ids}
        for kind in set(self.layer_types):
            rope = self.rope_by_type[kind]
            width = int(self.head_dim * rope["partial_rotary_factor"])
            exponent = (
                torch.arange(0, width, 2, device=position_ids.device, dtype=torch.float32)
                / width
            )
            inv = 1.0 / rope["theta"] ** exponent
            result[kind] = rotary_cos_sin(position_ids, inv, dtype)
        return result

    def project_logits(self, hidden):
        if self.enable_lm_head_fp32:
            logits = F.linear(hidden.float(), self.lm_head.weight.float())
        else:
            logits = self.lm_head(hidden)
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        return logits

    def validate_position_ids(self, position_ids, batch, length):
        super().validate_position_ids(position_ids, batch, length)
        if position_ids.numel() and (
            position_ids.amin() < 0 or position_ids.amax() >= self.max_positions
        ):
            raise ValueError("position_ids must be nonnegative and below max_position_embeddings")

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        **layer_inputs,
    ):
        del layer_inputs
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or not input_ids.size(1):
                raise ValueError("input_ids must be a nonempty matrix of token IDs")
            if input_ids.is_floating_point() or input_ids.is_complex() or input_ids.dtype == torch.bool:
                raise ValueError("input_ids must be an integer tensor")
            if input_ids.numel():
                low = int(input_ids.amin().item())
                high = int(input_ids.amax().item())
                if low < 0 or high >= self.config["vocab"]:
                    raise ValueError("input_ids contains an id outside the embedding table")
            hidden = self.embed(input_ids)
        else:
            if (
                inputs_embeds.ndim != 3
                or not inputs_embeds.size(1)
                or inputs_embeds.size(-1) != self.config["hidden_size"]
            ):
                raise ValueError("inputs_embeds must have shape [batch, sequence, hidden_size]")
            if not inputs_embeds.is_floating_point():
                raise ValueError("inputs_embeds must be floating point")
            hidden = inputs_embeds
        if cache is not None and not isinstance(cache, _IQuestQ1Cache):
            raise ValueError("StandaloneIQuestQ1 requires its package-owned cache")
        if not use_cache:
            cache = None
        elif cache is None:
            cache = _IQuestQ1Cache()
        offset = cache.get_seq_length() if cache is not None else 0
        length = hidden.shape[1]
        batch = hidden.shape[0]
        if attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.shape != (batch, offset + length):
                raise ValueError(
                    "2-D attention_mask must cover the current and all cached tokens"
                )
        if position_ids is None:
            position_ids = (
                torch.arange(offset, offset + length, device=hidden.device)[None, :]
                .expand(batch, -1)
                .clone()
            )
        else:
            if not isinstance(position_ids, torch.Tensor):
                raise ValueError("position_ids must be a tensor")
            if position_ids.ndim == 1:
                position_ids = position_ids.unsqueeze(0)
            if position_ids.ndim != 2:
                raise ValueError("position_ids must have shape [sequence] or [batch, sequence]")
            if position_ids.shape[0] not in (1, batch) or position_ids.shape[1] != length:
                raise ValueError("position_ids must match the batch and sequence length")
            position_ids = position_ids.to(device=hidden.device, dtype=torch.long)
            if position_ids.shape[0] == 1 and batch != 1:
                position_ids = position_ids.expand(batch, -1)
        self.validate_position_ids(position_ids, batch, length)
        rotations = self.rotary_embeddings(position_ids, hidden.dtype)
        for layer in self.text_backbone.layers:
            hidden = layer(hidden, rotations, attention_mask, cache)
        hidden = self.model.norm(hidden)
        return DecoderOutput(self.project_logits(hidden), cache)

    def normalize_checkpoint_index(self, index):
        refs = {}
        for source, ref in index.refs.items():
            name = _checkpoint_to_runtime(source)
            if name.endswith(".mlp.experts.fc"):
                prefix = name[: -len(".fc")]
                shape = ref.shape
                if len(shape) != 3 or shape[1] % 2:
                    raise ValueError(f"Invalid expert fc bank {source}: {shape}")
                count, rows, cols = shape
                if count <= 0:
                    raise ValueError(f"Invalid expert fc bank {source}: {shape}")
                expert_bytes = ref.wire.nbytes // count
                row_bytes = expert_bytes // rows
                half = rows // 2
                begin = ref.wire.begin
                for expert in range(count):
                    base = begin + expert * expert_bytes
                    gate = replace(
                        ref,
                        wire=ref.wire._replace(
                            shape=(half, cols),
                            begin=base,
                            end=base + half * row_bytes,
                        ),
                    )
                    up = replace(
                        ref,
                        wire=ref.wire._replace(
                            shape=(half, cols),
                            begin=base + half * row_bytes,
                            end=base + rows * row_bytes,
                        ),
                    )
                    refs[f"{prefix}.{expert}.gate.weight"] = gate
                    refs[f"{prefix}.{expert}.up.weight"] = up
                continue
            if name.endswith(".mlp.experts.proj"):
                prefix = name[: -len(".proj")]
                shape = ref.shape
                if len(shape) != 3 or shape[0] <= 0:
                    raise ValueError(f"Invalid expert projection bank {source}: {shape}")
                count, rows, cols = shape
                size = ref.wire.nbytes // count
                begin = ref.wire.begin
                for expert in range(count):
                    part = replace(
                        ref,
                        wire=ref.wire._replace(
                            shape=(rows, cols),
                            begin=begin + expert * size,
                            end=begin + (expert + 1) * size,
                        ),
                    )
                    refs[f"{prefix}.{expert}.down.weight"] = part
                continue
            if name in refs:
                raise ValueError(f"Conflicting IQuest-Q1 checkpoint keys for {name}")
            refs[name] = ref
        return CheckpointIndexView(refs)

    def checkpoint_export_key(self, name):
        return _runtime_to_checkpoint(name)


def _checkpoint_to_runtime(name):
    if name.startswith("model.embed_tokens."):
        name = "model.token_embedding." + name[len("model.embed_tokens.") :]
    name = name.replace(".attention_norm.", ".input_layernorm.")
    name = name.replace(".feed_forward_norm.", ".post_attention_layernorm.")
    name = name.replace(".self_attn.q_proj.", ".self_attn.q.")
    name = name.replace(".self_attn.k_proj.", ".self_attn.k.")
    name = name.replace(".self_attn.v_proj.", ".self_attn.v.")
    name = name.replace(".self_attn.o_proj.", ".self_attn.out.")
    if name.endswith(".self_attn.sink_k"):
        name = name[: -len("sink_k")] + "sink_key"
    name = name.replace(".mlp.gate_proj.", ".mlp.gate.")
    name = name.replace(".mlp.up_proj.", ".mlp.up.")
    name = name.replace(".mlp.down_proj.", ".mlp.down.")
    return name


def _runtime_to_checkpoint(name):
    if name.startswith("model.token_embedding."):
        name = "model.embed_tokens." + name[len("model.token_embedding.") :]
    name = name.replace(".input_layernorm.", ".attention_norm.")
    name = name.replace(".post_attention_layernorm.", ".feed_forward_norm.")
    for source, target in (
        ("q", "q_proj"),
        ("k", "k_proj"),
        ("v", "v_proj"),
        ("out", "o_proj"),
    ):
        name = name.replace(f".self_attn.{source}.", f".self_attn.{target}.")
    if name.endswith(".self_attn.sink_key"):
        name = name[: -len("sink_key")] + "sink_k"
    for source, target in (
        ("gate", "gate_proj"),
        ("up", "up_proj"),
        ("down", "down_proj"),
    ):
        name = name.replace(f".mlp.{source}.", f".mlp.{target}.")
    return name


__all__ = ["StandaloneIQuestQ1", "iquest_q1_config"]
