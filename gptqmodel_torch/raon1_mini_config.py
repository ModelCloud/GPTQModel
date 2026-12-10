# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Raon1-Mini layer schedule and released reasoning-effort controls."""

import math
from dataclasses import dataclass
from types import SimpleNamespace

from .config_group import FlatConfigGroup, expand_groups
from .model_config import _positive_float, _positive_int


RELEASED_MLA_LAYERS = (4, 8, 12, 16, 20, 24, 25)
RELEASED_RDA_LAYERS = tuple(i for i in range(1, 26) if i not in RELEASED_MLA_LAYERS)


@dataclass(frozen=True)
class RaonDeltaAttentionConfig(FlatConfigGroup):
    """Recurrent projections and depthwise convolution for one delta-attention block."""

    heads: int
    head_dim: int
    decay_rank: int = 128
    conv_kernel_size: int = 4
    gate_lower_bound: float | None = -5.0

    wire_fields = {
        "num_heads": "heads",
        "head_dim": "head_dim",
        "rda_decay_rank": "decay_rank",
        "conv_kernel_size": "conv_kernel_size",
        "gate_lower_bound": "gate_lower_bound",
    }

    @classmethod
    def from_layout(cls, layout, decay_rank, heads, head_dim):
        return cls(
            heads=int(layout.get("num_heads", heads)),
            head_dim=int(layout.get("head_dim", head_dim)),
            decay_rank=decay_rank,
            conv_kernel_size=int(layout.get("conv_kernel_size", 4)),
            gate_lower_bound=layout.get("gate_lower_bound", -5.0),
        )

    @classmethod
    def expand_checkpoint(cls, config):
        """Combine grouped geometry with the checkpoint's schedules and opaque RDA metadata."""
        if "recurrent_attention" not in config:
            return config
        result = config.copy()
        grouped = result.pop("recurrent_attention")
        layout = result.get("rda_config")
        if layout is None:
            layout = {"rda_layers": list(RELEASED_RDA_LAYERS), "mla_layers": list(RELEASED_MLA_LAYERS)}
        values = dict(layout)
        if "rda_decay_rank" in result:
            values["rda_decay_rank"] = result["rda_decay_rank"]
        values["recurrent_attention"] = grouped
        expand_groups(values, {"recurrent_attention": cls})
        if "rda_decay_rank" in values:
            result["rda_decay_rank"] = values.pop("rda_decay_rank")
        result["rda_config"] = values
        return result


def validate_mxfp8_source(metadata):
    if metadata.get("quant_method") != "mxfp8" or metadata.get("weight_block_size") != [1, 32]:
        raise ValueError("Raon routed MXFP8 storage requires weight_block_size=[1, 32].")
    if metadata.get("activation_scheme", "dynamic") != "dynamic" or metadata.get("dequantize", False):
        raise ValueError("Raon MXFP8 source requires dynamic activations and published encoded storage.")


def is_raon_moe_layer(index, experts, first_dense, frequency):
    return bool(experts and index >= first_dense and index % frequency == 0)


class RaonLayout(SimpleNamespace):
    def is_rda_layer(self, index):
        return index + 1 in self.rda_layers

    def is_moe_layer(self, index):
        return is_raon_moe_layer(index, self.experts, self.first_k_dense_replace, self.moe_layer_freq)


def raon_layout(config):
    fields = {
        "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
        "rms_norm_eps": 1e-5, "mla_latent_norm_eps": 1e-6, "raon_mhc_selector_eps": 1e-5,
        "raon_mhc_post_factor": 2.0, "moe_intermediate_size": 1088, "moe_router_activation_func": "sigmoid",
        "moe_renormalize": True, "routed_scaling_factor": 1.0, "first_k_dense_replace": 1,
        "moe_layer_freq": 1, "q_lora_rank": 576, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128, "mla_use_output_gate": True,
        "raon_mhc_streams": 4, "rda_decay_rank": 128,
    }
    rda = config.get("rda_config")
    if rda is None:
        rda = {"rda_layers": RELEASED_RDA_LAYERS, "mla_layers": RELEASED_MLA_LAYERS}
    if not isinstance(rda, dict) or rda.get("full_rank_gate", True) is not True:
        raise ValueError("Raon requires full-rank delta-attention output gates")
    linear, attention = rda.get("rda_layers", ()), rda.get("mla_layers", ())
    count = config["layers_hidden"]
    if (
        not isinstance(linear, (tuple, list)) or not isinstance(attention, (tuple, list))
        or not all(type(i) is int for i in (*linear, *attention))
        or sorted((*linear, *attention)) != list(range(1, count + 1))
    ):
        raise ValueError("Raon RDA and MLA schedules must partition the one-based decoder layers")
    if (
        config.get("hidden_act", "situ") != "situ" or config.get("mla_use_nope", True) is not True
        or config.get("rope_parameters") is not None or config.get("sliding_window") is not None
    ):
        raise ValueError("Raon requires SiTU and NoPE attention")
    layout = RaonLayout(
        **{name: config.get(name, default) for name, default in fields.items()},
        attention_heads=config["attention_heads"], experts=config.get("experts", 128),
        experts_per_token=config.get("experts_per_token", 6), shared_experts=config.get("shared_experts", 1),
    )
    if layout.raon_mhc_streams is None:
        layout.raon_mhc_streams = fields["raon_mhc_streams"]
    if _positive_int(layout.raon_mhc_streams, "raon_mhc_streams") < 2:
        raise ValueError("Raon mHC requires at least two streams")
    for name in ("raon_mhc_selector_eps", "raon_mhc_post_factor"):
        if getattr(layout, name) is None:
            setattr(layout, name, fields[name])
    for name in ("activation_situ_beta", "activation_situ_linear_beta", "rms_norm_eps", "mla_latent_norm_eps", "raon_mhc_selector_eps"):
        _positive_float(getattr(layout, name), name)
    for name in ("moe_layer_freq", "q_lora_rank", "kv_lora_rank", "v_head_dim", "rda_decay_rank"):
        _positive_int(getattr(layout, name), name)
    if layout.experts and not 0 < layout.experts_per_token <= layout.experts:
        raise ValueError("Raon router top-k must fit the expert count")
    layout.hidden_size = config["hidden_size"]
    layout.intermediate_size = config["intermediate_size"]
    layout.rda_layers = frozenset(linear)
    default_dim = config.get("head_dim") or layout.hidden_size // layout.attention_heads
    for key, default in (("num_heads", layout.attention_heads), ("head_dim", default_dim), ("conv_kernel_size", 4)):
        _positive_int(rda.get(key, default), f"rda_config.{key}")
    layout.recurrent_attention = RaonDeltaAttentionConfig.from_layout(rda, layout.rda_decay_rank, layout.attention_heads, default_dim)
    layout._attn_implementation = "eager"
    return layout


def reasoning_effort_fields(settings, count, is_moe_layer):
    if settings is None:
        return frozenset(), {}, None
    if not isinstance(settings, dict):
        raise ValueError("Raon reasoning_effort_steering must be a mapping")
    layers, scales, default = (settings.get(name) for name in ("layers", "alpha", "default"))
    if (
        not isinstance(layers, (list, tuple))
        or not all(type(i) is int and 0 <= i < count and is_moe_layer(i) for i in layers)
        or len(layers) != len(set(layers))
        or not isinstance(scales, dict) or any(
            type(name) is not str or type(value) not in (int, float) or not math.isfinite(value) or value < 0
            for name, value in scales.items()
        ) or default == "none" or (default is not None and (not isinstance(default, str) or default not in scales))
    ):
        raise ValueError("Invalid Raon reasoning effort layers or coefficients")
    return frozenset(layers), {**scales, "none": scales.get("none") or 0.1}, default


def reasoning_effort_alpha(scales, default, effort):
    effort = default if effort is None else effort
    if effort is None or (not scales and effort == "none"):
        return 0.0
    if not isinstance(effort, str) or effort not in scales:
        raise ValueError(f"Unknown Raon reasoning effort {effort!r}")
    return scales[effort]
