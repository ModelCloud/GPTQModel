# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Ling 3.x text decoding with KDA and gated latent attention."""

import math
from functools import partial

from torch import nn

from .bailing import _BailingMoE, _validate_routing
from .bailing_hybrid import _BailingHybridDecoder, _BailingLatentAttention, _periodic_recurrent
from .kda import KimiDeltaAttention
from .llama import _MLP, _Layer, _positive_int, _rotary


def _profile(config):
    fields = ("hidden_size", "num_hidden_layers", "num_attention_heads", "layer_group_size",
              "first_k_dense_replace", "moe_intermediate_size", "q_lora_rank")
    released = {
        (2560, 42, 32, 6, 2, 768, None): "3.0",
        (4096, 72, 64, 8, 4, 1280, 1536): "3.1",
    }.get(tuple(config.get(field) for field in fields))
    explicit = config.get("bailing_v3_profile")
    if explicit is not None:
        if explicit not in ("3.0", "3.1") or (released is not None and released != explicit):
            raise ValueError("Invalid Bailing v3 clipping profile for this checkpoint geometry")
        return explicit
    if released is None:
        raise ValueError("Ambiguous Bailing v3 geometry; set bailing_v3_profile to '3.0' or '3.1'")
    return released


def _limits(config, key, count, profile):
    values = config.get(key)
    if profile == "3.0" or values is None:
        return (None,) * count
    if not isinstance(values, (tuple, list)) or len(values) != count or any(
        type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values
    ):
        raise ValueError(f"{key} must declare one finite nonnegative limit per layer")
    return tuple(value or None for value in values)


class _GatedLatentAttention(_BailingLatentAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        style = config["gated_attention_proj_granularity_type"]
        if style is not None:
            channels = heads if style == "head_wise" else heads * self.value_width
            self.g_proj = nn.Linear(config["hidden_size"], channels, bias=False)

    def project_context(self, x, context):
        if hasattr(self, "g_proj"):
            gate = self.g_proj(x).float().sigmoid().to(context.dtype)
            context = context * gate.unflatten(-1, (self.heads, -1))
        return super().project_context(x, context)


class _BailingV3Layer(_Layer):
    attention_name = "attention"

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.recurrent = _periodic_recurrent(index, config["layer_group_size"], config["num_hidden_layers"])
        mlp = _MLP
        if index >= config["first_k_dense_replace"]:
            mlp = partial(
                _BailingMoE, routed_limit=config["routed_limits"][index], shared_limit=config["shared_limits"][index],
            )
        attention = self.make_kda if self.recurrent else _GatedLatentAttention
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=mlp, attention_class=attention)

    @staticmethod
    def make_kda(config, index, heads, kv_heads, head_dim, group):
        return KimiDeltaAttention(config, index, group)


class StandaloneBailingV3(_BailingHybridDecoder):
    checkpoint_label = "Bailing v3"
    layer_class = _BailingV3Layer
    keep_in_fp32 = _BailingHybridDecoder.keep_in_fp32 + ("A_log", "dt_bias")

    def __init__(self, config):
        profile = _profile(config)
        settings = {
            "head_dim": 128, "rms_norm_eps": 1e-6, "rope_theta": 6000000, "kv_lora_rank": 512,
            "q_lora_rank": None, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
            "layer_group_size": 6, "short_conv_kernel_size": 4, "first_k_dense_replace": 2,
            "n_group": 8, "topk_group": 4, "num_experts": 512, "num_experts_per_tok": 8,
            "num_shared_experts": 1, "moe_intermediate_size": 768, "routed_scaling_factor": 2.5,
            "norm_topk_prob": True, "kda_lower_bound": -5.0, "kda_safe_gate": True,
            "gated_attention_proj_granularity_type": "head_wise", "num_nextn_predict_layers": 0,
            "rope_interleave": True, **config, "architectures": None, "legacy_gqa": False, "kda_use_full_proj": True,
        }
        count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
        heads = _positive_int(settings.get("num_attention_heads"), "num_attention_heads")
        period = _positive_int(settings["layer_group_size"], "layer_group_size")
        for key in ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "short_conv_kernel_size"):
            _positive_int(settings[key], key)
        if settings["q_lora_rank"] is not None:
            _positive_int(settings["q_lora_rank"], "q_lora_rank")
        first, mtp = settings["first_k_dense_replace"], settings["num_nextn_predict_layers"]
        if type(first) is not int or not 0 <= first <= count or type(mtp) is not int or not 0 <= mtp <= 1:
            raise ValueError("Invalid Bailing v3 dense or auxiliary layer count")
        if (
            not settings.get("no_kda_lora", True) or settings.get("use_kda_lora", False)
            or settings["kda_safe_gate"] is not True or settings.get("num_key_value_heads", heads) != heads
            or settings.get("sliding_window") is not None or settings["qk_rope_head_dim"] % 2
            or settings["gated_attention_proj_granularity_type"] not in (None, "head_wise", "element_wise")
            or any(settings.get(key) for key in ("use_nGPT", "value_norm", "up_proj_norm", "use_mla_nope",
                                               "attention_bias", "use_bias", "use_qkv_bias", "mlp_bias", "scale_router_input"))
        ):
            raise ValueError("Unsupported Bailing v3 KDA or MLA configuration")
        bound = settings["kda_lower_bound"]
        if type(bound) not in (int, float) or not math.isfinite(bound) or bound >= 0:
            raise ValueError("Bailing v3 KDA requires a finite negative safe gate bound")
        settings.update(
            kda_gate_lower_bound=bound,
            linear_attn_config={
                "num_heads": heads, "num_kv_heads": heads, "head_dim": _positive_int(settings["head_dim"], "head_dim"),
                "short_conv_kernel_size": settings["short_conv_kernel_size"],
            },
            routed_limits=_limits(settings, "expert_swiglu_limit_list", count, profile),
            shared_limits=_limits(settings, "share_expert_swiglu_limit_list", count, profile),
        )
        layer_types = settings.pop("layer_types", None)
        schedule = ["linear_attention" if _periodic_recurrent(i, period, count) else "full_attention" for i in range(count)]
        if layer_types is not None and layer_types != schedule:
            raise ValueError("Bailing v3 requires its published periodic KDA and MLA schedule")
        _validate_routing(settings)
        super().__init__(settings)
        if self.rope["type"] != "default":
            raise ValueError("Bailing v3 supports standard rotary embeddings")
        self.config["architectures"] = config.get("architectures")
        self.packed_config = dict(config, bailing_v3_profile=profile)
        self.auxiliary_tensor_prefixes = (f"model.layers.{count}.",) if mtp else ()

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.config["qk_rope_head_dim"], self.rope, dtype)

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        # The released KDA path processes physical token rows, including padding.
        return layer(x, context, None if layer.recurrent else mask, cache)
