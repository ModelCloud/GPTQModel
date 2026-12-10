# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The published KDA mapping, including optional schedules and vendor extensions."""


class KimiDeltaConfig(dict):
    """Keep the checkpoint mapping editable while exposing one model-facing vocabulary."""

    def __init__(self, values=(), **kwargs):
        fields = dict(values, **kwargs)
        for name, wire in (("attention_heads", "num_heads"), ("key_value_heads", "num_kv_heads")):
            if name in fields:
                value = fields.pop(name)
                if fields.setdefault(wire, value) != value:
                    raise ValueError(f"Conflicting {name} and {wire} configuration values")
        super().__init__(fields)

    @property
    def attention_heads(self) -> int:
        return self["num_heads"]

    @property
    def key_value_heads(self) -> int:
        return self.get("num_kv_heads") or self.attention_heads

    @property
    def head_dim(self) -> int:
        return self["head_dim"]

    @property
    def conv_kernel(self) -> int:
        return self["short_conv_kernel_size"]

    @property
    def full_gate(self) -> bool:
        return self.get("use_full_rank_gate", False)

    @property
    def gate_lower_bound(self) -> float | None:
        return self.get("gate_lower_bound")


class KimiDeltaConfigMixin:
    """Convert nested input on construction, loader overrides and later reassignment."""

    def __setattr__(self, name, value):
        if name == "linear_attn_config" and value is not None and not isinstance(value, KimiDeltaConfig):
            value = KimiDeltaConfig(value)
        super().__setattr__(name, value)


def set_kda_options(config, linear):
    config["linear_attn_config"] = KimiDeltaConfig(linear)
    config.setdefault("kimi_release_layout", False)
    config.setdefault("kda_use_full_proj", False)
    config.setdefault("kda_use_full_forget_proj", config["kda_use_full_proj"])
    config.setdefault("kda_gate_lower_bound", None)
    config.setdefault("kda_safe_gate", False)
    config.setdefault("kda_allow_neg_eigval", False)
