# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


class DecoderGeometryOverrides:
    """Apply checkpoint loader overrides before deriving decoder geometry."""

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        fields = ("hidden_size", "num_attention_heads", "head_dim", "num_hidden_layers", "layer_types")
        overrides = {key: kwargs.pop(key) for key in fields if key in kwargs and key in cls.__dataclass_fields__}
        return super().from_dict({**config_dict, **overrides}, **kwargs)
