# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


class DecoderGeometryOverrides:
    """Apply checkpoint loader overrides before deriving decoder geometry."""

    geometry_fields = ("hidden_size", "num_attention_heads", "head_dim", "num_hidden_layers", "layer_types", "first_k_dense_replace", "mlp_layer_types")

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        overrides = {
            key: kwargs.pop(key) for key in cls.geometry_fields
            if key in kwargs and (key in cls.__dataclass_fields__ or key in config_dict)
        }
        return super().from_dict({**config_dict, **overrides}, **kwargs)


class InferredHeadDim(DecoderGeometryOverrides):
    """Derive a missing attention head width before rotary configuration is validated."""

    def __post_init__(self, **kwargs):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        super().__post_init__(**kwargs)
