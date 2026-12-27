# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interpret ViP-LLaVA's ordered CLIP layer selection."""

from ..native.llava.configuration_llava import LlavaConfig


_DEFAULT_FEATURE_LAYERS = (-2, -5, -8, -11, 6)


class VipLlavaConfig(LlavaConfig):
    model_type = "vipllava"
    vision_feature_layer: int | list[int] | tuple[int, ...] = _DEFAULT_FEATURE_LAYERS
    projector_layernorm_eps: float = 1e-5

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config_dict = dict(config_dict)
        legacy_norm_flag = "projector_layernorm" in config_dict
        config_dict.pop("projector_layernorm", None)
        if "vision_feature_layers" in config_dict:
            config_dict["vision_feature_layer"] = config_dict.pop("vision_feature_layers")
        elif legacy_norm_flag and config_dict.get("vision_feature_layer") == -2:
            # The first release wrote a stale single layer and a disabled norm flag,
            # although its projector consumes five layers and owns a learned norm.
            config_dict["vision_feature_layer"] = list(_DEFAULT_FEATURE_LAYERS)
        return super().from_dict(config_dict, **kwargs)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if isinstance(self.vision_feature_layer, tuple):
            self.vision_feature_layer = list(self.vision_feature_layer)
