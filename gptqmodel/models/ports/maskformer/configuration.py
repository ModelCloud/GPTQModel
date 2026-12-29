# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..detr.configuration import DetrConfig
from ..runtime import SubConfigSpec
from ..swin.configuration import SwinConfig


class MaskFormerConfig(ModelingConfig):
    model_type = "maskformer"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(SwinConfig), "decoder_config": SubConfigSpec(DetrConfig)}
    backbone_config: SwinConfig | dict | None = None
    decoder_config: DetrConfig | dict | None = None
    fpn_feature_size: int = 256
    mask_feature_size: int = 256
    num_queries: int = 100
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        for field, cls in (("backbone_config", SwinConfig), ("decoder_config", DetrConfig)):
            value = getattr(self, field)
            if isinstance(value, dict):
                if value.get("model_type", cls.model_type) != cls.model_type:
                    raise ValueError("MaskFormer requires Swin and DETR")
                value = cls.from_dict(value)
            setattr(self, field, value or cls())
        super().__post_init__(**kwargs)
        self.num_queries = self.decoder_config.num_queries
        if self.fpn_feature_size % 32 or min(self.fpn_feature_size, self.mask_feature_size, self.num_queries) < 1:
            raise ValueError("MaskFormer requires positive dimensions and 32 FPN normalization groups")
