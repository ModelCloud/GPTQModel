# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HGNetV2 and quadrilateral detector settings."""

from ..pp_doclayout_v2.configuration import LayoutBackboneConfig
from ..rt_detr_v2.configuration import RTDetrConfig
from ..runtime import SubConfigSpec


class PPDocLayoutV4Config(RTDetrConfig):
    model_type = "pp_doclayout_v4"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(LayoutBackboneConfig)}
    backbone_config: LayoutBackboneConfig | dict | None = None
    num_labels: int = 25
    encoder_in_channels: tuple | list = (512, 1024, 2048)
    decoder_layers: int = 6
    hidden_expansion: float = 1.0
    deform_conv_width: int = 128
    deform_kbins: int = 41
    deform_krange: float = 1.5
    deform_level: int = 1
    deform_out: bool = True
    deform_pred: bool = True
    s2r_steps: int = 3
    s2r_damping: float = 0.5
    s2r_a_init: float = 0.0
    s2r_b_init: float = 1.0
    s2r_learnable_b: bool = False
    use_s2r: bool = True
    global_pointer_head_size: int = 64
    gp_dropout_value: float = 0.1

    def _normalize_backbone(self):
        if isinstance(self.backbone_config, LayoutBackboneConfig):
            return self.backbone_config
        return LayoutBackboneConfig.from_dict(self.backbone_config or {})

    def _feature_widths(self):
        backbone = self.backbone_config
        if not self.freeze_backbone_batch_norms or self.use_timm_backbone or self.use_pretrained_backbone:
            raise ValueError("PP-DocLayoutV4 requires a local frozen HGNetV2 backbone")
        return tuple(backbone.stage_out_channels[i] for i in backbone.feature_stages)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not (self.deform_out and self.deform_pred and self.use_s2r) or self.s2r_learnable_b:
            raise ValueError("PP-DocLayoutV4 requires page deformation and fixed-scale successor fusion")
        if not 0 <= self.deform_level < len(self.encoder_in_channels) or self.deform_kbins < 2 or self.s2r_steps < 1:
            raise ValueError("Invalid page deformation or reading order geometry")
