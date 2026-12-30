# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Four HGNet stages feed a mask branch and three-scale RT-DETR pyramid."""

from ..pp_doclayout_v2.configuration import LayoutBackboneConfig
from ..rt_detr_v2.configuration import RTDetrConfig
from ..runtime import SubConfigSpec


class PPDocLayoutV3Config(RTDetrConfig):
    model_type = "pp_doclayout_v3"
    sub_configs_defaults = {"backbone_config": SubConfigSpec(LayoutBackboneConfig)}
    backbone_config: LayoutBackboneConfig | dict | None = None
    num_labels: int = 25
    encoder_in_channels: tuple | list = (512, 1024, 2048)
    decoder_layers: int = 6
    hidden_expansion: float = 1.0
    global_pointer_head_size: int = 64
    mask_feature_channels: tuple | list = (64, 64)
    x4_feat_dim: int = 128

    def _normalize_backbone(self):
        if isinstance(self.backbone_config, LayoutBackboneConfig):
            return self.backbone_config
        return LayoutBackboneConfig.from_dict({
            "out_features": ["stage1", "stage2", "stage3", "stage4"], **(self.backbone_config or {}),
        })

    def _feature_widths(self):
        backbone = self.backbone_config
        if (not self.freeze_backbone_batch_norms or self.use_timm_backbone or self.use_pretrained_backbone
                or backbone.feature_stages != (0, 1, 2, 3) or self.x4_feat_dim != backbone.stage_out_channels[0]
                or self.learn_initial_query or self.global_pointer_head_size < 1
                or tuple(self.mask_feature_channels) != (64, 64)):
            raise ValueError("PP-DocLayoutV3 requires four frozen HGNet stages and mask-guided queries")
        return tuple(backbone.stage_out_channels[1:])
