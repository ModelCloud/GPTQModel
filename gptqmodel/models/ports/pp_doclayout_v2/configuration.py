# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PP-DocLayoutV2 combines HGNetV2-L, an RT-DETR pyramid, and region ordering."""

from ..configuration import ModelingConfig
from ..pp_ocrv5_server_rec.configuration import HGNetV2Config
from ..rt_detr_v2.configuration import RTDetrConfig
from ..runtime import SubConfigSpec


class LayoutBackboneConfig(HGNetV2Config):
    stem_strides: tuple | list = (2, 1, 1, 2, 1)
    stage_downsample: tuple | list = (False, True, True, True)
    stage_downsample_strides: tuple | list = (2, 2, 2, 2)
    out_features: tuple | list = ("stage2", "stage3", "stage4")

    @property
    def feature_stages(self):
        return tuple(int(stage.removeprefix("stage")) - 1 for stage in self.out_features)


class ReadingOrderConfig(ModelingConfig):
    model_type = "pp_doclayout_v2_reading_order"
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_attention_heads: int = 8
    num_hidden_layers: int = 6
    layer_norm_eps: float = 1e-5
    vocab_size: int = 4
    num_classes: int = 20
    start_token_id: int = 0
    pad_token_id: int = 1
    end_token_id: int = 2
    pred_token_id: int = 3
    type_vocab_size: int = 1
    max_position_embeddings: int = 514
    max_2d_position_embeddings: int = 1024
    coordinate_size: int = 171
    shape_size: int = 170
    relation_bias_embed_dim: int = 16
    relation_bias_theta: int = 10000
    relation_bias_scale: int = 100
    global_pointer_head_size: int = 64
    hidden_act: str = "gelu"
    tril_mask: bool = True
    has_spatial_attention_bias: bool = True
    has_relative_attention_bias: bool = False


class PPDocLayoutV2Config(RTDetrConfig):
    model_type = "pp_doclayout_v2"
    sub_configs_defaults = {
        "backbone_config": SubConfigSpec(LayoutBackboneConfig),
        "reading_order_config": SubConfigSpec(ReadingOrderConfig),
    }
    backbone_config: LayoutBackboneConfig | dict | None = None
    reading_order_config: ReadingOrderConfig | dict | None = None
    num_labels: int = 25
    encoder_in_channels: tuple | list = (512, 1024, 2048)
    decoder_layers: int = 6
    hidden_expansion: float = 1.0
    class_order: tuple | list = (4,2,14,1,5,7,8,6,11,11,9,13,10,10,1,2,3,0,2,2,12,1,2,15,6)
    class_thresholds: tuple | list = (0.5,0.5,0.5,0.5,0.5,0.4,0.4,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.4,0.5,0.4,0.5,0.5,0.45,0.5,0.4,0.4,0.5)

    def _normalize_backbone(self):
        if isinstance(self.backbone_config, LayoutBackboneConfig):
            return self.backbone_config
        return LayoutBackboneConfig.from_dict(self.backbone_config or {})

    def _feature_widths(self):
        backbone = self.backbone_config
        if not self.freeze_backbone_batch_norms or self.use_timm_backbone or self.use_pretrained_backbone:
            raise ValueError("PP-DocLayoutV2 requires a local frozen HGNetV2 backbone")
        return tuple(backbone.stage_out_channels[i] for i in backbone.feature_stages)

    def __post_init__(self, **kwargs):
        if not isinstance(self.reading_order_config, ReadingOrderConfig):
            self.reading_order_config = ReadingOrderConfig.from_dict(self.reading_order_config or {})
        super().__post_init__(**kwargs)
        order = self.reading_order_config
        if len(self.class_order) != self.num_labels or len(self.class_thresholds) != self.num_labels or any(
            index < 0 or index >= order.classes for index in self.class_order
        ):
            raise ValueError("PP-DocLayoutV2 requires one threshold and reading class per label")
        if (order.hidden_size % order.attention_heads or order.relation_bias_embed_dim % 2
                or not order.has_spatial_attention_bias or order.has_relative_attention_bias
                or order.max_position_embeddings < self.queries + 4):
            raise ValueError("Unsupported reading order geometry")
