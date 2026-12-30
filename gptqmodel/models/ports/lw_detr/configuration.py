# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..configuration import ModelingConfig
from ..depth_anything.configuration import DepthAnythingDinoV2Config
from ..runtime import SubConfigSpec


class LwDetrVisionConfig(DepthAnythingDinoV2Config):
    model_type = "lw_detr_vit"
    attribute_map = {"layerscale_value": "cae_init_values"}
    image_size: int = 1024
    patch_size: int = 16
    hidden_size: int = 192
    num_hidden_layers: int = 6
    num_attention_heads: int = 12
    out_indices: list[int] | tuple[int, ...] = (2, 4, 6)
    cae_init_values: float = 0.1
    num_windows_side: int = 4
    num_windows: int = 16
    pretrain_image_size: int = 224
    window_block_indices: list[int] | tuple[int, ...] = (0, 2, 4)
    use_absolute_position_embeddings: bool = True
    dropout_prob: float = 0.0

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.windows_side < 1 or self.windows != self.windows_side**2:
            raise ValueError("LW-DETR requires a square grid of windows")
        if (
            not self.use_absolute_position_embeddings
            or self.pretrain_image_size < self.patch_size
            or self.pretrain_image_size % self.patch_size
        ):
            raise ValueError("LW-DETR requires a square pretrained patch grid")


class LwDetrConfig(ModelingConfig):
    model_type = "lw_detr"
    attribute_map = {
        "d_model": "hidden_size",
        "decoder_attention_heads": "decoder_self_attention_heads",
        "decoder_sampling_points": "decoder_n_points",
    }
    sub_configs_defaults = {"backbone_config": SubConfigSpec(LwDetrVisionConfig)}
    backbone_config: LwDetrVisionConfig | dict | None = None
    hidden_size: int = 256
    decoder_self_attention_heads: int = 8
    decoder_cross_attention_heads: int = 16
    decoder_ffn_dim: int = 2048
    decoder_layers: int = 3
    decoder_n_points: int = 2
    num_feature_levels: int = 1
    num_queries: int = 100
    group_detr: int = 13
    c2f_num_blocks: int = 3
    hidden_expansion: float = 0.5
    batch_norm_eps: float = 1e-5
    activation_function: str = "silu"
    decoder_activation_function: str = "relu"
    attention_dropout: float = 0.0
    projector_scale_factors: list[float] | tuple[float, ...] = (1.0,)
    projector_out_channels: int = 256

    def __post_init__(self, **kwargs):
        if self.backbone_config is None:
            self.backbone_config = LwDetrVisionConfig()
        elif isinstance(self.backbone_config, dict):
            if self.backbone_config.get("model_type", "lw_detr_vit") != "lw_detr_vit":
                raise ValueError("LW-DETR requires a windowed ViT backbone")
            self.backbone_config = LwDetrVisionConfig.from_dict(self.backbone_config)
        super().__post_init__(**kwargs)
        if not isinstance(self.backbone_config, LwDetrVisionConfig):
            raise ValueError("LW-DETR requires a windowed ViT backbone")
        if (
            self.feature_levels != 1
            or tuple(self.projector_scale_factors) != (1.0,)
            or self.projector_out_channels != self.hidden_size
        ):
            raise ValueError("LW-DETR supports the single-scale detector")
        if min(
            self.group_detr,
            self.num_queries,
            self.decoder_layers,
            self.decoder_attention_heads,
            self.decoder_cross_attention_heads,
            self.decoder_sampling_points,
        ) < 1 or any(
            self.hidden_size % n for n in (4, self.decoder_attention_heads, self.decoder_cross_attention_heads)
        ):
            raise ValueError("Invalid LW-DETR decoder geometry")
