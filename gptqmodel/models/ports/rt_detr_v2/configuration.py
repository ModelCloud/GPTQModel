# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the released ResNet-vd, hybrid encoder and box decoder geometry."""

from ..configuration import ModelingConfig
from ..runtime import SubConfigSpec


class RTDetrV2ResNetConfig(ModelingConfig):
    model_type = "rt_detr_resnet"
    embedding_size: int = 64
    num_channels: int = 3
    hidden_sizes: tuple | list = (64, 128, 256, 512)
    depths: tuple | list = (2, 2, 2, 2)
    out_features: tuple | list = ("stage2", "stage3", "stage4")
    out_indices: tuple | list = (2, 3, 4)
    hidden_act: str = "relu"
    layer_type: str = "basic"
    downsample_in_first_stage: bool = False

    @property
    def feature_indices(self):
        return tuple(int(stage.removeprefix("stage")) - 1 for stage in self.out_features)


class RTDetrV2Config(ModelingConfig):
    model_type = "rt_detr_v2"
    attribute_map = {
        "hidden_size": "d_model", "num_attention_heads": "encoder_attention_heads",
        "num_hidden_layers": "encoder_layers",
    }
    sub_configs_defaults = {"backbone_config": SubConfigSpec(RTDetrV2ResNetConfig)}
    backbone_config: RTDetrV2ResNetConfig | dict | None = None
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = False
    num_labels: int = 80
    d_model: int = 256
    encoder_hidden_dim: int = 256
    encoder_in_channels: tuple | list = (128, 256, 512)
    encoder_layers: int = 1
    encoder_attention_heads: int = 8
    encoder_ffn_dim: int = 1024
    encoder_activation_function: str = "gelu"
    decoder_layers: int = 3
    decoder_attention_heads: int = 8
    decoder_in_channels: tuple | list = (256, 256, 256)
    decoder_ffn_dim: int = 1024
    decoder_activation_function: str = "relu"
    activation_function: str = "silu"
    decoder_method: str = "default"
    decoder_n_points: int = 4
    decoder_n_levels: int = 3
    decoder_offset_scale: float = 0.5
    num_feature_levels: int = 3
    feat_strides: tuple | list = (8, 16, 32)
    encode_proj_layers: tuple | list = (2,)
    num_queries: int = 300
    num_denoising: int = 100
    positional_encoding_temperature: int = 10000
    eval_size: tuple | list | None = None
    anchor_image_size: tuple | list | None = None
    normalize_before: bool = False
    hidden_expansion: float = 0.5
    dropout: float = 0.0
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    batch_norm_eps: float = 1e-5
    layer_norm_eps: float = 1e-5
    freeze_backbone_batch_norms: bool = True
    learn_initial_query: bool = False
    with_box_refine: bool = True
    use_focal_loss: bool = True
    use_timm_backbone: bool = False
    use_pretrained_backbone: bool = False

    # The published RT-DETRv2 feature pyramid uses three RepVGG blocks per CSP.
    depth_mult = 1.0

    def __post_init__(self, **kwargs):
        self.backbone_config = self._normalize_backbone()
        super().__post_init__(**kwargs)
        widths = self._feature_widths()
        levels = self.feature_levels
        if (widths != tuple(self.encoder_in_channels) or levels != len(widths)
                or levels != self.decoder_n_levels or levels != len(self.decoder_in_channels)
                or any(x != self.encoder_hidden_dim for x in self.decoder_in_channels)):
            raise ValueError("RT-DETRv2 feature levels must match the backbone, pyramid and decoder widths")
        if (len(self.encode_proj_layers) != 1 or not 0 <= self.encode_proj_layers[0] < levels
                or not self.with_box_refine or not self.use_focal_loss or self.decoder_method != "default"):
            raise ValueError("RT-DETR requires one intra-scale stack and bilinear focal detection")
        if (min(self.layers_hidden, self.decoder_layers, self.queries, self.decoder_n_points) < 1
                or self.encoder_hidden_dim % 4 or self.encoder_hidden_dim % self.attention_heads
                or self.hidden_size % self.decoder_attention_heads):
            raise ValueError("RT-DETR requires nonempty layers and compatible attention geometry")
        if self.eval_size is not None or self.anchor_image_size is not None:
            raise ValueError("RT-DETR uses dynamic feature positions and anchors for the released layout")
        self.decoder_points = (self.decoder_n_points,) * levels

    def _normalize_backbone(self):
        if self.backbone_config is None:
            return RTDetrV2ResNetConfig()
        if isinstance(self.backbone_config, dict):
            return RTDetrV2ResNetConfig.from_dict(self.backbone_config)
        return self.backbone_config

    def _feature_widths(self):
        backbone = self.backbone_config
        if (backbone.model_type != "rt_detr_resnet" or backbone.layer_type != "basic"
                or self.use_timm_backbone or self.use_pretrained_backbone or backbone.downsample_in_first_stage
                or not self.freeze_backbone_batch_norms):
            raise ValueError("RT-DETR requires the native basic ResNet-vd backbone with frozen batch norms")
        indices = backbone.feature_indices
        if len(backbone.depths) != len(backbone.hidden_sizes) or any(
            not 0 <= index < len(backbone.depths) for index in indices
        ):
            raise ValueError("RT-DETR has invalid backbone stage indices")
        return tuple(backbone.hidden_sizes[index] for index in indices)


class RTDetrConfig(RTDetrV2Config):
    """Original RT-DETR scales offsets by a fixed count per feature level."""

    model_type = "rt_detr"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.decoder_offset_scale != 0.5:
            raise ValueError("RT-DETR uses half-box sampling offsets")
