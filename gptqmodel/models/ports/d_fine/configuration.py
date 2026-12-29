# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the D-FINE HGNet, hybrid encoder, and decoder checkpoint geometry."""

from ..configuration import ModelingConfig
from ..pp_ocrv5_server_rec.configuration import HGNetV2Config
from ..runtime import SubConfigSpec


class DFineBackboneConfig(HGNetV2Config):
    stem_channels: tuple | list = (3, 16, 16)
    stem_strides: tuple | list = (2, 1, 1, 2, 1)
    stage_in_channels: tuple | list = (16, 64, 256, 512)
    stage_mid_channels: tuple | list = (16, 32, 64, 128)
    stage_out_channels: tuple | list = (64, 256, 512, 1024)
    stage_blocks: tuple | list = (1, 1, 2, 1)
    stage_layers: tuple | list = (3, 3, 3, 3)
    stage_downsample: tuple | list = (False, True, True, True)
    stage_downsample_strides: tuple | list = (2, 2, 2, 2)
    use_learnable_affine_block: bool = True
    out_features: tuple | list = ("stage3", "stage4")

    @property
    def feature_stages(self):
        return tuple(int(feature.removeprefix("stage")) - 1 for feature in self.out_features)


class DFineConfig(ModelingConfig):
    model_type = "d_fine"
    attribute_map = {"hidden_size": "d_model", "num_attention_heads": "encoder_attention_heads"}
    sub_configs_defaults = {"backbone_config": SubConfigSpec(DFineBackboneConfig)}
    backbone_config: DFineBackboneConfig | dict | None = None
    num_labels: int = 80
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = False
    d_model: int = 128
    encoder_hidden_dim: int = 128
    encoder_in_channels: tuple | list = (512, 1024)
    encoder_layers: int = 1
    encoder_attention_heads: int = 8
    encoder_ffn_dim: int = 512
    encoder_activation_function: str = "gelu"
    decoder_activation_function: str = "relu"
    activation_function: str = "silu"
    decoder_layers: int = 3
    decoder_attention_heads: int = 8
    decoder_ffn_dim: int = 512
    decoder_in_channels: tuple | list = (128, 128)
    decoder_n_points: int | tuple | list = (6, 6)
    decoder_offset_scale: float = 0.5
    decoder_method: str = "default"
    num_feature_levels: int = 2
    feat_strides: tuple | list = (16, 32)
    encode_proj_layers: tuple | list = (1,)
    num_queries: int = 300
    num_denoising: int = 100
    position_embedding_temperature: int = 10000
    positional_encoding_temperature: int | None = None
    max_num_bins: int = 32
    reg_scale: float = 4.0
    up: float = 0.5
    eval_idx: int = -1
    layer_scale: float = 1.0
    eval_size: tuple | list | None = None
    anchor_image_size: tuple | list | None = None
    top_prob_values: int = 4
    lqe_hidden_dim: int = 64
    lqe_layers: int = 2
    dropout: float = 0.0
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    layer_norm_eps: float = 1e-5
    batch_norm_eps: float = 1e-5
    depth_mult: float = 0.5
    hidden_expansion: float = 0.34
    normalize_before: bool = False
    freeze_backbone_batch_norms: bool = True
    learn_initial_query: bool = False
    use_focal_loss: bool = True

    def __post_init__(self, **kwargs):
        if self.positional_encoding_temperature is not None:
            self.position_embedding_temperature = self.positional_encoding_temperature
        if self.backbone_config is None:
            self.backbone_config = DFineBackboneConfig()
        elif isinstance(self.backbone_config, dict):
            self.backbone_config = DFineBackboneConfig.from_dict(self.backbone_config)
        super().__post_init__(**kwargs)
        levels = self.num_feature_levels
        channels = tuple(self.backbone_config.stage_out_channels[i] for i in self.backbone_config.feature_stages)
        if (self.backbone_config.model_type != "hgnet_v2" or tuple(self.encoder_in_channels) != channels
                or len(channels) != levels or len(self.decoder_in_channels) != levels
                or any(width != self.encoder_hidden_dim for width in self.decoder_in_channels)):
            raise ValueError("D-FINE requires the released HGNetV2 feature layout")
        if (len(self.encode_proj_layers) != 1 or not 0 <= self.encode_proj_layers[0] < levels
                or min(self.encoder_layers, self.decoder_layers, self.num_queries) < 1):
            raise ValueError("D-FINE requires a single active hybrid encoder sequence and a nonempty decoder")
        if (self.encoder_hidden_dim % 4 or self.encoder_hidden_dim % self.encoder_attention_heads
                or self.hidden_size % self.decoder_attention_heads):
            raise ValueError("D-FINE hidden widths must match their attention head geometry")
        if self.layer_scale != 1 or self.decoder_method != "default" or not self.use_focal_loss:
            raise ValueError("D-FINE supports the released bilinear focal-loss inference layout")
        if (self.max_num_bins < 4 or self.max_num_bins % 2 or self.reg_scale <= 0 or self.up <= 0
                or not 1 <= self.top_prob_values <= self.max_num_bins + 1):
            raise ValueError("Invalid D-FINE refinement bin geometry")
        self.decoder_points = ((self.decoder_n_points,) * levels if isinstance(self.decoder_n_points, int)
                               else tuple(self.decoder_n_points))
        if len(self.decoder_points) != levels or min(self.decoder_points) < 1:
            raise ValueError("D-FINE requires positive sampling points for each feature level")
        self.inference_layer = self.eval_idx % self.decoder_layers
