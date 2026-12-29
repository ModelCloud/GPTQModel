# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..bert_decoders.configuration import BertConfig
from ..configuration import ModelingConfig
from ..donut.configuration import DonutVisionConfig
from ..runtime import SubConfigSpec


class GroundingDinoVisionConfig(DonutVisionConfig):
    model_type = "swin"
    image_size: int | list | tuple = 224
    embed_dim: int = 96
    depths: list | tuple = (2, 2, 6, 2)
    num_heads: list | tuple = (3, 6, 12, 24)
    window_size: int = 7
    out_indices: list | tuple = (2, 3, 4)
    out_features: list | tuple = ("stage2", "stage3", "stage4")

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        stages = tuple(f"stage{index}" for index in self.out_indices)
        if (self.model_type != "swin" or tuple(self.out_features) != stages
                or tuple(self.out_indices) != tuple(sorted(set(self.out_indices)))
                or not stages or min(self.out_indices) < 1 or max(self.out_indices) > len(self.depths)):
            raise ValueError("Grounding DINO expects ordered Swin stage outputs")


class GroundingDinoConfig(ModelingConfig):
    model_type = "grounding-dino"
    attribute_map = {
        "hidden_size": "d_model", "initializer_range": "init_std",
        "encoder_layers_hidden": "encoder_layers", "decoder_layers_hidden": "decoder_layers",
        "encoder_intermediate_size": "encoder_ffn_dim", "decoder_intermediate_size": "decoder_ffn_dim",
        "encoder_sampling_points": "encoder_n_points", "decoder_sampling_points": "decoder_n_points",
    }
    sub_configs_defaults = {
        "backbone_config": SubConfigSpec(GroundingDinoVisionConfig),
        "text_config": SubConfigSpec(BertConfig, init_kwargs={"is_decoder": False, "use_cache": False}),
    }
    backbone_config: GroundingDinoVisionConfig | dict | None = None
    text_config: BertConfig | dict | None = None

    d_model: int = 256
    encoder_layers: int = 6
    decoder_layers: int = 6
    encoder_attention_heads: int = 8
    decoder_attention_heads: int = 8
    encoder_ffn_dim: int = 2048
    decoder_ffn_dim: int = 2048
    encoder_n_points: int = 4
    decoder_n_points: int = 4
    num_feature_levels: int = 4
    num_queries: int = 900
    max_text_len: int = 256
    positional_embedding_temperature: int = 20
    dropout: float = 0.1
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    fusion_dropout: float = 0.0
    fusion_droppath: float = 0.1
    text_enhancer_dropout: float = 0.0
    layer_norm_eps: float = 1e-5
    init_std: float = 0.02
    activation_function: str = "relu"

    two_stage: bool = True
    decoder_bbox_embed_share: bool = True
    two_stage_bbox_embed_share: bool = False
    embedding_init_target: bool = True
    position_embedding_type: str = "sine"
    query_dim: int = 4
    use_timm_backbone: bool = False
    use_pretrained_backbone: bool = False
    backbone: str | None = None
    auxiliary_loss: bool = False
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if self.backbone_config is None or isinstance(self.backbone_config, dict):
            self.backbone_config = GroundingDinoVisionConfig(**(self.backbone_config or {}))
        super().__post_init__(**kwargs)
        self.text_config.use_cache = False
        if (self.backbone or self.use_timm_backbone or self.use_pretrained_backbone
                or self.text_config.model_type != "bert" or self.text_config.is_decoder
                or self.text_config.add_cross_attention):
            raise ValueError("Grounding DINO requires a native Swin backbone and bidirectional BERT")
        if (not self.two_stage or not self.decoder_bbox_embed_share or self.two_stage_bbox_embed_share
                or not self.embedding_init_target or self.query_dim != 4
                or self.position_embedding_type != "sine" or self.auxiliary_loss):
            raise ValueError("Grounding DINO requires two-stage detection with learned queries and a shared decoder box head")
        if (min(self.encoder_layers, self.decoder_layers, self.queries, self.max_text_len,
                self.encoder_n_points, self.decoder_n_points) < 1
                or self.feature_levels < len(self.backbone_config.out_indices)
                or self.max_text_len > self.text_config.max_position_embeddings
                or self.d_model < 32 or self.d_model % 32
                or self.encoder_attention_heads < 2 or self.encoder_attention_heads % 2
                or self.decoder_attention_heads < 1 or self.d_model % self.encoder_attention_heads
                or self.d_model % self.decoder_attention_heads
                or self.encoder_ffn_dim % self.encoder_attention_heads):
            raise ValueError("Invalid Grounding DINO attention or detector geometry")
