# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..native.bart.configuration_bart import BartConfig
from ..runtime import SubConfigSpec


class Florence2VisionConfig(ModelingConfig):
    model_type = "florence_vision"
    base_config_key = "vision_config"
    attribute_map = {"stage_widths": "embed_dim", "stage_heads": "num_heads", "stage_groups": "num_groups"}

    embed_dim: tuple[int, ...] | list[int] = (128, 256, 512, 1024)
    num_heads: tuple[int, ...] | list[int] = (4, 8, 16, 32)
    num_groups: tuple[int, ...] | list[int] = (4, 8, 16, 32)
    depths: tuple[int, ...] | list[int] = (1, 1, 9, 1)
    patch_size: tuple[int, ...] | list[int] = (7, 3, 3, 3)
    patch_stride: tuple[int, ...] | list[int] = (4, 2, 2, 2)
    patch_padding: tuple[int, ...] | list[int] = (3, 1, 1, 1)
    patch_prenorm: tuple[bool, ...] | list[bool] = (False, True, True, True)
    in_channels: int = 3
    window_size: int = 12
    mlp_ratio: float = 4.0
    activation_function: str = "gelu"
    drop_path_rate: float = 0.1
    qkv_bias: bool = True
    projection_dim: int = 768
    max_position_embeddings: int = 50
    max_temporal_embeddings: int = 100
    initializer_range: float = 0.02

    def __post_init__(self, **kwargs):
        if "dim_embed" in kwargs:
            self.stage_widths = kwargs.pop("dim_embed")
        position = kwargs.pop("image_pos_embed", None)
        if position:
            self.max_position_embeddings = position["max_pos_embeddings"]
        temporal = kwargs.pop("visual_temporal_embedding", None)
        if temporal:
            self.max_temporal_embeddings = temporal["max_temporal_embeddings"]
        sources = kwargs.pop("image_feature_source", ["spatial_avg_pool", "temporal_avg_pool"])
        if tuple(sources) != ("spatial_avg_pool", "temporal_avg_pool"):
            raise ValueError("Florence-2 requires the released spatial and temporal image feature order")
        super().__post_init__(**kwargs)
        lengths = {
            len(values) for values in (self.stage_widths, self.stage_heads, self.stage_groups, self.depths,
                                      self.patch_size, self.patch_stride, self.patch_padding, self.patch_prenorm)
        }
        if lengths != {len(self.depths)} or not self.depths:
            raise ValueError("Florence-2 vision stage specifications must have matching nonempty lengths")
        for width, heads, groups in zip(self.stage_widths, self.stage_heads, self.stage_groups, strict=True):
            if min(width, heads, groups) < 1 or width % heads or width % groups:
                raise ValueError("Each Florence-2 vision stage width must be divisible by its heads and groups")


class Florence2Config(ModelingConfig):
    model_type = "florence2"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(BartConfig, init_kwargs={
            "d_model": 768, "vocab_size": 51328, "encoder_layers": 6, "decoder_layers": 6,
            "encoder_attention_heads": 12, "decoder_attention_heads": 12,
            "encoder_ffn_dim": 3072, "decoder_ffn_dim": 3072,
        }),
        "vision_config": SubConfigSpec(Florence2VisionConfig),
    }
    text_config: BartConfig | dict | None = None
    vision_config: Florence2VisionConfig | dict | None = None
    image_token_id: int = 51289
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool = True
    use_cache: bool = True

    def __post_init__(self, **kwargs):
        vision = self.vision_config
        if isinstance(vision, dict) and vision.get("model_type") == "davit":
            raise ValueError("Use the Florence-2 safetensors converted to the Transformers 5.26 checkpoint layout")
        if self.image_token_id is None:
            raise ValueError("Florence-2 requires the released image placeholder token ID")
        super().__post_init__(**kwargs)
        text = self.text_config
        self.bos_token_id = text.bos_token_id
        self.pad_token_id = text.pad_token_id
        self.eos_token_id = text.eos_token_id
        self.decoder_start_token_id = text.decoder_start_token_id
        if text.hidden_size != self.vision_config.projection_dim:
            raise ValueError("Florence-2 image projection width must equal the BART hidden width")
