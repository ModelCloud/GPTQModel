# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Geometry for BLIP-2 vision, learned query, and language towers."""

from typing import ClassVar

from ..blip.configuration import BlipVisionConfig
from ..configuration import ModelingConfig
from ..native.auto import NativeConfig
from ..runtime import SubConfigSpec


class Blip2VisionConfig(BlipVisionConfig):
    model_type = "blip_2_vision_model"
    hidden_size: int = 1408
    intermediate_size: int = 6144
    num_hidden_layers: int = 39
    num_attention_heads: int = 16
    image_size: int = 224
    patch_size: int = 14
    layer_norm_eps: float = 1e-6


class Blip2QFormerConfig(ModelingConfig):
    model_type = "blip_2_qformer"
    base_config_key = "qformer_config"

    hidden_size: int = 768
    encoder_hidden_size: int = 1408
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-12
    initializer_range: float = 0.02
    cross_attention_frequency: int = 2
    use_qformer_text_input: bool = False
    supports_text_input: ClassVar[bool] = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.use_qformer_text_input and not self.supports_text_input:
            raise ValueError("BLIP-2 requires a Q-Former that accepts learned queries")
        if self.cross_attention_frequency < 1:
            raise ValueError("BLIP-2 cross-attention frequency must be positive")
        if self.attention_heads <= 0 or self.hidden_size % self.attention_heads:
            raise ValueError("BLIP-2 Q-Former attention heads must divide the hidden size")


class Blip2Config(ModelingConfig):
    model_type = "blip-2"
    generation_architecture: ClassVar[str] = "Blip2ForConditionalGeneration"
    language_model_types: ClassVar[tuple[str, ...]] = ("opt", "t5")
    default_language_model_type: ClassVar[str] = "opt"
    attribute_map = {"image_token_id": "image_token_index"}
    sub_configs_defaults = {
        "vision_config": Blip2VisionConfig,
        "qformer_config": Blip2QFormerConfig,
        "text_config": SubConfigSpec(NativeConfig, model_type="opt"),
    }

    vision_config: Blip2VisionConfig | dict | None = None
    qformer_config: Blip2QFormerConfig | dict | None = None
    text_config: ModelingConfig | dict | None = None
    num_query_tokens: int = 32
    image_token_index: int | None = None
    initializer_range: float = 0.02
    use_decoder_only_language_model: bool | None = None
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        supported = " or ".join(kind.upper() for kind in self.language_model_types)
        if (isinstance(self.text_config, dict)
                and self.text_config.get("model_type", self.default_language_model_type) not in self.language_model_types):
            raise ValueError(f"GPT-QModel {self.model_type} generation requires {supported}")
        super().__post_init__(**kwargs)
        if self.architectures and self.generation_architecture not in self.architectures:
            raise ValueError(f"GPT-QModel supports {self.model_type} image-to-text generation checkpoints")
        text = self.text_config
        if text.model_type not in self.language_model_types:
            raise ValueError(f"GPT-QModel {self.model_type} generation requires {supported}")
        decoder_only = text.model_type == "opt"
        if self.use_decoder_only_language_model is not None and self.use_decoder_only_language_model != decoder_only:
            raise ValueError("BLIP-2 text configuration disagrees with its language model layout")
        if decoder_only and (not text.do_layer_norm_before or text.word_embed_proj_dim != text.hidden_size):
            raise ValueError("BLIP-2 OPT requires a pre-norm decoder with matching token and residual widths")
        if self.num_query_tokens <= 0 or (self.image_token_id is not None and not 0 <= self.image_token_id < text.vocab):
            raise ValueError("BLIP-2 requires positive image query count and an in-vocabulary image token")
        self.use_decoder_only_language_model = decoder_only
        self.is_encoder_decoder = not decoder_only
        self.tie_word_embeddings = self.tie_word_embeddings and text.tie_word_embeddings
        self.qformer_config.encoder_hidden_size = self.vision_config.hidden_size
