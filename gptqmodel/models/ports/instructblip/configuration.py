# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""InstructBLIP configuration for the FLAN-T5 checkpoint."""

from ..blip2.configuration import Blip2Config, Blip2QFormerConfig, Blip2VisionConfig
from ..native.auto import NativeConfig
from ..runtime import SubConfigSpec


class InstructBlipVisionConfig(Blip2VisionConfig):
    model_type = "instructblip_vision_model"
    initializer_range: float = 1e-10


class InstructBlipQFormerConfig(Blip2QFormerConfig):
    model_type = "instructblip_qformer"

    vocab_size: int = 30522
    max_position_embeddings: int = 512
    pad_token_id: int = 0
    use_qformer_text_input: bool = True
    supports_text_input = True


class InstructBlipConfig(Blip2Config):
    model_type = "instructblip"
    feature_architecture = "InstructBlipModel"
    generation_architecture = "InstructBlipForConditionalGeneration"
    language_model_types = ("t5",)
    default_language_model_type = "t5"
    attribute_map = {**Blip2Config.attribute_map, "video_token_id": "video_token_index"}
    video_token_index: int | None = None
    sub_configs_defaults = {
        "vision_config": InstructBlipVisionConfig,
        "qformer_config": InstructBlipQFormerConfig,
        "text_config": SubConfigSpec(NativeConfig, model_type="t5"),
    }

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.video_token_id is not None and (
            not 0 <= self.video_token_id < self.text_config.vocab or self.video_token_id == self.image_token_id
        ):
            raise ValueError("InstructBLIP requires a distinct in-vocabulary video token")


class InstructBlipVideoConfig(InstructBlipConfig):
    model_type = "instructblipvideo"
    feature_architecture = None
    generation_architecture = "InstructBlipVideoForConditionalGeneration"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.video_token_id is None:
            raise ValueError("InstructBLIPVideo requires a configured video token")
