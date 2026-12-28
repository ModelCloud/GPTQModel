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
    generation_architecture = "InstructBlipForConditionalGeneration"
    language_model_types = ("t5",)
    default_language_model_type = "t5"
    sub_configs_defaults = {
        "vision_config": InstructBlipVisionConfig,
        "qformer_config": InstructBlipQFormerConfig,
        "text_config": SubConfigSpec(NativeConfig, model_type="t5"),
    }
