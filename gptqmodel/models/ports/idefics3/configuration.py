# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..configuration import ModelingConfig
from ..native.llama.configuration_llama import LlamaConfig
from ..native.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
from ..runtime import SubConfigSpec


class Idefics3VisionConfig(SmolVLMVisionConfig):
    model_type = "idefics3_vision"

    image_size: int = 364
    patch_size: int = 14


class Idefics3Config(ModelingConfig):
    model_type = "idefics3"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(
            LlamaConfig, init_kwargs={"vocab_size": 128259, "pad_token_id": 128002, "rms_norm_eps": 1e-5}
        ),
        "vision_config": Idefics3VisionConfig,
    }

    image_token_id: int = 128257
    scale_factor: int = 2
    tie_word_embeddings: bool = False
    use_cache: bool = True
    text_config: LlamaConfig | dict | None = None
    vision_config: Idefics3VisionConfig | dict | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        vision = self.vision_config
        sizes = (vision.image_size, vision.patch_size, self.scale_factor)
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Idefics3 requires positive square image, patch and spatial merge sizes")
        if vision.image_size % (vision.patch_size * self.scale_factor):
            raise ValueError("Idefics3 image size must be divisible by the patch size times the spatial merge factor")

    @property
    def image_sequence_length(self) -> int:
        patches = self.vision_config.image_size // self.vision_config.patch_size
        return (patches // self.scale_factor) ** 2
