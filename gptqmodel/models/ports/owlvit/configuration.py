# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.clip.configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig


class OwlViTConfig(CLIPConfig):
    model_type = "owlvit"

    def __post_init__(self, **kwargs):
        if not isinstance(self.text_config, CLIPTextConfig):
            self.text_config = CLIPTextConfig(**{
                "max_position_embeddings": 16, "bos_token_id": 0, "eos_token_id": 2,
                **(self.text_config or {}),
            })
        if not isinstance(self.vision_config, CLIPVisionConfig):
            self.vision_config = CLIPVisionConfig(**{"image_size": 768, **(self.vision_config or {})})
        super().__post_init__(**kwargs)
        vision = self.vision_config
        if vision.patch_size < 1 or vision.image_size < vision.patch_size or vision.image_size % vision.patch_size:
            raise ValueError("OWL requires a positive square grid of whole patches")
        if self.projection_dim != self.text_config.hidden_size:
            raise ValueError("OWL detector queries require a projection matching the text width")


class OwlViTVisionConfig(CLIPVisionConfig):
    model_type = "owlvit_vision_model"
    image_size: int = 768


class OwlViTTextConfig(CLIPTextConfig):
    model_type = "owlvit_text_model"
    max_position_embeddings: int = 16
    pad_token_id: int = 0
