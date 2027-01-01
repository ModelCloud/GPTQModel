# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..owlvit.configuration import OwlViTConfig, OwlViTTextConfig, OwlViTVisionConfig


class Owlv2Config(OwlViTConfig):
    model_type = "owlv2"

    def __post_init__(self, **kwargs):
        if self.text_config is None or isinstance(self.text_config, dict):
            self.text_config = {
                "pad_token_id": 0, "bos_token_id": 49406, "eos_token_id": 49407, **(self.text_config or {}),
            }
        if self.vision_config is None or isinstance(self.vision_config, dict):
            self.vision_config = {"patch_size": 16, **(self.vision_config or {})}
        super().__post_init__(**kwargs)


class Owlv2VisionConfig(OwlViTVisionConfig):
    model_type = "owlv2_vision_model"
    patch_size: int = 16


class Owlv2TextConfig(OwlViTTextConfig):
    model_type = "owlv2_text_model"
