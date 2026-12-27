# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The Video-LLaVA image and video towers both use the 224-pixel CLIP geometry."""

from ..native.llava.configuration_llava import LlavaConfig
from ..runtime import SubConfigSpec


class VideoLlavaConfig(LlavaConfig):
    model_type = "video_llava"
    attribute_map = {**LlavaConfig.attribute_map, "video_token_id": "video_token_index"}
    _vision = LlavaConfig.sub_configs_defaults["vision_config"]
    sub_configs_defaults = {
        **LlavaConfig.sub_configs_defaults,
        "vision_config": SubConfigSpec(
            _vision.config_class, model_type=_vision.model_type, init_kwargs={**_vision.init_kwargs, "image_size": 224},
        ),
    }
    video_token_index: int = 32001
    image_seq_length: int = 256
    video_seq_length: int = 2056
