# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.minicpmv4_6.configuration_minicpmv4_6 import MiniCPMV4_6Config, MiniCPMV4_6VisionConfig


class MiniCPMV4_7VisionConfig(MiniCPMV4_6VisionConfig):
    model_type = "minicpmv4_7_vision"


class MiniCPMV4_7Config(MiniCPMV4_6Config):
    model_type = "minicpmv4_7"
    sub_configs_defaults = {**MiniCPMV4_6Config.sub_configs_defaults, "vision_config": MiniCPMV4_7VisionConfig}

    image_token_id: int = 248056
    video_token_id: int = 248057
    image_start_id: int = 248078
    image_end_id: int = 248079
    slice_start_id: int = 248088
    slice_end_id: int = 248089
    newline_id: int = 198
    mrope_mode: str = "canvas"

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.mrope_mode != "canvas":
            raise ValueError(f"Unsupported MiniCPM-V 4.7 M-RoPE mode {self.mrope_mode!r}")
        if self.text_config.model_type != "qwen3_5_text":
            raise ValueError("MiniCPM-V 4.7 currently supports the dense Qwen3.5 decoder")
