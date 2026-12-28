# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.minicpmv4_6.configuration_minicpmv4_6 import MiniCPMV4_6Config, MiniCPMV4_6VisionConfig


class MiniCPMOcrVisionConfig(MiniCPMV4_6VisionConfig):
    model_type = "minicpm_ocr_vision"


class MiniCPMOcrConfig(MiniCPMV4_6Config):
    model_type = "minicpm_ocr"
    sub_configs_defaults = {**MiniCPMV4_6Config.sub_configs_defaults, "vision_config": MiniCPMOcrVisionConfig}
    tie_word_embeddings: bool = True
    downsample_mode: str = "4x"
