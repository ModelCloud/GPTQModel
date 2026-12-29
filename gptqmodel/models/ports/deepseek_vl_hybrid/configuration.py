# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.deepseek_vl.configuration_deepseek_vl import DeepseekVLConfig
from ..native.got_ocr2.configuration_got_ocr2 import GotOcr2VisionConfig
from ..runtime import ConfigBase


class DeepseekVLHybridSamConfig(GotOcr2VisionConfig):
    model_type = "sam_vision_model"
    base_config_key = "high_res_vision_config"

    @property
    def downsample_channels(self):
        return (2 * self.output_channels, 4 * self.output_channels)

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if not self.global_attn_indexes or any(
            index < 0 or index >= self.layers_hidden for index in self.global_attn_indexes
        ):
            raise ValueError("DeepSeek-VL Hybrid requires a valid global SAM attention layer")


class DeepseekVLHybridConfig(DeepseekVLConfig):
    model_type = "deepseek_vl_hybrid"
    sub_configs_defaults = {
        **DeepseekVLConfig.sub_configs_defaults,
        "high_res_vision_config": DeepseekVLHybridSamConfig,
    }

    high_res_vision_config: dict | ConfigBase | None = None
