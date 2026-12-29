# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.internvl.configuration_internvl import InternVLConfig, InternVLVisionConfig
from ..native.qwen3.configuration_qwen3 import Qwen3Config


class QianfanOCRVisionConfig(InternVLVisionConfig):
    model_type = "qianfan_ocr_vision"
    attention_bias: bool = True
    drop_path_rate: float = 0.1

    def __post_init__(self, **kwargs):
        if "qkv_bias" in kwargs:
            self.attention_bias = kwargs.pop("qkv_bias")
        super().__post_init__(**kwargs)


class QianfanOCRConfig(InternVLConfig):
    model_type = "qianfan_ocr"
    sub_configs_defaults = {
        "text_config": Qwen3Config,
        "vision_config": QianfanOCRVisionConfig,
    }
    image_token_id: int = 151671
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if "select_layer" in kwargs:
            self.vision_feature_layer = kwargs.pop("select_layer")
        super().__post_init__(**kwargs)
