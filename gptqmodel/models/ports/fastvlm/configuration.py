# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..native.auto import NativeConfig
from ..native.llava.configuration_llava import LlavaConfig
from ..runtime import SubConfigSpec


class FastVlmConfig(LlavaConfig):
    model_type = "fast_vlm"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(
            config_class=NativeConfig,
            model_type="qwen2",
            init_kwargs={
                "hidden_size": 896,
                "intermediate_size": 4864,
                "num_hidden_layers": 24,
                "num_attention_heads": 14,
                "num_key_value_heads": 2,
                "vocab_size": 152000,
                "tie_word_embeddings": True,
            },
        ),
        "vision_config": SubConfigSpec(
            config_class=NativeConfig,
            model_type="timm_wrapper",
            init_kwargs={
                "architecture": "fastvit_mci3",
                "hidden_size": 3072,
                "label_names": [],
                "model_args": {"inference_mode": True},
            },
        ),
    }
    image_token_index: int = 151646
    image_seq_length: int = 256
    vision_feature_select_strategy: str = "full"
    vision_feature_layer: int = -1

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.vision_config.model_type != "timm_wrapper":
            raise ValueError("FastVLM requires a spatial vision tower with a timm_wrapper checkpoint config")
        if self.vision_feature_layer != -1 or self.vision_feature_select_strategy != "full":
            raise ValueError("FastVLM requires the full final vision feature map")
