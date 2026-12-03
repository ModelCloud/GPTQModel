# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from transformers import PretrainedConfig

from ..native.gemma.configuration_gemma import GemmaConfig
from ..native.siglip.configuration_siglip import SiglipVisionConfig


class PI05VisionLanguageConfig(PretrainedConfig):
    model_type = "paligemma"
    sub_configs = {"vision_config": SiglipVisionConfig, "text_config": GemmaConfig}
    attribute_map = {"image_token_id": "image_token_index"}

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_index=None,
        projection_dim=2048,
        hidden_size=2048,
        vocab_size=257152,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.projection_dim = projection_dim
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.image_token_index = image_token_index if image_token_index is not None else vocab_size
        if text_config is None:
            text_config = {
                "hidden_size": 2048,
                "intermediate_size": 16384,
                "num_hidden_layers": 18,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "vocab_size": vocab_size,
            }
        if vision_config is None:
            vision_config = {
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "image_size": 224,
                "patch_size": 14,
            }
        self.text_config = text_config if isinstance(text_config, GemmaConfig) else GemmaConfig(**text_config)
        self.vision_config = (
            vision_config if isinstance(vision_config, SiglipVisionConfig) else SiglipVisionConfig(**vision_config)
        )
        self.text_config.use_bidirectional_attention = True
        self.vision_config.vision_use_head = False


class PI05Config(PretrainedConfig):
    model_type = "pi05"
    sub_configs = {"vlm_config": PI05VisionLanguageConfig, "dit_config": GemmaConfig}

    def __init__(
        self,
        vlm_config=None,
        dit_config=None,
        chunk_size=50,
        max_action_dim=32,
        num_inference_steps=10,
        time_sampling_beta_alpha=1.5,
        time_sampling_beta_beta=1.0,
        time_sampling_scale=0.999,
        time_sampling_offset=0.001,
        min_period=0.004,
        max_period=4.0,
        loss_reduction="mean",
        **kwargs,
    ):
        super().__init__(**kwargs)
        if (
            isinstance(vlm_config, dict)
            and "image_token_index" not in vlm_config
            and "image_token_id" not in vlm_config
        ):
            vlm_config = {"image_token_index": 256000, **vlm_config}
        self.vlm_config = (
            vlm_config
            if isinstance(vlm_config, PI05VisionLanguageConfig)
            else PI05VisionLanguageConfig(**(vlm_config or {}))
        )
        if dit_config is None:
            dit_config = {
                "vocab_size": 257152,
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "num_hidden_layers": 18,
                "num_attention_heads": 8,
                "head_dim": 256,
                "num_key_value_heads": 1,
            }
        self.dit_config = dit_config if isinstance(dit_config, GemmaConfig) else GemmaConfig(**dit_config)
        self.dit_config.use_bidirectional_attention = True
        self.chunk_size = chunk_size
        self.max_action_dim = max_action_dim
        self.num_inference_steps = num_inference_steps
        self.time_sampling_beta_alpha = time_sampling_beta_alpha
        self.time_sampling_beta_beta = time_sampling_beta_beta
        self.time_sampling_scale = time_sampling_scale
        self.time_sampling_offset = time_sampling_offset
        self.min_period = min_period
        self.max_period = max_period
        self.loss_reduction = loss_reduction
