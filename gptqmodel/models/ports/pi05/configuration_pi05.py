# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..configuration import ModelingConfig, _is_external_pretrained_config
from ..native.gemma.configuration_gemma import GemmaConfig
from ..native.siglip.configuration_siglip import SiglipVisionConfig
from ..runtime import ConfigBase


def _local_config(value, config_class):
    if isinstance(value, config_class):
        return value
    if isinstance(value, ConfigBase) or _is_external_pretrained_config(value):
        value = value.to_dict()
    return config_class(**value)


class PI05VisionLanguageConfig(ModelingConfig):
    model_type = "paligemma"
    sub_configs = {"vision_config": SiglipVisionConfig, "text_config": GemmaConfig}
    attribute_map = {"image_token_id": "image_token_index"}

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_index=256000,
        projection_dim=2048,
        hidden_size=2048,
        vocab_size=257152,
        **kwargs,
    ):
        image_token_index = kwargs.pop("image_token_id", image_token_index)
        pi05_defaults = kwargs.pop("_pi05_defaults", False)
        super().__init__(**kwargs)
        self.projection_dim = projection_dim
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.image_token_index = image_token_index
        if text_config is None:
            text_config = {
                "hidden_size": 2048,
                "intermediate_size": 16384,
                "num_hidden_layers": 18,
                "num_attention_heads": 8,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "vocab_size": 257152,
            }
        if vision_config is None:
            vision_config = {
                "hidden_size": 1152,
                "intermediate_size": 4304 if pi05_defaults else 4096,
                "vision_use_head": False,
                "vocab_size": 257152,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "image_size": 224,
                "patch_size": 14,
            }
        self.text_config = _local_config(text_config, GemmaConfig)
        self.vision_config = _local_config(vision_config, SiglipVisionConfig)
        self.vision_config.projection_dim = projection_dim
        self.text_config.num_image_tokens = (self.vision_config.image_size // self.vision_config.patch_size) ** 2
        self.text_config.use_bidirectional_attention = True
        if self._attn_implementation is not None:
            for config in (self.text_config, self.vision_config):
                if config._attn_implementation is None:
                    config._attn_implementation = self._attn_implementation


class PI05Config(ModelingConfig):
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
        if vlm_config is None:
            vlm_config = {"image_token_index": 257152, "_pi05_defaults": True}
        self.vlm_config = _local_config(vlm_config, PI05VisionLanguageConfig)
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
        self.dit_config = _local_config(dit_config, GemmaConfig)
        self.dit_config.vocab_size = self.vlm_config.text_config.vocab_size
        self.dit_config.use_bidirectional_attention = True
        if self._attn_implementation is not None:
            for config in (self.vlm_config, self.dit_config):
                if config._attn_implementation is None:
                    config._attn_implementation = self._attn_implementation
            for config in (self.vlm_config.text_config, self.vlm_config.vision_config):
                if config._attn_implementation is None and self.vlm_config._attn_implementation is not None:
                    config._attn_implementation = self.vlm_config._attn_implementation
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
