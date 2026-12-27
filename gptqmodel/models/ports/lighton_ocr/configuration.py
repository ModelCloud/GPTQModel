# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LightOnOCR configuration for a Pixtral encoder and Qwen3 language model."""

from ...local import is_legacy_lighton_ocr
from ..native.mistral3.configuration_mistral3 import Mistral3Config
from ..native.pixtral.configuration_pixtral import PixtralVisionConfig
from ..native.qwen3.configuration_qwen3 import Qwen3Config
from ..runtime import SubConfigSpec


class LightOnOcrConfig(Mistral3Config):
    model_type = "lighton_ocr"
    sub_configs_defaults = {
        "vision_config": SubConfigSpec(
            PixtralVisionConfig, init_kwargs={"image_size": 1540, "patch_size": 14, "hidden_act": "silu"},
        ),
        "text_config": SubConfigSpec(
            Qwen3Config,
            init_kwargs={
                "hidden_size": 1024, "intermediate_size": 3072, "head_dim": 128,
                "num_attention_heads": 16, "num_key_value_heads": 8, "num_hidden_layers": 28,
                "vocab_size": 151936, "max_position_embeddings": 16384,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
            },
        ),
    }
    image_token_index: int = 151655

    @classmethod
    def _read_pretrained_config_dict(cls, model_id_or_path, **kwargs):
        payload, remaining = super()._read_pretrained_config_dict(model_id_or_path, **kwargs)
        if is_legacy_lighton_ocr(payload):
            payload = {**payload, "model_type": cls.model_type}
        return payload, remaining

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        if is_legacy_lighton_ocr(config_dict):
            config_dict = {**config_dict, "model_type": cls.model_type}
        return super().from_dict(config_dict, **kwargs)
