# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama decoders whose public checkpoint formats define different configuration defaults."""

from .llama import StandaloneLlama, _positive_int
from .llama_variant_config import emu3_config, internlm3_config, iquestcoder_config


class _LlamaCheckpointDecoder(StandaloneLlama):
    def __init__(self, config):
        super().__init__(self.normalize_config(config))
        self.config.update(model_type=config["model_type"], architectures=config.get("architectures"))


class StandaloneInternLM3(_LlamaCheckpointDecoder):
    normalize_config = staticmethod(internlm3_config)


class StandaloneIQuestCoder(_LlamaCheckpointDecoder):
    normalize_config = staticmethod(iquestcoder_config)


class StandaloneEmu3(_LlamaCheckpointDecoder):
    """Discrete-token Emu3 decoder. Residual dropout is an identity at inference."""

    normalize_config = staticmethod(emu3_config)


class StandaloneCwm(StandaloneLlama):
    """CWM shares the Llama block and uses a full-attention layer every four blocks."""

    family = "cwm"

    def __init__(self, config):
        if config.get("attention_bias"):
            raise ValueError("CWM requires bias-free attention projections")
        settings = {
            "vocab_size": 128256,
            "hidden_size": 6144,
            "intermediate_size": 21504,
            "num_hidden_layers": 64,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "sliding_window": 8192,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 131072,
            **config,
        }
        if settings.get("layer_types") is None:
            count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
            settings["layer_types"] = ["full_attention" if i % 4 == 0 else "sliding_attention" for i in range(count)]
        if settings.get("rope_parameters") is None and settings.get("rope_scaling") is None:
            settings["rope_parameters"] = {
                "rope_type": "llama3",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "original_max_position_embeddings": 8192,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
            }
        super().__init__(settings)
