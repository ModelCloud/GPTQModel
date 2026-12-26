# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize released Qwen3 ASR configuration fields."""

from ..configuration import ModelingConfig
from ..native.qwen3.configuration_qwen3 import Qwen3Config
from ..native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from ..runtime import SubConfigSpec


class Qwen3ASRConfig(ModelingConfig):
    model_type = "qwen3_asr"
    sub_configs_defaults = {
        "text_config": SubConfigSpec(Qwen3Config, init_kwargs={
            "hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
            "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
        }),
        "audio_config": SubConfigSpec(Qwen3OmniMoeAudioEncoderConfig, init_kwargs={
            "d_model": 896, "encoder_attention_heads": 14, "encoder_ffn_dim": 3584,
            "encoder_layers": 18, "output_dim": 1024,
        }),
    }
    _subconfig_type_aliases = {"audio_config": {
        "qwen3_asr_encoder": "qwen3_omni_moe_audio_encoder",
        "qwen3_asr_audio_encoder": "qwen3_omni_moe_audio_encoder",
    }}
    audio_config: Qwen3OmniMoeAudioEncoderConfig | dict | None = None
    text_config: Qwen3Config | dict | None = None
    audio_token_id: int = 151676
    tie_word_embeddings: bool = True
    eos_token_id: int | list[int] | None = None
    pad_token_id: int = 151645

    def __init__(self, thinker_config=None, **kwargs):
        if thinker_config is not None:
            raw = {k: v for k, v in thinker_config.items() if k not in ("model_type", "architectures")}
            kwargs = raw | kwargs
        if isinstance(kwargs.get("audio_config"), dict):
            audio = dict(kwargs["audio_config"])
            if "max_position_embeddings" in audio:
                audio["max_source_positions"] = audio.pop("max_position_embeddings")
            audio["model_type"] = Qwen3OmniMoeAudioEncoderConfig.model_type
            kwargs["audio_config"] = Qwen3OmniMoeAudioEncoderConfig.from_dict(audio)
        if isinstance(kwargs.get("text_config"), dict):
            text = dict(kwargs["text_config"])
            params = text.pop("rope_scaling", None) or text.get("rope_parameters") or {}
            # Speech-only positions are shared across all three axes.
            text["rope_parameters"] = {
                "rope_type": params.get("rope_type", "default"),
                "rope_theta": params.get("rope_theta", text.pop("rope_theta", 1000000.0)),
            }
            kwargs["text_config"] = Qwen3Config.from_dict(text)
        kwargs.setdefault("tie_word_embeddings", True)
        super().__init__(**kwargs)
