# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama decoders whose public checkpoint formats define different configuration defaults."""

from .llama import StandaloneLlama, _positive_int


def _llama_config(config, family, architecture, defaults):
    if config.get("model_type") != family:
        raise ValueError(f"Expected model_type={family!r}")
    if config.get("architectures") and config["architectures"] not in ([architecture], ["LlamaForCausalLM"]):
        raise ValueError(f"Unsupported {family} architecture {config['architectures']!r}")
    return {**defaults, **config, "model_type": "llama", "architectures": ["LlamaForCausalLM"]}


class StandaloneInternLM3(StandaloneLlama):
    def __init__(self, config):
        settings = _llama_config(
            config,
            "internlm3",
            "InternLM3ForCausalLM",
            {
                "vocab_size": 128512,
                "hidden_size": 4096,
                "intermediate_size": 10240,
                "num_hidden_layers": 48,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "rms_norm_eps": 1e-5,
            },
        )
        for source, target in (("qkv_bias", "attention_bias"), ("bias", "mlp_bias")):
            if source in config and target in config and config[source] != config[target]:
                raise ValueError(f"Conflicting InternLM3 settings {source} and {target}")
            settings[target] = config.get(source, config.get(target, False))
        if settings["attention_bias"] != settings["mlp_bias"]:
            raise ValueError("InternLM3 requires qkv_bias and bias to agree")
        super().__init__(settings)
        self.config.update(model_type="internlm3", architectures=config.get("architectures"))


class StandaloneIQuestCoder(StandaloneLlama):
    def __init__(self, config):
        settings = _llama_config(
            config,
            "iquestcoder",
            "IQuestCoderForCausalLM",
            {
                "vocab_size": 76800,
                "hidden_size": 5120,
                "intermediate_size": 27648,
                "num_hidden_layers": 80,
                "num_attention_heads": 40,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "rms_norm_eps": 1e-5,
            },
        )
        super().__init__(settings)
        self.config.update(model_type="iquestcoder", architectures=config.get("architectures"))


class StandaloneEmu3(StandaloneLlama):
    """Discrete-token Emu3 decoder. Residual dropout is an identity at inference."""

    def __init__(self, config):
        family = config.get("model_type")
        if family not in ("Emu3", "emu3_text_model") or any(key in config for key in ("vq_config", "text_config")):
            raise ValueError("Emu3 requires a standalone discrete-token checkpoint")
        if config.get("architectures") and config["architectures"] != ["Emu3ForCausalLM"]:
            raise ValueError("Emu3 requires an Emu3ForCausalLM checkpoint")
        settings = _llama_config(config, family, "Emu3ForCausalLM", {
            "vocab_size": 184622,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 9216,
            "rope_theta": 1_000_000.0,
            "rms_norm_eps": 1e-5,
        })
        super().__init__(settings)
        self.config.update(model_type=family, architectures=config.get("architectures"))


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
