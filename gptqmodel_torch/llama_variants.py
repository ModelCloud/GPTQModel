# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Llama decoders whose public checkpoint formats define different configuration defaults."""

from .llama import StandaloneLlama
from .llama_variant_config import cwm_config, emu3_config, internlm3_config, iquestcoder_config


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
        super().__init__(cwm_config(config))
