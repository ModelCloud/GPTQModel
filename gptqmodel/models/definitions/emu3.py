# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .llama import LlamaQModel


class Emu3DecoderQModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.emu3.Emu3TextConfig",
        model_class="gptqmodel.models.ports.emu3.Emu3ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
