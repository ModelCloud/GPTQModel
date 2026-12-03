# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from .llama import LlamaQModel


class Emu3DecoderQModel(LlamaQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.emu3.Emu3TextConfig",
        model_class="gptqmodel.models.ports.emu3.Emu3ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.emu3.tokenization.Emu3Tokenizer",
    )
