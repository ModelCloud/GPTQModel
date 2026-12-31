# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from . import LlamaQModel


class DreamQModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.DIFFUSION})
    SUPPORTS = caps.SDPA

    fusable = None  # No qualified executor for this definition.

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dream.configuration_dream.DreamConfig",
        model_class="gptqmodel.models.ports.dream.modeling_dream.DreamModel",
        tokenizer_class="gptqmodel.models.ports.dream.tokenization_dream.DreamTokenizer",
    )

    # TODO: fix dream attention mask tensor size/dtype issues due to batching/padding
    support_batch_quantize = False
