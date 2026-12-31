# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Idefics3's text decoder with the image tower kept dense."""

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..local import LocalModelLoader
from .smolvlm import SmolVLMQModel


class Idefics3QModel(SmolVLMQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.idefics3.configuration.Idefics3Config",
        model_class="gptqmodel.models.ports.idefics3.modeling.Idefics3ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.idefics3.processing.Idefics3Processor",
        checkpoint_key_for_load=canonicalize_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(canonicalize_checkpoint_key)
    checkpoint_key_for_lazy_load = canonicalize_checkpoint_key
    require_pkgs = []
    fusable = None
    accept_processor_calibration_rows = True

    def awq_fold_declarations(self, layer):
        return []
