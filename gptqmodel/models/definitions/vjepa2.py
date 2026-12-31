# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.vjepa2.checkpoint import checkpoint_key
from .vit import ViTQModel


class VJEPA2QModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.vjepa2.configuration.VJEPA2Config",
        model_class="gptqmodel.models.ports.vjepa2.modeling.VJEPA2Model",
        processor_class="gptqmodel.models.ports.vjepa2.processing.VJEPA2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = []
    calibration_device_modules = ("embedder",)
    lm_head = "final_layernorm"
    module_tree = ViTQModel.module_tree[1:]
