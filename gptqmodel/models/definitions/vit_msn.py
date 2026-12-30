# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..local import DecoderCheckpointLoader
from ..ports.vit_msn.checkpoint import checkpoint_key
from .vit import ViTQModel


class ViTMSNQModel(ViTQModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.vit_msn.configuration.ViTMSNConfig",
        model_class="gptqmodel.models.ports.vit_msn.modeling.ViTMSNModel",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = []
    calibration_device_modules = ("embedder",)
    lm_head = "final_layernorm"
    module_tree = ViTQModel.module_tree[1:]


class ViTFeaturesQModel(ViTMSNQModel):
    loader = DecoderCheckpointLoader(
        config_class=ViTQModel.loader.config_class,
        model_class="gptqmodel.models.ports.vit.features.ViTModel",
        processor_class=ViTQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
