# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the mBART decoder in native Donut document-generation checkpoints."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.donut.checkpoint import checkpoint_key
from .mbart import MBartTranslationQModel


class DonutQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.donut.configuration.DonutConfig",
        model_class="gptqmodel.models.ports.donut.modeling.DonutForConditionalGeneration",
        processor_class="gptqmodel.models.ports.donut.processing.DonutProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("encoder", "decoder.token_embedding",
                                  "decoder.position_embedding", "decoder.token_embedding_layernorm")
    pre_lm_head_norm_module = "decoder.final_layernorm"
    module_tree = ["decoder", *MBartTranslationQModel.module_tree[2:]]

    @classmethod
    def get_base_modules(cls, model):
        names = [*super().get_base_modules(model), "encoder"]
        if model.encoder_projection is not None:
            names.append("encoder_projection")
        return names

    def calibration_device_module_paths(self):
        paths = super().calibration_device_module_paths()
        return (*paths, "encoder_projection") if self.model.encoder_projection is not None else paths

    def awq_fold_declarations(self, layer):
        return []
