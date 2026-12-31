# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the text decoder in PP-FormulaNet image-to-LaTeX checkpoints."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.pp_formulanet.checkpoint import checkpoint_key
from .mbart import MBartTranslationQModel


class PPFormulaNetQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pp_formulanet.configuration.PPFormulaNetConfig",
        model_class="gptqmodel.models.ports.pp_formulanet.modeling.PPFormulaNetForConditionalGeneration",
        processor_class="gptqmodel.models.ports.pp_formulanet.processing.PPFormulaNetProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = (
        "model.encoder", "model.decoder.token_embedding", "model.decoder.position_embedding",
        "model.decoder.token_embedding_layernorm",
    )
    pre_lm_head_norm_module = "model.decoder.final_layernorm"
    module_tree = MBartTranslationQModel.module_tree

    def awq_fold_declarations(self, layer):
        return []
