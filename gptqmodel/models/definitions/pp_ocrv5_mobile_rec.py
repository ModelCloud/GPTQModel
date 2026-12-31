# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the two PP-OCRv5 mobile SVTR blocks."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.pp_ocrv5_mobile_rec.checkpoint import checkpoint_key


class PPOCRV5MobileRecQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pp_ocrv5_mobile_rec.configuration.PPOCRV5MobileRecConfig",
        model_class="gptqmodel.models.ports.pp_ocrv5_mobile_rec.modeling.PPOCRV5MobileRecForTextRecognition",
        processor_class="gptqmodel.models.ports.pp_ocrv5_mobile_rec.processing.PPOCRV5MobileRecProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("feature_extractor", "encoder.conv_block")
    lm_head = "ctc_head"
    module_tree = ["encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("fused_qkv:0", "out:1"),
        "pre_mlp_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def awq_fold_declarations(self, layer):
        return []
