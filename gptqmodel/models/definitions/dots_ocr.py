# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantization definition for the clean-room dots.ocr port."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY, get_module
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.dots_ocr.checkpoint import checkpoint_key_for_load


class DotsOCRQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dots_ocr.DotsOCRConfig",
        model_class="gptqmodel.models.ports.dots_ocr.DotsOCRForCausalLM",
        processor_class="gptqmodel.models.ports.dots_ocr.DotsVLProcessor",
        tokenizer_class="gptqmodel.models.ports.dots_ocr.DotsOCRTokenizer",
        checkpoint_key_for_load=checkpoint_key_for_load,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key_for_load)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load

    fusable = None
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_trust_remote_code = False
    require_load_processor = True
    conversation_calibration = False
    support_batch_quantize = False

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    calibration_device_modules = (
        "model.token_embedding",
        "model.norm",
        "model.rotary_emb",
        "vision_tower",
    )

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    @classmethod
    def get_base_modules(cls, model):
        modules = []
        for name in (
            "model.token_embedding",
            "model.norm",
            "model.rotary_emb",
            "vision_tower",
        ):
            if get_module(model, name) is not None:
                modules.append(name)
        return modules

    def _resolve_processor(self, model_local_path):
        if model_local_path is None or not self._checkpoint_declares_processor(model_local_path):
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        del layer
        # AWQ scale folding is not qualified for this multimodal calibration
        # boundary; every decoder projection is quantized plainly.
        return []


__all__ = ["DotsOCRQModel"]
