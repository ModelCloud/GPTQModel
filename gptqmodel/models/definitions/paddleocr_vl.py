# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel definition for PaddleOCR-VL."""

from __future__ import annotations

from typing import Any, Dict

from ...utils.calibration import batched_conversations
from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.paddleocr_vl.checkpoint import (
    checkpoint_key_for_load as _checkpoint_key_for_load,
)
from ..ports.paddleocr_vl.checkpoint import (
    checkpoint_key_for_save as _checkpoint_key_for_save,
)
from ._vlm_calibration import prepare_vlm_calibration_dataset


class PaddleOCRVLQModel(BaseQModel):
    """Quantize the PaddleOCR-VL text decoder; keep vision and projector dense."""

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.paddleocr_vl.configuration_paddleocr_vl.PaddleOCRVLConfig",
        model_class="gptqmodel.models.ports.paddleocr_vl.modeling_paddleocr_vl.PaddleOCRVLForConditionalGeneration",
        processor_class="gptqmodel.models.ports.paddleocr_vl.processing_paddleocr_vl.PaddleOCRVLProcessor",
        checkpoint_key_for_load=_checkpoint_key_for_load,
    )

    require_trust_remote_code = False
    # Calibration loads the processor on demand; text-only consumers can omit it.
    require_load_processor = False
    support_batch_quantize = True
    accept_processor_calibration_rows = True

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    lm_head = "lm_head"
    pre_lm_head_norm_module = "model.norm"
    calibration_vision_module = "visual"
    calibration_device_modules = (
        "model.token_embedding",
        "model.norm",
        "visual",
        "mlp_AR",
        "lm_head",
    )

    fusable = None  # No qualified fusion executor for this architecture.

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    checkpoint_key_for_load = staticmethod(_checkpoint_key_for_load)
    checkpoint_key_for_save = staticmethod(_checkpoint_key_for_save)
    checkpoint_key_for_lazy_load = staticmethod(_checkpoint_key_for_load)

    @classmethod
    def get_base_modules(cls, model):
        base_modules = []
        for name in (
            "model.token_embedding",
            "model.norm",
            "visual",
            "mlp_AR",
            "lm_head",
        ):
            if getattr(model, name.split(".", 1)[0], None) is not None:
                base_modules.append(name)
        return base_modules

    def awq_fold_declarations(self, layer):
        # Plain AWQ packing only: no scale-folding path is qualified for this port.
        return []

    def _prepare_calibration_batches(self, conversations):
        processor = self.load_processor()
        calibration_data = []
        for batch in batched_conversations(conversations, 1):
            conversation = batch[0]
            text = processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=False,
            )
            images = processor.process_vision_info(conversation)
            calibration_data.append(
                processor(
                    text=[text],
                    images=images,
                    return_tensors="pt",
                )
            )
        return calibration_data

    def prepare_dataset(
        self,
        calibration_dataset,
        batch_size: int = 1,
        **kwargs,
    ) -> list[Dict[str, Any]]:
        return prepare_vlm_calibration_dataset(
            self,
            calibration_dataset,
            batch_size=batch_size,
            options=kwargs,
            prepare_conversations=self._prepare_calibration_batches,
            accept_processor_rows=self.accept_processor_calibration_rows,
        )


__all__ = ["PaddleOCRVLQModel"]
