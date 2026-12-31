# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PaliGemma image-conditioned language decoder quantization."""

from collections.abc import Mapping

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options
from .llava import LlavaQModel


def checkpoint_key(name):
    from ..ports.paligemma.modeling import checkpoint_key as translate

    return translate(name)


class PaliGemmaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.paligemma.modeling.PaliGemmaConfig",
        model_class="gptqmodel.models.ports.paligemma.modeling.PaliGemmaForConditionalGeneration",
        processor_class="gptqmodel.models.ports.paligemma.processing.PaliGemmaProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key
    require_load_processor = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "model.vision_tower"
    calibration_device_modules = LlavaQModel.calibration_device_modules
    pre_lm_head_norm_module = "model.language_model.norm"
    replay_outer_kwargs = ("attention_mask",)
    module_tree = LlavaQModel.module_tree

    @classmethod
    def _model_module_tree(cls, model, quantize_config, detector=None):
        config = getattr(model, "config", None)
        if config is not None and config.text_config.model_type == "gemma2":
            block = {
                **cls.module_tree[-1],
                "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
                "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
            }
            return [*cls.module_tree[:-1], block]
        return cls.module_tree

    def _resolve_processor(self, model_local_path):
        if model_local_path is None:
            return None
        return super()._resolve_processor(model_local_path)

    def awq_fold_declarations(self, layer):
        return []

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if not {"input_ids", "pixel_values", "token_type_ids"} <= row.keys():
                raise ValueError("Supply PaliGemma processor batches with images and prefix token types")
            batches.append({k: v for k, v in row.items() if k != "labels"})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="paligemma")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="paligemma")
