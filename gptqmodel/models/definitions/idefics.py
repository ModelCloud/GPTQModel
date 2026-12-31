# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize IDEFICS text decoder projections with dense visual conditioning."""

from collections.abc import Mapping

import pcre

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.idefics.checkpoint import checkpoint_key, gate_checkpoint_keys
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


class IdeficsQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.idefics.configuration.IdeficsConfig",
        model_class="gptqmodel.models.ports.idefics.modeling.IdeficsForVisionText2Text",
        processor_class="gptqmodel.models.ports.idefics.processing.IdeficsProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "model.vision_model"
    calibration_device_modules = ("model.token_embedding", "model.rotary_emb", "model.vision_model")
    CAPTURE_DERIVE_POSITION_IDS = False
    module_tree = ["model", "layers", "#", {
        "gated_cross_attn": (
            "gated_cross_attn:!", "input_layernorm:!", "post_attn_layernorm:!",
            "cross_attn.q:!", "cross_attn.k:!", "cross_attn.v:!", "cross_attn.out:!",
            "cross_attn.q_norm:!", "cross_attn.k_norm:!", "mlp.gate:!", "mlp.up:!", "mlp.down:!",
        ),
        "input_layernorm:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("gate:0", "up:0", "down:1"),
    }]

    @classmethod
    def get_lazy_checkpoint_aliases(cls, config):
        return tuple((f"^{pcre.escape(runtime)}$", source) for source, runtime in gate_checkpoint_keys(config))

    @classmethod
    def _model_module_tree(cls, model, quantize_config, detector=None):
        if getattr(quantize_config, "lm_head", False):
            raise ValueError("IDEFICS requires a dense LM head for its separate output vocabularies")
        return super()._model_module_tree(model, quantize_config, detector)

    def calibration_device_module_paths(self):
        paths = super().calibration_device_module_paths()
        if self.model.config.use_resampler:
            return (*paths, "model.perceiver_resampler")
        return paths

    def awq_fold_declarations(self, layer):
        return ()

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        if all(isinstance(row, str) for row in rows):
            return super().prepare_dataset(rows, batch_size=batch_size, **kwargs)
        batches = []
        for row in rows:
            if not isinstance(row, Mapping) or "input_ids" not in row:
                raise ValueError("Supply IDEFICS text or processor batches for calibration")
            batches.append({key: value for key, value in row.items() if key != "labels"})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="idefics")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="idefics")
