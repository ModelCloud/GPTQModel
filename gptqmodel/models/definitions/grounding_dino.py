# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Grounding DINO's phrase-masked BERT attention and feed-forward projections."""

from collections.abc import Mapping
from dataclasses import replace

import torch

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader
from ..ports.grounding_dino.checkpoint import checkpoint_key, feature_checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options


class GroundingDinoQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.grounding_dino.configuration.GroundingDinoConfig",
        model_class="gptqmodel.models.ports.grounding_dino.modeling.GroundingDinoForObjectDetection",
        processor_class="gptqmodel.models.ports.grounding_dino.processing.GroundingDinoProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_processor = True
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("model.text_backbone.embeddings",)
    lm_head = "model.text_projection"

    module_tree = ["model", "text_backbone", "encoder", "layer", "#", {
        "attention.self": ("q:0:in=x", "k:0:in=x", "v:0:in=x"),
        "attention.output": ("out:1", "LayerNorm:!:nosrc"),
        "intermediate": ("up:2:nosrc",),
        "output": ("down:3", "LayerNorm:!:nosrc"),
    }]
    awq_folds = (AWQFoldDeclaration("attention.self.v", "attention.output.out"),)

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            ids = row.get("input_ids")
            if not torch.is_tensor(ids) or ids.ndim != 2 or not ids.numel():
                raise ValueError("Provide nonempty Grounding DINO processor input_ids for calibration")
            batches.append({name: row[name] for name in ("input_ids", "token_type_ids", "attention_mask") if name in row})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="grounding-dino")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="grounding-dino")

    def run_input_capture(self, example, use_cache, data_device):
        from ..ports.grounding_dino.modeling import phrase_inputs

        args = phrase_inputs(example["input_ids"], example.get("token_type_ids"), self.model.config.max_text_len)
        return self.model.model.text_backbone(*args)


class GroundingDinoFeaturesQModel(GroundingDinoQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        GroundingDinoQModel.loader,
        model_class="gptqmodel.models.ports.grounding_dino.modeling.GroundingDinoModel",
        checkpoint_key_for_load=feature_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(feature_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
