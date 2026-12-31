# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the language decoder of a native BLIP-2 image-to-text checkpoint."""

from collections.abc import Mapping

import torch

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.blip2.checkpoint import LAZY_CHECKPOINT_ALIASES, checkpoint_key, checkpoint_key_for_lazy_load
from .blip import BlipQModel
from .opt import OptQModel
from .t5 import T5QModel


class Blip2QModel(BlipQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.blip2.configuration.Blip2Config",
        model_class="gptqmodel.models.ports.blip2.modeling.Blip2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.blip2.processing.Blip2Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    lazy_checkpoint_aliases = LAZY_CHECKPOINT_ALIASES
    # Positions are determined after image prefix assembly.
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("vision_model", "qformer", "language_projection")
    lm_head = "language_model.lm_head"
    module_tree = ["language_model", *OptQModel.module_tree]

    @classmethod
    def _model_module_tree(cls, model, quantize_config, detector=None):
        config = getattr(model, "config", None)
        if getattr(config, "is_encoder_decoder", False):
            return ["language_model", *T5QModel._model_module_tree(model.language_model, quantize_config, detector)]
        return super()._model_module_tree(model, quantize_config, detector)

    def calibration_device_module_paths(self):
        paths = super().calibration_device_module_paths()
        if self.model.config.is_encoder_decoder:
            return (*paths, "language_model.encoder")
        return (*paths, "language_model.model.decoder.token_embedding", "language_model.model.decoder.embed_positions")

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        if self.model.config.use_decoder_only_language_model:
            return super().prepare_dataset(calibration_dataset, batch_size=batch_size, **kwargs)
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        paired = []
        for row in rows:
            if row.get("decoder_input_ids") is None:
                labels = row.get("labels")
                if labels is None:
                    raise ValueError("Supply decoder_input_ids or target labels for BLIP-2 FLAN-T5 calibration")
                decoder = self.model.language_model
                row = {**row, "decoder_input_ids": decoder.prepare_decoder_input_ids_from_labels(labels)}
                if row.get("decoder_attention_mask") is None:
                    valid_targets = labels.ne(-100)
                    row["decoder_attention_mask"] = torch.cat(
                        (torch.ones_like(valid_targets[..., :1]), valid_targets[..., :-1]), dim=-1,
                    )
            paired.append(row)
        return super().prepare_dataset(paired, batch_size=batch_size, **kwargs)

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "qformer", "language_projection"]
