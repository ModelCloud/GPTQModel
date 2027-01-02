# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import RoFormerDecoderQModel


class RoFormerEncoderQModel(RoFormerDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        RoFormerDecoderQModel.loader,
        model_class="gptqmodel.models.ports.bert_decoders.roformer.RoFormerModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    module_tree = RoFormerDecoderQModel.module_tree[1:]
    lm_head = None
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings", "encoder.embed_positions")

    def calibration_device_module_paths(self):
        if self.model.has_embeddings_project:
            return (*self.calibration_device_modules, "embeddings_project")
        return self.calibration_device_modules


def roformer_definition(architectures):
    if architectures == ["RoFormerModel"]:
        return RoFormerEncoderQModel
    return RoFormerDecoderQModel
