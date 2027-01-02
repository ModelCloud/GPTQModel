# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import ElectraDecoderQModel


class ElectraFeaturesQModel(ElectraDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=ElectraDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.electra.modeling.ElectraModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    module_tree = ElectraDecoderQModel.module_tree[1:]
    lm_head = None

    def calibration_device_module_paths(self):
        if self.model.has_embeddings_project:
            return ("embeddings", "embeddings_project")
        return ("embeddings",)


def electra_definition(architectures):
    if architectures == ["ElectraModel"]:
        return ElectraFeaturesQModel
    return ElectraDecoderQModel
