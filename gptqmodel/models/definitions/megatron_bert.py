# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import MegatronBertDecoderQModel


class MegatronBertEncoderQModel(MegatronBertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class=MegatronBertDecoderQModel.loader.config_class,
        model_class="gptqmodel.models.ports.megatron_bert.modeling.MegatronBertModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    module_tree = MegatronBertDecoderQModel.module_tree[1:]
    lm_head = "pooler.dense"


def megatron_bert_definition(architectures):
    if architectures == ["MegatronBertModel"]:
        return MegatronBertEncoderQModel
    return MegatronBertDecoderQModel
