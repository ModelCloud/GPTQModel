# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.bert.checkpoint import checkpoint_key
from .bert_decoders import RobertaDecoderQModel


class RobertaEncoderQModel(RobertaDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.native.roberta.configuration_roberta.RobertaConfig",
        model_class="gptqmodel.models.ports.native.roberta.modeling_roberta.RobertaModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("embeddings",)
    # Standalone checkpoints own the encoder directly, without a roberta prefix.
    module_tree = RobertaDecoderQModel.module_tree[1:]
    lm_head = None


def roberta_definition(architectures, is_decoder=False, add_cross_attention=False):
    if architectures == ["RobertaModel"] and not is_decoder and not add_cross_attention:
        return RobertaEncoderQModel
    return RobertaDecoderQModel
