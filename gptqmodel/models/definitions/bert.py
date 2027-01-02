# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.chinese_clip.checkpoint import checkpoint_key
from .bert_decoders import BertDecoderQModel


class BertNSPQModel(BertDecoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.bert_decoders.configuration.BertConfig",
        model_class="gptqmodel.models.ports.bert.modeling.BertForNextSentencePrediction",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("bert.embeddings",)
    lm_head = "cls.seq_relationship"


def bert_definition(architectures):
    if architectures == ["BertForNextSentencePrediction"]:
        return BertNSPQModel
    return BertDecoderQModel
