# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..ports.t5.checkpoint import checkpoint_key, checkpoint_key_for_lazy_load
from .t5 import T5EncoderQModel


def _token_owner(name, translate):
    name = name.removeprefix("transformer.")
    # Native T5 MLP gates are dense projections. Keep them out of the generic router mapping.
    return name if name.startswith("encoder.layers.") else translate(name)


def token_checkpoint_key(name):
    return _token_owner(name, checkpoint_key)


def token_lazy_key(name):
    return _token_owner(name, checkpoint_key_for_lazy_load)


class T5TokenQModel(T5EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = replace(
        T5EncoderQModel.loader,
        model_class="gptqmodel.models.ports.t5.token_classification.T5ForTokenClassification",
        checkpoint_key_for_load=token_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(token_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(token_lazy_key)
    lm_head = "classifier"
