# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.mpnet.checkpoint import checkpoint_key
from .roberta import RobertaEncoderQModel


class MPNetQModel(RobertaEncoderQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mpnet.modeling.MPNetConfig",
        model_class="gptqmodel.models.ports.mpnet.modeling.MPNetModel",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("embeddings", "encoder.relative_attention_bias")
    lazy_checkpoint_aliases = ()


def mpnet_definition(architectures):
    if not architectures or architectures == ["MPNetModel"]:
        return MPNetQModel
    raise ValueError(f"Unsupported MPNet architecture: {architectures}")
