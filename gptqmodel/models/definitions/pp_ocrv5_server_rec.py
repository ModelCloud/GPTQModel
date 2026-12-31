# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the shared SVTR projections with the server HGNetV2 backbone."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.pp_ocrv5_server_rec.checkpoint import checkpoint_key
from .pp_ocrv5_mobile_rec import PPOCRV5MobileRecQModel


class PPOCRV5ServerRecQModel(PPOCRV5MobileRecQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pp_ocrv5_server_rec.configuration.PPOCRV5ServerRecConfig",
        model_class="gptqmodel.models.ports.pp_ocrv5_server_rec.modeling.PPOCRV5ServerRecForTextRecognition",
        processor_class="gptqmodel.models.ports.pp_ocrv5_mobile_rec.processing.PPOCRV5MobileRecProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
