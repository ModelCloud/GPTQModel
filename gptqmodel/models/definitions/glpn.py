# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the final GLPN depth estimation stage."""

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.glpn.checkpoint import checkpoint_key
from .segformer import SegformerQModel


class GLPNQModel(SegformerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.glpn.configuration.GLPNConfig",
        model_class="gptqmodel.models.ports.glpn.modeling.GLPNForDepthEstimation",
        processor_class="gptqmodel.models.ports.glpn.processing.GLPNProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.IMAGE_TO_DEPTH]
    lm_head = "depth_head"
