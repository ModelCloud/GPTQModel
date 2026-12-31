# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the final GLPN encoder stage."""

from dataclasses import replace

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


class GLPNFeaturesQModel(GLPNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(GLPNQModel.loader, model_class="gptqmodel.models.ports.glpn.modeling.GLPNModel")
    modality = []
    lm_head = "encoder.stages.3.norm"


def glpn_definition(architectures):
    if architectures and list(architectures) == ["GLPNModel"]:
        return GLPNFeaturesQModel
    if architectures and list(architectures) != ["GLPNForDepthEstimation"]:
        raise ValueError("Unsupported GLPN architecture")
    return GLPNQModel
