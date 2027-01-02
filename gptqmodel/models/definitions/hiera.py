# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.hiera.checkpoint import checkpoint_key
from .vit import ViTQModel


class HieraQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.hiera.configuration.HieraConfig",
        model_class="gptqmodel.models.ports.hiera.modeling.HieraForImageClassification",
        processor_class="gptqmodel.models.ports.dinov2.processing.Dinov2Processor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embeddings",)
    module_tree = ["encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("fused_qkv:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
        # The stage-transition residual projection stays in the source dtype.
        "residual_projection:!": (),
    }]


class HieraFeaturesQModel(HieraQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(HieraQModel.loader, model_class="gptqmodel.models.ports.hiera.modeling.HieraModel")
    modality = []
    lm_head = "final_layernorm"


class HieraBackboneQModel(HieraFeaturesQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(HieraQModel.loader, model_class="gptqmodel.models.ports.hiera.modeling.HieraBackbone")
    lm_head = "hidden_states_norms"


class HieraMaskedQModel(HieraQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(HieraQModel.loader, model_class="gptqmodel.models.ports.hiera.modeling.HieraForPreTraining")
    modality = [MODALITY.MASKED_IMAGE_MODELING]
    lm_head = "decoder.decoder_pred"


def hiera_definition(architectures):
    if architectures and list(architectures) == ["HieraBackbone"]:
        return HieraBackboneQModel
    if architectures and list(architectures) == ["HieraModel"]:
        return HieraFeaturesQModel
    return HieraMaskedQModel if architectures and list(architectures) == ["HieraForPreTraining"] else HieraQModel
