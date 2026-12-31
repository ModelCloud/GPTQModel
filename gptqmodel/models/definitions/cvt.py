# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.cvt.checkpoint import checkpoint_key
from .vit import ViTQModel


class CvtQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.cvt.configuration.CvtConfig",
        model_class="gptqmodel.models.ports.cvt.modeling.CvtForImageClassification",
        processor_class="gptqmodel.models.ports.convnext.processing.ConvNextProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("stages.0", "stages.1", "stages.2.embedder")
    # CvT projects q/k/v through depthwise convolutions, which stay in the
    # source dtype; the Linears after them are quantized as in ViT.
    module_tree = ["stages", "2", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("spatial_q:!", "spatial_k:!", "spatial_v:!", "q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]


class CvtFeaturesQModel(CvtQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(CvtQModel.loader, model_class="gptqmodel.models.ports.cvt.modeling.CvtModel")
    modality = []
    # Use a dense exclusion outside the packed layer list for this headless encoder.
    lm_head = "stages.2.embedder.norm"
