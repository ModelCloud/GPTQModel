# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.swiftformer.checkpoint import checkpoint_key
from .vit import ViTQModel


class SwiftFormerQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.swiftformer.configuration.SwiftFormerConfig",
        model_class="gptqmodel.models.ports.swiftformer.modeling.SwiftFormerForImageClassification",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    calibration_device_modules = ("embedder",)
    lm_head = "head"
    module_tree = [
        "encoder",
        "layers",
        "#",
        {
            # Only the additive-attention Linears are quantized; the conv
            # encoders, local representation, stage downsampling and the 1x1
            # conv MLP stay in the source dtype.
            "downsample:!": (),
            "blocks:!": (),
            "local_representation:!": (),
            "self_attn": ("q:0", "k:0", "proj:1", "out:2"),
            "mlp:!": (),
        },
    ]


class SwiftFormerFeaturesQModel(SwiftFormerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(
        SwiftFormerQModel.loader,
        model_class="gptqmodel.models.ports.swiftformer.modeling.SwiftFormerModel",
    )
    modality = []
    lm_head = "encoder.layers.3.mlp.down"
