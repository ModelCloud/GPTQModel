# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..local import LocalModelLoader
from ..ports.vitmatte.checkpoint import checkpoint_key
from .vit import ViTQModel


class VitMatteQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    modality = [MODALITY.IMAGE_MATTING]
    lm_head = "decoder"
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.vitmatte.configuration.VitMatteConfig",
        model_class="gptqmodel.models.ports.vitmatte.modeling.VitMatteForImageMatting",
        processor_class="gptqmodel.models.ports.vitmatte.processing.VitMatteProcessor",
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
        # The ViTDet residual conv blocks after the windowed layers stay in the source dtype.
        "residual:!": (),
    }]
