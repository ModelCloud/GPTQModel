# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the text decoder of TrOCR's image-to-text model."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.trocr_vision.checkpoint import checkpoint_key
from .donut import DonutQModel


class TrOCRVisionQModel(DonutQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.trocr_vision.configuration.TrOCRImageTextConfig",
        model_class="gptqmodel.models.ports.trocr_vision.modeling.TrOCRForConditionalGeneration",
        processor_class="gptqmodel.models.ports.trocr_vision.processing.TrOCRProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    lm_head = "decoder.output_projection"
    pre_lm_head_norm_module = None
    calibration_device_modules = ("encoder", "decoder.model.decoder.token_embedding", "decoder.model.decoder.embed_positions",
                                  "decoder.model.decoder.layernorm_embedding")
    module_tree = ["decoder", "model", "decoder", "layers", "#", {
        "self_attn_layer_norm:!": (), "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm:!": (), "cross_attn": ("q:0", "k:1", "v:1", "out:2"),
        "final_layernorm:!": (), "up": ("up",), "down": ("down",),
    }]

    def calibration_device_module_paths(self):
        paths = super().calibration_device_module_paths()
        stack = self.model.decoder.model.decoder
        if not stack.has_layernorm_embedding:
            paths = tuple(path for path in paths if path != "decoder.model.decoder.layernorm_embedding")
        return paths
