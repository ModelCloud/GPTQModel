# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.bridgetower.checkpoint import checkpoint_key
from .vit import ViTQModel


class BridgeTowerQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.bridgetower.configuration.BridgeTowerConfig",
        model_class="gptqmodel.models.ports.bridgetower.modeling.BridgeTowerForImageAndTextRetrieval",
        processor_class="gptqmodel.models.ports.bridgetower.processing.BridgeTowerProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vision_model",)
    lm_head = "itm_score"
    module_tree = [
        "vision_model",
        "layers",
        "#",
        {
            "input_layernorm:!": (),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm:!": (),
            "mlp": ("up:2", "down:3"),
        },
    ]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.vision_model(example["pixel_values"])


class BridgeTowerMaskedQModel(BridgeTowerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        BridgeTowerQModel.loader,
        model_class="gptqmodel.models.ports.bridgetower.modeling.BridgeTowerForMaskedLM",
    )
    lm_head = "mlm_score.decoder"


class BridgeTowerFeaturesQModel(BridgeTowerQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        BridgeTowerQModel.loader,
        model_class="gptqmodel.models.ports.bridgetower.modeling.BridgeTowerModel",
    )
    require_load_tokenizer = False
    require_load_processor = False
    lm_head = "cross_modal_text_pooler.dense"


def bridgetower_definition(architectures):
    if architectures == ["BridgeTowerModel"]:
        return BridgeTowerFeaturesQModel
    if architectures == ["BridgeTowerForMaskedLM"]:
        return BridgeTowerMaskedQModel
    return BridgeTowerQModel
