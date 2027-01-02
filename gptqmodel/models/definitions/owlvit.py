# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.owlvit.checkpoint import checkpoint_key, encoder_checkpoint_key
from .vit import ViTQModel


class OwlViTQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.owlvit.configuration.OwlViTConfig",
        model_class="gptqmodel.models.ports.owlvit.modeling.OwlViTForObjectDetection",
        processor_class="gptqmodel.models.ports.owlvit.processing.OwlViTProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        # OWL query padding uses the released CLIP "!" token at index zero.
        tokenicer_options=(("pad_tokens", (0,)),),
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("owlvit.vision_model.embeddings", "owlvit.vision_model.pre_layrnorm")
    lm_head = "class_head.dense0"
    module_tree = ["owlvit", "vision_model", *ViTQModel.module_tree[1:]]

    def run_input_capture(self, example, use_cache, data_device):
        flags = example.get("interpolate_pos_encoding")
        interpolate = bool(flags.all()) if flags is not None else False
        return self.model.owlvit.vision_model(example["pixel_values"], interpolate_pos_encoding=interpolate)


class OwlViTVisionQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.owlvit.configuration.OwlViTVisionConfig",
        model_class="gptqmodel.models.ports.owlvit.modeling.OwlViTVisionModel",
        processor_class="gptqmodel.models.ports.owlvit.processing.OwlViTVisionProcessor",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    modality = []
    calibration_device_modules = ("vision_model.embeddings", "vision_model.pre_layrnorm")
    lm_head = "vision_model.final_layernorm"
    module_tree = OwlViTQModel.module_tree[1:]

    def run_input_capture(self, example, use_cache, data_device):
        flags = example.get("interpolate_pos_encoding")
        if flags is not None:
            example = {**example, "interpolate_pos_encoding": bool(flags.all())}
        return self.model(**example)


class OwlViTTextQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.owlvit.configuration.OwlViTTextConfig",
        model_class="gptqmodel.models.ports.owlvit.modeling.OwlViTTextModel",
        tokenizer_class=OwlViTQModel.loader.tokenizer_class,
        tokenicer_options=OwlViTQModel.loader.tokenicer_options,
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    modality = []
    calibration_device_modules = ("text_model.embeddings",)
    lm_head = "text_model.final_layernorm"
    module_tree = ["text_model", *ViTQModel.module_tree[1:]]


class OwlViTDualQModel(OwlViTVisionQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(
        OwlViTQModel.loader,
        model_class="gptqmodel.models.ports.owlvit.modeling.OwlViTModel",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    require_load_tokenizer = True
    lm_head = "visual_projection"

    def run_input_capture(self, example, use_cache, data_device):
        flags = example.get("interpolate_pos_encoding")
        interpolate = bool(flags.all()) if flags is not None else False
        return self.model.vision_model(example["pixel_values"], interpolate_pos_encoding=interpolate)
