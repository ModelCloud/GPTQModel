# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize SigLIP encoders and image classifiers."""

import torch

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.clipseg.checkpoint import checkpoint_key as clip_key
from .vit import ViTQModel


def checkpoint_key(name):
    if name.startswith("vision_model.head.attention."):
        return name.replace(".head.attention.", ".head.self_attn.")
    return clip_key(name)


def _interpolate_batch(example):
    flags = example.get("interpolate_pos_encoding", False)
    if not torch.is_tensor(flags):
        return bool(flags)
    if flags.any() != flags.all():
        raise ValueError("SigLIP requires a consistent interpolation flag across the batch")
    return bool(flags.all())


class SiglipQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.siglip.configuration_siglip.SiglipConfig",
        model_class="gptqmodel.models.ports.native.siglip.modeling_siglip.SiglipModel",
        processor_class="gptqmodel.models.ports.native.siglip.processing_siglip.SiglipProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vision_model.embeddings",)
    lm_head = "text_model.head"
    module_tree = ["vision_model", *ViTQModel.module_tree[1:]]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.vision_model(example["pixel_values"], interpolate_pos_encoding=_interpolate_batch(example))


def vision_checkpoint_key(name):
    return checkpoint_key("vision_model." + name.removeprefix("vision_model.")).removeprefix("vision_model.")


class SiglipVisionQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.siglip.configuration_siglip.SiglipVisionConfig",
        model_class="gptqmodel.models.ports.native.siglip.modeling_siglip.SiglipVisionModel",
        processor_class="gptqmodel.models.ports.native.siglip.image_processing_siglip.SiglipImageProcessor",
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    modality = []
    calibration_device_modules = ("embeddings",)
    lm_head = "final_layernorm"
    module_tree = ViTQModel.module_tree[1:]

    def run_input_capture(self, example, use_cache, data_device):
        if "interpolate_pos_encoding" in example:
            example = {**example, "interpolate_pos_encoding": _interpolate_batch(example)}
        return super().run_input_capture(example, use_cache, data_device)


def text_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("text_model."))


class SiglipTextQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT, caps.TRAIT.DENSE})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.siglip.configuration_siglip.SiglipTextConfig",
        model_class="gptqmodel.models.ports.native.siglip.modeling_siglip.SiglipTextModel",
        checkpoint_key_for_load=text_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(text_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    modality = []
    calibration_device_modules = ("embeddings",)
    lm_head = "head"
    module_tree = ViTQModel.module_tree[1:]


class SiglipClassificationQModel(SiglipQModel):
    TRAITS = SiglipQModel.TRAITS
    SUPPORTS = SiglipQModel.SUPPORTS

    loader = LocalModelLoader(
        config_class=SiglipQModel.loader.config_class,
        model_class="gptqmodel.models.ports.native.siglip.modeling_siglip.SiglipForImageClassification",
        processor_class=SiglipVisionQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False
    modality = ViTQModel.modality
    lm_head = "classifier"
