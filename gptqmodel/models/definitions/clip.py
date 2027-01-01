# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.clipseg.checkpoint import checkpoint_key
from .vit import ViTQModel


def _capture_vision(encoder, example):
    # One image geometry is shared by the dense batch. Only enable resizing
    # when the request permits interpolation for every image.
    flags = example.get("interpolate_pos_encoding")
    interpolate = bool(flags.all()) if flags is not None else False
    return encoder(example["pixel_values"], interpolate_pos_encoding=interpolate)


class CLIPQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.clip.configuration_clip.CLIPConfig",
        model_class="gptqmodel.models.ports.native.clip.modeling_clip.CLIPModel",
        processor_class="gptqmodel.models.ports.clip_processor.CLIPVisionProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        tokenicer_options=(("pad_tokens", ("<|endoftext|>",)),),
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vision_model.embeddings", "vision_model.pre_layrnorm")
    lm_head = "visual_projection"
    module_tree = ["vision_model", *ViTQModel.module_tree[1:]]

    def get_input_embeddings(self):
        return self.model.text_model.embeddings.token_embedding

    def run_input_capture(self, example, use_cache, data_device):
        return _capture_vision(self.model.vision_model, example)


class CLIPVisionQModel(CLIPQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.clip.configuration_clip.CLIPVisionConfig",
        model_class="gptqmodel.models.ports.native.clip.modeling_clip.CLIPVisionModelWithProjection",
        processor_class="gptqmodel.models.ports.clip_processor.ProjectedVisionProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False

    def get_input_embeddings(self):
        return self.model.vision_model.embeddings.patch_embedding


def vision_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("vision_model."))


class CLIPVisionFeaturesQModel(CLIPVisionQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class=CLIPVisionQModel.loader.config_class,
        model_class="gptqmodel.models.ports.native.clip.modeling_clip.CLIPVisionModel",
        processor_class=CLIPVisionQModel.loader.processor_class,
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("embeddings", "pre_layrnorm")
    lm_head = "final_layernorm"
    module_tree = CLIPVisionQModel.module_tree[1:]

    def get_input_embeddings(self):
        return self.model.embeddings.patch_embedding

    def run_input_capture(self, example, use_cache, data_device):
        return _capture_vision(self.model, example)
