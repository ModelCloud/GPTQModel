# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.clipseg.checkpoint import checkpoint_key
from .vit import ViTQModel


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
        return self.model.vision_model(example["pixel_values"])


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


class CLIPImageClassificationQModel(CLIPVisionQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = replace(
        CLIPVisionQModel.loader,
        config_class=CLIPQModel.loader.config_class,
        model_class="gptqmodel.models.ports.native.clip.modeling_clip.CLIPForImageClassification",
        processor_class=CLIPQModel.loader.processor_class,
    )
    modality = ViTQModel.modality
    lm_head = "classifier"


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
        return self.model(example["pixel_values"])


def text_checkpoint_key(name):
    return checkpoint_key(name.removeprefix("text_model."))


class CLIPTextQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.clip.configuration_clip.CLIPTextConfig",
        model_class="gptqmodel.models.ports.native.clip.modeling_clip.CLIPTextModel",
        tokenizer_class=CLIPQModel.loader.tokenizer_class,
        tokenicer_options=CLIPQModel.loader.tokenicer_options,
        checkpoint_key_for_load=text_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(text_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    modality = []
    calibration_device_modules = ("embeddings",)
    lm_head = "final_layernorm"
    module_tree = ViTQModel.module_tree[1:]

    def get_input_embeddings(self):
        return self.model.embeddings.token_embedding


class CLIPTextProjectionQModel(CLIPTextQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = replace(
        CLIPTextQModel.loader,
        model_class="gptqmodel.models.ports.native.clip.modeling_clip.CLIPTextModelWithProjection",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    calibration_device_modules = ("text_model.embeddings",)
    lm_head = "text_projection"
    module_tree = ["text_model", *CLIPTextQModel.module_tree]

    def get_input_embeddings(self):
        return self.model.text_model.embeddings.token_embedding
