# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.clipseg.checkpoint import checkpoint_key, text_checkpoint_key, vision_checkpoint_key
from .vit import ViTQModel
from .vit_msn import ViTMSNQModel


class CLIPSegQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clipseg.configuration.CLIPSegConfig",
        model_class="gptqmodel.models.ports.clipseg.modeling.CLIPSegForImageSegmentation",
        processor_class="gptqmodel.models.ports.vit.processing.ViTProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    require_load_tokenizer = False
    modality = [MODALITY.SEMANTIC_SEGMENTATION]
    calibration_inputs = "tensor_kwargs"
    CAPTURE_DERIVE_POSITION_IDS = False
    calibration_device_modules = ("clip.vision_model.embeddings", "clip.vision_model.pre_layrnorm")
    lm_head = "decoder.transposed_convolution"
    module_tree = ["clip", "vision_model", *ViTQModel.module_tree[1:]]

    def awq_fold_declarations(self, layer):
        return []


class CLIPSegVisionQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clipseg.configuration.CLIPSegVisionConfig",
        model_class="gptqmodel.models.ports.clipseg.modeling.CLIPSegVisionModel",
        processor_class=CLIPSegQModel.loader.processor_class,
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(vision_checkpoint_key)
    calibration_device_modules = ("embeddings", "pre_layrnorm")


class CLIPSegTextQModel(ViTMSNQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.clipseg.configuration.CLIPSegTextConfig",
        model_class="gptqmodel.models.ports.clipseg.modeling.CLIPSegTextModel",
        checkpoint_key_for_load=text_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(text_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(text_checkpoint_key)
    require_load_processor = False
    calibration_device_modules = ("embeddings",)


class CLIPSegFeaturesQModel(CLIPSegQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=CLIPSegQModel.loader.config_class,
        model_class="gptqmodel.models.ports.clipseg.modeling.CLIPSegModel",
        processor_class=CLIPSegQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
    modality = []
    calibration_device_modules = ("vision_model.embeddings", "vision_model.pre_layrnorm")
    lm_head = "visual_projection"
    module_tree = ["vision_model", *ViTQModel.module_tree[1:]]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.vision_model(example["pixel_values"], interpolate_pos_encoding=True)
