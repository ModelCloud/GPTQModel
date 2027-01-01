# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

import torch

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.altclip.checkpoint import checkpoint_key, text_checkpoint_key, vision_checkpoint_key
from .visual_bert import VisualBertQModel
from .vit import ViTQModel


class AltCLIPQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.altclip.configuration.AltCLIPConfig",
        model_class="gptqmodel.models.ports.altclip.modeling.AltCLIPModel",
        processor_class="gptqmodel.models.ports.altclip.processing.AltCLIPProcessor",
        tokenizer_class="gptqmodel.models.ports.altclip.processing.XLMRobertaTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vision_model.embeddings", "vision_model.pre_layrnorm")
    lm_head = "visual_projection"
    module_tree = ["vision_model", *ViTQModel.module_tree[1:]]

    def run_input_capture(self, example, use_cache, data_device):
        interpolate = example.get("interpolate_pos_encoding", False)
        if isinstance(interpolate, torch.Tensor):
            if interpolate.any() != interpolate.all():
                raise ValueError("AltCLIP requires one interpolation setting per calibration batch")
            interpolate = bool(interpolate.all())
        return self.model.vision_model(example["pixel_values"], interpolate_pos_encoding=interpolate)


class AltCLIPVisionQModel(AltCLIPQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.altclip.configuration.AltCLIPVisionConfig",
        model_class="gptqmodel.models.ports.altclip.modeling.AltCLIPVisionModel",
        processor_class="gptqmodel.models.ports.altclip.processing.AltCLIPVisionProcessor",
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = False
    lm_head = None


class AltCLIPTextQModel(VisualBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.altclip.configuration.AltCLIPTextConfig",
        model_class="gptqmodel.models.ports.altclip.modeling.AltCLIPTextModel",
        tokenizer_class=AltCLIPQModel.loader.tokenizer_class,
        checkpoint_key_for_load=text_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(text_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = False
    calibration_device_modules = ("roberta.embeddings",)
    lm_head = "transformation"
    module_tree = ["roberta", "encoder", "layers", *VisualBertQModel.module_tree[3:]]
