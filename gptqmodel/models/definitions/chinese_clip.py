# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.chinese_clip.checkpoint import checkpoint_key, text_checkpoint_key, vision_checkpoint_key
from .visual_bert import VisualBertQModel
from .vit import ViTQModel


class ChineseCLIPQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.chinese_clip.configuration.ChineseCLIPConfig",
        model_class="gptqmodel.models.ports.chinese_clip.modeling.ChineseCLIPModel",
        processor_class="gptqmodel.models.ports.chinese_clip.processing.ChineseCLIPProcessor",
        tokenizer_class="gptqmodel.models.ports.chinese_clip.processing.BertTokenizer",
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
        return self.model.vision_model(
            example["pixel_values"], interpolate_pos_encoding=example.get("interpolate_pos_encoding", False),
        )


class ChineseCLIPVisionQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.chinese_clip.configuration.ChineseCLIPVisionConfig",
        model_class="gptqmodel.models.ports.chinese_clip.modeling.ChineseCLIPVisionModel",
        processor_class=ViTQModel.loader.processor_class,
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    modality = []
    calibration_device_modules = ("embeddings", "pre_layrnorm")
    lm_head = "final_layernorm"
    module_tree = ViTQModel.module_tree[1:]


class ChineseCLIPTextQModel(VisualBertQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.chinese_clip.configuration.ChineseCLIPTextConfig",
        model_class="gptqmodel.models.ports.chinese_clip.modeling.ChineseCLIPTextModel",
        tokenizer_class=ChineseCLIPQModel.loader.tokenizer_class,
        checkpoint_key_for_load=text_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(text_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = False
    calibration_device_modules = ("embeddings",)
    lm_head = "pooler.dense"
    module_tree = VisualBertQModel.module_tree[1:]
