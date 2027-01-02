# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the BLIP caption decoder or retrieval vision encoder."""

from collections.abc import Mapping
from dataclasses import replace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.blip.checkpoint import checkpoint_key, text_checkpoint_key, vision_checkpoint_key
from ._vlm_calibration import finalize_conversation_batches, pop_conversation_calibration_options
from .vit import ViTQModel, capture_vision_tower, with_vision_interpolation


class BlipQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.blip.configuration.BlipConfig",
        model_class="gptqmodel.models.ports.blip.modeling.BlipForConditionalGeneration",
        processor_class="gptqmodel.models.ports.blip.processing.BlipProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    require_load_processor = True
    modality = [MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "vision_model"
    calibration_device_modules = ("vision_model", "text_decoder.embeddings")
    lm_head = "text_decoder.lm_head"
    module_tree = ["text_decoder", "layers", "#", {
        "self_attn.self": ("q:0", "k:0", "v:0"),
        "self_attn.output": ("out:1", "LayerNorm:!"),
        "cross_attn.self": ("q:2", "k:3", "v:3"),
        "cross_attn.output": ("out:4", "LayerNorm:!"),
        "mlp": ("up:5", "down:6"),
        "final_layernorm": ("final_layernorm:!",),
    }]

    def awq_fold_declarations(self, layer):
        # Post-residual norms and separate image features require distinct fold evidence.
        return ()

    @classmethod
    def get_base_modules(cls, model):
        return [*super().get_base_modules(model), "vision_model"]

    def prepare_dataset(self, calibration_dataset, batch_size=1, **kwargs):
        rows = [calibration_dataset] if isinstance(calibration_dataset, Mapping) else list(calibration_dataset)
        batches = []
        for row in rows:
            if not {"input_ids", "pixel_values"} <= row.keys():
                raise ValueError("Supply BLIP processor batches with images and caption text")
            batches.append({key: value for key, value in row.items() if key != "labels"})
        sort, minimum = pop_conversation_calibration_options(kwargs, label="blip")
        return finalize_conversation_batches(batches, sort=sort, min_length=minimum, label="blip")

    def run_input_capture(self, example, use_cache, data_device):
        return super().run_input_capture(with_vision_interpolation(example), use_cache, data_device)


class BlipRetrievalQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(BlipQModel.loader, model_class="gptqmodel.models.ports.blip.modeling.BlipForImageTextRetrieval")
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vision_model.embeddings",)
    lm_head = "itm_head"
    module_tree = ["vision_model", "encoder", "layers", "#", {
        "input_layernorm:!": (),
        "self_attn": ("fused_qkv:0", "out:1"),
        "post_attn_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]

    def run_input_capture(self, example, use_cache, data_device):
        return capture_vision_tower(self.model.vision_model, example)


class BlipFeaturesQModel(BlipRetrievalQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(BlipQModel.loader, model_class="gptqmodel.models.ports.blip.modeling.BlipModel")
    lm_head = "visual_projection"


class BlipVQAQModel(BlipRetrievalQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = replace(BlipQModel.loader, model_class="gptqmodel.models.ports.blip.modeling.BlipForQuestionAnswering")
    lm_head = "text_decoder.lm_head"


class BlipVisionQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.blip.configuration.BlipVisionConfig",
        model_class="gptqmodel.models.ports.blip.modeling.BlipVisionModel",
        processor_class="gptqmodel.models.ports.blip.processing.BlipVisionProcessor",
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    modality = []
    calibration_device_modules = ("embeddings",)
    lm_head = "final_layernorm"
    module_tree = BlipRetrievalQModel.module_tree[1:]

    def get_input_embeddings(self):
        return self.model.embeddings.patch_embedding

    def run_input_capture(self, example, use_cache, data_device):
        return super().run_input_capture(with_vision_interpolation(example), use_cache, data_device)


class BlipTextQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.blip.configuration.BlipTextConfig",
        model_class="gptqmodel.models.ports.blip.modeling.BlipTextModel",
        checkpoint_key_for_load=text_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(text_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    modality = []
    calibration_device_modules = ("embeddings",)
    lm_head = "pooler.dense"
    module_tree = ["layers", "#", {
        "self_attn.self": ("q:0", "k:0", "v:0"),
        "self_attn.output": ("out:1", "LayerNorm:!"),
        "cross_attn:!": (),
        "mlp": ("up:2", "down:3"),
        "final_layernorm": ("final_layernorm:!",),
    }]
