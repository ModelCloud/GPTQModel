# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the visual encoder independently of the text queries."""

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.groupvit.checkpoint import checkpoint_key, text_checkpoint_key
from .vit import ViTQModel


class GroupViTQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.groupvit.configuration.GroupViTConfig",
        model_class="gptqmodel.models.ports.groupvit.modeling.GroupViTModel",
        processor_class="gptqmodel.models.ports.groupvit.processing.GroupViTProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_tokenizer = True
    modality = []
    calibration_device_modules = ("vision_model",)
    lm_head = "visual_projection.3"
    module_tree = ["vision_model", "stages", "0", *ViTQModel.module_tree[2:]]

    def run_input_capture(self, example, use_cache, data_device):
        return self.model.vision_model(example["pixel_values"])


class GroupViTVisionQModel(GroupViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.groupvit.configuration.GroupViTVisionConfig",
        model_class="gptqmodel.models.ports.groupvit.modeling.GroupViTVisionModel",
        processor_class="gptqmodel.models.ports.clip_processor.CLIPVisionProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False
    lm_head = "vision_model.final_layernorm"


class GroupViTTextQModel(ViTQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.groupvit.configuration.GroupViTTextConfig",
        model_class="gptqmodel.models.ports.groupvit.modeling.GroupViTTextModel",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=text_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(text_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
    require_load_processor = False
    require_load_tokenizer = False
    modality = []
    calibration_device_modules = ("embeddings",)
    lm_head = "final_layernorm"
    module_tree = ViTQModel.module_tree[1:]
