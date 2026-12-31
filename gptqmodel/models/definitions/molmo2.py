# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ...weight_loader.translate import CheckpointTranslator
from ..local import LocalModelLoader
from ..ports.molmo2.checkpoint import checkpoint_key, lazy_checkpoint_mapping
from .llava_next import LlavaNextQModel


class Molmo2QModel(LlavaNextQModel):
    """Pack Molmo2's language decoder while keeping the visual path dense."""
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.molmo2.configuration.Molmo2Config",
        model_class="gptqmodel.models.ports.molmo2.modeling.Molmo2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    CHECKPOINT_MAP = CheckpointTranslator.reverse_checkpoint_map(lazy_checkpoint_mapping())
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT, MODALITY.VIDEO_TO_TEXT]
    module_tree = [
        "model", "language_model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "q_norm:!", "k_norm:!", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    def finalize_input_capture_example(self, example):
        example = super().finalize_input_capture_example(example)
        if "image_num_crops" in example:
            example["image_num_crops"] = example["image_num_crops"].reshape(-1)
        return example
