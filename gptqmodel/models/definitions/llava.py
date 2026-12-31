# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig
from ..local import LocalModelLoader
from .llama import LlamaQModel


class LlavaQModel(BaseQModel):
    """Hugging Face Transformers LLaVA (e.g. LLaVA-1.5) model definition."""
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.CONDITIONAL_FLASH

    fusable = FusableConfig("llava").merge(LlamaQModel.fusable)


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"padding": True}
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "model.vision_tower"

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    # LLaVA's Transformers runtime nests the vision, projector, and language
    # modules under `model`, while the HF checkpoint stores them at the root.
    # Its language checkpoint also has an extra `model` segment.
    CHECKPOINT_MAP = (
        SimpleNamespace(
            source_patterns=[r"^lm_head"],
            target_patterns=[r"^language_model.lm_head"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"^model\.language_model\.(.+)$"],
            target_patterns=[r"^language_model.model.\1"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"^model\.vision_tower\.(.+)$"],
            target_patterns=[r"^vision_tower.vision_model.\1"],
            operations=[],
        ),
        SimpleNamespace(
            source_patterns=[r"^model\.multi_modal_projector\.(.+)$"],
            target_patterns=[r"^multi_modal_projector.\1"],
            operations=[],
        ),
    )

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
        "model.vision_tower",
        "model.multi_modal_projector",
    )
