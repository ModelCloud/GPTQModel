# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from gptqmodel import capabilities as caps
from gptqmodel.models.ports.runtime import ProcessorMixin

from ...utils.image import extract_vision_info, fetch_image
from ...utils.model import MODALITY
from ..base import BaseQModel
from ..fusable import FusableConfig
from ..local import LocalModelLoader
from ._vlm_calibration import prepare_text_template_batch
from .qwen2 import Qwen2QModel


if TYPE_CHECKING:
    from PIL import Image


class Ovis2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA | caps.FLASH

    fusable = FusableConfig("ovis2").merge(Qwen2QModel.fusable)

    _VISION_PREFIX = "model.vision_tower.transformer.encoder.layers."
    _VISION_KEY_MAP = (
        (".attention.q_proj.", ".self_attn.q."),
        (".attention.k_proj.", ".self_attn.k."),
        (".attention.v_proj.", ".self_attn.v."),
        (".attention.out_proj.", ".self_attn.out."),
        (".ffn.gate_proj.", ".mlp.gate."),
        (".ffn.up_proj.", ".mlp.up."),
        (".ffn.down_proj.", ".mlp.down."),
        (".rms_norm1.", ".input_layernorm."),
        (".rms_norm2.", ".post_attn_layernorm."),
    )

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    pre_lm_head_norm_module = ["model.language_model.norm", "model.language_model.model.norm"]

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
        }
    ]

    modality = [MODALITY.IMAGE_TO_TEXT]

    require_load_processor = True
    conversation_calibration = True

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
        "model.vision_tower",
        "model.visual_embeddings_table",
    )

    def load_processor(self) -> ProcessorMixin:
        return self.__dict__.get("processor") or type(self).loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        if name.startswith(cls._VISION_PREFIX):
            for source, target in cls._VISION_KEY_MAP:
                if source in name:
                    return name.replace(source, target)
        return name

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        if name.startswith(cls._VISION_PREFIX):
            for target, source in cls._VISION_KEY_MAP:
                if source in name:
                    return name.replace(source, target)
        return name

    @staticmethod
    def process_vision_info(
            conversations: list[dict] | list[list[dict]],
    ) -> Optional[list[Image.Image]]:
        vision_infos = extract_vision_info(conversations)
        # Read images
        image_inputs = []
        for vision_info in vision_infos:
            if "image" in vision_info or "image_url" in vision_info:
                image_inputs.append(fetch_image(vision_info))
            else:
                raise ValueError("image, image_url should in content.")
        if len(image_inputs) == 0:
            image_inputs = None
        return image_inputs

    @classmethod
    def prepare_inputs_for_conversations(cls, processor, conversations):
        return prepare_text_template_batch(processor, conversations, images=cls.process_vision_info(conversations))
