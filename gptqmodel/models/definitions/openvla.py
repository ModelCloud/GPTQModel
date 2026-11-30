# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""GPT-QModel support for the OpenVLA vision-language-action model."""

from __future__ import annotations

from typing import Any, Dict

import torch
from transformers import ProcessorMixin

from ...utils.calibration import batched_conversations
from ...utils.image import fetch_image
from ...utils.model import MODALITY, get_module
from ..base import BaseQModel
from ..local import LocalModelLoader
from ._vlm_calibration import prepare_vlm_calibration_dataset


class OpenVLAQModel(BaseQModel):
    """Quantization definition for OpenVLA checkpoints such as `openvla/openvla-7b`.

    OpenVLA/Prismatic mounts a Llama-2 causal LM below `language_model` while a
    fused DINOv2+SigLIP vision backbone and its projector live at the wrapper
    root. Only the language decoder is quantized; the vision stack keeps its
    native dtype, matching the reference OpenVLA inference path.
    """

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.openvla.configuration_prismatic.OpenVLAConfig",
        model_class="gptqmodel.models.ports.openvla.modeling_prismatic.OpenVLAForActionPrediction",
        processor_class="gptqmodel.models.ports.openvla.processing_prismatic.PrismaticProcessor",
    )

    require_load_processor = True
    support_batch_quantize = False

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    lm_head = "language_model.lm_head"
    pre_lm_head_norm_module = "language_model.model.norm"
    rotary_embedding = "language_model.model.rotary_emb"

    module_tree = [
        "language_model",
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
        },
    ]

    def __init__(self, model, *args, **kwargs):
        if model.config.text_config.model_type == "phi":
            self.pre_lm_head_norm_module = "language_model.model.final_layernorm"
        super().__init__(model, *args, **kwargs)

    @classmethod
    def extract_layers_node(cls):
        return ["language_model.model.layers"]

    @classmethod
    def get_base_modules(cls, model):
        base_modules = super().get_base_modules(model)
        seen = set(base_modules)
        for module_name in ("vision_backbone", "projector"):
            if get_module(model, module_name) is not None and module_name not in seen:
                base_modules.append(module_name)
                seen.add(module_name)
        return base_modules

    def calibration_device_module_paths(self):
        norm_name = "norm" if hasattr(self.model.language_model.model, "norm") else "final_layernorm"
        return (
            "language_model.model.embed_tokens",
            f"language_model.model.{norm_name}",
            "language_model.model.rotary_emb",
            "vision_backbone",
            "projector",
        )

    def _vision_backbone_dtype(self) -> torch.dtype | None:
        vision_backbone = get_module(self.model, "vision_backbone")
        if vision_backbone is None:
            return None
        for parameter in vision_backbone.parameters():
            if parameter.dtype.is_floating_point:
                return parameter.dtype
        return None

    def move_input_capture_example(
        self,
        example: Dict[str, Any],
        data_device: torch.device,
    ) -> Dict[str, Any]:
        example = super().move_input_capture_example(example, data_device)
        pixel_values = example.get("pixel_values")
        vision_dtype = self._vision_backbone_dtype()
        if torch.is_tensor(pixel_values) and vision_dtype is not None and pixel_values.dtype != vision_dtype:
            example["pixel_values"] = pixel_values.to(dtype=vision_dtype)
        return example

    @staticmethod
    def _extract_prompt_and_image(conversation) -> tuple[str, Any]:
        instruction = None
        image = None
        for message in conversation:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                if instruction is None:
                    instruction = content
                continue
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                if image is None and ("image" in item or "image_url" in item):
                    image = fetch_image(item)
                elif instruction is None and item.get("type") == "text":
                    instruction = item.get("text")

        instruction = (instruction or "").strip()
        if instruction.startswith("In:"):
            prompt = instruction
        else:
            # OpenVLA's reference prompt template, including the trailing space
            # that `predict_action()` expects before the action tokens.
            prompt = f"In: What action should the robot take to {instruction}?\nOut: "
        if not prompt.endswith(" "):
            prompt += " "
        return prompt, image

    def preprocess_dataset(self, sample: Dict) -> Dict:
        return sample

    def load_processor(self) -> ProcessorMixin:
        if getattr(self, "processor", None) is not None:
            return self.processor
        tokenizer = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        return self.loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=tokenizer,
        )

    def _prepare_calibration_batches(self, conversations, batch_size):
        processor = self.load_processor()
        calibration_data = []
        for batch in batched_conversations(
            conversations,
            batch_size,
            process_func=self.preprocess_dataset,
        ):
            for conversation in batch:
                prompt, image = self._extract_prompt_and_image(conversation)
                if image is None:
                    # Text-only calibration stays supported; the vision stack is
                    # never quantized, so image samples only refine the language
                    # activations.
                    inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
                else:
                    inputs = processor(
                        text=[prompt],
                        images=[image],
                        padding=True,
                        return_tensors="pt",
                    )
                calibration_data.append(dict(inputs))
        return calibration_data

    def prepare_dataset(
        self,
        calibration_dataset,
        batch_size: int = 1,
        **kwargs,
    ) -> list[Dict[str, Any]]:
        return prepare_vlm_calibration_dataset(
            self,
            calibration_dataset,
            batch_size=batch_size,
            options=kwargs,
            prepare_conversations=lambda rows: self._prepare_calibration_batches(rows, batch_size),
        )


__all__ = ["OpenVLAQModel"]
