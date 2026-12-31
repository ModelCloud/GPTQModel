# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..ports.llava_qwen2.multimodal import IMAGE_TOKEN_INDEX


class LlavaQwen2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.llava_qwen2.configuration_llava_qwen2.LlavaConfig",
        model_class="gptqmodel.models.ports.llava_qwen2.modeling_llava_qwen2.LlavaQwen2ForCausalLM",
        processor_class="gptqmodel.models.ports.llava_qwen2.processing_llava_qwen2.LlavaQwen2Processor",
    )
    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"padding": True}
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    modules_with_direct_meta_tensors = ["model"]

    def _sanitize_input_ids_for_embeddings(self, input_ids):
        image_mask = input_ids == IMAGE_TOKEN_INDEX
        sanitized = super()._sanitize_input_ids_for_embeddings(input_ids.masked_fill(image_mask, 0))
        return torch.where(image_mask, IMAGE_TOKEN_INDEX, sanitized)

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]
