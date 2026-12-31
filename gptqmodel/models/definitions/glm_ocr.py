# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .base_qwen3_vl import BaseQwen3VLGPTQ


class GlmOCRGPTQ(BaseQwen3VLGPTQ):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    # GLM-OCR computes multimodal RoPE from `mm_token_type_ids`, so the
    # processor-produced field must reach the model on the calibration path.
    fusable = FusableConfig("glm_ocr").merge(LlamaFusableConfig(), profiles=("qkv",))

    require_mm_token_type_ids = True

    require_load_processor = True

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
            "mlp": ("gate_up_proj:0", "down:1"),
        },
    ]


__all__ = ["GlmOCRGPTQ"]
