# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class BaiChuanQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.baichuan.configuration_baichuan.BaichuanConfig",
        model_class="gptqmodel.models.ports.baichuan.modeling_baichuan.BaichuanForCausalLM",
        tokenizer_class="gptqmodel.models.ports.baichuan.tokenization_baichuan.BaichuanTokenizer",
    )
    fusable = None  # Fused QKV; no qualified fusion executor.
    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0:q:k:v", "out:1", "rotary_emb:!"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]
