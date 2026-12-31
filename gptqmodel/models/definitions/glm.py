# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel

# GLM is HF-ied ChatGLM and marked by -HF suffix in THUDM hf repos
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class GlmQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH
    SUPPORTS_BY_TYPE = {
        "glm4": caps.SDPA_FLEX | caps.CONDITIONAL_FLASH,
    }

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig(("glm", "glm4")).merge(LlamaFusableConfig(), profiles=("qkv",))

    # q/k/v receive the same post-norm hidden state and gate/up the same MLP input,
    # so one Hessian capture covers each group. Verified against a real (tiny, CPU)
    # forward of the converted tree in
    # tests/module_tree/test_shared_input_cpu_forward.py.
    shared_input_verified_model_types = frozenset({"glm"})

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
        }
    ]
