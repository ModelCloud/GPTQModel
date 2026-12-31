# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks

from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from .base_qwen3_vl import BaseQwen3VLGPTQ


class Qwen3_5_MoeQModel(BaseQwen3VLGPTQ):
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.qwen3_5_tokenizer.Qwen3_5TokenizerLoader",
    )
    # Qwen3.5 computes multimodal RoPE from this processor-produced field.
    # Keep it opt-in on the shared VL base because Mage-VL's processor does
    # not emit mm_token_type_ids and remains compatible without it.
    fusable = FusableConfig("qwen3_5_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    require_mm_token_type_ids = True

    layer_modules_strict = False

    require_monkeypatch = False

    # allow dynamic expert index for layer_modules so we don't need to write out 64 layers here
    # config.num_experts contains the actual expert count used for index
    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "model.language_model.norm"

    rotary_embedding = "model.language_model.rotary_emb"

    out_of_model_tensors = {"prefixes": ["mtp"]}

    # awq scaling optimizations requires some modules within same subset to strictly match the shape of previous module
    # the out must match v or else scaling optimizations are skipped (GQA vs MHA)
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_norm:!",
                "q:0:in=x",
                "k_norm:!",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
            ),
            "linear_attn": (
                "norm:!",
                "conv1d:!",
                "in_proj_qkv:0:in=x",
                "in_proj_z:1:in=x",
                "in_proj_b:!:1",
                "in_proj_a:!:1",
                "out_proj:2",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),  # <-- 0.5MB per layer. Not worth quantizing
                "shared_expert_gate": ("shared_expert_gate:!",),
                # Qwen 3.5/3.6 executes the shared expert path before routed experts
                # in modeling_qwen3_5_moe.py, so keep the module tree aligned with
                # real forward order. The previous reversed order hid a tree-vs-
                # execution mismatch until subset early-stop started relying on the
                # final module in the merged block.
                "shared_expert:0": (
                    "gate:0:in=x",
                    "up:0:in=x",
                    "down:1",
                ),
                "experts:0": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
            },
        },
    ]
