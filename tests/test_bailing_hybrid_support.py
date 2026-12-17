# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from types import SimpleNamespace

from gptqmodel.models.definitions.bailing_moe import BailingMoeQModel
from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks


def _config():
    return SimpleNamespace(num_experts=2, num_local_experts=2, num_shared_experts=1)


def test_bailing_hybrid_simple_layer_modules_cover_attention_and_mlp():
    layer_modules = BailingMoeQModel.simple_layer_modules(
        model_config=_config(),
        quantize_config=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}

    expected = {
        # self_attn projections shared by delta/full-attention layers.
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "self_attn.g_proj",
        # delta/linear-attention extras.
        "self_attn.forget_gate.f_proj",
        "self_attn.b_proj",
        # MLA extras.
        "self_attn.kv_a_proj_with_mqa",
        "self_attn.kv_b_proj",
        # Dense (delta/linear-attention) MLP.
        "mlp.gate",
        "mlp.up",
        "mlp.down",
        # Shared experts plus routed expert projections expanded from the module
        # tree (they resolve only after the loader's Defuser splits the packed
        # expert tensors into per-expert Linears).
        "mlp.shared_experts.gate",
        "mlp.shared_experts.up",
        "mlp.shared_experts.down",
    }
    for expert in (0, 1):
        expected |= {
            f"mlp.experts.{expert}.gate",
            f"mlp.experts.{expert}.up",
            f"mlp.experts.{expert}.down",
        }

    assert expected <= flat_modules
    # Regression: only the plural `shared_experts` container exists.
    assert not any(name.startswith("mlp.shared_expert.") for name in flat_modules)

    assert BailingMoeQModel.layer_modules_strict is False
    assert isinstance(BailingMoeQModel.moe_lifecycle_hooks, GateUpDownMoELifecycleHooks)
