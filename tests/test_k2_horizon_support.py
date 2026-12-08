# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models import auto
from gptqmodel.models.definitions.k2_horizon import (
    K2HorizonMoELifecycleHooks,
    K2HorizonQModel,
)
from gptqmodel.utils.hf import load_model_config
from gptqmodel.utils.model import (
    find_moe_routing_modules,
    restore_moe_topk,
    set_moe_topk,
)


MOVA_MODEL_PATH = Path("/monster/data/model/K2-Horizon-MoVA-36B-A4B")
DENSE_MODEL_PATH = Path("/monster/data/model/K2-Horizon-0.9B")


def _quantize_config():
    return SimpleNamespace(dynamic=None)


@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_k2_horizon_model_type_selects_definition(tmp_path, trust_remote_code):
    # The definition-owned loader reads config.json directly; AutoConfig is never consulted.
    from gptqmodel.models.ports.k2_horizon import K2HorizonConfig

    K2HorizonConfig(num_hidden_layers=1, num_experts=0).save_pretrained(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path), trust_remote_code=trust_remote_code) is K2HorizonQModel


def test_k2_horizon_expands_mlp_and_mova_experts_with_independent_counts():
    config = SimpleNamespace(num_experts=100, mova_num_experts=64)
    blocks = K2HorizonQModel.simple_layer_modules(config, _quantize_config())
    modules = {name for block in blocks for name in block}

    assert K2HorizonQModel.dynamic_expert_index == "num_experts"
    assert K2HorizonQModel.dynamic_expert_indices == {
        "mlp.experts": "num_experts",
        "self_attn.v_experts": "mova_num_experts",
    }
    assert "self_attn.v_experts.0" in modules
    assert "self_attn.v_experts.63" in modules
    assert "self_attn.v_experts.64" not in modules
    assert "mlp.experts.0.gate_proj" in modules
    assert "mlp.experts.99.down_proj" in modules
    assert "mlp.experts.100.gate_proj" not in modules
    assert {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.gate_proj",
        "self_attn.o_proj",
        "mlp.shared_experts.gate_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    } <= modules
    assert "self_attn.v_router" not in modules
    assert "mlp.gate" not in modules


def test_k2_horizon_dense_config_does_not_expand_expert_placeholders():
    config = SimpleNamespace(num_experts=0, mova_num_experts=0)
    modules = {
        name
        for block in K2HorizonQModel.simple_layer_modules(config, _quantize_config())
        for name in block
    }

    assert not any(name.startswith("self_attn.v_experts.") for name in modules)
    assert not any(name.startswith("mlp.experts.") for name in modules)
    assert {
        "self_attn.v_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    } <= modules


def test_k2_horizon_attention_projections_share_one_awq_group():
    """Issue #4093 item 2: per-projection nodes chained single-module AWQ groups.

    q/k/v/gate all read the same attention input, so they must form one group.
    Declaring each as its own node made AWQ fold `input_layernorm` into
    `q_proj` alone (0.27-0.36 fold error, PPL 1100 vs RTN 21.03).
    """

    config = SimpleNamespace(num_experts=0, mova_num_experts=0)
    blocks = K2HorizonQModel.simple_layer_modules(config, _quantize_config())

    qkv_gate = {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.gate_proj",
    }

    assert qkv_gate in [set(block) for block in blocks], (
        "q/k/v/gate must be one flat attention group"
    )
    assert ["self_attn.o_proj"] in blocks, "o_proj consumes the attention output"
    # No projection may be split into its own single-module group.
    for name in qkv_gate:
        assert [name] not in blocks


@pytest.mark.parametrize(
    "variant,overrides",
    [("dense", {}), ("qknorm", {}), ("mova", {"query_key_norm": True, "attention_gate_func": "silu"})],
)
def test_k2_horizon_awq_attention_groups_with_mha_widths(variant, overrides):
    """With MHA widths v_proj -> o_proj and the q/k output norms pass the width
    check. o_proj reads the gated attention output (``v_proj`` is ``nosrc``) and
    q/k/v/gate read ``input_layernorm`` (q_norm/k_norm are ``postnorm``). A MoVA
    layer's attention input stays unscaled: its router never runs as a module."""

    from torch import nn

    from gptqmodel.models.ports.k2_horizon import K2HorizonForCausalLM
    from tests.test_k2_horizon_local_port import variant_config

    torch.manual_seed(0)
    model = K2HorizonForCausalLM(variant_config(variant, num_key_value_heads=4, **overrides)).eval()
    mova = variant == "mova"
    layer = next(layer for layer in model.model.layers if hasattr(layer.self_attn, "v_router") is mova)
    attention = layer.self_attn
    if not mova:
        assert attention.v_proj.out_features == attention.o_proj.in_features
    if variant != "dense":
        assert attention.q_norm.weight.numel() == attention.k_norm.weight.numel() == model.config.hidden_size
    qmodel = K2HorizonQModel.__new__(K2HorizonQModel)
    nn.Module.__init__(qmodel)
    qmodel.__dict__["model"] = model
    modules = dict(layer.named_modules())
    features = {
        name: torch.randn(1, 4, modules[name].in_features)
        for block in K2HorizonQModel.simple_layer_modules(model.config, _quantize_config())
        for name in block
        if isinstance(modules.get(name), nn.Linear)
    }

    nodes = qmodel.awq_get_modules_for_scaling(layer, features, {})
    groups = {id(node["prev_op"]): node["layers"] for node in nodes}
    assert all(attention.o_proj not in layers for layers in groups.values())
    assert id(getattr(attention, "q_norm", None)) not in groups
    assert id(getattr(attention, "k_norm", None)) not in groups
    if mova:
        assert id(layer.input_layernorm) not in groups
    else:
        expected = [attention.q_proj, attention.k_proj, attention.v_proj]
        expected += [attention.gate_proj] if getattr(attention, "gate_proj", None) is not None else []
        assert groups[id(layer.input_layernorm)] == expected
    assert id(layer.post_attention_layernorm) in groups


class _MLPRouter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.top_k = 8
        self.num_experts = 100


class _MoVARouter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts_per_tok = 4
        self.v_experts = torch.nn.ModuleList([torch.nn.Identity() for _ in range(64)])


def test_k2_horizon_routing_override_clamps_each_router_to_its_local_count():
    model = torch.nn.Module()
    model.mlp = _MLPRouter()
    model.self_attn = _MoVARouter()

    assert find_moe_routing_modules(model) == [model.mlp, model.self_attn]
    state = set_moe_topk(model, 100)
    assert model.mlp.top_k == 100
    assert model.self_attn.num_experts_per_tok == 64

    restore_moe_topk(state)
    assert model.mlp.top_k == 8
    assert model.self_attn.num_experts_per_tok == 4


def test_k2_horizon_lifecycle_selects_expert_family_from_subset():
    layer = torch.nn.Module()
    layer.self_attn = _MoVARouter()
    layer.mlp = _MLPRouter()
    hooks = K2HorizonMoELifecycleHooks()

    assert (
        hooks.get_moe_block_for_subset(
            layer,
            K2HorizonQModel,
            current_subset={"self_attn.v_experts.0": object()},
        )
        is layer.self_attn
    )
    assert (
        hooks.get_moe_block_for_subset(
            layer,
            K2HorizonQModel,
            current_subset={"mlp.experts.0.gate_proj": object()},
        )
        is layer.mlp
    )


def test_k2_horizon_lifecycle_replays_mova_inputs_through_each_value_expert():
    class _MoVABlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.v_experts = torch.nn.ModuleList(
                [torch.nn.Linear(4, 3, bias=False), torch.nn.Linear(4, 3, bias=False)]
            )

    class _Looper:
        def __init__(self):
            self.paused = []

        def _set_processor_hooks_paused(self, processor, paused):
            self.paused.append(paused)

    block = _MoVABlock()
    calls = [0, 0]
    handles = []
    for index, expert in enumerate(block.v_experts):
        handles.append(
            expert.register_forward_pre_hook(
                lambda module, args, index=index: calls.__setitem__(
                    index, calls[index] + 1
                )
            )
        )

    hidden_states = torch.randn(2, 3, 4)
    looper = _Looper()
    result = K2HorizonMoELifecycleHooks().forward_to_all_experts(
        moe_block=block,
        hidden_states=hidden_states,
        processor=object(),
        subset={
            "self_attn.v_experts.0": block.v_experts[0],
            "self_attn.v_experts.1": block.v_experts[1],
        },
        ordered_module_names=[
            "self_attn.v_experts.0",
            "self_attn.v_experts.1",
        ],
        original_forward=lambda inputs, **kwargs: inputs + 1,
        model_class=K2HorizonQModel,
        module_looper=looper,
        moe_block_prefix="self_attn",
    )

    for handle in handles:
        handle.remove()
    assert calls == [1, 1]
    assert looper.paused == [True, False]
    torch.testing.assert_close(result, hidden_states + 1)


@pytest.mark.parametrize("model_path", [MOVA_MODEL_PATH, DENSE_MODEL_PATH])
def test_local_k2_horizon_remote_config_matches_registered_definition(
    model_path, monkeypatch, tmp_path
):
    if not model_path.is_dir():
        pytest.skip(f"local K2 fixture is unavailable: {model_path}")

    # The definition-owned K2-Horizon port reads the config; no checkpoint Python runs.
    config = load_model_config(model_path, local_files_only=True)
    assert config.model_type == "k2_horizon"
    assert auto.MODEL_MAP[config.model_type] is K2HorizonQModel
