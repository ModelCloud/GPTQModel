# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real Clover MoE ownership, canonical aliases, and plain AWQ policy."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.clover_moe import CloverMoeQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.clover_moe.modeling_clover_moe import CloverMoeModelLM
from tests.test_clover_moe_local_port import _config


def test_exact_plan_and_no_fusion_admission():
    from gptqmodel.models.fusable import require_fusable_config

    assert MODEL_MAP["clover_moe"] is CloverMoeQModel
    assert CloverMoeQModel.extract_layers_node() == ["model.layers"]
    assert CloverMoeQModel.build_layer_modules(
        CloverMoeQModel.module_tree, include_capture_only=True
    ) == [
        ["input_layernorm:!"],
        [
            "self_attn.q_norm:!",
            "self_attn.q",
            "self_attn.k_norm:!",
            "self_attn.k",
            "self_attn.v",
        ],
        ["self_attn.out"],
        ["linear_attn:!"],
        [
            "linear_attn.A_log:!",
            "linear_attn.dt_bias:!",
            "linear_attn.conv_right_weight:!",
            "linear_attn.bd_softmax_logit_scale:!",
            "linear_attn.bd_softmax_history_bias:!",
            "linear_attn.bd_softmax_history_c:!",
            "linear_attn.norm:!",
            "linear_attn.conv1d:!",
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.in_proj_a:!",
            "linear_attn.in_proj_b:!",
        ],
        ["linear_attn.out_proj"],
        ["post_attention_layernorm:!"],
        ["mlp:?"],
        ["mlp.router:!"],
        ["mlp.shared_expert_gate:!"],
        [
            "mlp.shared_expert.gate",
            "mlp.shared_expert.up",
            "mlp.experts.{expert_index}.gate",
            "mlp.experts.{expert_index}.up",
        ],
        [
            "mlp.shared_expert.down",
            "mlp.experts.{expert_index}.down",
        ],
    ]
    with pytest.raises(ValueError):
        require_fusable_config(CloverMoeQModel, "clover_moe")
    assert CloverMoeQModel.fusable is None


@pytest.mark.parametrize("mode", ["eager", "sdpa"])
def test_real_checkpoint_owners_and_moe_consumers(mode):
    config = _config(mode)
    with torch.device("meta"):
        model = CloverMoeModelLM(config)
    assert _convert_model_with_defuser(
        CloverMoeQModel, model, cleanup_original=False
    )
    wrapper = CloverMoeQModel(
        model=model, quantized=False, quantize_config=None
    )
    plan = wrapper.module_plan()
    declared = {
        name
        for block in CloverMoeQModel.simple_layer_modules(
            config, SimpleNamespace(dynamic=None)
        )
        for name in block
    }
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert spec.quantize == (owner in declared), owner
            if not spec.quantize:
                assert "!" in spec.flags or spec.capture_only
            if spec.quantize:
                assert isinstance(layer.get_submodule(owner), nn.Linear)
            assert layer.state_dict()[key].is_meta
    assert plan.roles("mlp.experts.0.gate") == ("gate",)
    assert plan.roles("mlp.experts.0.up") == ("up",)
    assert plan.roles("mlp.experts.0.down") == ("down",)
    assert plan.same_moe_family("mlp.experts.0.up", "mlp.experts.0.down")
    assert not plan.same_moe_family("mlp.experts.0.up", "mlp.experts.1.down")
    hooks = copy.copy(CloverMoeQModel.moe_lifecycle_hooks)
    hooks.module_plan = plan
    for layer in model.model.layers:
        block = hooks.get_moe_block(layer, wrapper)
        assert block is layer.mlp
        assert hooks.get_experts_module(block, wrapper) is layer.mlp.experts
        if config.num_shared_experts:
            assert (
                hooks.get_shared_experts_module(block, wrapper)
                is layer.mlp.shared_expert
            )
    assert plan.find("self_attn.q_proj") is None
    assert plan.find("mlp.experts.0.gate.undeclared") is None


@pytest.mark.parametrize("mode", ["eager", "sdpa"])
def test_plain_awq_policy_quantizes_and_packs_every_supported_linear(
    mode, monkeypatch
):
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization import AWQConfig
    from tests.test_awq_empty_groups import _processor

    torch.manual_seed(23)
    config = _config(mode)
    config.moe_intermediate_size = 16
    model = CloverMoeModelLM(config).to(torch.bfloat16).eval()
    assert _convert_model_with_defuser(
        CloverMoeQModel, model, cleanup_original=False
    )
    definition = CloverMoeQModel(
        model=model, quantized=False, quantize_config=None
    )
    assert not definition.awq_groups_from_tree_order
    processor = _processor(model)
    processor.gptq_model = definition
    processor.qcfg = AWQConfig(group_size=-1, device="cpu")
    processor.apply_clip = False
    processor._feature_task_names = set()
    processor._awq_feature_kwargs = {}
    monkeypatch.setattr(processor, "_layer_input_features", lambda state: {})
    plan = ModulePlan.from_tree(CloverMoeQModel.module_tree)
    protected = {
        key: value.clone()
        for key, value in model.state_dict().items()
        if "norm" in key
        or ".router." in key
        or any(
            part in key
            for part in (
                ".A_log",
                ".dt_bias",
                ".conv_right_weight",
                ".bd_softmax",
                ".conv1d",
                "shared_expert_gate",
            )
        )
    }
    for index, layer in enumerate(model.model.layers):
        assert definition.awq_fold_declarations(layer) == []
        assert definition.awq_get_modules_for_scaling(layer, {}, {}) == []
        state = processor._get_layer_state(index)
        state.layer_module = layer
        linears = {
            name: module
            for name, module in layer.named_modules()
            if isinstance(module, nn.Linear)
            and plan.find(name) is not None
            and plan.find(name).quantize
        }
        assert linears
        state.modules = {
            name: NamedModule(
                module, name, f"model.layers.{index}.{name}", index
            )
            for name, module in linears.items()
        }
        named = dict(state.modules)
        processor._quantize_layer(index, state)
        assert state.quantized
        assert named
        assert all(
            "q_scales" in entry.state and "q_zeros" in entry.state
            for entry in named.values()
        )
        for name, entry in named.items():
            linear = linears[name]
            packed = AwqTorchLinear(
                4,
                -1,
                False,
                False,
                linear.in_features,
                linear.out_features,
                bias=linear.bias is not None,
                dtype=torch.bfloat16,
            )
            packed.pack(
                linear, entry.state["q_scales"], entry.state["q_zeros"]
            )
            assert packed.qweight.dtype == torch.int32
            assert "weight" not in dict(packed.named_parameters())
            layer.set_submodule(name, packed)
    for key, original in protected.items():
        torch.testing.assert_close(
            model.state_dict()[key], original, rtol=0, atol=0
        )
    with torch.no_grad():
        output = model(
            torch.tensor([[1, 3, 4]]),
            attention_mask=torch.ones(1, 3, dtype=torch.bool),
            use_cache=False,
        ).logits
    assert torch.isfinite(output).all()
