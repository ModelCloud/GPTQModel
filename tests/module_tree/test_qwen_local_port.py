# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-owned original Qwen shapes and actual module-plan consumers."""

import json
from types import SimpleNamespace

import pytest
import torch
from test_qwen_local_port import ASSETS, FIXTURES, tiny_model

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.qwen import QwenQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.qwen.configuration_qwen import QWenConfig
from gptqmodel.models.ports.qwen.modeling_qwen import QWenLMHeadModel
from gptqmodel_torch.attention_keys import canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key
from tests.port_assets import read_port_json


EXPECTED_PLAN = {
    "layers": ["transformer.h"],
    "blocks": [["input_layernorm:!"], ["self_attn.fused_qkv"], ["self_attn.out"],
               ["post_attention_layernorm:!"], ["mlp.gate", "mlp.up"], ["mlp.down"]],
}


def expected_shapes(c):
    h, mid = c.hidden_size, c.intermediate_size // 2
    shapes = {
        "transformer.token_embedding.weight": (c.vocab_size, h),
        "transformer.final_layernorm.weight": (h,),
        "lm_head.weight": (c.vocab_size, h),
    }
    block = {
        "input_layernorm.weight": (h,),
        "self_attn.fused_qkv.weight": (3 * h, h),
        "self_attn.fused_qkv.bias": (3 * h,),
        "self_attn.out.weight": (h, h),
        "post_attention_layernorm.weight": (h,),
        "mlp.gate.weight": (mid, h),
        "mlp.up.weight": (mid, h),
        "mlp.down.weight": (h, mid),
    }
    if not c.no_bias:
        block.update({"self_attn.out.bias": (h,), "mlp.gate.bias": (mid,), "mlp.up.bias": (mid,), "mlp.down.bias": (h,)})
    for idx in range(c.num_hidden_layers):
        shapes.update({f"transformer.h.{idx}.{key}": value for key, value in block.items()})
    return shapes


def canonical_released_name(name):
    return canonicalize_checkpoint_leaf(canonicalize_attention_key(canonicalize_container_key(name)))


@pytest.mark.parametrize("release", ["Qwen-1_8B", "Qwen-7B", "Qwen-14B", "Qwen-72B", "Qwen-7B-Chat"])
def test_released_indices_headers_exact_live_meta_owners(release):
    released = json.loads((FIXTURES / "released_metadata.json").read_text())[release]["config.json"]
    headers = read_port_json(ASSETS / "fixtures/checkpoint_headers.json")[release]
    c = QWenConfig.from_dict(released)
    with torch.device("meta"):
        model = QWenLMHeadModel(c)
    state = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    canonical_headers = {QwenQModel.checkpoint_key_for_load(key): value for key, value in headers.items()}
    canonical_headers = {canonical_released_name(key): value for key, value in canonical_headers.items()}
    assert set(state) == set(canonical_headers)
    assert state == expected_shapes(c) == {key: tuple(value["shape"]) for key, value in canonical_headers.items()}
    assert all(p.device.type == "meta" for p in model.parameters())
    del model


@pytest.mark.parametrize("no_bias", [False, True])
@pytest.mark.parametrize("rotary_pct", [0.5, 1.0])
@pytest.mark.parametrize("heads", [1, 2, 4])
def test_every_cpu_checkpoint_weight_resolves_through_live_plan(no_bias, rotary_pct, heads):
    model = tiny_model(no_bias=no_bias, rotary_pct=rotary_pct, num_attention_heads=heads, kv_channels=32 // heads)
    _convert_model_with_defuser(QwenQModel, model, cleanup_original=False)
    assert {k: tuple(v.shape) for k, v in model.state_dict().items()} == expected_shapes(model.config)
    for method in ["gptq", "awq"]:
        tree = QwenQModel._resolve_effective_module_tree(model, SimpleNamespace(method=method))
        assert QwenQModel.build_layer_modules(tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]
        plan = ModulePlan.from_tree(tree)
        for block in model.transformer.h:
            targets = set()
            for key in block.state_dict():
                owner = key.rsplit(".", 1)[0]
                spec = plan.find(owner)
                assert spec is not None, key
                assert spec.quantize == (owner not in {"input_layernorm", "post_attention_layernorm"})
                if spec.quantize:
                    targets.add(owner)
                else:
                    assert "!" in spec.flags
            assert targets == {"self_attn.fused_qkv", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
        assert "nosrc" in plan.find("mlp.up").flags
        for name in ["self_attn.fused_qkv.extra", "other.self_attn.fused_qkv", "self_attn.fused_qkv_suffix"]:
            assert plan.find(name) is None
    assert MODEL_MAP["qwen"] is QwenQModel and QwenQModel.fusable is None
    assert QwenQModel.extract_layers_node() == EXPECTED_PLAN["layers"]


@pytest.mark.parametrize("kwargs", [{}, {"no_bias": True}, {"use_logn_attn": True, "use_dynamic_ntk": True}])
def test_awq_folds_are_neutral_and_cover_norms_and_linear_mlp_branch(kwargs):
    from awq_neutrality import assert_awq_folds_neutral

    model = tiny_model(**kwargs)
    ids = torch.randint(2, 60, (1, 8))

    def forward():
        return model(input_ids=ids).logits

    for layer in model.transformer.h:
        checked = assert_awq_folds_neutral(QwenQModel, model, layer, forward)
        # Fused Q|K|V never folds into out; up sits behind SiLU, so the
        # linear gate branch is the only producer folded into the MLP down.
        assert [(source, targets) for source, targets, _consumers in checked] == [
            ("input_layernorm", ["self_attn.fused_qkv"]),
            ("post_attention_layernorm", ["mlp.gate", "mlp.up"]),
            ("mlp.gate", ["mlp.down"]),
        ]


def test_awq_definition_declares_all_five_targets():
    model = tiny_model()
    wrapper = QwenQModel.__new__(QwenQModel)
    torch.nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    assert [
        name for group in wrapper.simple_layer_modules(model.config, SimpleNamespace(method="awq")) for name in group
    ] == ["self_attn.fused_qkv", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"]
