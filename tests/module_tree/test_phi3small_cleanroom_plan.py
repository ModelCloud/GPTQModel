# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module-plan, fusion admission and AWQ policy checks for Phi-3-small."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.phi3small import Phi3SmallQModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.phi3small import (
    Phi3SmallConfig,
    Phi3SmallForCausalLM,
    phi3small_key_for_load,
)
from gptqmodel.models.ports.phi3small.modeling_phi3small import (
    Phi3SmallAttention,
    Phi3SmallMLP,
)


FIXTURES = Path(__file__).parent / "fixtures"


def _tiny_config(overrides=None):
    config = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32,
        "ff_intermediate_size": 12,
        "gegelu_pad_to_256": False,
        "blocksparse_block_size": 4,
        "blocksparse_num_local_blocks": 2,
        "blocksparse_vert_stride": 3,
        "embedding_dropout_prob": 0.0,
        "attention_dropout_prob": 0.0,
        "ffn_dropout_prob": 0.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    if overrides:
        config.update(overrides)
    return Phi3SmallConfig(**config)


def test_registered_definition_and_module_plan():
    definition = MODEL_MAP["phi3small"]
    assert definition is Phi3SmallQModel
    assert definition.require_trust_remote_code is False
    assert definition.pre_lm_head_norm_module == "model.final_layernorm"
    assert definition.rotary_embedding == "model.rotary_embeddings"
    assert definition.checkpoint_key_for_load("model.embed_tokens.weight") == (
        "model.token_embedding.weight"
    )
    assert definition.checkpoint_key_for_load("unknown.key") == "unknown.key"
    assert definition.awq_replay_accepts_attention_grid is True
    assert phi3small_key_for_load("model.layers.0.self_attn.dense.weight") == (
        "model.layers.0.self_attn.out.weight"
    )

    registry = json.loads((FIXTURES / "registered_module_plans.json").read_text())
    assert registry["models"]["phi3small"] == "Phi3SmallQModel"
    expected = registry["cases"]["Phi3SmallQModel/gptq"]
    tree = definition._resolve_effective_module_tree(
        SimpleNamespace(), SimpleNamespace(method="gptq")
    )
    with definition._module_tree_context(tree):
        assert definition.extract_layers_node() == expected["layers"]
    assert definition.build_layer_modules(tree, include_capture_only=True) == expected[
        "blocks"
    ]
    assert expected["blocks"] == [
        ["input_layernorm:!"],
        ["self_attn.fused_qkv"],
        ["self_attn.out"],
        ["post_attention_layernorm:!"],
        ["mlp.fused_gate_up"],
        ["mlp.down"],
    ]
    plan = ModulePlan.from_tree(tree)
    for block in expected["blocks"]:
        for entry in block:
            path = entry.replace(":!", "")
            spec = plan.find(path)
            assert spec is not None
            assert spec.quantize is (":!" not in entry)


def test_fusion_inventory_marks_phi3small_unqualified():
    definition = MODEL_MAP["phi3small"]
    inventory = json.loads((FIXTURES / "fusable_models.json").read_text())["models"]
    row = inventory["phi3small"]
    assert row["definition"] == definition.__name__ == "Phi3SmallQModel"
    assert row["reason"]
    assert definition.fusable is None
    with pytest.raises(ValueError):
        require_fusable_config(definition, "phi3small")


def test_canonical_module_tree_and_bias_contract():
    config = _tiny_config()
    with torch.device("meta"):
        model = Phi3SmallForCausalLM(config)
    modules = dict(model.named_modules())
    for path in (
        "model.token_embedding",
        "model.layers",
        "model.final_layernorm",
        "model.rotary_embeddings",
    ):
        assert path in modules, path
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        for suffix in (
            "input_layernorm",
            "self_attn",
            "self_attn.fused_qkv",
            "self_attn.out",
            "post_attention_layernorm",
            "mlp",
            "mlp.fused_gate_up",
            "mlp.down",
        ):
            assert f"{prefix}.{suffix}" in modules, f"{prefix}.{suffix}"
        for forbidden in (
            "query_key_value",
            "dense",
            "up_proj",
            "down_proj",
            "self_attention",
            "attention",
            "attn",
        ):
            assert all(
                forbidden not in name.split(".") for name in modules
            ), forbidden
        layer_module = model.model.layers[layer]
        assert isinstance(layer_module.self_attn, Phi3SmallAttention)
        assert isinstance(layer_module.mlp, Phi3SmallMLP)
        assert layer_module.is_sparse is (layer == 0)
        assert layer_module.self_attn.is_sparse is (layer == 0)
        assert layer_module.self_attn.fused_qkv.bias is not None
        assert layer_module.self_attn.out.bias is not None
        assert layer_module.mlp.fused_gate_up.bias is not None
        assert layer_module.mlp.down.bias is not None
    assert model.model.layers[0].self_attn.fused_qkv.out_features == 32
    assert model.model.layers[0].self_attn.fused_qkv.in_features == 16
    assert model.model.layers[0].self_attn.out.out_features == 16
    assert model.model.layers[0].mlp.fused_gate_up.out_features == 24
    assert model.model.layers[0].mlp.down.in_features == 12
    assert model.model.layers[0].mlp.down.out_features == 16
    assert "model.embed_tokens.weight" not in model.state_dict()


def test_awq_fold_declarations_match_inventory():
    definition = MODEL_MAP["phi3small"]
    policy = object.__new__(definition)
    inventory = json.loads((FIXTURES / "awq_fold_plans.json").read_text())
    spec = inventory["phi3small"]["default"]
    config = _tiny_config(spec["spec"]["overrides"])
    with torch.device("meta"):
        model = Phi3SmallForCausalLM(config)
    expected_layers = spec["layers"]["model.layers"]
    assert [row["layers"] for row in expected_layers] == ["0", "1"]
    for expected in expected_layers:
        layer_index = int(expected["layers"])
        layer = model.model.layers[layer_index]
        declarations = policy.awq_fold_declarations(layer)
        assert len(declarations) == len(expected["groups"]) == 2
        for declaration, group in zip(declarations, expected["groups"]):
            assert group["status"] == "ok"
            assert declaration.source == group["source"]
            assert list(declaration.targets) == group["targets"]
            assert declaration.boundary == group["boundary"]
            assert declaration.consumers == ()
            assert declaration.targets[0] == group["feature"]
            assert layer.get_submodule(declaration.source) is not None
            assert all(
                layer.get_submodule(target) is not None
                for target in declaration.targets
            )
            if declaration.boundary is not None:
                assert layer.get_submodule(declaration.boundary) is not None

    sparse = model.model.layers[0]
    dense = model.model.layers[1]
    assert sparse.is_sparse and not dense.is_sparse
    assert policy.awq_fold_declarations(sparse)[0].boundary == "self_attn.fused_qkv"
    assert policy.awq_fold_declarations(dense)[0].boundary == "self_attn"
    assert policy.awq_fold_declarations(sparse)[1].boundary == "mlp"
    assert definition.awq_hand_declared_folds is True
    assert [
        (fold.source, fold.targets) for fold in definition.awq_folds
    ] == [
        ("input_layernorm", ("self_attn.fused_qkv",)),
        ("post_attention_layernorm", ("mlp.fused_gate_up",)),
    ]


def test_awq_folds_are_neutral_for_packed_rows_and_document_boundaries():
    definition = MODEL_MAP["phi3small"]
    torch.manual_seed(19)
    model = Phi3SmallForCausalLM(_tiny_config()).eval()
    hidden = torch.randn(1, 6, 16)
    allowed = torch.zeros((6, 6), dtype=torch.bool)
    allowed[:3, :3] = torch.tril(torch.ones((3, 3), dtype=torch.bool))
    allowed[3:, 3:] = torch.tril(torch.ones((3, 3), dtype=torch.bool))
    bool_grid = allowed[None, None]
    additive_grid = torch.zeros((1, 1, 6, 6), dtype=hidden.dtype)
    additive_grid.masked_fill_(~allowed[None, None], torch.finfo(hidden.dtype).min)
    positions = torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long)
    separate_positions = torch.tensor([[0, 1, 2]], dtype=torch.long)
    embeddings = model.model.rotary_embeddings(hidden, positions)
    first_embeddings = model.model.rotary_embeddings(hidden[:, :3], separate_positions)
    second_embeddings = model.model.rotary_embeddings(hidden[:, 3:], separate_positions)
    separate_mask = torch.ones((1, 3), dtype=torch.bool)
    expected = [
        ("input_layernorm", ["self_attn.fused_qkv"]),
        ("post_attention_layernorm", ["mlp.fused_gate_up"]),
    ]
    cases = (
        (0, bool_grid),
        (1, additive_grid),
        (1, bool_grid),
    )
    for layer_index, grid in cases:
        layer = model.model.layers[layer_index]
        with torch.inference_mode():
            packed = layer(
                hidden,
                attention_mask=grid,
                position_embeddings=embeddings,
                position_ids=positions,
            )
            first = layer(
                hidden[:, :3],
                attention_mask=separate_mask,
                position_embeddings=first_embeddings,
                position_ids=separate_positions,
            )
            second = layer(
                hidden[:, 3:],
                attention_mask=separate_mask,
                position_embeddings=second_embeddings,
                position_ids=separate_positions,
            )
        torch.testing.assert_close(packed[:, :3], first, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(packed[:, 3:], second, atol=1e-6, rtol=1e-6)

        def forward(layer=layer, grid=grid):
            return layer(
                hidden,
                attention_mask=grid,
                position_embeddings=embeddings,
                position_ids=positions,
            )

        checked = assert_awq_folds_neutral(definition, model, layer, forward)
        assert [(source, targets) for source, targets, _ in checked] == expected


def test_awq_folds_are_neutral_for_sparse_and_dense_layouts():
    definition = MODEL_MAP["phi3small"]
    torch.manual_seed(17)
    model = Phi3SmallForCausalLM(_tiny_config()).eval()
    hidden = torch.randn(2, 4, 16)
    attention_mask = torch.ones(2, 4, dtype=torch.long)
    positions = torch.arange(4, dtype=torch.long).unsqueeze(0).expand(2, -1)
    embeddings = model.model.rotary_embeddings(hidden, positions)
    expected = [
        ("input_layernorm", ["self_attn.fused_qkv"]),
        ("post_attention_layernorm", ["mlp.fused_gate_up"]),
    ]
    for layer_index in (0, 1):
        layer = model.model.layers[layer_index]

        def forward(layer=layer):
            return layer(
                hidden,
                attention_mask=attention_mask,
                position_embeddings=embeddings,
            )

        checked = assert_awq_folds_neutral(definition, model, layer, forward)
        assert [(source, targets) for source, targets, _ in checked] == expected
