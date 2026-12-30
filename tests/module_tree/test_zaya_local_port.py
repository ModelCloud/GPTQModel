# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real Zaya decoder ownership: the MoE router is ``mlp.router``, not ``mlp.gate``.

``ZayaSparseMoE`` exposes ``self.router`` (commit b9da88fdf renamed it from
``gate``). The definition tree previously still declared ``mlp.gate.*``, so the
router's ``down`` / ``router_mlp`` Linears were checkpoint-owned but undeclared
and untagged.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models._const import SUPPORTS_MODULE_TYPES
from gptqmodel.models.definitions.zaya import ZayaQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan, split_spec
from gptqmodel.models.ports.zaya import ZayaConfig, ZayaForCausalLM
from gptqmodel.utils.model import get_layers_with_prefixes


QC = SimpleNamespace(dynamic=None, method="gptq")
EXPERT = "{expert_index}"
ROUTER_LEAVES = (
    "mlp.router.down",
    "mlp.router.router_mlp.norm",
    "mlp.router.router_mlp.fc1",
    "mlp.router.router_mlp.fc2",
    "mlp.router.router_mlp.out_proj",
)


def _config() -> ZayaConfig:
    return ZayaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_experts=4,
        router_hidden_size=8,
        layer_types=["hybrid", "hybrid"],
    )


def _entry_matches(entry: str, owner: str) -> bool:
    path, _ = split_spec(entry)
    if EXPERT in path:
        prefix, _, suffix = path.partition(EXPERT)
        return owner.startswith(prefix) and owner.endswith(suffix) and owner[len(prefix):-len(suffix)].isdigit()
    return path == owner


def _model_and_layers():
    config = _config()
    with torch.device("meta"):
        model = ZayaForCausalLM(config)
    _convert_model_with_defuser(ZayaQModel, model, cleanup_original=False)
    layers, _ = get_layers_with_prefixes(model, ZayaQModel.extract_layers_node())
    assert len(layers) == config.num_hidden_layers
    return config, model, layers


def test_zaya_router_owns_every_checkpoint_leaf():
    config, model, layers = _model_and_layers()
    wrapper = ZayaQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = [entry for block in wrapper.simple_layer_modules(config, QC) for entry in block]

    assert isinstance(plan, ModulePlan)
    for path in ROUTER_LEAVES:
        spec = plan.find(path)
        assert spec is not None, path
        assert not spec.quantize, path
        assert "!" in spec.flags, (path, spec.flags)
    assert plan.find("mlp.gate.down") is None
    assert plan.find("mlp.router.down.undeclared") is None

    for layer in layers:
        assert layer.mlp.router is not None
        for key in layer.state_dict():
            if "." not in key:
                continue
            owner = key.rsplit(".", 1)[0]
            try:
                module = layer.get_submodule(owner)
            except AttributeError:
                continue
            if not isinstance(module, tuple(SUPPORTS_MODULE_TYPES)):
                continue
            spec = plan.find(owner)
            assert spec is not None, f"unowned checkpoint tensor: {key}"
            if spec.quantize:
                assert any(_entry_matches(entry, owner) for entry in declared), (owner, declared)
            else:
                assert "!" in spec.flags or "?" in spec.flags, (owner, spec.flags)


def test_zaya_router_state_dict_uses_canonical_names():
    _, model, layers = _model_and_layers()
    keys = set(layers[0].state_dict())
    assert "mlp.router.down.weight" in keys
    assert "mlp.router.down.bias" in keys
    assert "mlp.router.router_mlp.fc1.weight" in keys
    assert "mlp.router.router_mlp.fc2.weight" in keys
    assert "mlp.router.router_mlp.out_proj.weight" in keys
    assert not any(key.startswith("mlp.gate.") for key in keys)


def test_zaya_registry_fixture_pins_router_paths():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/registered_module_plans.json").read_text()
    )
    assert fixture["models"]["zaya"] == "ZayaQModel"
    blocks = fixture["cases"]["ZayaQModel/gptq"]["blocks"]
    flattened = [entry for block in blocks for entry in block]
    assert "mlp.router:!" in flattened
    assert any(entry.startswith("mlp.router.router_") for entry in flattened)
    assert not any(entry.startswith("mlp.gate") for entry in flattened)
    assert fixture["cases"]["ZayaQModel/gptq"]["layers"] == ["model.layers"]


def test_zaya_router_initializes_skip_expert_bias_to_minus_one():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {
        "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "intermediate_size": 32, "moe_intermediate_size": 16, "num_experts": 4,
        "num_experts_per_tok": 1, "router_hidden_size": 8, "cca_time0": 3, "cca_time1": 2,
        "layer_types": ["hybrid_sliding", "hybrid"], "sliding_window": 4, "attention_bias": True,
        "lm_head_bias": True, "max_position_embeddings": 64, "eos_token_id": 2,
    }
    reference = oracle.ZayaForCausalLM(oracle.ZayaConfig(**settings)).eval()
    native = ZayaForCausalLM(ZayaConfig(**settings)).eval()
    expected = torch.tensor([0.0, 0.0, 0.0, 0.0, -1.0])
    for index in range(2):
        torch.testing.assert_close(native.model.layers[index].mlp.router.balancing_biases, expected)
        torch.testing.assert_close(reference.model.layers[index].mlp.gate.balancing_biases, expected)
