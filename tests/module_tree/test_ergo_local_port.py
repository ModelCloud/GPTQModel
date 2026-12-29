# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real Ergo decoder ownership: the MoE router is ``mlp.router``, not ``mlp.gate``.

``ErgoMoE`` exposes ``self.router`` (commit b9da88fdf renamed it from
``gate``). The definition tree and the released-checkpoint map must both use
that runtime name; otherwise ``mlp.router.linear`` is an undeclared
checkpoint-owned Linear and a released ``feed_forward.gate_kernel`` is mapped
to a path the runtime shell does not own.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from gptqmodel.models._const import SUPPORTS_MODULE_TYPES
from gptqmodel.models.definitions.ergo import ErgoQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan, split_spec
from gptqmodel.models.ports.ergo import ErgoConfig, ErgoForCausalLM
from gptqmodel.utils.model import get_layers_with_prefixes
from gptqmodel_torch.ergo_checkpoint import ergo_release_weights


QC = SimpleNamespace(dynamic=None, method="gptq")
EXPERT = "{expert_index}"


def _config() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        first_dense_intermediate_size=32,
        shared_intermediate_size=32,
        moe_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
        global_attention_every_n_layers=2,
        mlp_layer_types=["dense", "sparse"],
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
        model = ErgoForCausalLM(config)
    _convert_model_with_defuser(ErgoQModel, model, cleanup_original=False)
    layers, _ = get_layers_with_prefixes(model, ErgoQModel.extract_layers_node())
    assert len(layers) == config.num_hidden_layers
    return config, model, layers


def test_ergo_router_owns_every_checkpoint_leaf():
    config, model, layers = _model_and_layers()
    wrapper = ErgoQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = [entry for block in wrapper.simple_layer_modules(config, QC) for entry in block]

    assert isinstance(plan, ModulePlan)
    assert plan.find("mlp.router.linear") is not None
    assert not plan.find("mlp.router.linear").quantize
    assert plan.find("mlp.router.e_score_correction_bias") is not None
    assert plan.find("mlp.gate.linear") is None
    assert plan.find("mlp.router.linear.undeclared") is None

    for layer in layers:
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


def test_ergo_released_router_keys_map_to_runtime_modules():
    config, model, _ = _model_and_layers()
    runtime_keys = set(model.state_dict())
    router_targets = [
        target
        for target, source, _ in ergo_release_weights(config.mlp_layer_types, native=False)
        if ".router." in target
    ]
    assert router_targets
    for target in router_targets:
        assert target in runtime_keys, target
    assert "model.layers.1.mlp.router.linear.weight" in runtime_keys
    assert "model.layers.1.mlp.router.e_score_correction_bias" in runtime_keys
    assert not any(".mlp.gate.linear." in key for key in runtime_keys)


def test_ergo_released_weights_target_canonical_runtime_modules():
    """Every released spelling resolves onto a live canonical runtime key."""

    from gptqmodel.models.ports.ergo.checkpoint import release_weights

    config = _config()
    with torch.device("meta"):
        runtime_keys = set(ErgoForCausalLM(config).state_dict())
    mapping = {source: runtime for runtime, source, _ in release_weights(config)}
    expected = {
        "tok_embeddings.weight": "model.token_embedding.weight",
        "layers.0.attention.wqkv.weight": "model.layers.0.self_attn.fused_qkv.weight",
        "layers.0.attention.wo.weight": "model.layers.0.self_attn.out.weight",
        "layers.0.post_attention_residual.scale": "model.layers.0.attn_residual_gate.weight",
        "layers.0.feed_forward.up.weight": "model.layers.0.mlp.up.weight",
        "layers.0.feed_forward.down.weight": "model.layers.0.mlp.down.weight",
        "layers.1.feed_forward.gate_kernel": "model.layers.1.mlp.router.linear.weight",
        "layers.1.feed_forward.shared_up_proj": "model.layers.1.mlp.shared_experts.up.weight",
        "layers.1.feed_forward.shared_down_proj": "model.layers.1.mlp.shared_experts.down.weight",
        "layers.1.feed_forward.up_proj": "model.layers.1.mlp.experts.up",
        "layers.1.feed_forward.down_proj": "model.layers.1.mlp.experts.down",
    }
    for released, runtime in expected.items():
        assert mapping[released] == runtime
        assert runtime in runtime_keys, (released, runtime)


def test_ergo_registry_fixture_pins_router_paths():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/registered_module_plans.json").read_text()
    )
    assert fixture["models"]["ergo"] == "ErgoQModel"
    blocks = fixture["cases"]["ErgoQModel/gptq"]["blocks"]
    flattened = [entry for block in blocks for entry in block]
    assert "mlp.router.linear:!" in flattened
    assert "mlp.router.e_score_correction_bias:!" in flattened
    assert not any(entry.startswith("mlp.gate") for entry in flattened)
    assert fixture["cases"]["ErgoQModel/gptq"]["layers"] == ["model.layers"]
