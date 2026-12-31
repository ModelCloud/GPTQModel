# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact native EXAONE decoder ownership, aliases and post-norm-safe AWQ scale search."""

import json
from pathlib import Path
from types import SimpleNamespace

import pcre
import pytest


pytest.importorskip("torchvision")
import torch
from awq_neutrality import _wrapper, assert_awq_folds_neutral

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.loop_processor import CalibrationConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import get_layers_with_prefixes
from gptqmodel_torch.attention_keys import canonicalize_attn_key
from gptqmodel_torch.checkpoint_keys import (
    canonicalize_checkpoint_leaf,
    canonicalize_container_key,
    canonicalize_moe_router,
)
from tests.test_exaone4_local_port import tiny_model


LINEARS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
           "mlp.gate", "mlp.up", "mlp.down"}
NORMS = {"self_attn.q_norm", "self_attn.k_norm", "post_attn_layernorm", "post_feedforward_layernorm"}
CHECKPOINTS = json.loads((Path(__file__).resolve().parents[1] / "fixtures/ports/exaone4/checkpoint_contract.json").read_text())["models"]


def _canonicalize_live_key(key, live):
    """Canonicalize a released key, renaming the attention container only where live owns it."""
    key = canonicalize_container_key(key, exists=live)
    key = canonicalize_attn_key(key)
    key = canonicalize_moe_router(key)
    return canonicalize_checkpoint_leaf(key)


@pytest.mark.parametrize(
    "model_type,device,kv_heads", [("exaone4", "meta", 2), ("exaone4_5_text", "cpu", 4), ("exaone4_5", "meta", 4)]
)
def test_exact_native_state_dict_plan_ownership_and_roles(model_type, device, kv_heads):
    definition = MODEL_MAP[model_type]
    with torch.device(device):
        model = tiny_model(model_type, num_key_value_heads=kv_heads)
    _convert_model_with_defuser(definition, model, cleanup_original=False)
    layers, names = get_layers_with_prefixes(model, definition.extract_layers_node())
    assert len(layers) == 2
    prefix = "model.language_model" if model_type == "exaone4_5" else "model"
    assert names == [f"{prefix}.layers.{index}" for index in range(2)]
    blocks = definition.simple_layer_modules(model_config=model.config, quantize_config=SimpleNamespace(dynamic=None))
    assert {name for block in blocks for name in block} == LINEARS
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in layers:
        assert set(layer.state_dict()) == {f"{owner}.weight" for owner in LINEARS | NORMS}
        for owner in LINEARS | NORMS:
            spec = plan.find(owner)
            assert spec is not None
            assert spec.quantize == (owner in LINEARS)
            if owner in NORMS:
                assert "!" in spec.flags
            assert plan.find(owner + ".undeclared") is None
            assert plan.find("other." + owner) is None
        for role, leaf in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "out")):
            assert plan.role_paths_in_parent("self_attn", role) == (f"self_attn.{leaf}",)
    # Every language weight, including the head and embedding, has the native checkpoint name.
    language_keys = {f"{prefix}.layers.{index}.{owner}.weight" for index in range(2) for owner in LINEARS | NORMS}
    language_keys |= {f"{prefix}.token_embedding.weight", f"{prefix}.norm.weight", "lm_head.weight"}
    if model_type == "exaone4_5":
        assert {key for key in model.state_dict() if not key.startswith("model.visual.")} == language_keys
        assert all(not key.startswith("model.visual") for key in names)
    else:
        assert set(model.state_dict()) == language_keys

    # This oracle was reduced from the published checkpoint header, not from the model or tree.
    observed_keys = {pcre.sub(r"(?<=\.)\d+(?=\.)", "#", key) for key in model.state_dict()}
    checkpoint = CHECKPOINTS["exaone4_5" if model_type == "exaone4_5" else "exaone4"]

    def owns(candidate):
        candidate = pcre.sub(r"(?<=\.)\d+(?=\.)", "#", candidate)
        prefix = candidate + "."
        return any(key.startswith(prefix) for key in observed_keys)

    checkpoint_keys = {
        _canonicalize_live_key(key, owns)
        for key in checkpoint["normalized_weight_keys"]
    }
    omitted = checkpoint_keys - observed_keys
    if model_type == "exaone4_5":
        assert omitted and all(key.startswith("mtp.") for key in omitted)
        assert definition.out_of_model_tensors == {"prefixes": ["mtp"]}
    else:
        assert not omitted
    assert not observed_keys - checkpoint_keys


def _language(model, model_type):
    return model.model.language_model if model_type == "exaone4_5" else model.model


@pytest.mark.parametrize("model_type,kv_heads", [("exaone4", 2), ("exaone4", 4), ("exaone4_5", 4)])
def test_awq_folds_only_into_linear_producers_and_preserve_layer_output(model_type, kv_heads):
    # EXAONE 4 is post-norm: q/k/v and gate/up read the raw residual stream, and
    # post_attention/post_feedforward norms rescale block outputs. No norm may
    # absorb a scale; only v_proj -> o_proj (MHA) and up_proj -> down_proj are valid.
    torch.manual_seed(11)
    model = tiny_model(model_type, num_key_value_heads=kv_heads)
    definition = MODEL_MAP[model_type]
    language = _language(model, model_type)
    ids = torch.randint(3, 60, (1, 8))

    def forward():
        return language(input_ids=ids).last_hidden_state

    for layer in language.layers:
        checked = assert_awq_folds_neutral(definition, model, layer, forward)
        pairs = {(source, tuple(targets)) for source, targets, _ in checked}
        assert ("mlp.up", ("mlp.down",)) in pairs
        if model_type == "exaone4" and kv_heads == 4:
            assert ("self_attn.v", ("self_attn.out",)) in pairs
        assert {source for source, _ in pairs} <= {"self_attn.v", "mlp.up"}


@pytest.mark.parametrize("model_type,fallback", [("exaone4", None), ("exaone4_5", {})])
def test_awq_scales_and_quantizes_every_native_linear_without_norm_folds(tmp_path, monkeypatch, model_type, fallback):
    model = tiny_model(model_type)
    definition = MODEL_MAP[model_type]
    layer = model.get_submodule("model.language_model.layers.0" if model_type == "exaone4_5" else "model.layers.0")
    planner = _wrapper(definition, model, definition.module_tree)
    wrapper = SimpleNamespace(
        model=model, qlinear_kernel=None, rotary_embedding=None, lm_head="lm_head",
        awq_get_modules_for_scaling=planner.awq_get_modules_for_scaling,
    )
    qcfg = AWQConfig(placement=PlacementConfig(device="cpu"), group_size=16, fallback=fallback)
    processor = AWQProcessor(tokenizer=None, qcfg=qcfg, calibration=CalibrationConfig(), gptq_model=wrapper,
                             model=model, calculate_w_wq_diff=False)
    processor.draw_progress = lambda *args, **kwargs: None
    processor.log_new_row = lambda *args, **kwargs: None
    processor.apply_clip = False
    processor._feature_task_names = set()
    processor._awq_feature_kwargs = {}
    state = processor._get_layer_state(0)
    state.layer_module = layer
    state.modules = {name: NamedModule(layer.get_submodule(name), name, f"model.layers.0.{name}", 0)
                     for name in sorted(LINEARS)}
    features = {name: torch.randn(5, item.module.in_features) for name, item in state.modules.items()}
    monkeypatch.setattr(processor, "_layer_input_features", lambda state: features)
    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})
    sources = {next(name for name, module in layer.named_modules() if module is node["prev_op"]) for node in nodes}
    assert "mlp.up" in sources
    assert not sources & NORMS
    before = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
    processor._quantize_layer(0, state)
    assert state.quantized
    for name, item in state.modules.items():
        assert {"q_scales", "q_zeros", "wq"} <= item.state.keys()
        assert torch.isfinite(item.state["wq"]).all()
        assert not torch.equal(before[name + ".weight"], item.module.weight)
    for name in NORMS:
        torch.testing.assert_close(layer.get_submodule(name).weight, before[name + ".weight"], atol=0, rtol=0)
