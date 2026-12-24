# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real Phi-3-small decoder ownership, module-plan, and AWQ policy checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models._const import SUPPORTS_MODULE_TYPES
from gptqmodel.models.definitions.phi3small import Phi3SmallQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.phi3small import Phi3SmallConfig, Phi3SmallForCausalLM
from gptqmodel.quantization.awq.quantize.scale import apply_scale, is_foldable_source
from gptqmodel.quantization.awq.utils.module import get_op_name
from gptqmodel.utils.model import get_layers_with_prefixes


QC = SimpleNamespace(dynamic=None, method="gptq")


def _config() -> Phi3SmallConfig:
    return Phi3SmallConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        ff_intermediate_size=12,
        gegelu_pad_to_256=False,
        max_position_embeddings=32,
        blocksparse_block_size=4,
        blocksparse_num_local_blocks=2,
        blocksparse_vert_stride=3,
        embedding_dropout_prob=0.0,
        attention_dropout_prob=0.0,
        ffn_dropout_prob=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


def _model_and_layers():
    config = _config()
    with torch.device("meta"):
        model = Phi3SmallForCausalLM(config)
    _convert_model_with_defuser(Phi3SmallQModel, model, cleanup_original=False)
    layers, _ = get_layers_with_prefixes(model, Phi3SmallQModel.extract_layers_node())
    assert len(layers) == config.num_hidden_layers
    return config, model, layers


def test_phi3small_plan_owns_every_decoder_weight():
    config, model, layers = _model_and_layers()
    wrapper = Phi3SmallQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = [entry for block in wrapper.simple_layer_modules(config, QC) for entry in block]

    assert isinstance(plan, ModulePlan)
    for layer in layers:
        for key in layer.state_dict():
            if "." not in key:
                continue
            owner = key.rsplit(".", 1)[0]
            module = layer.get_submodule(owner)
            if not isinstance(module, tuple(SUPPORTS_MODULE_TYPES)):
                continue
            spec = plan.find(owner)
            assert spec is not None, f"unowned checkpoint tensor: {key}"
            if spec.quantize:
                assert owner in declared or spec.template in declared, (owner, declared)
            else:
                assert "!" in spec.flags or "?" in spec.flags, (owner, spec.flags)

    assert plan.find("self_attn.fused_qkv") is not None
    assert plan.find("self_attn.out") is not None
    assert plan.find("mlp.fused_gate_up") is not None
    assert plan.find("mlp.down") is not None
    assert plan.find("self_attn.fused_qkv.undeclared") is None


def test_phi3small_awq_policy_is_limited_to_norm_inputs():
    _, model, layers = _model_and_layers()
    wrapper = Phi3SmallQModel(model=model, quantized=False, quantize_config=None)
    for layer_index, layer in enumerate(layers):
        folds = wrapper.awq_fold_declarations(layer)
        assert [(fold.source, fold.targets) for fold in folds] == [
            ("input_layernorm", ("self_attn.fused_qkv",)),
            ("post_attention_layernorm", ("mlp.fused_gate_up",)),
        ]
        assert all("out" not in fold.targets and "down" not in fold.targets for fold in folds)
        assert not folds[0].consumers
        assert folds[0].boundary == ("self_attn.fused_qkv" if layer_index == 0 else "self_attn")


@pytest.mark.parametrize("layer_index", [0, 1])
def test_phi3small_neutral_norm_folds_preserve_full_model_output(layer_index):
    torch.manual_seed(19)
    config = _config()
    model = Phi3SmallForCausalLM(config).eval()
    wrapper = Phi3SmallQModel(model=model, quantized=False, quantize_config=None)
    ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19]])
    with torch.inference_mode():
        reference = model(ids, use_cache=False).logits.clone()

    layer = model.model.layers[layer_index]
    assert layer.self_attn.is_dense is (layer_index == 1)
    features = {}
    handles = []

    def record(name):
        def hook(module, args):
            features[name] = args[0].detach().clone()
        return hook

    for name, module in layer.named_modules():
        if name in ("self_attn.fused_qkv", "mlp.fused_gate_up"):
            handles.append(module.register_forward_pre_hook(record(name)))
    try:
        with torch.inference_mode():
            model(ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    nodes = wrapper.awq_get_modules_for_scaling(layer, features, {})
    checked = 0
    for node in nodes:
        source = node["prev_op"]
        targets = node["layers"]
        assert is_foldable_source(source)
        snapshot = {name: value.clone() for name, value in layer.state_dict().items()}
        source_name = get_op_name(layer, source)
        target_names = [get_op_name(layer, target) for target in targets]
        scales = torch.linspace(0.55, 1.45, node["inp"].shape[-1])
        try:
            apply_scale(
                layer,
                [(source_name, target_names, scales, None)],
                consumer_map={source_name: node.get("_scale_consumers") or []},
            )
            with torch.inference_mode():
                actual = model(ids, use_cache=False).logits
            error = (actual - reference).norm() / reference.norm()
            assert error < 1e-5, (source_name, error.item())
            checked += 1
        finally:
            layer.load_state_dict(snapshot)
    assert checked == 2


def test_phi3small_registry_and_fusion_fixtures():
    fixtures = Path(__file__).parent / "fixtures"
    registered = json.loads((fixtures / "registered_module_plans.json").read_text())
    assert registered["models"]["phi3small"] == "Phi3SmallQModel"
    blocks = registered["cases"]["Phi3SmallQModel/gptq"]["blocks"]
    flattened = [entry for block in blocks for entry in block]
    assert flattened == [
        "input_layernorm:!",
        "self_attn.fused_qkv",
        "self_attn.out",
        "post_attention_layernorm:!",
        "mlp.fused_gate_up",
        "mlp.down",
    ]
    fusable = json.loads((fixtures / "fusable_models.json").read_text())
    assert fusable["models"]["phi3small"]["definition"] == "Phi3SmallQModel"
    assert "fusion" in fusable["models"]["phi3small"]["reason"].lower()
