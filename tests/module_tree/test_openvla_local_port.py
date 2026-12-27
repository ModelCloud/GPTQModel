# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real decoder weight owners, source layouts and released OpenVLA schema."""

import hashlib
from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.openvla import OpenVLAQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.openvla.configuration_prismatic import OpenVLAConfig
from gptqmodel.models.ports.openvla.modeling_prismatic import OpenVLAForActionPrediction
from gptqmodel_torch.attention_keys import canonicalize_attention_key
from tests.test_openvla_local_port import _config, _model, _write_assets


@pytest.fixture(scope="module")
def processor_assets(tmp_path_factory):
    path = tmp_path_factory.mktemp("openvla-plan-processor")
    _write_assets(path, _config())
    return str(path)


def _canonical_tree(node, container=""):
    if isinstance(node, dict):
        result = {}
        for key, value in node.items():
            result[_canonical_spec(key, container)] = _canonical_tree(
                value, key.split(":", 1)[0] if key != "#" else container
            )
        return result
    if isinstance(node, (list, tuple)):
        return type(node)(_canonical_tree(item, container) for item in node)
    if isinstance(node, str):
        return _canonical_spec(node, container)
    return node


def _canonical_spec(spec, container=""):
    path, separator, flags = spec.partition(":")
    if container:
        mapped = canonicalize_attention_key(f"{container}.{path}")
        prefix = f"{container}."
        if mapped.startswith(prefix):
            path = mapped[len(prefix):]
    else:
        path = canonicalize_attention_key(path)
    return f"{path}:{flags}" if separator else path


@pytest.mark.parametrize("llm,kv_heads,bias,device", [
    ("llama2-7b-pure", 1, False, "cpu"), ("vicuna-v15-13b", 4, True, "meta"),
    ("mistral-v0.1-7b-pure", 2, True, "cpu"), ("phi-2-3b", 4, True, "meta"), ("phi-2-3b", 2, False, "cpu"),
])
def test_openvla_real_weight_owners_and_module_plans(llm, kv_heads, bias, device, processor_assets):
    with torch.device(device):
        model = OpenVLAForActionPrediction(_config(
            llm=llm, text_config={"num_key_value_heads": kv_heads, "attention_bias": bias, "mlp_bias": bias,
                                    "qk_layernorm": bias},
        ))
    _convert_model_with_defuser(OpenVLAQModel, model, cleanup_original=False)
    wrapper = OpenVLAQModel(model, quantized=False, quantize_config=None, model_local_path=processor_assets)
    plan = ModulePlan.from_tree(_canonical_tree(wrapper.effective_module_tree))
    phi = llm == "phi-2-3b"
    declared = {
        canonicalize_attention_key(path)
        for block in wrapper.simple_layer_modules(model.config, SimpleNamespace(dynamic=None))
        for path in block
    }
    expected = {"self_attn." + name for name in ("q", "k", "v")}
    expected |= {"self_attn.out", "mlp.up", "mlp.down"} if phi else {
        "self_attn.out", "mlp.gate", "mlp.up", "mlp.down",
    }
    assert declared == expected
    assert wrapper.lm_head == "language_model.lm_head"
    norm_name = "final_layernorm" if phi else "norm"
    assert wrapper.pre_lm_head_norm_module == "language_model.model." + norm_name
    assert wrapper.extract_layers_node() == ["language_model.model.layers"]
    base_modules = wrapper.get_base_modules(model)
    assert {"vision_backbone", "projector", "language_model.model.token_embedding",
            "language_model.model." + norm_name, "language_model.lm_head"} <= set(base_modules)
    for name, value in model.state_dict().items():
        assert value.device.type == device
        if name.startswith("language_model.model.layers."):
            leaf = name.split(".", 4)[-1].rsplit(".", 1)[0]
            spec = plan.find(leaf)
            assert spec is not None, name
            assert spec.quantize == (leaf in expected), name
            assert plan.find(leaf + ".foreign_child") is None
        else:
            assert any(name.startswith(root + ".") for root in base_modules), name
    for layer in model.language_model.model.layers:
        for path in expected:
            assert isinstance(layer.get_submodule(path), nn.Linear)
    assert wrapper.fusable is None
    assert MODEL_MAP["openvla"] is OpenVLAQModel


@pytest.mark.parametrize("llm,kv_heads,qk_layernorm", [
    ("llama2-7b-pure", 4, False), ("llama2-7b-pure", 2, False), ("mistral-v0.1-7b-pure", 4, False),
    ("phi-2-3b", 4, False), ("phi-2-3b", 4, True),
])
def test_openvla_awq_scale_folds_preserve_decoder_output(llm, kv_heads, qk_layernorm):
    model = _model(llm=llm, text_config={"num_key_value_heads": kv_heads, "qk_layernorm": qk_layernorm})
    _convert_model_with_defuser(OpenVLAQModel, model, cleanup_original=False)
    tree = _canonical_tree(OpenVLAQModel._resolve_effective_module_tree(model, None))
    language_model = model.language_model
    ids = torch.randint(2, 250, (1, 8))

    def forward():
        return language_model(input_ids=ids).logits

    for layer in language_model.model.layers:
        checked = assert_awq_folds_neutral(OpenVLAQModel, model, layer, forward, tree=tree)
        groups = [(source, targets) for source, targets, _consumers in checked]
        if llm == "phi-2-3b":
            # Phi's attention and MLP read one norm in parallel and GELU splits
            # fc1/fc2, so the only fold is the value path into `dense`.
            assert groups == [("self_attn.v", ["self_attn.out"])]
            continue
        expected = [
            ("input_layernorm", ["self_attn.q", "self_attn.k", "self_attn.v"]),
            ("self_attn.v", ["self_attn.out"]),
            ("post_attention_layernorm", ["mlp.gate", "mlp.up"]),
            ("mlp.up", ["mlp.down"]),
        ]
        if kv_heads != 4:
            # GQA: the value width differs from `o_proj`'s input.
            expected.remove(("self_attn.v", ["self_attn.out"]))
        assert groups == expected


# openvla/openvla-7b @ 47a0ec7fc4ec123775a391911046cf33cf9ed83f: config geometry and the
# sha256 of "name [shape]" lines over the sorted union of its three safetensors headers.
RELEASED_CONFIG = {
    "vision_backbone_id": "dinosiglip-vit-so-224px", "llm_backbone_id": "llama2-7b-pure",
    "text_config": {"vocab_size": 32064, "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
                    "num_attention_heads": 32, "num_key_value_heads": 32, "pad_token_id": 32000},
}
RELEASED_INVENTORY_SHA256 = "99212ba7b2a20bff01a94924f778724810deca58ecd0cfc4beddd9b81bd1398f"


def test_openvla_full_pinned_release_header_inventory():
    with torch.device("meta"):
        model = OpenVLAForActionPrediction(OpenVLAConfig(**RELEASED_CONFIG))
    _convert_model_with_defuser(OpenVLAQModel, model, cleanup_original=False)
    from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

    def released_key(name):
        name = default_checkpoint_leaf(default_checkpoint_attention_key(name))
        if name.startswith("vision_backbone."):
            name = name.replace(".attn.qkv_proj.", ".attn.qkv.")
        return name

    state = model.state_dict()
    assert len(state) == 982
    canonical = "\n".join(
        sorted(f"{released_key(name)} {list(value.shape)}" for name, value in state.items())
    )
    assert hashlib.sha256(canonical.encode()).hexdigest() == RELEASED_INVENTORY_SHA256
    # Last vision blocks/norms are owned even though the reference extracts the penultimate block.
    assert "vision_backbone.featurizer.blocks.23.ls1.scale_factor" in state
    assert "vision_backbone.fused_featurizer.blocks.26.attn.qkv.weight" in state
    assert "vision_backbone.featurizer.norm.weight" in state
