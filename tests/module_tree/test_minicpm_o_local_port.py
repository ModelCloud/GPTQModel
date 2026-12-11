# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.definitions.minicpm_o import MiniCPMOQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.minicpm_o.configuration_minicpmo import MiniCPMOConfig
from gptqmodel.models.ports.minicpm_o.modeling_minicpmo import MiniCPMO
from tests.test_minicpm_o_local_port import LEGACY_TTS_AVAILABLE, tiny_config, tiny_model


EXPECTED_PLAN = {
    "layers": ["llm.model.layers"],
    "blocks": [
        ["input_layernorm:!"],
        ["self_attn.q_norm:!", "self_attn.q", "self_attn.k_norm:!", "self_attn.k", "self_attn.v"],
        ["self_attn.out"],
        ["post_attention_layernorm:!"],
        ["mlp.gate", "mlp.up"],
        ["mlp.down"],
    ],
}


def test_exact_registry_contract():
    registry = Path(__file__).with_name("fixtures") / "registered_module_plans.json"
    assert json.loads(registry.read_text())["cases"]["MiniCPMOQModel/gptq"] == EXPECTED_PLAN
    tree = MiniCPMOQModel._resolve_effective_module_tree(SimpleNamespace(), SimpleNamespace(method="gptq"))
    assert MiniCPMOQModel.extract_layers_node() == EXPECTED_PLAN["layers"]
    assert MiniCPMOQModel.build_layer_modules(tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]


@pytest.mark.parametrize("version,kv_heads,bias", [("4.5", 4, False), ("4.5", 1, True), ("2.6", 2, True)])
def test_actual_cpu_meta_owners(version, kv_heads, bias):
    with torch.device("meta"):
        model = MiniCPMO(tiny_config(version=version, kv_heads=kv_heads, bias=bias))
    wrapper = MiniCPMOQModel.__new__(MiniCPMOQModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    plan = ModulePlan.from_tree(wrapper.module_tree)
    declared = {
        name for block in wrapper.simple_layer_modules(model.config, SimpleNamespace(dynamic=None)) for name in block
    }
    assert declared == {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    }
    count = 0
    for layer in model.llm.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert owner in declared if spec.quantize else "!" in spec.flags
            if spec.quantize:
                assert isinstance(layer.get_submodule(owner), nn.Linear)
                count += key.endswith("weight")
    assert count == 14
    assert plan.find("self_attn.q_norm.weight.undeclared") is None


@pytest.mark.parametrize("version,kv_heads", [("4.5", 4), ("4.5", 2), ("2.6", 4)])
def test_awq_scale_folds_preserve_real_decoder_output(version, kv_heads):
    from awq_neutrality import assert_awq_folds_neutral

    model = tiny_model(version=version, kv_heads=kv_heads, bias=version == "2.6")
    ids = torch.randint(3, 500, (1, 8))

    def forward():
        return model.llm(input_ids=ids, use_cache=False).logits

    for layer in model.llm.model.layers:
        checked = assert_awq_folds_neutral(MiniCPMOQModel, model, layer, forward)
        groups = {(source, tuple(targets)) for source, targets, _ in checked}
        expected = {
            ("input_layernorm", ("self_attn.q", "self_attn.k", "self_attn.v")),
            ("post_attention_layernorm", ("mlp.gate", "mlp.up")),
            ("mlp.up", ("mlp.down",)),
        }
        # v -> out is only shape-compatible without GQA.
        if kv_heads == 4:
            expected.add(("self_attn.v", ("self_attn.out",)))
        assert groups == expected


# SHA-256 of sorted "key:shape" lines read from the pinned released safetensors
# headers: openbmb/MiniCPM-o-4_5@fb09628e and openbmb/MiniCPM-o-2_6@cf0b69a6.
RELEASED_LAYOUTS = {
    "4_5": (1414, "e228920cc2edc3b0156c6a8f8d664a658c1a3e91736372a5b9bf938e78a8dedc"),
    "2_6": (1599, "60355c01aa88a731f6b98d7e0bab19299771581aa3037d023de76d9cf6d4e8e1"),
}


@pytest.mark.parametrize("version", ["4_5", "2_6"])
def test_every_real_pinned_checkpoint_key_and_header_shape(version):
    if version == "2_6" and not LEGACY_TTS_AVAILABLE:
        pytest.skip("MiniCPM-o 2.6 TTS requires gptqmodel[minicpm-o]")
    fixture = Path(__file__).resolve().parents[1] / f"fixtures/ports/minicpm_o/checkpoint-{version}-config.json"
    config = MiniCPMOConfig(**json.loads(fixture.read_text()))
    with torch.device("meta"):
        model = MiniCPMO(config)
    from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

    def released_key(name):
        # The pinned digest is the released checkpoint spelling, not the runtime tree.
        name = default_checkpoint_leaf(default_checkpoint_attention_key(name))
        if name.startswith("apm.layers."):
            name = name.replace(".up_proj.", ".fc1.").replace(".down_proj.", ".fc2.")
        if name.startswith("vpm.encoder.layers."):
            name = name.replace(".mlp.up_proj.", ".mlp.fc1.").replace(".mlp.down_proj.", ".mlp.fc2.")
        if name.startswith("resampler.self_attn."):
            name = name.replace("resampler.self_attn.", "resampler.attn.")
        if name.startswith("apm."):
            name = name.replace(".self_attn.o_proj.", ".self_attn.out_proj.")
            name = name.replace(".final_layernorm.", ".final_layer_norm.")
        elif name.startswith("vpm."):
            name = name.replace(".self_attn.o_proj.", ".self_attn.out_proj.")
            if ".layers." in name:
                name = name.replace(".input_layernorm.", ".layer_norm1.")
                name = name.replace(".post_attention_layernorm.", ".layer_norm2.")
            else:
                name = name.replace(".post_attention_layernorm.", ".post_layernorm.")
        return name

    actual = {released_key(key): list(value.shape) for key, value in model.state_dict().items()}
    canonical = "\n".join(f"{key}:{','.join(map(str, shape))}" for key, shape in sorted(actual.items()))
    assert (len(actual), hashlib.sha256(canonical.encode()).hexdigest()) == RELEASED_LAYOUTS[version]
    assert actual["apm.conv1.weight"] == [1024, 80, 3]
    assert all(
        key.startswith(("llm.", "vpm.", "resampler.", "apm.", "audio_projection_layer.", "tts.")) for key in actual
    )
    assert actual["llm.model.layers.0.self_attn.k_proj.weight"][0] == config.num_key_value_heads * config.head_dim
    assert model.tts.model.config.hidden_size == config.tts_config.hidden_size
