# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint inventories and real decoder plan owners, without trained payloads."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.definitions.minicpmv import MiniCPMVQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.minicpmv.configuration_minicpm import MiniCPMVConfig
from gptqmodel.models.ports.minicpmv.modeling_minicpmv import MiniCPMV
from tests.test_minicpmv_local_port import VERSIONS, tiny_config


RELEASES = json.loads((Path(__file__).resolve().parents[1] / "fixtures/ports/minicpmv/release_inventory.json").read_text())


class PlanOnlyMiniCPMV(MiniCPMVQModel):
    # Media loading is qualified through GPTQModel.load in the sibling suite.
    # This constructor receives an in-memory CPU/meta model with no checkpoint.
    require_load_processor = False


EXPECTED_PLAN = {
    "layers": ["llm.model.layers"],
    "blocks": [["input_layernorm:!"],
               ["self_attn.q_norm:!", "self_attn.k_norm:!", "self_attn.q", "self_attn.k", "self_attn.v"],
               ["self_attn.out"],
               ["post_attention_layernorm:!"], ["mlp.gate", "mlp.up"], ["mlp.down"]],
}


def _released_checkpoint_key(name):
    """Map a canonical runtime tensor name to the pinned released checkpoint spelling."""
    from gptqmodel_torch.attention_keys import default_checkpoint_attention_key
    from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

    name = default_checkpoint_leaf(default_checkpoint_attention_key(name))
    if name.startswith("resampler.self_attn."):
        name = name.replace("resampler.self_attn.", "resampler.attn.")
    if name.startswith("vpm."):
        name = name.replace(".self_attn.o_proj.", ".self_attn.out_proj.")
        name = name.replace(".attn.qkv_proj.", ".attn.qkv.")
        name = name.replace(".mlp.up_proj.", ".mlp.fc1.").replace(".mlp.down_proj.", ".mlp.fc2.")
        if ".blocks." in name:
            name = name.replace(".input_layernorm.", ".norm1.")
            name = name.replace(".post_attention_layernorm.", ".norm2.")
        elif ".layers." in name:
            name = name.replace(".input_layernorm.", ".layer_norm1.")
            name = name.replace(".post_attention_layernorm.", ".layer_norm2.")
        else:
            name = name.replace(".post_attention_layernorm.", ".post_layernorm.")
    return name


@pytest.mark.parametrize("name", sorted(RELEASES))
def test_every_released_checkpoint_key_and_shape(name):
    # Digest of the sorted (key, shape) inventory read from each pinned release's safetensors headers.
    entry = RELEASES[name]
    with torch.device("meta"):
        model = MiniCPMV(MiniCPMVConfig(**entry["config"]))
    rows = sorted([_released_checkpoint_key(key), list(value.shape)] for key, value in model.state_dict().items())
    assert len(rows) == entry["tensors"]
    assert hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest() == entry["sha256"]


@pytest.mark.parametrize("name", sorted(RELEASES))
def test_every_released_standalone_checkpoint_key_and_shape(name):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.minicpmv import StandaloneMiniCPMV

    entry = RELEASES[name]
    config = entry["config"] | {
        "quantization_config": {"bits": 4, "group_size": 64, "quant_method": "gptq", "format": "gptq_v2"},
    }
    with torch.device("meta"):
        model = StandaloneMiniCPMV(config)
    shapes, projections = _source_shapes(model)
    rows = sorted([_released_checkpoint_key(model.checkpoint_export_key(key)), list(shape)] for key, shape in shapes.items())
    assert len(rows) == entry["tensors"]
    assert hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest() == entry["sha256"]
    assert len(projections) == 7 * config["num_hidden_layers"]


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("kv,bias", [(1, False), (2, True), (4, False)])
def test_live_owners_all_attention_layouts(version, device, kv, bias):
    config = tiny_config(version, num_key_value_heads=kv, attention_bias=bias)
    with torch.device(device):
        model = MiniCPMV(config)
    _convert_model_with_defuser(MiniCPMVQModel, model, cleanup_original=False)
    wrapper = PlanOnlyMiniCPMV(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = {name for block in wrapper.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in block}
    for layer in model.llm.model.layers:
        quantized = set()
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in declared
                assert isinstance(layer.get_submodule(owner), torch.nn.Linear)
                quantized.add(owner)
            else:
                assert "!" in spec.flags, key
        assert len(quantized) == 7
    assert MiniCPMVQModel.fusable is None
    for key in ["self_attn.q_norm.child", "self_attn.q_projection", "mlp.down_extra"]:
        assert plan.find(key) is None


def test_exact_declared_subset_order_and_native_46_separation():
    from gptqmodel.models.auto import MODEL_MAP
    from gptqmodel.models.definitions.minicpmv_4_6 import MiniCPMV4_6QModel

    assert MODEL_MAP["minicpmv"] is MiniCPMVQModel
    assert MODEL_MAP["minicpmv4_6"] is MiniCPMV4_6QModel
    assert MiniCPMVQModel.simple_layer_modules(tiny_config(), SimpleNamespace(dynamic=None)) == [
        ["self_attn.q", "self_attn.k", "self_attn.v"], ["self_attn.out"],
        ["mlp.gate", "mlp.up"], ["mlp.down"],
    ]
    assert MiniCPMVQModel.build_layer_modules(MiniCPMVQModel.module_tree, include_capture_only=True) == EXPECTED_PLAN["blocks"]
    assert not MiniCPMVQModel.require_trust_remote_code
