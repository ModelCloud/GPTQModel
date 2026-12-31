# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""XVERSE's packed dense and expert layouts with request-local rotary."""

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.port_assets import PORTS, read_port_json
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["dense", "long", "moe_with_frequency", "moe_derived_frequency"])
def packed(tmp_path_factory, request):
    from tests.test_llama_local_port import save_tokenizer
    from tests.test_xverse_local_port import tiny_model

    kind = request.param
    directory = tmp_path_factory.mktemp(kind)
    dense = directory / "dense"
    moe = kind.startswith("moe")
    persistent = kind != "moe_derived_frequency"
    model = tiny_model(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_key_value_heads=2,
        num_experts=4 if moe else 0,
        moe_top_k=2,
        num_shared_experts=2 if moe else None,
        xverse_rope_persistent=persistent,
        xverse_rope_type="dynamic_256k" if kind == "long" else "default",
        max_position_embeddings=8 if kind == "long" else 128,
        rope_theta=160.0,
        rope_scaling={"type": "linear", "factor": 2.0} if kind == "moe_derived_frequency" else None,
    ).half().eval()
    with torch.no_grad():
        for index, layer in enumerate(model.model.layers):
            if persistent:
                # Distinct values ensure each layer honors the input tensor.
                layer.self_attn.rotary_emb.inv_freq.mul_(1.5 + index)
            if moe:
                layer.mlp.router.float()
    model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="35KB")))
    save_tokenizer(dense)
    path = dense / "config.json"
    metadata = json.loads(path.read_text())
    del metadata["xverse_rope_persistent"]
    path.write_text(json.dumps(metadata))
    mode = {"long": "calibrate_gptq_v2", "moe_with_frequency": "convert_gptq_v2"}.get(kind, "convert")
    output = convert_sharded(dense, directory / "packed", mode)
    assert json.loads((output / "config.json").read_text())["xverse_rope_persistent"] is persistent
    return output


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_packed_xverse_matches_native(packed, tmp_path, device):
    compare_decoding(packed, tmp_path, device)


@pytest.mark.parametrize("release", [
    "XVERSE-7B-Chat", "XVERSE-13B-256K", "XVERSE-Ent-A4.2B", "XVERSE-Ent-A5.7B",
    "XVERSE-MoE-A4.2B", "XVERSE-MoE-A4.2B-Chat", "XVERSE-MoE-A36B",
])
def test_xverse_published_inventory(release):
    from types import SimpleNamespace

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class
    from tests.test_standalone_llama import released_key_map

    fixture = read_port_json(PORTS / "xverse/checkpoint_inventories.json")[release]
    keys = fixture["keys"]
    config = {**fixture["config"], "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 64}}
    with torch.device("meta"):
        model = decoder_class(config).from_dense_index(config, SimpleNamespace(keys=lambda: keys))
    shapes, _ = _source_shapes(model)
    # The published fixture uses released leaf names; compare after the loader's
    # canonicalization so the invariant is about coverage, not spelling.
    released = SimpleNamespace(state_dict=lambda: dict.fromkeys(keys, torch.empty(0)))
    mapped = released_key_map(released, dict.fromkeys(shapes, torch.empty(0)))
    assert set(mapped.values()) == set(shapes)
    if "state" in fixture:
        assert shapes == {
            mapped[key]: tuple(tensor["shape"]) for key, tensor in fixture["state"].items()
        }


def test_xverse_rejects_stateful_dynamic_moe_rotary():
    from gptqmodel_torch.llama import decoder_class

    config = {"model_type": "xverse", "num_experts": 4, "moe_top_k": 2,
              "rope_scaling": {"type": "dynamic", "factor": 2}}
    with pytest.raises(ValueError, match="rotary"):
        decoder_class(config)(config)


def test_xverse_keeps_native_rotary_defaults():
    from gptqmodel_torch.llama import decoder_class

    config = {
        "model_type": "xverse",
        "xverse_rope_type": "dynamic_256k",
        "rope_theta": None,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "vocab_size": 96,
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
    }
    with torch.device("meta"):
        model = decoder_class(config)(config)
    assert model.original_length == 8192
    assert model.rope["theta"] == 500000.0
