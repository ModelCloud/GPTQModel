# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""MACaQ checkpoints decode exactly to their effective dense weight.

MACaQ stores MXFP4 weights in a rotated activation frame: the runtime applies
a block-Hadamard and a per-channel pre-scale to the input before the packed
matmul.  The dense export must fold both into the weight, and must use the
``w4a16`` activation path so the identity basis is not itself MXFP4-quantized.
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, SaveConfig, ShardConfig
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.quantization import MacaqConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model_dequant import dequantize_model, detect_format


CALIBRATION = [
    {"input_ids": [1, 3, 5, 7, 9, 11, 13, 15], "attention_mask": [1] * 8}
] * 4


def _source(tmp_path, *, bias=False):
    path = tmp_path / ("source_bias" if bias else "source")
    config = AutoConfig.for_model(
        "llama",
        vocab_size=64,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attention_bias=bias,
    )
    config._attn_implementation = "eager"
    AutoModelForCausalLM.from_config(config).eval().half().save_pretrained(path)
    save_tokenizer(path)
    return path


def _quantize(source, **config_kwargs):
    model = GPTQModel.load(
        str(source),
        quantization=MacaqConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), **config_kwargs),
        dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.TORCH,
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    return model


def _effective_weight(module):
    """The module's dense weight, with activation quantization disabled."""

    # Decode the checkpoint wire format independently in FP64.
    magnitude = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    packed = module.W_packed
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(module.out_features, -1)
    weights = magnitude[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)
    scales = torch.exp2(module.W_scales.double() - 127)
    weights = weights * scales.repeat_interleave(32, dim=1)
    if module.BH is not None:
        block = module.BH.shape[0]
        weights = (weights.unflatten(1, (-1, block)) @ module.BH.double().T).flatten(1)
    if module.pre_scale is not None:
        weights *= module.pre_scale.double()
    return weights.float()


def _kernel_state(model):
    weights, biases = {}, {}
    for name, module in model.model.named_modules():
        if isinstance(module, MacaqLinear):
            weights[name + ".weight"] = _effective_weight(module)
            if module.bias is not None:
                biases[name + ".bias"] = module.bias.detach().clone()
    return weights, biases


def _canonical_name(name):
    for suffix, canonical in (
        (".self_attn.q.", ".self_attn.q_proj."),
        (".self_attn.k.", ".self_attn.k_proj."),
        (".self_attn.v.", ".self_attn.v_proj."),
        (".self_attn.out.", ".self_attn.o_proj."),
        (".self_attn.o.", ".self_attn.o_proj."),
        (".mlp.gate.", ".mlp.gate_proj."),
        (".mlp.up.", ".mlp.up_proj."),
        (".mlp.down.", ".mlp.down_proj."),
    ):
        if suffix in name:
            return name.replace(suffix, canonical)
    return name


def _read_dense(path):
    state = {}
    for shard in sorted(path.glob("*.safetensors")):
        state.update(load_file(str(shard)))
    return state


@pytest.mark.parametrize("sharded", [False, True], ids=["single", "sharded"])
def test_macaq_dense_export_matches_the_effective_weight(tmp_path, sharded):
    model = _quantize(_source(tmp_path))
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    shard = ShardConfig(layout="flat", max_shard_size="2KB") if sharded else None
    model.save(dst=checkpoint, config=SaveConfig(shard=shard))
    assert detect_format(checkpoint, json.loads((checkpoint / "config.json").read_text())) == "macaq"

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)

    for name, weight in expected.items():
        canonical = _canonical_name(name)
        assert canonical in state, canonical
        assert torch.equal(state[canonical], weight), canonical
    assert any(
        key.endswith("embed_tokens.weight") or key.endswith("token_embedding.weight")
        for key in state
    )
    assert "quantization_config" not in json.loads((dense / "config.json").read_text())


def test_macaq_dense_export_preserves_bias_and_loads_in_transformers(tmp_path):
    model = _quantize(_source(tmp_path, bias=True))
    expected, biases = _kernel_state(model)
    assert biases

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2KB")))
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")

    state = _read_dense(dense)
    for name, weight in expected.items():
        canonical = _canonical_name(name)
        assert canonical in state, canonical
        assert torch.equal(state[canonical], weight), canonical
    for name, bias in biases.items():
        canonical = _canonical_name(name)
        assert canonical in state, canonical
        assert torch.equal(state[canonical], bias), canonical

    loaded = AutoModelForCausalLM.from_pretrained(str(dense), dtype=torch.float16)
    with torch.inference_mode():
        logits = loaded(torch.tensor([[1, 3, 5, 7]])).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()


def test_macaq_dense_export_resume_keeps_the_same_tensors(tmp_path):
    model = _quantize(_source(tmp_path))
    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    dense = tmp_path / "dense"

    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    first = _read_dense(dense)
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu", resume=True)
    second = _read_dense(dense)

    assert set(first) == set(second)
    for name, tensor in first.items():
        assert torch.equal(second[name], tensor), name


def test_macaq_plain_mxfp4_exports_without_activation_transforms(tmp_path):
    """`rotation="none"` / `pre_mode="none"` checkpoints carry no BH/pre_scale."""

    model = _quantize(_source(tmp_path), rotation="none", pre_mode="none")
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["quantization_config"]["format"] == "mxfp4"
    assert detect_format(checkpoint, config) == "macaq"

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)
    for name, weight in expected.items():
        canonical = _canonical_name(name)
        assert torch.equal(state[canonical], weight), canonical
    assert not any(key.endswith(".BH") or key.endswith(".pre_scale") for key in state)


def _write_packed_fixture(tmp_path, packed_tensors, **config_overrides):
    source = tmp_path / "checkpoint"
    source.mkdir()
    selected = {"method": "macaq", "format": "mxfp4_macaq", "bits": 4, "group_size": 32}
    selected.update(config_overrides)
    (source / "config.json").write_text(json.dumps({"quantization_config": selected}))
    weight_map = {}
    for index, (name, tensor) in enumerate(packed_tensors.items()):
        filename = f"model-{index:05}.safetensors"
        save_file({f"proj.{name}": tensor}, str(source / filename))
        weight_map[f"proj.{name}"] = filename
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return source


@pytest.mark.parametrize("rotation_field", ["macaq_rotation", "rotation"])
def test_macaq_dense_export_honors_local_rotation_and_preserves_shard_bias(tmp_path, rotation_field):
    packed = {
        "W_packed": torch.full((2, 16), 0x22, dtype=torch.uint8),
        "W_scales": torch.full((2, 1), 127, dtype=torch.uint8),
        "BH": torch.diag(torch.arange(1.0, 33.0)),
        "pre_scale": torch.full((32,), 2.0),
        "bias": torch.tensor([2.0, -3.0]),
    }
    source = _write_packed_fixture(
        tmp_path,
        packed,
        pre_mode="none",
        dynamic={"^proj$": {"rotation": "hadamard", "pre_mode": "balance"}},
        **{rotation_field: "hadamard" if rotation_field == "rotation" else "none"},
    )
    output = tmp_path / "dense"
    dequantize_model(src=source, dst=output, dtype=torch.float32, device="cpu")
    state = _read_dense(output)
    torch.testing.assert_close(state["proj.weight"], 2 * torch.arange(1.0, 33.0).repeat(2, 1), rtol=0, atol=0)
    torch.testing.assert_close(state["proj.bias"], packed["bias"], rtol=0, atol=0)
    assert sum(
        "proj.bias" in load_file(str(path))
        for path in output.glob("*.safetensors")
    ) == 1


def test_macaq_dense_export_publishes_split_bias_once(tmp_path):
    source = _write_packed_fixture(
        tmp_path,
        {
            "W_packed": torch.full((2, 16), 0x22, dtype=torch.uint8),
            "W_scales": torch.full((2, 1), 127, dtype=torch.uint8),
            "bias": torch.tensor([2.0, -3.0]),
        },
        macaq_rotation="none",
        pre_mode="none",
    )
    output = tmp_path / "dense"
    dequantize_model(src=source, dst=output, dtype=torch.float32, device="cpu")
    shards_with_bias = [
        path.name
        for path in output.glob("*.safetensors")
        if "proj.bias" in load_file(str(path))
    ]
    assert shards_with_bias == ["model-00002.safetensors"]
    index = json.loads((output / "model.safetensors.index.json").read_text())
    assert index["weight_map"]["proj.bias"] == shards_with_bias[0]


@pytest.mark.parametrize(
    ("field", "invalid_tensor"),
    [
        ("W_scales", torch.full((2, 1), 127, dtype=torch.uint8)),
        ("pre_scale", torch.ones(64, dtype=torch.float16)),
    ],
    ids=["scale-group-count", "mixed-transform-dtypes"],
)
def test_macaq_dense_export_validates_dynamic_owner_layout(tmp_path, field, invalid_tensor):
    packed = {
        "W_packed": torch.full((2, 32), 0x22, dtype=torch.uint8),
        "W_scales": torch.full((2, 2), 127, dtype=torch.uint8),
        "BH": torch.eye(64, dtype=torch.bfloat16),
        "pre_scale": torch.ones(64, dtype=torch.bfloat16),
    }
    packed[field] = invalid_tensor
    source = _write_packed_fixture(
        tmp_path,
        packed,
        macaq_rotation="none",
        pre_mode="none",
        dynamic={"^proj$": {"rotation": "hadamard", "pre_mode": "balance", "had_block": 64}},
    )
    with pytest.raises(ValueError, match=f"invalid {field} tensor"):
        dequantize_model(src=source, dst=tmp_path / "dense", dtype=torch.float32, device="cpu")


@pytest.mark.parametrize("field", ["BH", "pre_scale"])
def test_macaq_dense_export_rejects_missing_declared_transform(tmp_path, field):
    packed = {
        "W_packed": torch.full((2, 16), 0x22, dtype=torch.uint8),
        "W_scales": torch.full((2, 1), 127, dtype=torch.uint8),
        "BH": torch.eye(32),
        "pre_scale": torch.ones(32),
    }
    del packed[field]
    source = _write_packed_fixture(tmp_path, packed, rotation=None, macaq_rotation="hadamard")
    with pytest.raises(KeyError, match=field):
        dequantize_model(src=source, dst=tmp_path / "dense", dtype=torch.float32, device="cpu")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_macaq_dense_export_folds_extreme_finite_weight_before_rounding(tmp_path, device):
    hadamard = torch.ones((1, 1))
    for _ in range(6):
        hadamard = torch.cat((
            torch.cat((hadamard, hadamard), dim=1),
            torch.cat((hadamard, -hadamard), dim=1),
        ), dim=0)
    source = _write_packed_fixture(
        tmp_path,
        {
            "W_packed": torch.full((1, 32), 0x77, dtype=torch.uint8),
            "W_scales": torch.full((1, 2), 254, dtype=torch.uint8),
            "BH": hadamard / 8,
            "pre_scale": torch.full((64,), 1 / 128),
        },
        had_block=64,
        macaq_rotation="hadamard",
    )
    output = tmp_path / "dense"
    dequantize_model(src=source, dst=output, dtype=torch.float32, device=device)
    expected = torch.zeros((1, 64))
    expected[0, 0] = 6 * 2.0**123
    torch.testing.assert_close(_read_dense(output)["proj.weight"], expected, rtol=0, atol=0)
