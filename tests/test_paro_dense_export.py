# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Paro checkpoints decode to the effective dense weight.

Paro stores an AWQ grid plus a Givens rotation (``pairs``/``theta``) and
per-channel scales. The runtime rotates the input before the packed matmul, so
a dense layer must fold that rotation into the weight. The decoder rebuilds a
``ParoLinear`` from the exact checkpoint buffers and feeds it the identity,
which is the effective weight by definition.
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, SaveConfig, ShardConfig
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.quantization import ParoConfig
from gptqmodel.utils import model_dequant
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model_dequant import (
    _ShardTensorLookup,
    convert_paro_file,
    dequantize_model,
    detect_format,
)
from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf


CALIBRATION = [
    {"input_ids": [1, 3, 5, 7, 9, 11, 13, 15], "attention_mask": [1] * 8}
] * 4


def _source(tmp_path, *, bias=False):
    path = tmp_path / ("source_bias" if bias else "source")
    config = AutoConfig.for_model(
        "llama",
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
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
    model = AutoModelForCausalLM.from_config(config).eval().half()
    model.save_pretrained(path)
    save_tokenizer(path)
    return path


def _quantize(source):
    config = ParoConfig(
        bits=4, group_size=32, sym=True, desc_act=False, placement=PlacementConfig(device="cpu")
    )
    model = GPTQModel.load(
        str(source), quantization=config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.PARO
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    return model


def _effective_weight(module):
    module.eval()
    identity = torch.eye(module.in_features, dtype=torch.float32)
    with torch.inference_mode():
        weight = module(identity)
    if module.bias is not None:
        weight = weight - module.bias.float()
    return weight.t().contiguous()


def _published_key(name):
    return default_checkpoint_leaf(default_checkpoint_attn_key(name))


def _kernel_state(model):
    weights, biases = {}, {}
    for name, module in model.model.named_modules():
        if isinstance(module, ParoLinear):
            weights[_published_key(name + ".weight")] = _effective_weight(module)
            if module.bias is not None:
                biases[_published_key(name + ".bias")] = module.bias.detach().clone()
    return weights, biases


def _read_dense(path):
    state = {}
    for shard in sorted(path.glob("*.safetensors")):
        state.update(load_file(str(shard)))
    return state


@pytest.mark.parametrize("sharded", [False, True], ids=["single", "sharded"])
def test_paro_dense_export_matches_the_effective_weight(tmp_path, sharded):
    model = _quantize(_source(tmp_path))
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    shard = ShardConfig(layout="flat", max_shard_size="2KB") if sharded else None
    model.save(dst=checkpoint, config=SaveConfig(shard=shard))
    assert detect_format(checkpoint, json.loads((checkpoint / "config.json").read_text())) == "paro"

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)

    for name, weight in expected.items():
        assert torch.equal(state[name], weight), name
    assert "model.embed_tokens.weight" in state
    assert "model.token_embedding.weight" not in state
    assert "quantization_config" not in json.loads((dense / "config.json").read_text())


def test_paro_dense_export_preserves_bias_and_loads_in_transformers(tmp_path):
    model = _quantize(_source(tmp_path, bias=True))
    expected, biases = _kernel_state(model)
    assert biases

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2KB")))
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float16, device="cpu")

    state = _read_dense(dense)
    for name, bias in biases.items():
        assert torch.equal(state[name].to(torch.float16), bias), name

    loaded, loading_info = AutoModelForCausalLM.from_pretrained(
        str(dense), dtype=torch.float16, output_loading_info=True
    )
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    loaded_state = loaded.state_dict()
    for name, bias in biases.items():
        assert torch.equal(loaded_state[name].to(torch.float16), bias), name
    with torch.inference_mode():
        logits = loaded(torch.tensor([[1, 3, 5, 7]])).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()


def test_paro_dense_export_resume_keeps_the_same_tensors(tmp_path):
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


def _paro_state(*, in_features=32, out_features=16, group_size=16, krot=2):
    """A checkpoint-shaped Paro state dict with the given buffer geometry."""

    module = ParoLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        register_buffers=True,
        krot=krot,
    )
    return {"x." + name: tensor for name, tensor in module.state_dict().items()}


def _paro_identity_state(*, in_features=32, out_features=16, group_size=16, krot=2):
    """The issue #7905 fixture: a tiny uniform grid and an identity rotation."""

    state = _paro_state(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        krot=krot,
    )
    state["x.qweight"].fill_(0x11111111)
    state["x.qzeros"].zero_()
    state["x.scales"].fill_(2**-14)
    return state


def _convert_state(tmp_path, state, config):
    path = tmp_path / "paro.safetensors"
    save_file(state, str(path))
    return convert_paro_file(path, torch.float32, config, "cpu")


def test_paro_dense_export_large_bias_does_not_zero_small_weights(tmp_path):
    plain = _paro_identity_state()
    biased = dict(plain)
    biased["x.bias"] = torch.full((16,), 32768.0, dtype=torch.float16)
    config = {"bits": 4, "group_size": 16, "krot": 2}

    plain_out = _convert_state(tmp_path, plain, config)
    biased_out = _convert_state(tmp_path, biased, config)

    assert torch.equal(plain_out["x.weight"], biased_out["x.weight"])
    assert biased_out["x.weight"].abs().sum() > 0


def test_paro_dense_export_honors_dynamic_group_size_and_krot(tmp_path):
    state = _paro_identity_state()
    path = tmp_path / "paro.safetensors"
    save_file(state, str(path))

    global_config = {"bits": 4, "group_size": 16, "krot": 2}
    dynamic_config = {
        "bits": 4,
        "group_size": 32,
        "krot": 8,
        "dynamic": {"+:x": {"group_size": 16, "krot": 2}},
    }

    global_out = convert_paro_file(path, torch.float32, global_config, "cpu")
    dynamic_out = convert_paro_file(path, torch.float32, dynamic_config, "cpu")
    assert torch.equal(global_out["x.weight"], dynamic_out["x.weight"])


def test_paro_dense_export_sharded_bias_is_emitted_once(tmp_path):
    state = _paro_identity_state()
    state["x.bias"] = torch.arange(16, dtype=torch.float16)
    shard_a = {"x.bias": state["x.bias"]}
    shard_b = {name: tensor for name, tensor in state.items() if name != "x.bias"}
    save_file(shard_a, str(tmp_path / "a.safetensors"))
    save_file(shard_b, str(tmp_path / "b.safetensors"))
    weight_map = {
        name: "a.safetensors" if name == "x.bias" else "b.safetensors"
        for name in state
    }
    lookup = _ShardTensorLookup(
        model_path=tmp_path, device="cpu", weight_map=weight_map
    )
    config = {"bits": 4, "group_size": 16, "krot": 2}
    try:
        out_a = convert_paro_file(
            tmp_path / "a.safetensors", torch.float32, config, "cpu", tensor_lookup=lookup
        )
        out_b = convert_paro_file(
            tmp_path / "b.safetensors", torch.float32, config, "cpu", tensor_lookup=lookup
        )
    finally:
        lookup.close()

    assert ("x.bias" in out_a) + ("x.bias" in out_b) == 1
    assert "x.weight" in out_b and "x.weight" not in out_a
    combined = {**out_a, **out_b}
    assert len(combined) == len(out_a) + len(out_b)
    # The index total_size is the sum over emitted tensors.  A duplicated bias
    # would make that sum larger than the unique payload.
    unique_bytes = sum(t.element_size() * t.numel() for t in combined.values())
    emitted_bytes = sum(
        t.element_size() * t.numel() for out in (out_a, out_b) for t in out.values()
    )
    assert emitted_bytes == unique_bytes


def test_paro_dense_export_drops_qzeros_format_marker(tmp_path):
    state = _paro_identity_state()
    assert "x.qzeros_format" in state
    out = _convert_state(tmp_path, state, {"bits": 4, "group_size": 16, "krot": 2})
    assert "x.qzeros_format" not in out
    assert "x.weight" in out


def test_paro_dense_export_streams_the_identity_basis(monkeypatch, tmp_path):
    in_features = 256
    state = _paro_identity_state(in_features=in_features, out_features=8, krot=2)
    # Force multiple chunks so the test exercises the streamed path even on a
    # small layer.
    monkeypatch.setattr(model_dequant, "_PARO_DENSE_IDENTITY_BYTES", 16 * 1024)
    rows = model_dequant._paro_dense_identity_rows(in_features)
    assert 0 < rows < in_features

    out = _convert_state(tmp_path, state, {"bits": 4, "group_size": 16, "krot": 2})

    module = ParoLinear(
        bits=4,
        group_size=16,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=8,
        register_buffers=True,
        krot=2,
    )
    module.load_state_dict(
        {name[2:]: tensor for name, tensor in state.items()}
    )
    module.eval()
    with torch.inference_mode():
        expected = module(
            torch.eye(in_features, dtype=torch.float32)
        ).t().contiguous()
    assert torch.equal(out["x.weight"], expected)
