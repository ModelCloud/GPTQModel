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
from safetensors.torch import load_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.quantization import MacaqConfig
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
        quantize_config=MacaqConfig(bits=4, group_size=32, device="cpu", **config_kwargs),
        dtype=torch.float16,
        backend=BACKEND.TORCH,
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    return model


def _effective_weight(module):
    """The module's dense weight, with activation quantization disabled."""

    old = module.activation_precision
    module.activation_precision = "w4a16"
    try:
        with torch.inference_mode():
            weight = module(torch.eye(module.in_features, dtype=torch.float32))
        return weight.t().contiguous()
    finally:
        module.activation_precision = old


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
    save_kwargs = {"max_shard_size": "2KB"} if sharded else {}
    model.save_quantized(str(checkpoint), **save_kwargs)
    assert detect_format(checkpoint, json.loads((checkpoint / "config.json").read_text())) == "macaq"

    dense = tmp_path / "dense"
    dequantize_model(checkpoint, dense, target_dtype=torch.float32, device="cpu")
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
    model.save_quantized(str(checkpoint), max_shard_size="2KB")
    dense = tmp_path / "dense"
    dequantize_model(checkpoint, dense, target_dtype=torch.float32, device="cpu")

    state = _read_dense(dense)
    for name, weight in expected.items():
        canonical = _canonical_name(name)
        assert canonical in state, canonical
        assert torch.equal(state[canonical], weight), canonical
    for name, bias in biases.items():
        canonical = _canonical_name(name)
        assert canonical in state, canonical
        assert torch.equal(state[canonical], bias), canonical

    loaded = AutoModelForCausalLM.from_pretrained(str(dense), torch_dtype=torch.float16)
    with torch.inference_mode():
        logits = loaded(torch.tensor([[1, 3, 5, 7]])).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()


def test_macaq_dense_export_resume_keeps_the_same_tensors(tmp_path):
    model = _quantize(_source(tmp_path))
    checkpoint = tmp_path / "checkpoint"
    model.save_quantized(str(checkpoint))
    dense = tmp_path / "dense"

    dequantize_model(checkpoint, dense, target_dtype=torch.float32, device="cpu")
    first = _read_dense(dense)
    dequantize_model(checkpoint, dense, target_dtype=torch.float32, device="cpu", resume=True)
    second = _read_dense(dense)

    assert set(first) == set(second)
    for name, tensor in first.items():
        assert torch.equal(second[name], tensor), name


def test_macaq_plain_mxfp4_exports_without_activation_transforms(tmp_path):
    """`rotation="none"` / `pre_mode="none"` checkpoints carry no BH/pre_scale."""

    model = _quantize(_source(tmp_path), rotation="none", pre_mode="none")
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    model.save_quantized(str(checkpoint))
    config = json.loads((checkpoint / "config.json").read_text())
    assert config["quantization_config"]["format"] == "mxfp4"
    assert detect_format(checkpoint, config) == "macaq"

    dense = tmp_path / "dense"
    dequantize_model(checkpoint, dense, target_dtype=torch.float32, device="cpu")
    state = _read_dense(dense)
    for name, weight in expected.items():
        canonical = _canonical_name(name)
        assert torch.equal(state[canonical], weight), canonical
    assert not any(key.endswith(".BH") or key.endswith(".pre_scale") for key in state)
