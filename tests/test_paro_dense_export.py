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
from safetensors.torch import load_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.quantization import ParoConfig
from gptqmodel.utils.model_dequant import dequantize_model, detect_format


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
        bits=4, group_size=32, sym=True, desc_act=False, device="cpu"
    )
    model = GPTQModel.load(
        str(source), quantize_config=config, dtype=torch.float16, backend=BACKEND.PARO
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


def _kernel_state(model):
    weights, biases = {}, {}
    for name, module in model.model.named_modules():
        if isinstance(module, ParoLinear):
            weights[name + ".weight"] = _effective_weight(module)
            if module.bias is not None:
                biases[name + ".bias"] = module.bias.detach().clone()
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
    save_kwargs = {"max_shard_size": "2KB"} if sharded else {}
    model.save_quantized(str(checkpoint), **save_kwargs)
    assert detect_format(checkpoint, json.loads((checkpoint / "config.json").read_text())) == "paro"

    dense = tmp_path / "dense"
    dequantize_model(checkpoint, dense, target_dtype=torch.float32, device="cpu")
    state = _read_dense(dense)

    for name, weight in expected.items():
        assert torch.equal(state[name], weight), name
    assert any(
        key.endswith("embed_tokens.weight") or key.endswith("token_embedding.weight")
        for key in state
    )
    assert "quantization_config" not in json.loads((dense / "config.json").read_text())


def test_paro_dense_export_preserves_bias_and_loads_in_transformers(tmp_path):
    model = _quantize(_source(tmp_path, bias=True))
    expected, biases = _kernel_state(model)
    assert biases

    checkpoint = tmp_path / "checkpoint"
    model.save_quantized(str(checkpoint), max_shard_size="2KB")
    dense = tmp_path / "dense"
    dequantize_model(checkpoint, dense, target_dtype=torch.float16, device="cpu")

    state = _read_dense(dense)
    for name, bias in biases.items():
        assert torch.equal(state[name].to(torch.float16), bias), name

    loaded = AutoModelForCausalLM.from_pretrained(str(dense), torch_dtype=torch.float16)
    with torch.inference_mode():
        logits = loaded(torch.tensor([[1, 3, 5, 7]])).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()


def test_paro_dense_export_resume_keeps_the_same_tensors(tmp_path):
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
