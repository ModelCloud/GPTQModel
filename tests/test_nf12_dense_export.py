# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""NF12 checkpoints decode exactly to their dense BF16 source.

NF12 is a lossless 12-bit encoding of BF16 weights. The packed matrix is
``[out_features, in_features * 3 // 2]``, so the decoder can recover both
dimensions without metadata; rebuilding an ``NF12Linear`` and calling its
``dequantize_weight`` keeps the tiled layout and escape table in one owner.
"""

import json

import pytest
import torch
from safetensors.torch import load_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, SaveConfig, ShardConfig
from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.quantization import NF12Config
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model_dequant import dequantize_model, detect_format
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
    model = GPTQModel.load(
        str(source),
        quantization=NF12Config(bits=12, placement=PlacementConfig(device="cpu")),
        dtypes=DtypeConfig(compute=torch.float16),
        backend=BACKEND.NF12,
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    return model


def _published_key(name):
    return default_checkpoint_leaf(default_checkpoint_attn_key(name))


def _kernel_state(model):
    weights, biases = {}, {}
    for name, module in model.model.named_modules():
        if isinstance(module, NF12Linear):
            weights[_published_key(name + ".weight")] = module.dequantize_weight(dtype=torch.float32)
            if module.bias is not None:
                biases[_published_key(name + ".bias")] = module.bias.detach().clone()
    return weights, biases


def _read_dense(path):
    state = {}
    for shard in sorted(path.glob("*.safetensors")):
        state.update(load_file(str(shard)))
    return state


@pytest.mark.parametrize("sharded", [False, True], ids=["single", "sharded"])
def test_nf12_dense_export_matches_the_codec_weight(tmp_path, sharded):
    model = _quantize(_source(tmp_path))
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    shard = ShardConfig(layout="flat", max_shard_size="2KB") if sharded else None
    model.save(dst=checkpoint, config=SaveConfig(shard=shard))
    assert detect_format(checkpoint, json.loads((checkpoint / "config.json").read_text())) == "nf12"

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)

    for name, weight in expected.items():
        assert torch.equal(state[name], weight), name
    assert "model.embed_tokens.weight" in state
    assert "model.token_embedding.weight" not in state
    assert "quantization_config" not in json.loads((dense / "config.json").read_text())


def test_nf12_dense_export_preserves_bias_and_loads_in_transformers(tmp_path):
    model = _quantize(_source(tmp_path, bias=True))
    expected, biases = _kernel_state(model)
    assert biases

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2KB")))
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float16, device="cpu")

    state = _read_dense(dense)
    for name, weight in expected.items():
        assert torch.equal(state[name].to(torch.float32), weight), name
    for name, bias in biases.items():
        assert torch.equal(state[name].to(torch.float16), bias), name

    loaded, loading_info = AutoModelForCausalLM.from_pretrained(
        str(dense), dtype=torch.float16, output_loading_info=True
    )
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    loaded_state = loaded.state_dict()
    for name, weight in expected.items():
        assert torch.equal(loaded_state[name].to(torch.float32), weight), name
    for name, bias in biases.items():
        assert torch.equal(loaded_state[name].to(torch.float16), bias), name
    with torch.inference_mode():
        logits = loaded(torch.tensor([[1, 3, 5, 7]])).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()


def test_nf12_dense_export_resume_keeps_the_same_tensors(tmp_path):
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
