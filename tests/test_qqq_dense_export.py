# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""QQQ checkpoints have a complete dense decoder.

``B``, ``s_group`` and ``s_channel`` describe the kernel's nibble layout, so
``dequantize_model`` can build the same ``QQQTorchLinear`` the runtime uses and
reuse its decoder. The dense weight must match the in-memory kernel weight
exactly and the non-quantized state must survive the export.
"""

import json

import pytest
import torch
from safetensors.torch import load_file
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, SaveConfig, ShardConfig
from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear
from gptqmodel.quantization import QQQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model_dequant import dequantize_model, detect_format
from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf


CALIBRATION = [
    {"input_ids": [1, 3, 5, 7, 9, 11, 13, 15], "attention_mask": [1] * 8}
] * 4


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path = tmp_path_factory.mktemp("qqq_dense_source")
    config = AutoConfig.for_model(
        "llama",
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval().half()
    model.save_pretrained(path)
    save_tokenizer(path)
    return path


def _published_key(name):
    return default_checkpoint_leaf(default_checkpoint_attn_key(name))


def _kernel_state(model):
    weights = {}
    biases = {}
    for name, module in model.model.named_modules():
        if isinstance(module, QQQTorchLinear):
            plane, channel = module._dequantize_weight_for_torch()
            weights[_published_key(name + ".weight")] = (
                (plane * channel.reshape(1, -1)).t().contiguous()
            )
            if module.bias is not None:
                biases[_published_key(name + ".bias")] = module.bias.detach().clone()
    return weights, biases


def _read_dense(path):
    state = {}
    for shard in sorted(path.glob("*.safetensors")):
        state.update(load_file(str(shard)))
    return state


def _quantize(source, group_size, dtype=torch.float16):
    config = QQQConfig(
        bits=4, group_size=group_size, sym=True, desc_act=False, placement=PlacementConfig(device="cpu")
    )
    model = GPTQModel.load(
        str(source), quantization=config, dtypes=DtypeConfig(compute=dtype), backend=BACKEND.TORCH
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    return model


@pytest.mark.parametrize("group_size", [128, -1], ids=["grouped", "channelwise"])
@pytest.mark.parametrize("sharded", [False, True], ids=["single", "sharded"])
def test_qqq_dense_export_matches_the_kernel_weight(
    source, tmp_path, group_size, sharded
):
    model = _quantize(source, group_size)
    expected, _ = _kernel_state(model)

    checkpoint = tmp_path / "checkpoint"
    shard = ShardConfig(layout="flat", max_shard_size="2KB") if sharded else None
    model.save(dst=checkpoint, config=SaveConfig(shard=shard))
    assert detect_format(checkpoint, json.loads((checkpoint / "config.json").read_text())) == "qqq"

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")

    state = {}
    for shard in sorted(dense.glob("*.safetensors")):
        state.update(load_file(str(shard)))
    for name, weight in expected.items():
        assert torch.equal(state[name], weight), name
    assert "model.embed_tokens.weight" in state
    assert "lm_head.weight" in state
    assert "quantization_config" not in json.loads((dense / "config.json").read_text())


def test_qqq_dense_export_loads_as_a_transformers_model(source, tmp_path):
    model = _quantize(source, 128)
    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)

    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float16, device="cpu")

    loaded, loading_info = AutoModelForCausalLM.from_pretrained(
        str(dense), dtype=torch.float16, output_loading_info=True
    )
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    with torch.inference_mode():
        logits = loaded(torch.tensor([[1, 3, 5, 7]])).logits
    assert logits.shape == (1, 4, 64)
    assert torch.isfinite(logits).all()


def _source_with_bias(tmp_path):
    """A tiny decoder whose attention projections carry biases."""

    source = tmp_path / "source_bias"
    config = AutoConfig.for_model(
        "llama",
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attention_bias=True,
    )
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config).eval().half()
    model.save_pretrained(source)
    save_tokenizer(source)
    return source


def test_qqq_dense_export_preserves_biases_and_dynamic_groups(tmp_path):
    source = _source_with_bias(tmp_path)
    config = QQQConfig(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        # One layer uses the channelwise layout while the rest stay grouped.
        dynamic={"model.layers.0.self_attn.q_proj": {"group_size": -1}},
    )
    model = GPTQModel.load(
        str(source), quantization=config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH
    )
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=2, min_length=1))
    expected, biases = _kernel_state(model)
    assert biases

    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="2KB")))
    dense = tmp_path / "dense"
    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    state = _read_dense(dense)

    for name, weight in expected.items():
        assert torch.equal(state[name], weight), name
    for name, bias in biases.items():
        assert torch.equal(state[name].to(torch.float16), bias), name


def test_qqq_dense_export_resume_keeps_the_same_tensors(source, tmp_path):
    model = _quantize(source, 128)
    checkpoint = tmp_path / "checkpoint"
    model.save(dst=checkpoint)
    dense = tmp_path / "dense"

    dequantize_model(src=checkpoint, dst=dense, dtype=torch.float32, device="cpu")
    first = _read_dense(dense)
    dequantize_model(
        src=checkpoint, dst=dense, dtype=torch.float32, device="cpu", resume=True
    )
    second = _read_dense(dense)

    assert set(first) == set(second)
    for name, tensor in first.items():
        assert torch.equal(second[name], tensor), name
