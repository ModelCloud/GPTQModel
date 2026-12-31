# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Re-saving a loaded quantized model must preserve non-quantized BF16 tensors."""

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, PlacementConfig
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.utils.loading import get_config_dtype


def _bf16_bits(tensor):
    return tensor.contiguous().view(torch.uint16).cpu()


def _save_tokenizer(directory):
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    specials = ["<unk>", "<pad>", "<bos>", "<eos>"]
    tokenizer.train_from_iterator(
        ["tiny calibration text", "another dtype round trip"],
        trainer=trainers.WordLevelTrainer(
            special_tokens=specials,
            vocab_size=64,
        ),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    ).save_pretrained(directory)


def test_loaded_quantized_resave_preserves_bf16_non_quantized_bits(tmp_path):
    source_dir = tmp_path / "source"
    quantized_dir = tmp_path / "quantized"
    resaved_dir = tmp_path / "resaved"
    source_dir.mkdir()

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        dtype=torch.bfloat16,
        attention_bias=True,
        mlp_bias=True,
    )
    source = LlamaForCausalLM(config).to(dtype=torch.bfloat16)
    # A finite BF16 value above the FP16 range plus a subnormal-sized value.
    # The re-save rebuild used to register quantized-module biases as FP16, so
    # these became [inf, 2.98e-07, -inf] after the round trip.
    extreme_bias = torch.tensor([99840.0, 3e-7, -70144.0], dtype=torch.bfloat16)
    with torch.no_grad():
        source.model.norm.weight.fill_(70144.0)
        source.model.layers[0].input_layernorm.weight.fill_(9.98e-7)
        for name, parameter in source.named_parameters():
            if name.endswith("bias"):
                flat = parameter.view(-1)
                count = min(flat.numel(), extreme_bias.numel())
                flat[:count].copy_(extreme_bias[:count].to(flat.dtype))
    source.save_pretrained(source_dir)
    _save_tokenizer(source_dir)

    runtime_projections = {
        "q_proj": "q",
        "k_proj": "k",
        "v_proj": "v",
        "o_proj": "out",
        "gate_proj": "gate",
        "up_proj": "up",
        "down_proj": "down",
    }
    expected = {
        "norm": _bf16_bits(source.model.norm.weight),
        "input_layernorm": _bf16_bits(source.model.layers[0].input_layernorm.weight),
        "bias": {
            ".".join(runtime_projections.get(part, part) for part in name.split(".")): _bf16_bits(parameter)
            for name, parameter in source.named_parameters()
            if name.endswith("bias")
        },
    }
    assert len(expected["bias"]) == 7

    qcfg = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(
        str(source_dir),
        quantization=qcfg,
        backend=BACKEND.TORCH,
    )
    model.quantize(
        CalibrationConfig(
            dataset=[
            {
                "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
                "attention_mask": torch.ones((1, 8), dtype=torch.long),
            }
        ],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    model.save(str(quantized_dir))
    del model

    loaded = GPTQModel.load(
        str(quantized_dir),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
    )
    loaded.save(str(resaved_dir))
    del loaded

    resaved = GPTQModel.load(
        str(resaved_dir),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
    )
    assert get_config_dtype(resaved.model.config) is torch.bfloat16
    assert resaved.model.model.norm.weight.dtype is torch.bfloat16
    assert (
        resaved.model.model.layers[0].input_layernorm.weight.dtype
        is torch.bfloat16
    )
    assert torch.equal(
        _bf16_bits(resaved.model.model.norm.weight),
        expected["norm"],
    )
    assert torch.equal(
        _bf16_bits(resaved.model.model.layers[0].input_layernorm.weight),
        expected["input_layernorm"],
    )
    resaved_biases = {
        name: buffer
        for name, buffer in resaved.model.named_buffers()
        if name.endswith("bias")
    }
    assert set(resaved_biases) == set(expected["bias"])
    for name, expected_bits in expected["bias"].items():
        buffer = resaved_biases[name]
        assert buffer.dtype is torch.bfloat16, name
        assert torch.equal(_bf16_bits(buffer), expected_bits), name
