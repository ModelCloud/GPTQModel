# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""TesseraQ quantize -> save -> reload on a tiny local Llama."""

import json

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeEmbed
from gptqmodel.adapter.adapter import Lora
from gptqmodel.quantization.config import FORMAT, METHOD, TesseraQConfig


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tokenizer():
    words = (
        "[UNK]", "[PAD]", "<s>", "</s>", "A", "short", "calibration", "sentence",
        "about", "fox", "Another", "moon", ".", "runs",
    )
    inner = Tokenizer(
        models.WordLevel(vocab={word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=inner,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<s>",
        eos_token="</s>",
    )


def _packed_modules(model):
    return [
        (name, module)
        for name, module in model.model.named_modules()
        if hasattr(module, "qweight")
    ]


def _packed_state(module):
    return {
        key: tensor.detach().cpu()
        for key, tensor in module.state_dict().items()
        if key in ("qweight", "qzeros", "scales", "g_idx", "bias")
    }


def _assert_no_dense_weight_cache(model):
    for name, module in model.model.named_modules():
        if not hasattr(module, "qweight"):
            continue
        assert "weight" not in module.state_dict(), f"dense weight retained on {name}"
        assert not hasattr(module, "dequantized"), f"dense dequant retained on {name}"
        assert not hasattr(module, "_tesseraq_weight"), f"dense cache retained on {name}"


@pytest.mark.parametrize(
    ("quant_out", "bits", "checkpoint_format"),
    [(True, 2, FORMAT.GPTQ), (False, 3, FORMAT.GPTQ_V2), (True, 4, FORMAT.GPTQ)],
)
def test_tiny_llama_tesseraq_roundtrip(tmp_path, quant_out, bits, checkpoint_format):
    torch.manual_seed(41)
    source = tmp_path / "source"
    saved = tmp_path / "quantized"
    source.mkdir()
    tokenizer = _tokenizer()
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=2,
        eos_token_id=3,
        pad_token_id=1,
    )
    LlamaForCausalLM(config).save_pretrained(source)
    tokenizer.save_pretrained(source)

    qcfg = TesseraQConfig(
        bits=bits,
        format=checkpoint_format,
        group_size=16,
        rounds=2,
        thresholds=(0.8, 0.5),
        iterations=2,
        batch_size=1,
        quant_out=quant_out,
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(str(source), quantization=qcfg, placement=PlacementConfig(device=DEVICE), dtypes=DtypeConfig(compute=torch.float16))
    calibration = [
        "A short calibration sentence about a fox.",
        "Another sentence.",
    ]
    calibration_config = CalibrationConfig(dataset=calibration, batch_size=2, min_length=1)
    if quant_out:
        with pytest.raises(NotImplementedError, match="TesseraQ.*embed"):
            model.quantize(calibration_config, embed=QuantizeEmbed.OUTPUT)
    else:
        with pytest.raises(NotImplementedError, match="TesseraQ.*adapter"):
            model.quantize_config.adapter = Lora(rank=1)
            model.quantize(calibration_config)
    assert not model.quantized
    assert model.quantize_config.adapter is None
    model.quantize(calibration_config, backend=BACKEND.GPTQ_TORCH)

    assert model.quantize_config.method is METHOD.TESSERAQ
    assert model.quantize_config.quant_out is quant_out
    selected = _packed_modules(model)
    assert len(selected) == 14
    expected = {name: _packed_state(module) for name, module in selected}
    _assert_no_dense_weight_cache(model)

    model.save(str(saved))
    with open(saved / "config.json") as handle:
        saved_config = json.load(handle)["quantization_config"]
    assert saved_config["quant_method"] == "gptq"
    assert saved_config["method"] == "tesseraq"
    assert saved_config["bits"] == bits
    assert saved_config["checkpoint_format"] == checkpoint_format.value
    assert saved_config["group_size"] == 16
    meta = saved_config["meta"]
    assert meta["rounds"] == 2
    assert meta["thresholds"] == [0.8, 0.5]
    assert meta["iterations"] == 2
    assert meta["batch_size"] == 1
    assert meta["quant_out"] is quant_out
    assert meta["rounding_activation"] == "rectified"
    assert meta["harden_direction"] == "high_score"

    loaded = GPTQModel.load(
        str(saved), backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device=DEVICE), dtypes=DtypeConfig(compute=torch.float16)
    )
    assert isinstance(loaded.quantize_config, TesseraQConfig)
    assert loaded.quantize_config.method is METHOD.TESSERAQ
    assert loaded.quantize_config.bits == bits
    assert loaded.quantize_config.group_size == 16
    assert loaded.quantize_config.rounds == 2
    assert tuple(loaded.quantize_config.thresholds) == (0.8, 0.5)
    assert loaded.quantize_config.quant_out is quant_out
    _assert_no_dense_weight_cache(loaded)

    restored = _packed_modules(loaded)
    assert [name for name, _ in restored] == [name for name, _ in selected]
    for name, module in restored:
        state = _packed_state(module)
        assert state.keys() == expected[name].keys()
        for key, tensor in expected[name].items():
            torch.testing.assert_close(state[key], tensor, rtol=0, atol=0)

    ids = tokenizer("A fox runs", return_tensors="pt").input_ids.to(DEVICE)
    with torch.inference_mode():
        logits = loaded.model(input_ids=ids).logits
    assert logits.shape == (1, ids.shape[1], 32)
    assert torch.isfinite(logits).all()
