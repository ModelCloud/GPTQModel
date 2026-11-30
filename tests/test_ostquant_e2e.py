# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end OSTQuant quantize/save check on a tiny Llama model."""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.quantization.config import METHOD, OstQuantConfig


_CALIBRATION_TEXTS = [
    "tiny ost calibration sample one with enough tokens to survive minimum length filtering",
    "tiny ost calibration sample two exercising the transform and gptq path",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
] * 2


def _build_tiny_llama_fixture(model_dir: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    tokenizer.train_from_iterator(_CALIBRATION_TEXTS, trainer=trainer)
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(model_dir)

    config = LlamaConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(model_dir)
    return fast_tokenizer


@pytest.mark.slow
def test_ostquant_quantize_save_and_metadata(tmp_path: Path):
    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    model_dir.mkdir()

    tokenizer = _build_tiny_llama_fixture(model_dir)
    calibration = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        )

    quantize_config = OstQuantConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        device="cpu",
        ost_steps=1,
        ost_kl_top=8,
        ost_seed=5,
    )
    model = GPTQModel.load(str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    assert model.quantized is True
    assert model.quantize_config.method == METHOD.OSTQUANT
    stats = model.ostquant_stats
    assert stats["steps"] == 1
    assert stats["neutrality_relative_error"] < quantize_config.ost_neutrality_tol

    model.save(quantized_dir)
    with open(quantized_dir / "config.json") as handle:
        saved = json.load(handle)
    quantization_config = saved["quantization_config"]
    assert quantization_config["method"] == "ostquant"
    assert quantization_config["quant_method"] == "gptq"
    assert quantization_config["meta"]["ost"]["ost_steps"] == 1
    assert quantization_config["meta"]["ost"]["ost_seed"] == 5

    encoded = tokenizer("tiny ost calibration sample", return_tensors="pt")
    with torch.inference_mode():
        logits = model.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(logits).all()

    # The exported checkpoint publishes the GPTQ packing contract but keeps the
    # OSTQuant method and schedule for provenance, and it must load and run.
    reloaded = GPTQModel.load(str(quantized_dir), device="cpu", backend=BACKEND.TORCH)
    assert reloaded.quantize_config.method == METHOD.OSTQUANT
    assert reloaded.quantize_config.ost_steps == 1
    assert reloaded.quantize_config.ost_seed == 5
    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(reloaded_logits).all()
    assert torch.allclose(reloaded_logits, logits, atol=1e-3, rtol=1e-3)
