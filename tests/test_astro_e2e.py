# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Whole-model validation of the Astro preprocessing option.

Quantize a tiny Llama with ``astro=AstroConfig(...)``, save it, and reload it
from disk.  The checkpoint must keep the GPTQ layout and ``meta.astro``, the
reloaded model must reproduce the in-memory quantized logits, and Astro must
change at least one packed tensor relative to a plain GPTQ run.
"""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig


_TEXT = [
    "tiny astro calibration sample one with enough tokens to survive filtering",
    "tiny astro calibration sample two exercising activation guidance",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
] * 2


def _write_tiny_llama(model_dir: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    tokenizer.train_from_iterator(_TEXT, trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast.save_pretrained(model_dir)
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
    return fast


def _calibration(tokenizer):
    rows = []
    for text in _TEXT:
        encoded = tokenizer(text, return_tensors="pt")
        rows.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
    return rows


def _quantize(model_dir: Path, output_dir: Path, astro, calibration):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel
    from gptqmodel.quantization.config import QuantizeConfig

    config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        act_group_aware=False,
        astro=astro,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(
        str(model_dir),
        quantization=config,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    model.save(output_dir)
    return model


@pytest.mark.slow
def test_astro_model_quantize_save_reload_inference(tmp_path: Path):
    from safetensors.torch import load_file

    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization import AstroConfig

    model_dir = tmp_path / "native"
    gptq_dir = tmp_path / "gptq"
    astro_dir = tmp_path / "astro"
    model_dir.mkdir()

    tokenizer = _write_tiny_llama(model_dir)
    calibration = _calibration(tokenizer)
    _quantize(model_dir, gptq_dir, None, calibration)

    astro_config = AstroConfig(beta=0.5, iterations=3, dtype="float64", device="cpu")
    model = _quantize(model_dir, astro_dir, astro_config, calibration)

    encoded = tokenizer("tiny astro calibration sample", return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    model.model.eval()
    with torch.inference_mode():
        ref_logits = model.model(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits.float()
    ref_generate = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=8,
        do_sample=False,
    )
    del model

    with open(astro_dir / "config.json") as handle:
        saved = json.load(handle)
    quantization_config = saved["quantization_config"]
    assert quantization_config["quant_method"] == "gptq"
    assert quantization_config["meta"]["astro"] == astro_config.meta_payload()

    gptq_tensors = load_file(str(gptq_dir / "model.safetensors"))
    astro_tensors = load_file(str(astro_dir / "model.safetensors"))
    assert gptq_tensors.keys() == astro_tensors.keys()
    for key, tensor in gptq_tensors.items():
        assert astro_tensors[key].shape == tensor.shape
        assert astro_tensors[key].dtype == tensor.dtype
    assert any(
        not torch.equal(tensor, astro_tensors[key])
        for key, tensor in gptq_tensors.items()
    )

    reloaded = GPTQModel.load(
        str(astro_dir), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16)
    )
    assert isinstance(reloaded.quantize_config.astro, AstroConfig)
    assert reloaded.quantize_config.astro == astro_config
    reloaded.model.eval()
    with torch.inference_mode():
        reload_logits = reloaded.model(
            input_ids=input_ids, attention_mask=attention_mask
        ).logits.float()
    assert torch.allclose(reload_logits, ref_logits, atol=2e-3, rtol=0)
    reload_generate = reloaded.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=8,
        do_sample=False,
    )
    assert torch.equal(reload_generate, ref_generate)
