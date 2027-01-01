# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end TSGO quantization, checkpoint reload and drift checks."""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization.config import QuantizeConfig, TSGOConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


_CALIBRATION_TEXTS = [
    "tiny tsgo calibration sample one with enough tokens to survive minimum length filtering",
    "tiny tsgo calibration sample two exercising two stage grid optimization",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
    "a fourth sample gives the Hessian more than one batch of calibration tokens",
] * 2


def _build_tiny_llama_fixture(model_dir: Path, layers: int = 2):
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    write_tiny_tokenizer(model_dir, texts=_CALIBRATION_TEXTS)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
    config = LlamaConfig(
        num_hidden_layers=layers,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.save_pretrained(model_dir)
    return tokenizer


def _calibration(tokenizer):
    calibration = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        )
    return calibration


def _quantize(model_dir: Path, output_dir: Path, quant_config, calibration):
    model = GPTQModel.load(
        str(model_dir),
        quantization=quant_config,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    model.save(output_dir)
    return model


def _packed(path: Path):
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


@pytest.mark.slow
def test_tsgo_model_quantize_save_reload_and_drift(tmp_path: Path):
    source = tmp_path / "native"
    tsgo_dir = tmp_path / "tsgo"
    drift_dir = tmp_path / "tsgo-no-drift"
    gptq_dir = tmp_path / "gptq"
    source.mkdir()

    tokenizer = _build_tiny_llama_fixture(source)
    calibration = _calibration(tokenizer)

    tsgo_config = TSGOConfig(
        bits=2,
        group_size=16,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
        use_drift=True,
        beta_steps=11,
        sweeps=1,
    )
    model = _quantize(source, tsgo_dir, tsgo_config, calibration)
    assert model.quantize_config.method.value == "tsgo"
    diagnostics = getattr(model, "tsgo_diagnostics", None)
    assert diagnostics is not None
    layers = diagnostics["layers"]
    assert len(layers) > 0
    assert layers["model.layers.0.self_attn.q"]["drift_norm"] < 1e-7
    assert any(entry["drift_norm"] > 1e-4 for entry in layers.values())

    encoded = tokenizer("tiny tsgo calibration sample", return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    model.model.eval()
    with torch.inference_mode():
        ref_logits = model.model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    ref_generate = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=8,
        do_sample=False,
    )
    del model

    with open(tsgo_dir / "config.json") as handle:
        saved = json.load(handle)
    quantization_config = saved["quantization_config"]
    assert quantization_config["quant_method"] == "gptq"
    assert quantization_config["method"] == "tsgo"
    meta = quantization_config["meta"]
    assert meta["beta_steps"] == 11
    assert meta["sweeps"] == 1
    assert meta["use_drift"] is True
    assert meta["drift_device"] == "cpu"
    assert meta["literal"] is False
    assert meta["stage1"] is True and meta["stage2"] is True

    reloaded = GPTQModel.load(
        str(tsgo_dir), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16)
    )
    assert isinstance(reloaded.quantize_config, TSGOConfig)
    assert reloaded.quantize_config.beta_steps == 11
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

    # No-drift ablation changes at least one later projection.
    no_drift = _quantize(
        source,
        drift_dir,
        TSGOConfig(
            bits=2,
            group_size=16,
            desc_act=False,
            offload=OffloadConfig(enabled=False),
            placement=PlacementConfig(device="cpu"),
            use_drift=False,
            beta_steps=11,
            sweeps=1,
        ),
        calibration,
    )
    assert no_drift is not None
    with_drift_tensors = _packed(tsgo_dir)
    no_drift_tensors = _packed(drift_dir)
    assert any(
        key.endswith("qweight") and not torch.equal(with_drift_tensors[key], no_drift_tensors[key])
        for key in with_drift_tensors
    )

    # Plain GPTQ shares the layout but must not reproduce TSGO's grid.
    gptq_config = QuantizeConfig(
        bits=2,
        group_size=16,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    _quantize(source, gptq_dir, gptq_config, calibration)
    gptq_tensors = _packed(gptq_dir)
    assert set(gptq_tensors) == set(with_drift_tensors)
    assert any(
        not torch.equal(gptq_tensors[key], with_drift_tensors[key])
        for key in gptq_tensors
        if gptq_tensors[key].shape == with_drift_tensors[key].shape
    )


@pytest.mark.slow
def test_tsgo_literal_mode_roundtrip(tmp_path: Path):
    source = tmp_path / "native"
    output = tmp_path / "literal"
    source.mkdir()
    tokenizer = _build_tiny_llama_fixture(source, layers=1)
    calibration = _calibration(tokenizer)
    config = TSGOConfig(
        bits=2,
        group_size=16,
        desc_act=False,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
        literal=True,
        lm_head=True,
        sym=False,
        beta_steps=5,
        use_drift=False,
    )
    model = _quantize(source, output, config, calibration)
    encoded = tokenizer("tiny tsgo calibration sample", return_tensors="pt")
    with torch.inference_mode():
        logits = model.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(logits).all()
    del model
    reloaded = GPTQModel.load(
        str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16)
    )
    assert reloaded.quantize_config.literal is True
    assert "lm_head.qweight" in _packed(output)
