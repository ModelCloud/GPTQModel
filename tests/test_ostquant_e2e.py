# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end OSTQuant quantize and save checks on tiny Llama and Qwen2 models."""

import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.models import base as model_base
from gptqmodel.quantization import ost
from gptqmodel.quantization.config import METHOD, OstQuantConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


_CALIBRATION_TEXTS = [
    "tiny ost calibration sample one with enough tokens to survive minimum length filtering",
    "tiny ost calibration sample two exercising the transform and gptq path",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
] * 2


def _build_tiny_fixture(model_dir: Path, model_type: str):
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    write_tiny_tokenizer(model_dir, texts=_CALIBRATION_TEXTS)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)

    config_class, model_class = {
        "llama": (LlamaConfig, LlamaForCausalLM),
        "qwen2": (Qwen2Config, Qwen2ForCausalLM),
    }[model_type]
    config = config_class(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=model_type == "qwen2",
    )
    torch.manual_seed(0)
    model = model_class(config)
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(0.5, 1.5, config.hidden_size))
    model.save_pretrained(model_dir)
    return tokenizer


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model_type", "grad_context", "quantize_head"),
    [
        pytest.param("llama", nullcontext, False, id="grad"),
        pytest.param("llama", torch.no_grad, False, id="no_grad"),
        pytest.param("llama", torch.inference_mode, False, id="inference_mode"),
        pytest.param("qwen2", nullcontext, False, id="tied_qwen2"),
        pytest.param("qwen2", nullcontext, True, id="quantized_head"),
    ],
)
def test_ostquant_quantize_save_and_metadata(tmp_path: Path, monkeypatch, model_type, grad_context, quantize_head):
    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    model_dir.mkdir()

    tokenizer = _build_tiny_fixture(model_dir, model_type)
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
        lm_head=quantize_head,
        device="cpu",
        ost_steps=1,
        ost_kl_top=8,
        ost_seed=5,
    )
    model = GPTQModel.load(str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH)
    if model_type == "qwen2":
        assert model.model.get_input_embeddings().weight is model.model.get_output_embeddings().weight

    # Observe policy placement while leaving the actual training and GPTQ run in place.
    deterministic_blas = False
    original_blas_context = model_base.quant_blas_backend
    original_apply = ost.apply_ostquant

    @contextmanager
    def observe_blas_context(*, deterministic):
        nonlocal deterministic_blas
        with original_blas_context(deterministic=deterministic):
            deterministic_blas = deterministic
            try:
                yield
            finally:
                deterministic_blas = False

    def check_ost_blas_context(owner, batches):
        assert deterministic_blas, "OSTQuant training ran outside the deterministic BLAS scope"
        return original_apply(owner, batches)

    monkeypatch.setattr(model_base, "quant_blas_backend", observe_blas_context)
    monkeypatch.setattr(ost, "apply_ostquant", check_ost_blas_context)
    with grad_context():
        model.quantize(
            CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )

    assert model.quantized is True
    assert model.quantize_config.method == METHOD.OSTQUANT
    stats = model.ostquant_stats
    assert stats["steps"] == 1
    assert stats["neutrality_relative_error"] < quantize_config.ost_neutrality_tol

    if quantize_head:
        assert model.model.lm_head.bits == quantize_config.bits
        assert model.model.lm_head.group_size == quantize_config.group_size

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
    if model_type == "qwen2":
        assert reloaded.model.config.tie_word_embeddings is False
    if quantize_head:
        assert reloaded.model.lm_head.bits == quantize_config.bits
        assert reloaded.model.lm_head.group_size == quantize_config.group_size
        assert torch.equal(reloaded.model.lm_head.qweight, model.model.lm_head.qweight)
    elif model_type == "qwen2":
        reloaded_head = reloaded.model.get_output_embeddings().weight
        assert reloaded_head is not reloaded.model.get_input_embeddings().weight
        torch.testing.assert_close(reloaded_head, model.model.get_output_embeddings().weight, rtol=0, atol=0)
    assert reloaded.quantize_config.method == METHOD.OSTQUANT
    assert reloaded.quantize_config.ost_steps == 1
    assert reloaded.quantize_config.ost_seed == 5
    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(reloaded_logits).all()
    assert torch.allclose(reloaded_logits, logits, atol=1e-3, rtol=1e-3)


@pytest.mark.slow
def test_ostquant_bf16_documented_path_quantizes_and_saves(tmp_path: Path):
    """The docs load with ``dtype=torch.bfloat16``; that path must pass.

    The bf16 neutrality budget is the epsilon-scaled one, so this is the
    user-facing half of the regression: the same load/quantize/save flow the
    documentation shows.
    """

    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    model_dir.mkdir()

    tokenizer = _build_tiny_fixture(model_dir, "qwen2")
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
    model = GPTQModel.load(
        str(model_dir),
        quantize_config=quantize_config,
        backend=BACKEND.TORCH,
        dtype=torch.bfloat16,
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    assert model.quantized is True
    stats = model.ostquant_stats
    assert stats["neutrality_relative_error"] < 8.0 * quantize_config.ost_neutrality_tol

    model.save(quantized_dir)
    reloaded = GPTQModel.load(str(quantized_dir), device="cpu", backend=BACKEND.TORCH)
    assert reloaded.quantize_config.method == METHOD.OSTQUANT
    encoded = tokenizer("tiny ost calibration sample", return_tensors="pt")
    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(reloaded_logits).all()


@pytest.mark.slow
def test_ostquant_mse_grid_quantizes_saves_and_reloads(tmp_path: Path):
    """The shared shrink-grid search must survive the public quantize/save path."""

    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    model_dir.mkdir()

    tokenizer = _build_tiny_fixture(model_dir, "llama")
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
        mse={"norm": 2.4, "grid_budget": "4K"},
    )
    model = GPTQModel.load(str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH)
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    assert model.quantized is True
    assert model.quantize_config.mse.norm == pytest.approx(2.4)

    model.save(quantized_dir)
    with open(quantized_dir / "config.json") as handle:
        saved = json.load(handle)
    assert saved["quantization_config"]["meta"]["mse"] == {"norm": 2.4, "grid_budget": 4096}

    reloaded = GPTQModel.load(str(quantized_dir), device="cpu", backend=BACKEND.TORCH)
    assert reloaded.quantize_config.method == METHOD.OSTQUANT
    assert reloaded.quantize_config.mse == quantize_config.mse
    encoded = tokenizer("tiny ost calibration sample", return_tensors="pt")
    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(reloaded_logits).all()
