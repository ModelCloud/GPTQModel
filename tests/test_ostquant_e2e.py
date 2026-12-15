# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end OSTQuant quantize and save checks on tiny Llama and Qwen2 models."""

import json
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.models import base as model_base
from gptqmodel.quantization import ost
from gptqmodel.quantization.config import METHOD, OstQuantConfig
from gptqmodel.quantization.ost.stage import staged_checkpoint_path
from gptqmodel.utils.tied_weights import lm_head_is_tied
from tests.tiny_tokenizer import write_tiny_tokenizer


_CALIBRATION_TEXTS = [
    "tiny ost calibration sample one with enough tokens to survive minimum length filtering",
    "tiny ost calibration sample two exercising the transform and gptq path",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
] * 2


def _build_tiny_fixture(model_dir: Path, model_type: str, *, tie_word_embeddings=None):
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    if tie_word_embeddings is None:
        tie_word_embeddings = model_type == "qwen2"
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
        tie_word_embeddings=tie_word_embeddings,
    )
    torch.manual_seed(0)
    model = model_class(config)
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(0.5, 1.5, config.hidden_size))
    model.save_pretrained(model_dir)
    return tokenizer


def _output_head_is_independent(model) -> bool:
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is input_embeddings:
        return False
    input_weight = getattr(input_embeddings, "weight", None)
    output_weight = getattr(output_embeddings, "weight", None)
    if not (torch.is_tensor(input_weight) and torch.is_tensor(output_weight)):
        return True
    if input_weight is output_weight:
        return False
    if input_weight.is_meta or output_weight.is_meta:
        return True
    try:
        return not (
            input_weight.untyped_storage().data_ptr()
            == output_weight.untyped_storage().data_ptr()
            and input_weight.data_ptr() == output_weight.data_ptr()
        )
    except Exception:
        return True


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
@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
@pytest.mark.parametrize(
    "quantize_head",
    [pytest.param(False, id="dense_head"), pytest.param(True, id="quantized_head")],
)
def test_ostquant_tied_embeddings_fuse_save_and_reload(
    tmp_path: Path, model_type, quantize_head
):
    """OSTQuant separates a tied head and persists the untied result."""

    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    model_dir.mkdir()

    tokenizer = _build_tiny_fixture(
        model_dir, model_type, tie_word_embeddings=True
    )
    calibration = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        )
    encoded = tokenizer("tiny ost calibration sample", return_tensors="pt")

    dense = GPTQModel.load(str(model_dir), backend=BACKEND.TORCH, device="cpu")
    with torch.inference_mode():
        dense_logits = dense.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits.float()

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
    model = GPTQModel.load(
        str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH
    )
    assert (
        model.model.get_input_embeddings().weight
        is model.model.get_output_embeddings().weight
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    assert model.quantized is True
    assert model.model.config.tie_word_embeddings is False
    assert lm_head_is_tied(model.model) is False
    assert _output_head_is_independent(model.model)
    assert torch.equal(
        model.model.model.norm.weight,
        torch.ones_like(model.model.model.norm.weight),
    )
    if quantize_head:
        assert model.model.lm_head.bits == quantize_config.bits
        assert model.model.lm_head.group_size == quantize_config.group_size
    else:
        assert torch.is_tensor(model.model.get_output_embeddings().weight)
        assert not torch.equal(
            model.model.get_output_embeddings().weight,
            model.model.get_input_embeddings().weight,
        )

    with torch.inference_mode():
        logits = model.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits.float()
    assert torch.isfinite(logits).all()
    relative = ((logits - dense_logits).norm() / dense_logits.norm()).item()
    assert relative < 0.15, f"quantized logits drifted from dense baseline: {relative:.3e}"

    model.save(quantized_dir)
    with open(quantized_dir / "config.json") as handle:
        saved = json.load(handle)
    assert saved["tie_word_embeddings"] is False

    reloaded = GPTQModel.load(str(quantized_dir), device="cpu", backend=BACKEND.TORCH)
    assert reloaded.model.config.tie_word_embeddings is False
    assert _output_head_is_independent(reloaded.model)
    if quantize_head:
        assert reloaded.model.lm_head.bits == quantize_config.bits
        assert reloaded.model.lm_head.group_size == quantize_config.group_size
        assert torch.equal(reloaded.model.lm_head.qweight, model.model.lm_head.qweight)
    else:
        torch.testing.assert_close(
            reloaded.model.get_output_embeddings().weight,
            model.model.get_output_embeddings().weight,
            rtol=0,
            atol=0,
        )
    with torch.inference_mode():
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits.float()
    assert torch.isfinite(reloaded_logits).all()
    torch.testing.assert_close(reloaded_logits, logits, atol=1e-3, rtol=1e-3)
    reloaded_relative = (
        (reloaded_logits - dense_logits).norm() / dense_logits.norm()
    ).item()
    assert reloaded_relative < 0.15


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
        CalibrationConfig(dataset=calibration, batch_size=3, min_length=1),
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


def _calibration_rows(tokenizer):
    rows = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        rows.append(
            {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        )
    return rows


@pytest.mark.slow
@pytest.mark.parametrize("model_type", ["llama", "qwen2"])
def test_ostquant_staged_fused_checkpoint_quantizes_saves_and_reloads(
    tmp_path: Path, model_type: str
):
    """The staged shell must feed the GPTQ loop, save and reload."""

    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    model_dir.mkdir()

    tokenizer = _build_tiny_fixture(model_dir, model_type)
    calibration = _calibration_rows(tokenizer)
    quantize_config = OstQuantConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        device="cpu",
        ost_steps=1,
        ost_kl_top=8,
        ost_seed=5,
        ost_stage_fused_checkpoint=True,
    )
    model = GPTQModel.load(
        str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH
    )

    materialized_paths = []
    original_materialize = model.shell_module_materialize

    def record_materialize(*args, **kwargs):
        materialized_paths.append(kwargs.get("module_path"))
        return original_materialize(*args, **kwargs)

    model.shell_module_materialize = record_materialize
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    assert model.quantized is True
    assert model.ostquant_stats["staged_fused_checkpoint"] is True
    # The staged shell is consumed by the ordinary layer loop, not by a
    # whole-model forward.
    assert "model.layers.0" in materialized_paths
    # The temporary checkpoint is released once the loop materializes every
    # module, and the in-session model no longer depends on it.
    assert model.checkpoint_source is None
    assert staged_checkpoint_path(model) is None
    if model_type == "qwen2":
        # Fusion separates the tied embedding and head; the staged checkpoint
        # must preserve that split instead of re-tying the shell from config.
        assert (
            model.model.get_input_embeddings().weight
            is not model.model.get_output_embeddings().weight
        )

    model.save(quantized_dir)
    reloaded = GPTQModel.load(
        str(quantized_dir), device="cpu", backend=BACKEND.TORCH
    )
    assert reloaded.quantize_config.method == METHOD.OSTQUANT
    encoded = tokenizer("tiny ost calibration sample", return_tensors="pt")
    with torch.inference_mode():
        logits = model.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(logits).all()
    assert torch.allclose(logits, reloaded_logits, atol=1e-3, rtol=1e-3)


@pytest.mark.slow
def test_ostquant_staged_fused_checkpoint_preserves_quantized_tensors(tmp_path: Path):
    """Reloading the fused checkpoint must not change the GPTQ solve."""

    model_dir = tmp_path / "native"
    model_dir.mkdir()
    tokenizer = _build_tiny_fixture(model_dir, "llama")
    calibration = _calibration_rows(tokenizer)

    def quantize(stage: bool):
        quantize_config = OstQuantConfig(
            bits=4,
            group_size=16,
            desc_act=False,
            device="cpu",
            ost_steps=0,
            ost_womi=True,
            ost_seed=5,
            ost_stage_fused_checkpoint=stage,
        )
        model = GPTQModel.load(
            str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH
        )
        model.quantize(
            CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )
        assert model.ostquant_stats["staged_fused_checkpoint"] is stage
        return model

    direct = quantize(False)
    staged = quantize(True)
    direct_state = direct.model.state_dict()
    staged_state = staged.model.state_dict()
    assert set(direct_state) == set(staged_state)
    for name, direct_tensor in direct_state.items():
        staged_tensor = staged_state[name]
        if torch.is_tensor(direct_tensor):
            assert torch.equal(staged_tensor, direct_tensor), name


def test_ostquant_staging_failure_keeps_the_fused_model(tmp_path: Path, monkeypatch):
    """A failed staging write is an optimization miss, not a failed run."""

    model_dir = tmp_path / "native"
    model_dir.mkdir()
    tokenizer = _build_tiny_fixture(model_dir, "llama")
    quantize_config = OstQuantConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        device="cpu",
        ost_steps=0,
        ost_womi=False,
        ost_stage_fused_checkpoint=True,
    )
    model = GPTQModel.load(
        str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH
    )

    def fail_save(*args, **kwargs):
        raise RuntimeError("injected staging failure")

    monkeypatch.setattr(model.model, "save_pretrained", fail_save)
    encoded = tokenizer("tiny ost calibration sample", return_tensors="pt")
    batch = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "use_cache": False,
    }
    stats = ost.apply_ostquant(model, [batch])

    assert stats["staged_fused_checkpoint"] is False
    assert model.checkpoint_source is None
    assert all(not parameter.is_meta for parameter in model.model.parameters())
    with torch.inference_mode():
        logits = model.model(**batch).logits
    assert torch.isfinite(logits).all()


def test_ostquant_release_keeps_a_checkpoint_with_meta_tensors(tmp_path: Path):
    """A partially materialized model must keep its staged checkpoint."""

    from gptqmodel.quantization.ost.stage import (
        StagedFusedCheckpoint,
        release_staged_checkpoint,
    )

    class _Owner:
        pass

    owner = _Owner()
    owner.model = torch.nn.Linear(2, 2, device="meta")
    source = object()
    directory = tempfile.TemporaryDirectory(prefix="ost-release-", dir=tmp_path)
    owner.checkpoint_source = source
    owner._ost_staged_checkpoint = StagedFusedCheckpoint(
        directory=directory, source=source
    )
    staged_path = directory.name

    assert release_staged_checkpoint(owner) is False
    assert Path(staged_path).is_dir()
    assert owner.checkpoint_source is source

    owner.model = torch.nn.Linear(2, 2)
    assert release_staged_checkpoint(owner) is True
    assert not Path(staged_path).exists()
    assert owner.checkpoint_source is None
    assert owner._ost_staged_checkpoint is None


@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA/ROCm device"
)
def test_ostquant_staged_fused_checkpoint_on_accelerator(tmp_path: Path):
    """The fused checkpoint may be written from and staged back onto an accelerator."""

    model_dir = tmp_path / "native"
    quantized_dir = tmp_path / "quantized"
    model_dir.mkdir()

    tokenizer = _build_tiny_fixture(model_dir, "llama")
    calibration = _calibration_rows(tokenizer)
    quantize_config = OstQuantConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        device="cuda:0",
        ost_steps=0,
        ost_womi=True,
        ost_seed=5,
        ost_stage_fused_checkpoint=True,
    )
    model = GPTQModel.load(
        str(model_dir), quantize_config=quantize_config, backend=BACKEND.TORCH
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )

    assert model.ostquant_stats["staged_fused_checkpoint"] is True
    assert model.checkpoint_source is None
    assert staged_checkpoint_path(model) is None

    model.save(quantized_dir)
    reloaded = GPTQModel.load(
        str(quantized_dir), device="cpu", backend=BACKEND.TORCH
    )
    encoded = tokenizer("tiny ost calibration sample", return_tensors="pt")
    with torch.inference_mode():
        logits = model.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
        reloaded_logits = reloaded.model(
            input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]
        ).logits
    assert torch.isfinite(logits).all()
    assert torch.allclose(logits, reloaded_logits, atol=1e-3, rtol=1e-3)
