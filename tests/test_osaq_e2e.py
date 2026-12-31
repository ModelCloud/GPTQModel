# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end validation of OSAQ on GPTQ and AWQ checkpoints.

Quantize a tiny Llama with ``osaq=OSAQConfig(...)``, save it, and reload it
from disk. The checkpoint keeps the base method layout and records the nested
configuration under ``meta.osaq``. The corrected weight must change at least
one packed tensor relative to the base run, and reloaded logits must match the
in-memory quantized model.
"""

import json
import shutil
import uuid
from pathlib import Path

import pytest
import torch

from gptqmodel import OffloadConfig


_CALIBRATION_TEXTS = [
    "tiny osaq calibration sample one with enough tokens to survive minimum length filtering",
    "tiny osaq calibration sample two exercising outlier self absorption",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
] * 2

_PROMPT = "tiny osaq calibration sample"


def _artifact_root() -> Path:
    root = Path(__file__).resolve().parents[1] / ".test-artifacts" / "osaq-e2e"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def model_workdir():
    path = _artifact_root() / f"case-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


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
    model_dir.mkdir(parents=True, exist_ok=True)
    fast_tokenizer.save_pretrained(model_dir)

    config = LlamaConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.save_pretrained(model_dir)
    return fast_tokenizer


def _calibration(tokenizer):
    calibration = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            }
        )
    return calibration


def _quantize(model_dir: Path, output_dir: Path, quant_config, calibration, backend):
    from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel

    model = GPTQModel.load(
        str(model_dir),
        quantization=quant_config,
        backend=backend,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=backend,
    )
    model.save(output_dir)
    return model


def _packed_tensors(path: Path):
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


def _logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    model.model.eval()
    with torch.inference_mode():
        return model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).logits.float()


def _assert_no_dense_weight_buffers(model):
    state = model.model.state_dict()
    found = 0
    for name, module in model.model.named_modules():
        if not hasattr(module, "qweight") and not hasattr(module, "scales"):
            continue
        found += 1
        parameters = {param for param, _ in module.named_parameters(recurse=False)}
        buffers = {buffer for buffer, _ in module.named_buffers(recurse=False)}
        assert "weight" not in parameters, f"{name} keeps a dense weight parameter"
        assert "weight" not in buffers, f"{name} keeps a dense weight buffer"
        assert f"{name}.weight" not in state, f"{name}.weight persisted in state_dict"
    assert found > 0, "fixture produced no quantized linear modules"


def _assert_payload_matches_baseline(base_dir: Path, osaq_dir: Path):
    base_tensors = _packed_tensors(base_dir)
    osaq_tensors = _packed_tensors(osaq_dir)
    assert set(base_tensors) == set(osaq_tensors)
    for key, tensor in base_tensors.items():
        assert osaq_tensors[key].shape == tensor.shape, key
        assert osaq_tensors[key].dtype == tensor.dtype, key
    assert any(
        not torch.equal(base_tensors[key], osaq_tensors[key])
        for key in base_tensors
        if key.endswith((".qweight", ".scales", ".qzeros", ".g_idx"))
    ), "OSAQ produced the same packed codes as the baseline on the same fixture"


def _read_quantization_config(directory: Path) -> dict:
    with open(directory / "config.json") as handle:
        return json.load(handle)["quantization_config"]


def _osaq_config():
    from gptqmodel.quantization.config import OSAQConfig

    return OSAQConfig(
        gamma=0.1,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
        dtype="float64",
        device="cpu",
    )


@pytest.mark.slow
def test_osaq_gptq_model_quantize_save_reload_inference(model_workdir: Path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization.config import GPTQConfig

    model_dir = model_workdir / "native"
    base_dir = model_workdir / "gptq"
    osaq_dir = model_workdir / "gptq_osaq"
    tokenizer = _build_tiny_llama_fixture(model_dir)
    calibration = _calibration(tokenizer)
    osaq_config = _osaq_config()

    base_config = GPTQConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    osaq_qcfg = GPTQConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        osaq=osaq_config,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    base_model = _quantize(model_dir, base_dir, base_config, calibration, BACKEND.TORCH)
    _assert_no_dense_weight_buffers(base_model)
    del base_model

    model = _quantize(model_dir, osaq_dir, osaq_qcfg, calibration, BACKEND.TORCH)
    _assert_no_dense_weight_buffers(model)

    encoded = tokenizer(_PROMPT, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    ref_logits = _logits(model, input_ids, attention_mask)
    del model

    base_quantization = _read_quantization_config(base_dir)
    assert "osaq" not in base_quantization["meta"]
    quantization_config = _read_quantization_config(osaq_dir)
    assert quantization_config["quant_method"] == "gptq"
    assert quantization_config["meta"]["osaq"] == osaq_config.meta_payload()

    _assert_payload_matches_baseline(base_dir, osaq_dir)

    reloaded = GPTQModel.load(
        str(osaq_dir),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    assert isinstance(reloaded.quantize_config.osaq, type(osaq_config))
    assert reloaded.quantize_config.osaq == osaq_config
    _assert_no_dense_weight_buffers(reloaded)

    reload_logits = _logits(reloaded, input_ids, attention_mask)
    assert torch.allclose(reload_logits, ref_logits, atol=2e-3, rtol=0), (
        "reloaded OSAQ GPTQ logits diverge from the in-memory quantized model "
        f"(max diff {(reload_logits - ref_logits).abs().max().item():.3e})"
    )


@pytest.mark.slow
def test_osaq_awq_model_quantize_save_reload_inference(model_workdir: Path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization.config import FORMAT, AWQConfig

    model_dir = model_workdir / "native"
    base_dir = model_workdir / "awq"
    osaq_dir = model_workdir / "awq_osaq"
    tokenizer = _build_tiny_llama_fixture(model_dir)
    calibration = _calibration(tokenizer)
    osaq_config = _osaq_config()

    base_config = AWQConfig(
        bits=4,
        group_size=32,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    osaq_qcfg = AWQConfig(
        bits=4,
        group_size=32,
        format=FORMAT.GEMM,
        osaq=osaq_config,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    base_model = _quantize(model_dir, base_dir, base_config, calibration, BACKEND.TORCH)
    _assert_no_dense_weight_buffers(base_model)
    del base_model

    model = _quantize(model_dir, osaq_dir, osaq_qcfg, calibration, BACKEND.TORCH)
    _assert_no_dense_weight_buffers(model)

    encoded = tokenizer(_PROMPT, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    ref_logits = _logits(model, input_ids, attention_mask)
    del model

    base_quantization = _read_quantization_config(base_dir)
    assert "osaq" not in base_quantization["meta"]
    quantization_config = _read_quantization_config(osaq_dir)
    assert quantization_config["quant_method"] == "awq"
    assert quantization_config["meta"]["osaq"] == osaq_config.meta_payload()

    _assert_payload_matches_baseline(base_dir, osaq_dir)

    reloaded = GPTQModel.load(
        str(osaq_dir),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    assert isinstance(reloaded.quantize_config.osaq, type(osaq_config))
    assert reloaded.quantize_config.osaq == osaq_config
    _assert_no_dense_weight_buffers(reloaded)

    reload_logits = _logits(reloaded, input_ids, attention_mask)
    assert torch.allclose(reload_logits, ref_logits, atol=2e-3, rtol=0), (
        "reloaded OSAQ AWQ logits diverge from the in-memory quantized model "
        f"(max diff {(reload_logits - ref_logits).abs().max().item():.3e})"
    )
