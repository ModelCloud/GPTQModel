# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end validation of DRQ code refinement on GPTQ and AWQ checkpoints.

Quantize a tiny Llama with ``drq=DRQConfig(...)``, save it, and reload it from
disk.  The checkpoint keeps the base method layout and records the nested
configuration under ``meta.drq``.  The refined packed codes differ from a
baseline run, reloaded logits match the in-memory quantized model, and no
dense weight copy survives in the quantized linear modules.
"""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import OffloadConfig


_CALIBRATION_TEXTS = [
    "tiny drq calibration sample one with enough tokens to survive minimum length filtering",
    "tiny drq calibration sample two exercising the distributionally robust refinement",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
] * 2

_PROMPT = "tiny drq calibration sample"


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
    model = LlamaForCausalLM(config)
    model.save_pretrained(model_dir)
    return fast_tokenizer


def _calibration(tokenizer):
    # One long calibration batch keeps the AWQ token-row budget the same with
    # and without DRQ, so any packed-code difference comes from the refinement.
    encoded = tokenizer(" ".join(_CALIBRATION_TEXTS), return_tensors="pt")
    return [
        {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }
    ]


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
        if not hasattr(module, "qweight"):
            continue
        found += 1
        parameters = {param for param, _ in module.named_parameters(recurse=False)}
        buffers = {buffer for buffer, _ in module.named_buffers(recurse=False)}
        assert "weight" not in parameters, f"{name} keeps a dense weight parameter"
        assert "weight" not in buffers, f"{name} keeps a dense weight buffer"
        assert "wq" not in parameters and "wq" not in buffers, f"{name} keeps a wq copy"
        assert "pack_wq" not in parameters and "pack_wq" not in buffers, (
            f"{name} keeps a pack_wq copy"
        )
        assert f"{name}.weight" not in state, f"{name}.weight persisted in state_dict"
        assert "qweight" in buffers and "scales" in buffers, (
            f"{name} is missing packed DRQ payload buffers"
        )
    assert found > 0, "fixture produced no quantized linear modules"


def _assert_payload_matches_baseline(base_dir: Path, drq_dir: Path):
    base_tensors = _packed_tensors(base_dir)
    drq_tensors = _packed_tensors(drq_dir)
    assert set(base_tensors) == set(drq_tensors)
    for key, tensor in base_tensors.items():
        assert drq_tensors[key].shape == tensor.shape, key
        assert drq_tensors[key].dtype == tensor.dtype, key
    assert (base_dir / "model.safetensors").stat().st_size == (
        drq_dir / "model.safetensors"
    ).stat().st_size
    assert any(
        not torch.equal(base_tensors[key], drq_tensors[key])
        for key in base_tensors
        if key.endswith(".qweight")
    ), "DRQ produced the same packed codes as the baseline on the same fixture"


def _read_quantization_config(directory: Path) -> dict:
    with open(directory / "config.json") as handle:
        return json.load(handle)["quantization_config"]


def _drq_config():
    from gptqmodel.quantization.config import DRQConfig

    return DRQConfig(
        alpha=0.3,
        beta=0.25,
        rounds=3,
        search_size=64,
        check_size=32,
        shortlist=8,
        dtype="float64",
        seed=42,
    )


@pytest.mark.parametrize("act_group_aware", [False, True])
@pytest.mark.slow
def test_drq_gptq_model_quantize_save_reload_inference(
    tmp_path: Path, act_group_aware: bool
):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization.config import DRQConfig, GPTQConfig

    model_dir = tmp_path / "native"
    base_dir = tmp_path / "gptq"
    drq_dir = tmp_path / "gptq_drq"
    tokenizer = _build_tiny_llama_fixture(model_dir)
    calibration = _calibration(tokenizer)
    drq_config = _drq_config()

    base_config = GPTQConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        act_group_aware=act_group_aware,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    drq_qcfg = GPTQConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        act_group_aware=act_group_aware,
        drq=drq_config,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    base_model = _quantize(
        model_dir, base_dir, base_config, calibration, BACKEND.TORCH
    )
    _assert_no_dense_weight_buffers(base_model)
    del base_model

    model = _quantize(
        model_dir, drq_dir, drq_qcfg, calibration, BACKEND.TORCH
    )
    _assert_no_dense_weight_buffers(model)

    encoded = tokenizer(_PROMPT, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    ref_logits = _logits(model, input_ids, attention_mask)
    del model

    base_quantization = _read_quantization_config(base_dir)
    assert "drq" not in base_quantization["meta"]
    quantization_config = _read_quantization_config(drq_dir)
    assert quantization_config["quant_method"] == "gptq"
    assert quantization_config["meta"]["drq"] == drq_config.meta_payload()
    assert quantization_config["meta"]["act_group_aware"] is act_group_aware

    _assert_payload_matches_baseline(base_dir, drq_dir)

    reloaded = GPTQModel.load(
        str(drq_dir),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    assert isinstance(reloaded.quantize_config.drq, DRQConfig)
    assert reloaded.quantize_config.drq == drq_config
    _assert_no_dense_weight_buffers(reloaded)

    reload_logits = _logits(reloaded, input_ids, attention_mask)
    assert torch.allclose(reload_logits, ref_logits, atol=2e-3, rtol=0), (
        "reloaded DRQ GPTQ logits diverge from the in-memory quantized model "
        f"(max diff {(reload_logits - ref_logits).abs().max().item():.3e})"
    )


@pytest.mark.slow
def test_drq_awq_model_quantize_save_reload_inference(tmp_path: Path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization.config import FORMAT, AWQConfig, DRQConfig

    model_dir = tmp_path / "native"
    base_dir = tmp_path / "awq"
    drq_dir = tmp_path / "awq_drq"
    tokenizer = _build_tiny_llama_fixture(model_dir)
    calibration = _calibration(tokenizer)
    drq_config = _drq_config()

    base_config = AWQConfig(
        bits=4,
        group_size=32,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    drq_qcfg = AWQConfig(
        bits=4,
        group_size=32,
        format=FORMAT.GEMM,
        drq=drq_config,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    base_model = _quantize(
        model_dir, base_dir, base_config, calibration, BACKEND.AWQ_TORCH
    )
    _assert_no_dense_weight_buffers(base_model)
    del base_model

    model = _quantize(
        model_dir, drq_dir, drq_qcfg, calibration, BACKEND.AWQ_TORCH
    )
    _assert_no_dense_weight_buffers(model)

    encoded = tokenizer(_PROMPT, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    ref_logits = _logits(model, input_ids, attention_mask)
    del model

    base_quantization = _read_quantization_config(base_dir)
    assert "drq" not in base_quantization["meta"]
    quantization_config = _read_quantization_config(drq_dir)
    assert quantization_config["quant_method"] == "awq"
    assert quantization_config["format"] == "gemm"
    assert quantization_config["meta"]["drq"] == drq_config.meta_payload()

    _assert_payload_matches_baseline(base_dir, drq_dir)

    reloaded = GPTQModel.load(
        str(drq_dir),
        backend=BACKEND.AWQ_TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    assert isinstance(reloaded.quantize_config.drq, DRQConfig)
    assert reloaded.quantize_config.drq == drq_config
    _assert_no_dense_weight_buffers(reloaded)

    reload_logits = _logits(reloaded, input_ids, attention_mask)
    assert torch.allclose(reload_logits, ref_logits, atol=2e-3, rtol=0), (
        "reloaded DRQ AWQ logits diverge from the in-memory quantized model "
        f"(max diff {(reload_logits - ref_logits).abs().max().item():.3e})"
    )
