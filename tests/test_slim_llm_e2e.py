# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""End-to-end SliM-LLM lifecycle on a tiny causal model."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.slim_llm import SlimLLMLinear
from gptqmodel.quantization.config import SlimLLMConfig
from gptqmodel.quantization.slim_llm_codec import slim_llm_payload_bytes


DEVICES = [
    pytest.param("cpu", marks=pytest.mark.cpu),
    pytest.param("cuda:0", marks=pytest.mark.gpu),
]


def _tiny_source(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source = tmp_path / "source"
    source.mkdir()
    config = Qwen2Config(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(source)
    build_wordlevel_tokenizer().save(source)
    return source


def _calibration():
    return [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15 + index]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for index in range(4)
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_slim_llm_tiny_model_quantize_save_reload(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("accelerator round trip requires CUDA or ROCm")
    root = Path(__file__).resolve().parents[1] / ".test-artifacts" / "slim_llm_e2e"
    root.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(__import__("tempfile").mkdtemp(prefix="case-", dir=root))
    try:
        _run_tiny_lifecycle(tmp_path, device)
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)
        try:
            root.rmdir()
        except OSError:
            pass


def _run_tiny_lifecycle(tmp_path, device):
    source = _tiny_source(tmp_path)
    dtypes = DtypeConfig(compute=torch.bfloat16)
    qcfg = SlimLLMConfig(
        bits=2,
        group_size=8,
        dynamic={r"+:.*[.]q$": {"bits": 4}},
        use_sba=True,
        use_sqc=True,
        tau_steps=4,
        sba_tokens=16,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device),
    )
    model = GPTQModel.load(str(source), quantization=qcfg, dtypes=dtypes)
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.SLIM_LLM_TORCH,
    )
    model.model.to(device)
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), config=SaveConfig(meta={"description": "SliM-LLM fixture"}))

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "slim_llm"
    assert quantization["format"] == "slim_llm"
    assert quantization["quant_method"] == "slim_llm"
    assert quantization["bits"] == 2
    assert quantization["group_size"] == 8
    assert quantization["use_sba"] is True
    assert quantization["use_sqc"] is True
    assert quantization["tau_steps"] == 4
    assert quantization["sba_tokens"] == 16
    assert quantization["layout_version"] == "slim-llm-v1"
    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "slim_llm"
    assert sidecar["format"] == "slim_llm"
    assert sidecar["layout_version"] == "slim-llm-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=dtypes, placement=PlacementConfig(device=device))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, SlimLLMLinear)
    }
    assert len(modules) == 7
    assert {name: module.bits for name, module in modules.items()} == {
        name: 4 if name.endswith(".q") else 2 for name in modules
    }
    assert sum(name.endswith(".q") for name in modules) == 1
    assert all(module.slim_codes.device.type == ("cpu" if device == "cpu" else "cuda") for module in modules.values())

    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    checkpoint = output_dir / "model.safetensors"
    resaved = resave_dir / "model.safetensors"
    header = {
        "quant_method": "slim_llm",
        "checkpoint_format": "slim_llm",
        "layout_version": "slim-llm-v1",
        "slim_llm_bits": "2",
        "slim_llm_group_size": "8",
        "slim_llm_use_sba": "true",
        "slim_llm_use_sqc": "true",
        "slim_llm_salience_weight": "1.0",
        "slim_llm_tau_radius": "0.1",
        "slim_llm_tau_steps": "4",
        "slim_llm_sba_tokens": "16",
    }
    with safe_open(checkpoint, framework="pt") as original:
        with safe_open(resaved, framework="pt") as again:
            for key, value in header.items():
                assert original.metadata().get(key) == value
                assert again.metadata().get(key) == value
            assert original.metadata()["description"] == "SliM-LLM fixture"
            for name, module in modules.items():
                payload_bytes = 0
                for suffix in ("slim_codes", "slim_bits", "slim_scales", "slim_zeros"):
                    stored = original.get_tensor(f"{name}.{suffix}")
                    assert torch.equal(getattr(module, suffix).cpu(), stored)
                    assert torch.equal(again.get_tensor(f"{name}.{suffix}"), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                assert f"{name}.weight" not in original.keys()
                expected = slim_llm_payload_bytes(
                    module.out_features,
                    module.in_features,
                    module.group_size,
                    module.slim_bits,
                )
                assert payload_bytes == expected
                if module.bias is not None:
                    bias = original.get_tensor(f"{name}.bias")
                    assert bias.dtype == torch.float32
                    assert torch.equal(module.bias.cpu(), bias)
                    assert torch.equal(again.get_tensor(f"{name}.bias"), bias)

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    loaded_again = GPTQModel.load(str(resave_dir), dtypes=dtypes, placement=PlacementConfig(device=device))
    with torch.inference_mode():
        torch.testing.assert_close(
            loaded_again.model(input_ids).logits, before, rtol=0, atol=0
        )
