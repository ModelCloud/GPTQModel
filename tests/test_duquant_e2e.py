# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end DuQuant model lifecycle: quantize, save, reload, and resave."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.looper.duquant_processor import DuQuantProcessor
from gptqmodel.nn_modules.qlinear.duquant import DuQuantLinear
from gptqmodel.quantization.config import DuQuantConfig
from gptqmodel.quantization.duquant import DuQuant
from gptqmodel.quantization.duquant_codec import encode_weight, payload_bytes


def _tiny_model_dir(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=1,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        max_position_embeddings=16,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)
    return source_dir


def _calibration():
    return [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.int64),
        }
        for _ in range(4)
    ]


@pytest.mark.parametrize(
    "device,unobserved",
    [
        pytest.param("cpu", False, marks=pytest.mark.cpu, id="cpu"),
        pytest.param("cpu", True, marks=pytest.mark.cpu, id="cpu-unobserved"),
        pytest.param(
            "cuda:0",
            False,
            id="accelerator",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA or ROCm required"),
            ],
        ),
    ],
)
def test_duquant_tiny_model_quantize_save_reload(tmp_path, monkeypatch, device, unobserved):
    dtype = torch.bfloat16 if device != "cpu" else torch.float32
    source_dir = _tiny_model_dir(tmp_path)
    if unobserved:
        with safe_open(source_dir / "model.safetensors", framework="pt") as source:
            original_q_weight = source.get_tensor("model.layers.0.self_attn.q_proj.weight")
        add_batch = DuQuant.add_batch

        def skip_q_proj(self, *args, **kwargs):
            if self.name != "self_attn.q":
                add_batch(self, *args, **kwargs)

        monkeypatch.setattr(DuQuant, "add_batch", skip_q_proj)
    qcfg = DuQuantConfig(
        block_size=8,
        shared_rotation=True,
        max_rotation_steps=4,
        permutation_rounds=1,
        rotation_seed=0,
        offload=OffloadConfig(path=str(tmp_path / 'offload')),
        placement=PlacementConfig(device=device),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=dtype))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.DUQUANT_TORCH,
    )
    model.model.to(device)

    input_ids = torch.tensor([[1, 3, 5, 7]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
    assert torch.isfinite(before).all()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), config=SaveConfig(meta={"description": "DuQuant fixture"}))

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "duquant"
    assert quantization["format"] == "duquant"
    assert quantization["quant_method"] == "duquant"
    assert quantization["bits"] == 4
    assert quantization["activation_bits"] == 4
    assert quantization["block_size"] == 8
    assert quantization["shared_rotation"] is True
    assert quantization["layout_version"] == "duquant-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=dtype), placement=PlacementConfig(device=device))
    modules = {name: module for name, module in reloaded.model.named_modules() if isinstance(module, DuQuantLinear)}
    assert len(modules) == 7
    assert all(module.bits == 4 for module in modules.values())
    assert all(module.block_size == 8 for module in modules.values())
    assert all(module.shared_rotation for module in modules.values())
    if unobserved:
        q_proj = modules["model.layers.0.self_attn.q"]
        for actual, expected in zip(
            (q_proj.dq_codes, q_proj.dq_delta, q_proj.dq_zero),
            encode_weight(original_q_weight, clip_ratio=qcfg.clip_ratio_weight),
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(q_proj.dq_smooth_scale, torch.ones_like(q_proj.dq_smooth_scale))
        torch.testing.assert_close(q_proj.dq_perm, torch.arange(16, dtype=torch.int32))
        identity = torch.eye(qcfg.block_size, dtype=torch.float16).expand_as(q_proj.dq_rotations)
        assert q_proj.dq_rotations.shape[:2] == (2, 1)
        torch.testing.assert_close(q_proj.dq_rotations, identity)

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "quant_method": "duquant",
        "checkpoint_format": "duquant",
        "layout_version": "duquant-v1",
        "duquant_bits": "4",
        "duquant_activation_bits": "4",
        "duquant_block_size": "8",
        "duquant_shared_rotation": "true",
        "duquant_alpha": "0.6",
        "duquant_clip_ratio_activation": "0.9",
        "duquant_clip_ratio_weight": "0.8",
        "duquant_max_rotation_steps": "4",
        "duquant_permutation_rounds": "1",
        "duquant_rotation_seed": "0",
        "duquant_smoothing": "true",
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "DuQuant fixture"
            for name, module in modules.items():
                suffixes = (
                    "dq_codes",
                    "dq_delta",
                    "dq_zero",
                    "dq_smooth_scale",
                    "dq_perm",
                    "dq_rotations",
                )
                payload_bytes_sum = 0
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix).cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes_sum += stored.numel() * stored.element_size()
                if module.bias is not None:
                    stored_bias = checkpoint.get_tensor(f"{name}.bias")
                    assert stored_bias.dtype == torch.float32
                    assert torch.equal(module.bias.cpu(), stored_bias)
                    assert torch.equal(resaved.get_tensor(f"{name}.bias"), stored_bias)
                    payload_bytes_sum += stored_bias.numel() * stored_bias.element_size()
                assert f"{name}.weight" not in checkpoint.keys()
                expected = payload_bytes(
                    module.out_features,
                    module.in_features,
                    module.block_size,
                    rotation=module.dq_rotations.shape[0] > 0,
                    permutation=module.dq_rotations.shape[0] >= 2,
                    shared_rotation=module.shared_rotation,
                    include_bias=module.bias is not None,
                )
                assert payload_bytes_sum == expected

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved_model = GPTQModel.load(str(resave_dir), dtypes=DtypeConfig(compute=dtype), placement=PlacementConfig(device=device))
    with torch.inference_mode():
        torch.testing.assert_close(resaved_model.model(input_ids).logits, before, rtol=0, atol=0)


def test_duquant_failed_quantization_releases_packed_replay(tmp_path, monkeypatch):
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = DuQuantConfig(
        block_size=8,
        shared_rotation=True,
        max_rotation_steps=4,
        permutation_rounds=1,
        rotation_seed=0,
        offload=OffloadConfig(path=str(tmp_path / 'offload')),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    process = DuQuantProcessor.process
    captured = []

    def fail_after_process(self, module, *args, **kwargs):
        live = module.module
        process(self, module, *args, **kwargs)
        assert isinstance(live._dq_replay, DuQuantLinear)
        captured.append((live, live.weight.detach().clone(), module))
        raise RuntimeError("injected failure after DuQuant process")

    monkeypatch.setattr(DuQuantProcessor, "process", fail_after_process)
    with pytest.raises(RuntimeError, match="injected failure"):
        model.quantize(CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1))
    assert captured
    for live, original_weight, named in captured:
        assert not hasattr(live, "_dq_replay")
        assert "forward" not in live.__dict__
        assert "duquant_result" not in named.state
        assert "wq" not in named.state
        torch.testing.assert_close(live.weight, original_weight, rtol=0, atol=0)
