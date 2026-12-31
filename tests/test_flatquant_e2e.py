# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end FlatQuant model lifecycle: quantize, save, reload, forward."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.looper.flatquant_processor import FlatQuantProcessor
from gptqmodel.nn_modules.qlinear.flatquant import FlatQuantLinear
from gptqmodel.quantization import flatquant_codec as codec
from gptqmodel.quantization.config import Fallback, FlatQuantConfig
from gptqmodel.quantization.flatquant import factor_dims


pytestmark = [pytest.mark.cpu]


def _tiny_model_dir(tmp_path, *, num_hidden_layers=1):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=num_hidden_layers,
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


def test_flatquant_failed_quantization_releases_packed_replay(tmp_path, monkeypatch):
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = FlatQuantConfig(group_size=8, epochs=0, transform_init="identity", placement=PlacementConfig(device="cpu"))
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    process = FlatQuantProcessor.process
    captured = []

    def fail_after_process(self, module, *args, **kwargs):
        live = module.module
        assert isinstance(live._fq_replay, FlatQuantLinear)
        captured.append((live, live.weight.detach().clone()))
        process(self, module, *args, **kwargs)
        raise RuntimeError("injected failure after FlatQuant process")

    monkeypatch.setattr(FlatQuantProcessor, "process", fail_after_process)
    with pytest.raises(RuntimeError, match="injected failure"):
        model.quantize(CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1))
    assert captured
    for live, original_weight in captured:
        assert not hasattr(live, "_fq_replay")
        torch.testing.assert_close(live.weight, original_weight, rtol=0, atol=0)


@pytest.mark.parametrize("a_bits", [4, 16])
def test_flatquant_tiny_model_quantize_save_reload(tmp_path, a_bits):
    source_dir = _tiny_model_dir(tmp_path, num_hidden_layers=2)
    qcfg = FlatQuantConfig(
        bits=4,
        a_bits=a_bits,
        group_size=8,
        epochs=1,
        micro_batch=2,
        transform_init="identity",
        diag_init="ones",
        seed=0,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.FLATQUANT_TORCH,
    )

    input_ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
    assert torch.isfinite(before).all()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), config=SaveConfig(meta={"description": "FlatQuant fixture"}))

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "flatquant"
    assert quantization["format"] == "flatquant"
    assert quantization["quant_method"] == "flatquant"
    assert quantization["bits"] == 4
    assert quantization["a_bits"] == a_bits
    assert quantization["group_size"] == 8
    assert quantization["layout_version"] == "flatquant-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"))
    modules = {name: module for name, module in reloaded.model.named_modules() if isinstance(module, FlatQuantLinear)}
    assert modules
    assert {module.bits for module in modules.values()} == {4}
    assert {module.a_bits for module in modules.values()} == {a_bits}
    assert {module.group_size for module in modules.values()} == {8}
    for module in modules.values():
        r, s = factor_dims(module.in_features)
        assert module.fq_left.shape == (r, r)
        assert module.fq_right.shape == (s, s)
        assert module.fq_diag.shape == (module.in_features,)
        assert module.fq_act_clip.shape == (2,)

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "format": "pt",
        "quant_method": "flatquant",
        "checkpoint_format": "flatquant",
        "layout_version": "flatquant-v1",
        "flatquant_bits": "4",
        "flatquant_act_bits": str(a_bits),
        "flatquant_group_size": "8",
        "flatquant_sym": "true",
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "FlatQuant fixture"
            for name, module in modules.items():
                suffixes = [
                    "fq_codes",
                    "fq_scales",
                    "fq_left",
                    "fq_right",
                    "fq_diag",
                    "fq_act_clip",
                ]
                has_bias = module.bias is not None
                if has_bias:
                    suffixes.append("bias")
                payload_bytes_sum = 0
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes_sum += stored.numel() * stored.element_size()
                assert "weight" not in module.state_dict()
                expected = codec.payload_bytes(
                    module.out_features,
                    module.in_features,
                    module.group_size,
                    module.bits,
                    left_size=module.fq_left.shape[0],
                    right_size=module.fq_right.shape[0],
                    a_bits=module.a_bits,
                    bias=has_bias,
                )
                assert payload_bytes_sum == expected
                assert codec.stored_bpw(
                    module.out_features,
                    module.in_features,
                    module.group_size,
                    module.bits,
                    left_size=module.fq_left.shape[0],
                    right_size=module.fq_right.shape[0],
                    a_bits=module.a_bits,
                    bias=has_bias,
                ) == pytest.approx(8 * expected / (module.in_features * module.out_features))

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved_model = GPTQModel.load(str(resave_dir), dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"))
    with torch.inference_mode():
        torch.testing.assert_close(resaved_model.model(input_ids).logits, before, rtol=0, atol=0)


@pytest.mark.parametrize("fallback", [None, Fallback()])
def test_flatquant_quantizes_moe_with_unobserved_experts(tmp_path, fallback):
    from tests.test_tiny_moe_quant_smoke import _build_tiny_qwen3_moe_fixture

    source = tmp_path / "source"
    _build_tiny_qwen3_moe_fixture(source, num_experts=8, num_experts_per_tok=1)
    qcfg = FlatQuantConfig(epochs=0, transform_init="identity", placement=PlacementConfig(device="cpu"), fallback=fallback)
    model = GPTQModel.load(str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    # Four tokens with top-1 routing cannot cover all eight experts.
    calibration = _calibration()[:1]
    input_ids = calibration[0]["input_ids"]
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1))
    output = tmp_path / "quantized"
    model.save(str(output))
    reloaded = GPTQModel.load(str(output), dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"))
    experts = reloaded.model.model.layers[0].mlp.experts
    packed = [expert for expert in experts if isinstance(expert.gate, FlatQuantLinear)]
    if fallback is None:
        assert 0 < len(packed) <= input_ids.numel()
    else:
        assert len(packed) == len(experts)
        assert sum(torch.equal(expert.gate.fq_diag, torch.ones_like(expert.gate.fq_diag)) for expert in packed) >= 4
    for expert in packed:
        torch.testing.assert_close(expert.gate.fq_diag, expert.up.fq_diag, rtol=0, atol=0)
    with torch.inference_mode():
        torch.testing.assert_close(reloaded.model(input_ids).logits, model.model(input_ids).logits, rtol=0, atol=0)
