# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end RPTQ model lifecycle: quantize, save, reload, and generate."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.rptq import RPTQLinear
from gptqmodel.quantization.config import RPTQConfig
from gptqmodel.quantization.rptq_codec import LAYOUT_ID, payload_bytes
from gptqmodel.utils.model_dequant import dequantize_model


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _tiny_source(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=2,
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
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)
    return source_dir


def _calibration():
    return [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for _ in range(4)
    ]


def _quantize(source_dir, qcfg, device):
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.RPTQ_TORCH,
    )
    model.model.to(device)
    assert model.quantized is True
    assert model.quantize_config.method.value == "rptq"
    return model


@pytest.mark.parametrize("device", DEVICES)
def test_rptq_tiny_model_w4a4_dynamic_save_reload(tmp_path, device):
    source_dir = _tiny_source(tmp_path)
    qcfg = RPTQConfig(
        bits=4,
        activation_bits=4,
        clusters=4,
        solver="gptq",
        hessian_mode="full",
        dynamic={
            r"+:^model\.layers\.0\.self_attn\.q$": {
                "bits": 2,
                "activation_bits": 8,
            }
        },
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device),
    )
    model = _quantize(source_dir, qcfg, device)
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
        generated_before = model.generate(
            input_ids=input_ids, max_new_tokens=3, do_sample=False
        )

    output_dir = tmp_path / "quantized"
    model.save(
        str(output_dir),
        config=SaveConfig(meta={"layout_version": "caller-value", "description": "RPTQ fixture"}),
    )

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "rptq"
    assert quantization["format"] == "rptq"
    assert quantization["quant_method"] == "rptq"
    assert quantization["bits"] == 4
    assert quantization["activation_bits"] == 4
    assert quantization["activation_dynamic"] is True
    assert quantization["clusters"] == 4
    assert quantization["solver"] == "gptq"
    assert quantization["hessian_mode"] == "full"
    assert quantization["group_size"] == -1
    assert quantization["layout_version"] == LAYOUT_ID

    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "rptq"
    assert sidecar["format"] == "rptq"

    load_device = "cuda:0" if device == "cuda" else device
    reloaded = GPTQModel.load(
        str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device=load_device)
    )
    reloaded.model.to(load_device)
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, RPTQLinear)
    }
    assert modules
    assert {module.bits for module in modules.values()} == {2, 4}
    assert modules["model.layers.0.self_attn.q"].activation_bits == 8
    assert modules["model.layers.0.self_attn.q"].bits == 2
    assert {module.clusters for module in modules.values()} == {4}
    assert all(module.group_size == -1 for module in modules.values())
    assert all(module.activation_dynamic is True for module in modules.values())

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "format": "pt",
        "quant_method": "rptq",
        "checkpoint_format": "rptq",
        "layout_version": LAYOUT_ID,
        "rptq_bits": "4",
        "rptq_group_size": "-1",
        "rptq_activation_bits": "4",
        "rptq_activation_dynamic": "True",
        "rptq_clusters": "4",
        "rptq_solver": "gptq",
        "rptq_hessian_mode": "full",
    }
    suffixes = (
        ("rptq_codes", torch.uint8),
        ("rptq_scales", torch.float16),
        ("rptq_zeros", torch.int16),
        ("rptq_perm", torch.int32),
        ("rptq_bounds", torch.int32),
        ("rptq_act_scales", torch.float16),
        ("rptq_act_zeros", torch.int16),
    )
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "RPTQ fixture"
            for name, module in modules.items():
                payload_count = 0
                for suffix, dtype in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert stored.dtype == dtype
                    assert torch.equal(getattr(module, suffix).cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_count += stored.numel() * stored.element_size()
                if module.bias is not None:
                    key = f"{name}.bias"
                    stored = checkpoint.get_tensor(key)
                    assert stored.dtype == torch.float32
                    assert torch.equal(module.bias.cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_count += stored.numel() * stored.element_size()
                assert "weight" not in module.state_dict()
                expected_bytes = payload_bytes(
                    module.out_features,
                    module.in_features,
                    module.clusters,
                    module.bits,
                    activation_bits=module.activation_bits,
                    bias=module.bias is not None,
                )
                assert payload_count == expected_bytes
                stored_bpw = 8.0 * payload_count / (
                    module.in_features * module.out_features
                )
                expected_bpw = 8.0 * expected_bytes / (
                    module.in_features * module.out_features
                )
                assert stored_bpw == pytest.approx(expected_bpw, rel=0, abs=0)

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
        generated_after = reloaded.generate(
            input_ids=input_ids, max_new_tokens=3, do_sample=False
        )
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert torch.equal(generated_before, generated_after)

    resaved = GPTQModel.load(
        str(resave_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device=load_device)
    )
    resaved.model.to(load_device)
    with torch.inference_mode():
        torch.testing.assert_close(
            resaved.model(input_ids).logits, before, rtol=0, atol=0
        )

    dense_dir = tmp_path / "dense"
    with pytest.raises(NotImplementedError, match="rptq"):
        dequantize_model(str(output_dir), str(dense_dir))
    assert not dense_dir.exists()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("activation_bits", [4, 16])
def test_rptq_tiny_model_static_round_trip(tmp_path, device, activation_bits):
    source_dir = _tiny_source(tmp_path)
    qcfg = RPTQConfig(
        bits=4,
        activation_bits=activation_bits,
        activation_dynamic=False,
        clusters=4,
        solver="rtn",
        hessian_mode="full",
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device),
    )
    model = _quantize(source_dir, qcfg, device)
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))
    load_device = "cuda:0" if device == "cuda" else device
    reloaded = GPTQModel.load(
        str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device=load_device)
    )
    reloaded.model.to(load_device)
    modules = [
        module
        for module in reloaded.model.modules()
        if isinstance(module, RPTQLinear)
    ]
    assert modules
    assert all(module.activation_bits == activation_bits for module in modules)
    assert all(module.activation_dynamic is False for module in modules)
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded.model(input_ids).logits, before, rtol=0, atol=0
        )
