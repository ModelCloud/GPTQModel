# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end SpQR model lifecycle: quantize, save, reload, and resave."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.spqr import SpQRLinear
from gptqmodel.quantization.config import SpQRConfig
from gptqmodel.quantization.spqr_codec import spqr_payload_bytes


DEVICES = [
    pytest.param("cpu", marks=pytest.mark.cpu),
    pytest.param("cuda:0", marks=pytest.mark.gpu),
]


def _tiny_model_dir(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=1,
        hidden_size=256,
        intermediate_size=256,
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
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(source_dir)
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


@pytest.mark.parametrize("device", DEVICES)
def test_spqr_tiny_model_quantize_save_reload(tmp_path, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("SpQR accelerator round trip requires CUDA or ROCm")
    dtypes = DtypeConfig(compute=torch.bfloat16)
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = SpQRConfig(
        simplified_outliers=True,
        outlier_relative_threshold=0.2,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=dtypes)
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.SPQR_TORCH,
    )
    model.model.to(device)

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(
        str(output_dir),
        config=SaveConfig(meta={"layout_version": "caller-value", "description": "SpQR fixture"}),
    )

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "spqr"
    assert quantization["format"] == "spqr"
    assert quantization["quant_method"] == "spqr"
    assert quantization["bits"] == 3
    assert quantization["group_size"] == 16
    assert quantization["row_group_size"] == 16
    assert quantization["outlier_relative_threshold"] == pytest.approx(0.2)
    assert quantization["simplified_outliers"] is True
    assert quantization["layout_version"] == "spqr-v1"

    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "spqr"
    assert sidecar["format"] == "spqr"
    assert sidecar["layout_version"] == "spqr-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=dtypes, placement=PlacementConfig(device=device))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, SpQRLinear)
    }
    assert len(modules) == 7
    assert all(
        module.spqr_qweight.device == torch.device(device)
        for module in modules.values()
    )

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "quant_method": "spqr",
        "checkpoint_format": "spqr",
        "layout_version": "spqr-v1",
        "spqr_bits": "3",
        "spqr_group_size": "16",
        "spqr_row_group_size": "16",
        "spqr_outlier_relative_threshold": "0.2",
        "spqr_simplified_outliers": "true",
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "SpQR fixture"
            for name, module in modules.items():
                suffixes = (
                    "spqr_qweight",
                    "spqr_group_codes",
                    "spqr_ss",
                    "spqr_zs",
                    "spqr_sz",
                    "spqr_zz",
                    "spqr_rows",
                    "spqr_cols",
                    "spqr_vals",
                )
                payload_bytes = 0
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix).cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                assert f"{name}.weight" not in checkpoint.keys()
                nnz = int(module.spqr_cols.numel())
                expected = spqr_payload_bytes(
                    module.out_features, module.in_features, nnz
                )
                assert payload_bytes == expected
                assert 8 * payload_bytes / (
                    module.in_features * module.out_features
                ) > 3.0
                if module.bias is not None:
                    bias_key = f"{name}.bias"
                    stored_bias = checkpoint.get_tensor(bias_key)
                    assert stored_bias.dtype == torch.float32
                    assert torch.equal(module.bias.cpu(), stored_bias)
                    assert torch.equal(resaved.get_tensor(bias_key), stored_bias)

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved_model = GPTQModel.load(str(resave_dir), dtypes=dtypes, placement=PlacementConfig(device=device))
    with torch.inference_mode():
        torch.testing.assert_close(
            resaved_model.model(input_ids).logits, before, rtol=0, atol=0
        )
