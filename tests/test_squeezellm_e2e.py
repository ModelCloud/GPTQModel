# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end SqueezeLLM model lifecycle: quantize, save, reload, resave."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.squeezellm import SqueezeLLMLinear
from gptqmodel.quantization.config import SqueezeLLMConfig
from gptqmodel.quantization.squeezellm_codec import stored_bpw


pytestmark = [pytest.mark.cpu]


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
def test_squeezellm_tiny_model_quantize_save_reload(tmp_path, device):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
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
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)

    qcfg = SqueezeLLMConfig(
        bits=3,
        sensitivity_percent=5.0,
        outlier_mode="percent",
        outlier_percent=5.0,
        max_iters=8,
        dynamic={r"+:.*mlp\.down.*": {"bits": 4}},
        offload=OffloadConfig(enabled=False, path=str(tmp_path / 'fisher-store')),
        fisher_accumulator_bytes=16 * 1024,
        placement=PlacementConfig(device=device),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = [
        {
            "input_ids": torch.tensor(
                [[1, 3, 5, 7, 9, 11, 13, 15 + i]]
            ),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for i in range(4)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.SQUEEZELLM_TORCH,
    )
    assert not any((tmp_path / "fisher-store").iterdir())

    model.model.to(device)
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.cpu()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), config=SaveConfig(meta={"layout_version": "caller-value", "description": "SqueezeLLM fixture"}))

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "squeezellm"
    assert quantization["format"] == "squeezellm"
    assert quantization["quant_method"] == "squeezellm"
    assert quantization["bits"] == 3
    assert quantization["group_size"] == -1
    assert quantization["sensitivity_percent"] == pytest.approx(5.0)
    assert quantization["outlier_mode"] == "percent"
    assert quantization["outlier_percent"] == pytest.approx(5.0)
    assert quantization["layout_version"] == "squeezellm-v1"
    assert "fisher_accumulator_bytes" not in quantization

    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "squeezellm"
    assert sidecar["format"] == "squeezellm"
    assert sidecar["layout_version"] == "squeezellm-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device=device))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, SqueezeLLMLinear)
    }
    assert len(modules) == 7
    assert {module.bits for module in modules.values()} == {3, 4}
    assert all(module.format.value == "squeezellm" for module in modules.values())

    with torch.inference_mode():
        after = reloaded.model(input_ids.to(device)).logits.cpu()
    torch.testing.assert_close(before, after, rtol=0, atol=0)

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "format": "pt",
        "quant_method": "squeezellm",
        "checkpoint_format": "squeezellm",
        "layout_version": "squeezellm-v1",
        "squeezellm_bits": "3",
        "squeezellm_outlier_mode": "percent",
        "squeezellm_sensitivity_percent": "5.0",
        "squeezellm_outlier_percent": "5.0",
        "squeezellm_outlier_iqr_range": "1.5",
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "SqueezeLLM fixture"
            for name, module in modules.items():
                suffixes = (
                    "squeezellm_qweight",
                    "squeezellm_codebook",
                    "squeezellm_rows",
                    "squeezellm_cols",
                    "squeezellm_vals",
                )
                payload_bytes = 0
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix).cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                if module.bias is not None:
                    key = f"{name}.bias"
                    stored = checkpoint.get_tensor(key)
                    assert stored.dtype == torch.float32
                    assert torch.equal(module.bias.cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                assert "weight" not in module.state_dict()
                expected_bpw = stored_bpw(
                    module.out_features,
                    module.in_features,
                    module.bits,
                    nnz=int(module.squeezellm_rows[-1].item()),
                    include_bias=module.bias is not None,
                )
                assert payload_bytes * 8.0 / (
                    module.out_features * module.in_features
                ) == pytest.approx(expected_bpw)
