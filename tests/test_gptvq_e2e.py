# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end GPTVQ model lifecycle: quantize, save, reload, and resave."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.gptvq import GPTVQLinear
from gptqmodel.quantization.config import GPTVQConfig
from gptqmodel.quantization.gptvq_codec import GPTVQ_GROUP_BYTES, GPTVQ_GROUP_SIZE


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
def test_gptvq_tiny_model_quantize_save_reload(tmp_path, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("GPTVQ accelerator round trip requires CUDA or ROCm")
    dtypes = DtypeConfig(compute=torch.bfloat16)
    source_dir = _tiny_model_dir(tmp_path)
    qcfg = GPTVQConfig(
        kmeans_iters=2,
        block_size=64,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=dtypes)
    model.quantize(
        CalibrationConfig(dataset=_calibration(), batch_size=1, min_length=1),
        backend=BACKEND.GPTVQ_TORCH,
    )
    model.model.to(device)

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(
        str(output_dir),
        config=SaveConfig(meta={"layout_version": "caller-value", "description": "GPTVQ fixture"}),
    )

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "gptvq"
    assert quantization["format"] == "gptvq"
    assert quantization["quant_method"] == "gptvq"
    assert quantization["bits"] == 2
    assert quantization["group_size"] == 2048
    assert quantization["vector_size"] == 2
    assert quantization["index_bits"] == 4
    assert quantization["group_columns"] == 256
    assert quantization["group_rows"] == 8
    assert quantization["kmeans_iters"] == 2
    assert quantization["layout_version"] == "gptvq-d2-v1"

    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "gptvq"
    assert sidecar["format"] == "gptvq"
    assert sidecar["layout_version"] == "gptvq-d2-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=dtypes, placement=PlacementConfig(device=device))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, GPTVQLinear)
    }
    assert len(modules) == 7
    assert all(module.gptvq_indices.device == torch.device(device) for module in modules.values())

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "quant_method": "gptvq",
        "checkpoint_format": "gptvq",
        "layout_version": "gptvq-d2-v1",
        "gptvq_bits": "2",
        "gptvq_group_size": "2048",
        "gptvq_group_columns": "256",
        "gptvq_group_rows": "8",
        "gptvq_vector_size": "2",
        "gptvq_index_bits": "4",
        "gptvq_kmeans_iters": "2",
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "GPTVQ fixture"
            for name, module in modules.items():
                payload_bytes = 0
                for suffix in (
                    "gptvq_indices",
                    "gptvq_codebook",
                    "gptvq_codebook_scale",
                ):
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix).cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                assert f"{name}.weight" not in checkpoint.keys()
                groups = module.gptvq_indices.shape[0]
                assert payload_bytes == groups * (
                    GPTVQ_GROUP_BYTES + 16 * 2 + 4
                )
                bpw = 8 * payload_bytes / (
                    module.in_features * module.out_features
                )
                assert bpw == pytest.approx(8 * 548 / GPTVQ_GROUP_SIZE)
                if module.bias is not None:
                    bias_key = f"{name}.bias"
                    stored_bias = checkpoint.get_tensor(bias_key)
                    assert stored_bias.dtype == torch.float32
                    assert torch.equal(module.bias.cpu(), stored_bias)
                    assert torch.equal(resaved.get_tensor(bias_key), stored_bias)

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved_model = GPTQModel.load(
        str(resave_dir), dtypes=dtypes, placement=PlacementConfig(device=device)
    )
    with torch.inference_mode():
        torch.testing.assert_close(
            resaved_model.model(input_ids).logits, before, rtol=0, atol=0
        )
