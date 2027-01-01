# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end CDQuant model lifecycle: quantize, save, reload, forward."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.cdquant import CDQuantLinear
from gptqmodel.quantization.config import CDQuantConfig


pytestmark = [pytest.mark.cpu]


def test_cdquant_tiny_model_quantize_save_reload(tmp_path):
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

    qcfg = CDQuantConfig(
        bits=3,
        group_size=16,
        cd_steps=4,
        bcd_steps=4,
        block_size=2,
        seed=7,
        dynamic={r"+:^model\.layers\.0\.self_attn\.q$": {"bits": 2}},
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for _ in range(4)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.CDQUANT_TORCH,
    )

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), config=SaveConfig(meta={"layout_version": "caller-value", "description": "CDQuant fixture"}))

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "cdquant"
    assert quantization["format"] == "cdquant"
    assert quantization["quant_method"] == "cdquant"
    assert quantization["bits"] == 3
    assert quantization["group_size"] == 16
    assert quantization["layout_version"] == "cdquant-affine-v1"

    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "cdquant"
    assert sidecar["format"] == "cdquant"

    reloaded = GPTQModel.load(
        str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu")
    )
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, CDQuantLinear)
    }
    assert modules
    assert {module.bits for module in modules.values()} == {2, 3}

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "format": "pt",
        "quant_method": "cdquant",
        "checkpoint_format": "cdquant",
        "layout_version": "cdquant-affine-v1",
        "cdquant_bits": "3",
        "cdquant_group_size": "16",
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "CDQuant fixture"
            for name, module in modules.items():
                payload_bytes = 0
                for suffix, dtype in (
                    ("cdquant_codes", torch.uint8),
                    ("cdquant_scales", torch.float16),
                    ("cdquant_offsets", torch.float16),
                ):
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert stored.dtype == dtype
                    assert torch.equal(getattr(module, suffix), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                if module.bias is not None:
                    key = f"{name}.bias"
                    stored = checkpoint.get_tensor(key)
                    assert stored.dtype == torch.float32
                    assert torch.equal(module.bias, stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                assert "weight" not in module.state_dict()
                assert 8 * payload_bytes / (module.in_features * module.out_features) == module.bits + 2

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved = GPTQModel.load(str(resave_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    with torch.inference_mode():
        torch.testing.assert_close(resaved.model(input_ids).logits, before, rtol=0, atol=0)
