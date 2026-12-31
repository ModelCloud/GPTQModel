# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end KronQ model lifecycle: quantize, save, reload, forward."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.kronq import KronQLinear
from gptqmodel.quantization.config import KronQConfig
from gptqmodel.quantization.kronq_codec import stored_bpw


pytestmark = [pytest.mark.cpu]


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
def test_kronq_tiny_model_quantize_save_reload(tmp_path, device):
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

    qcfg = KronQConfig(
        bits=4,
        group_size=8,
        desc_act=True,
        alpha=0.25,
        block_size=13,
        seed=7,
        fisher_samples=1,
        dynamic={r"+:^model\.layers\.0\.self_attn\.q$": {"bits": 2}},
        offload=OffloadConfig(enabled=False),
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
        backend=BACKEND.KRONQ_TORCH,
    )

    model.model.to(device)
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.cpu()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), config=SaveConfig(meta={"layout_version": "caller-value", "description": "KronQ fixture"}))

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "kronq"
    assert quantization["format"] == "kronq"
    assert quantization["quant_method"] == "kronq"
    assert quantization["bits"] == 4
    assert quantization["group_size"] == 8
    assert quantization["kronq_rotation"] == "hadamard"
    assert quantization["layout_version"] == "kronq-v1"

    sidecar = json.loads((output_dir / "quantize_config.json").read_text())
    assert sidecar["method"] == "kronq"
    assert sidecar["format"] == "kronq"
    assert sidecar["kronq_rotation"] == "hadamard"

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device=device))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, KronQLinear)
    }
    assert modules
    assert {module.bits for module in modules.values()} == {2, 4}
    assert all(module.rotation == "hadamard" for module in modules.values())

    checkpoint_path = output_dir / "model.safetensors"
    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    header_fields = {
        "format": "pt",
        "quant_method": "kronq",
        "checkpoint_format": "kronq",
        "layout_version": "kronq-v1",
        "kronq_bits": "4",
        "kronq_group_size": "8",
        "kronq_rotation": "hadamard",
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "KronQ fixture"
            for name, module in modules.items():
                suffixes = (
                    "kronq_codes",
                    "kronq_scale",
                    "kronq_zero",
                    "kronq_input_mul",
                    "kronq_output_mul",
                )
                if module.requested_group_size > 0:
                    suffixes += ("kronq_gid",)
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
                    module.out_features, module.in_features,
                    module.requested_group_size, module.bits,
                    include_bias=module.bias is not None,
                )
                assert 8 * payload_bytes / (
                    module.in_features * module.out_features
                ) == pytest.approx(expected_bpw, rel=0, abs=1e-12)

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.cpu()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    resaved_model = GPTQModel.load(str(resave_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device=device))
    with torch.inference_mode():
        torch.testing.assert_close(
            resaved_model.model(input_ids).logits.cpu(), before, rtol=0, atol=0,
        )


def test_kronq_alpha_zero_rotation_none_roundtrip(tmp_path):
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
    torch.manual_seed(1)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)

    qcfg = KronQConfig(
        bits=2,
        group_size=-1,
        desc_act=False,
        alpha=0.0,
        rotation="none",
        block_size=16,
        seed=3,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15 + i]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for i in range(4)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.KRONQ_TORCH,
    )
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))
    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    modules = [
        module
        for module in reloaded.model.modules()
        if isinstance(module, KronQLinear)
    ]
    assert modules
    assert all(module.rotation == "none" and module.bits == 2 for module in modules)
    assert all("kronq_gid" not in module.state_dict() for module in modules)
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded.model(input_ids).logits, before, rtol=0, atol=0
        )
