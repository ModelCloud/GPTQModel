# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.quik import QUIKLinear
from gptqmodel.quantization.config import QuikConfig


pytestmark = [pytest.mark.cpu]


def _tiny_qwen2(source_dir, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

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
    torch.manual_seed(seed)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save(source_dir)


def test_quik_tiny_model_quantize_save_reload_resave(tmp_path):
    source_dir = tmp_path / "source"
    _tiny_qwen2(source_dir)
    qcfg = QuikConfig(
        bits=4,
        kept_columns=4,
        activation_bits=16,
        dynamic={r"+:^model\.layers\.0\.self_attn\.q$": {"kept_columns": 2}},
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
        backend=BACKEND.QUIK_TORCH,
    )

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))
    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "quik"
    assert quantization["format"] == "quik"
    assert quantization["quant_method"] == "quik"
    assert quantization["layout_version"] == "quik-v1"
    assert quantization["activation_bits"] == 16

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, QUIKLinear)
    }
    assert modules
    kept_by_name = {name: module.kept_columns for name, module in modules.items()}
    q_names = [name for name in kept_by_name if name.endswith("self_attn.q")]
    assert len(q_names) == 1
    assert kept_by_name[q_names[0]] == 2
    assert {
        value for name, value in kept_by_name.items() if name != q_names[0]
    } == {4}

    resaved = tmp_path / "resaved"
    reloaded.save(str(resaved))
    with safe_open(output_dir / "model.safetensors", framework="pt") as checkpoint:
        metadata = checkpoint.metadata()
        assert metadata["quant_method"] == "quik"
        assert metadata["checkpoint_format"] == "quik"
        assert metadata["layout_version"] == "quik-v1"
        assert metadata["quik_bits"] == "4"
        assert metadata["quik_kept_columns"] == "4"
        assert metadata["quik_activation_bits"] == "16"
        with safe_open(resaved / "model.safetensors", framework="pt") as resaved_file:
            for name, module in modules.items():
                for suffix in (
                    "quik_qweight",
                    "quik_scales",
                    "quik_rows_sum",
                    "quik_kept_weight",
                    "quik_perm",
                    "quik_inv_perm",
                ):
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    live = getattr(module, suffix)
                    assert torch.equal(stored, live)
                    assert torch.equal(resaved_file.get_tensor(key), stored)
                if module.bias is not None:
                    key = f"{name}.bias"
                    stored = checkpoint.get_tensor(key)
                    assert stored.dtype == module.bias.dtype
                    assert torch.equal(stored, module.bias)
                    assert torch.equal(resaved_file.get_tensor(key), stored)
                assert "weight" not in module.state_dict()

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    reloaded_again = GPTQModel.load(str(resaved), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded_again.model(input_ids).logits, before, rtol=0, atol=0
        )


@pytest.mark.parametrize("activation_bits", [4, 16])
@pytest.mark.parametrize("placement", ["zero", "half_step", "override"])
def test_quik_a4_and_a16_round_trip(tmp_path, activation_bits, placement):
    source_dir = tmp_path / f"source-{activation_bits}"
    _tiny_qwen2(source_dir, seed=activation_bits)
    options = {
        "zero": {"kept_columns": 0},
        "half_step": {"keep_ratio": 5 / 64},
        "override": {
            "kept_columns": 4,
            "dynamic": {r"+:^model\.layers\.0\.self_attn\.q$": {"keep_ratio": 5 / 64}},
        },
    }[placement]
    qcfg = QuikConfig(
        bits=4,
        **options,
        activation_bits=activation_bits,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    calibration = [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for _ in range(3)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.QUIK_TORCH,
    )
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()
    output_dir = tmp_path / f"quantized-{activation_bits}"
    model.save(str(output_dir))
    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"))
    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    q_proj = reloaded.model.get_submodule("model.layers.0.self_attn.q")
    assert isinstance(q_proj, QUIKLinear)
    assert q_proj.kept_columns == (0 if placement == "zero" else 3)
