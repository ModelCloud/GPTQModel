# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.owq import OWQLinear
from gptqmodel.quantization.config import OWQConfig


pytestmark = [pytest.mark.cpu]


def test_owq_tiny_model_quantize_save_reload_resave(tmp_path):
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

    qcfg = OWQConfig(
        bits=3,
        weak_columns=2,
        selection_steps=8,
        search_steps=12,
        dynamic={r"+:^model\.layers\.0\.self_attn\.q$": {"weak_columns": 1}},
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
        backend=BACKEND.OWQ_TORCH,
    )

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))
    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "owq"
    assert quantization["format"] == "owq"
    assert quantization["quant_method"] == "owq"
    assert quantization["layout_version"] == "owq-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, OWQLinear)
    }
    assert modules
    weak_by_name = {name: module.weak_columns for name, module in modules.items()}
    q_names = [name for name in weak_by_name if name.endswith("self_attn.q")]
    assert len(q_names) == 1
    assert weak_by_name[q_names[0]] == 1
    assert {
        value for name, value in weak_by_name.items() if name != q_names[0]
    } == {2}

    resaved = tmp_path / "resaved"
    reloaded.save(str(resaved))
    with safe_open(output_dir / "model.safetensors", framework="pt") as checkpoint:
        metadata = checkpoint.metadata()
        assert metadata["quant_method"] == "owq"
        assert metadata["checkpoint_format"] == "owq"
        assert metadata["layout_version"] == "owq-v1"
        assert metadata["owq_bits"] == "3"
        assert metadata["owq_weak_columns"] == "2"
        with safe_open(resaved / "model.safetensors", framework="pt") as resaved_file:
            for name, module in modules.items():
                for suffix in (
                    "owq_qweight",
                    "owq_scales",
                    "owq_zeros",
                    "owq_weak_weight",
                    "owq_weak_indices",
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


@pytest.mark.cpu
def test_owq_target_budget_round_trip(tmp_path):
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

    qcfg = OWQConfig(
        bits=3,
        target_bpw=4.0,
        selection_steps=4,
        search_steps=6,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    calibration = [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for _ in range(3)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.OWQ_TORCH,
    )
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir))
    with safe_open(output_dir / "model.safetensors", framework="pt") as checkpoint:
        metadata = checkpoint.metadata()
        assert metadata["owq_weak_columns"] == "auto"
        assert metadata["owq_bits"] == "3"
    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"))
    modules = [
        module
        for module in reloaded.model.modules()
        if isinstance(module, OWQLinear)
    ]
    assert modules
    assert all(module.weak_columns > 0 for module in modules)
    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)

    resaved = tmp_path / "resaved"
    reloaded.save(str(resaved))
    reloaded_again = GPTQModel.load(
        str(resaved), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu")
    )
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded_again.model(input_ids).logits, before, rtol=0, atol=0
        )
