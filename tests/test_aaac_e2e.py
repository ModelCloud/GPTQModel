# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AAAC end-to-end tiny model lifecycle: quantize, save, reload, resave."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig
from gptqmodel.nn_modules.qlinear.aaac import AAACLinear
from gptqmodel.quantization.config import AAACConfig


pytestmark = [pytest.mark.cpu]


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
@pytest.mark.parametrize("mixed_layouts", [False, True])
def test_aaac_tiny_model_quantize_save_reload(tmp_path, device, mixed_layouts, monkeypatch):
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

    q_proj = "model.layers.0.self_attn.q"
    k_proj = "model.layers.0.self_attn.k"
    v_proj = "model.layers.0.self_attn.v"
    dynamic = {
        r"+:.*\.q$": {"group_size": 16},
        r"+:.*\.k$": {"selection_group_size": 8, "outer_iters": 2, "inner_iters": 3},
        r"+:.*\.v$": {"outer_iters": 2},
    } if mixed_layouts else None
    qcfg = AAACConfig(
        group_size=128 if mixed_layouts else 16,
        selection_group_size=16,
        outer_iters=1,
        inner_iters=2,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device=device),
        dynamic=dynamic,
    )
    model = GPTQModel.load(str(source_dir), quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    if mixed_layouts:
        from gptqmodel.quantization.aaac import AAAC

        add_batch = AAAC.add_batch

        def add_batch_with_inactive_v_proj(task, inp, *args, **kwargs):
            if task.name == "self_attn.v":
                inp = torch.zeros_like(inp)
            if task.name == "self_attn.k":
                assert task.qcfg.selection_group_size == 8
                assert task.qcfg.outer_iters == 2
                assert task.qcfg.inner_iters == 3
            return add_batch(task, inp, *args, **kwargs)

        monkeypatch.setattr(AAAC, "add_batch", add_batch_with_inactive_v_proj)
    calibration = [
        {
            "input_ids": torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15 + i]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.int64),
        }
        for i in range(4)
    ]
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.AAAC_TORCH,
    )

    model.model.to(device)
    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]], device=device)
    with torch.inference_mode():
        before = model.model(input_ids).logits.cpu()

    output_dir = tmp_path / "quantized"
    model.save(str(output_dir), config=SaveConfig(meta={"description": "AAAC fixture"}))

    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["method"] == "aaac"
    assert quantization["format"] == "aaac"
    assert quantization["quant_method"] == "aaac"
    assert quantization["bits"] == 4
    assert quantization["group_size"] == (128 if mixed_layouts else 16)
    assert quantization["selection_group_size"] == 16
    assert quantization["scale_type"] == ("fp16" if mixed_layouts else "e4m3fn")
    assert quantization["layout_version"] == "aaac-v1"

    reloaded = GPTQModel.load(str(output_dir), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device=device))
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, AAACLinear)
    }
    assert len(modules) == (6 if mixed_layouts else 7)
    assert all(module.format.value == "aaac" for module in modules.values())
    if mixed_layouts:
        assert modules[q_proj].group_size == 16
        assert modules[q_proj].scale_type == "e4m3fn"
        assert modules[k_proj].group_size == 128
        assert modules[k_proj].selection_group_size == 8
        torch.testing.assert_close(
            reloaded.model.get_submodule(v_proj).weight.cpu(),
            model.model.get_submodule(v_proj).weight.cpu(),
            rtol=0,
            atol=0,
        )

    with torch.inference_mode():
        after = reloaded.model(input_ids.to(device)).logits.cpu()
    torch.testing.assert_close(before, after, rtol=0, atol=0)

    resave_dir = tmp_path / "resaved"
    reloaded.save(str(resave_dir))
    checkpoint_path = output_dir / "model.safetensors"
    header_fields = {
        "quant_method": "aaac",
        "checkpoint_format": "aaac",
        "layout_version": "aaac-v1",
        "aaac_bits": "4",
        "aaac_group_size": str(qcfg.group_size),
        "aaac_selection_group_size": "16",
        "aaac_scale_type": qcfg.scale_type,
    }
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        with safe_open(resave_dir / "model.safetensors", framework="pt") as resaved:
            for key, value in header_fields.items():
                assert checkpoint.metadata().get(key) == value
                assert resaved.metadata().get(key) == value
            assert checkpoint.metadata()["description"] == "AAAC fixture"
            for name, module in modules.items():
                suffixes = ("aaac_indices", "aaac_scales", "aaac_tables")
                if module.selection_group_size < module.group_size:
                    suffixes = suffixes + ("aaac_selection",)
                payload_bytes = 0
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    stored = checkpoint.get_tensor(key)
                    assert torch.equal(getattr(module, suffix).cpu(), stored)
                    assert torch.equal(resaved.get_tensor(key), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                if module.bias is not None:
                    stored = checkpoint.get_tensor(f"{name}.bias")
                    assert stored.dtype == torch.float32
                    assert torch.equal(module.bias.cpu(), stored)
                    assert torch.equal(resaved.get_tensor(f"{name}.bias"), stored)
                    payload_bytes += stored.numel() * stored.element_size()
                assert "weight" not in module.state_dict()
                expected_bpw = module.payload_bytes() * 8.0 / (
                    module.out_features * module.in_features
                )
                assert payload_bytes * 8.0 / (
                    module.out_features * module.in_features
                ) == pytest.approx(expected_bpw)
