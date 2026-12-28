# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""End-to-end CDQuant model lifecycle: quantize, save, reload, forward."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors import safe_open

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
from gptqmodel.nn_modules.qlinear.cdquant import CDQuantLinear
from gptqmodel.quantization.cdquant_codec import cdquant_bpw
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
        offload_to_disk=False,
        device="cpu",
    )
    model = GPTQModel.load(str(source_dir), quant=qcfg, dtype=torch.bfloat16)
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
    model.save(str(output_dir))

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
        str(output_dir), dtype=torch.bfloat16, device="cpu"
    )
    modules = {
        name: module
        for name, module in reloaded.model.named_modules()
        if isinstance(module, CDQuantLinear)
    }
    assert modules

    checkpoint_path = output_dir / "model.safetensors"
    payload_bytes = 0
    total_weights = 0
    with safe_open(checkpoint_path, framework="pt") as checkpoint:
        for name, module in modules.items():
            assert module.cdquant_codes.dtype is torch.uint8
            assert module.cdquant_scales.dtype is torch.float16
            assert module.cdquant_offsets.dtype is torch.float16
            for suffix in ("cdquant_codes", "cdquant_scales", "cdquant_offsets"):
                stored = checkpoint.get_tensor(f"{name}.{suffix}")
                assert torch.equal(getattr(module, suffix), stored)
                payload_bytes += stored.numel() * stored.element_size()
            total_weights += module.in_features * module.out_features
            assert all(
                not key.endswith("weight")
                for key in module.state_dict()
                if key != "bias"
            )

    expected_bpw = 8.0 * payload_bytes / total_weights
    assert expected_bpw < 6.0
    for module in modules.values():
        per_layer_bpw = cdquant_bpw(
            module.in_features,
            module.out_features,
            module.requested_group_size,
            module.bits,
        )
        assert per_layer_bpw == pytest.approx(
            8.0
            * (
                module.cdquant_codes.numel()
                + module.cdquant_scales.numel() * 2
                + module.cdquant_offsets.numel() * 2
            )
            / (module.in_features * module.out_features)
        )

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
