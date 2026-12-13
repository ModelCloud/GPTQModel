# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import torch
from transformers import UnlimitedOcrConfig, UnlimitedOcrForConditionalGeneration

from gptqmodel.models.local import local_model_loader


def test_unlimited_ocr_loads_vision_qkv_split_into_canonical_roles(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "unlimited_ocr.json"
    config = UnlimitedOcrConfig.from_dict(json.loads(fixture.read_text())["config"])
    torch.manual_seed(80)
    stock = UnlimitedOcrForConditionalGeneration(config).eval()
    attention = "model.vision_tower.vision_encoder.encoder.layers.0.self_attn"
    with torch.no_grad():
        for offset, role in enumerate(("q", "k", "v"), 1):
            stock.get_parameter(f"{attention}.{role}_proj.bias").fill_(offset / 32)
    stock.save_pretrained(tmp_path)

    loaded = local_model_loader("unlimited_ocr").from_pretrained(tmp_path)
    for role in ("q", "k", "v"):
        for field in ("weight", "bias"):
            source = stock.get_parameter(f"{attention}.{role}_proj.{field}")
            target = loaded.get_parameter(f"{attention}.{role}.{field}")
            torch.testing.assert_close(target, source, rtol=0, atol=0)
