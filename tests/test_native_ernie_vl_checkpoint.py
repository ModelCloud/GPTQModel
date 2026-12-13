# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import torch
from transformers import Ernie4_5_VLMoeConfig, Ernie4_5_VLMoeForConditionalGeneration

from gptqmodel.models.local import local_model_loader


def test_ernie_vl_restores_dense_gate_and_both_modality_routers(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "ernie4_5_vl_moe.json"
    config = Ernie4_5_VLMoeConfig.from_dict(json.loads(fixture.read_text())["config"])
    torch.manual_seed(80)
    stock = Ernie4_5_VLMoeForConditionalGeneration(config).eval()
    root = "model.language_model.layers"
    pairs = [(f"{root}.0.mlp.gate_proj.weight", f"{root}.0.mlp.gate.weight")]
    pairs += [
        (f"{root}.1.mlp.{modality}_moe.gate.{parameter}", f"{root}.1.mlp.{modality}_moe.router.{parameter}")
        for modality in ("text", "vision")
        for parameter in ("weight", "moe_statics.e_score_correction_bias")
    ]
    with torch.no_grad():
        for index, (source, _) in enumerate(pairs, start=1):
            stock.get_parameter(source).add_(index / 32)
    stock.save_pretrained(tmp_path)

    loaded = local_model_loader("ernie4_5_vl_moe").from_pretrained(tmp_path)
    for source, target in pairs:
        torch.testing.assert_close(loaded.get_parameter(target), stock.get_parameter(source), atol=0, rtol=0)
