# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import torch
from transformers import Idefics2Config, Idefics2ForConditionalGeneration

from gptqmodel.models.local import LocalModelLoader


def test_idefics2_loads_stock_modality_projection(tmp_path):
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "idefics2.json"
    config = Idefics2Config.from_dict(json.loads(fixture.read_text())["config"])
    torch.manual_seed(80)
    stock = Idefics2ForConditionalGeneration(config).eval()
    with torch.no_grad():
        for offset, projection in enumerate(("gate_proj", "up_proj", "down_proj"), 1):
            stock.get_submodule(f"model.connector.modality_projection.{projection}").weight.add_(offset / 10)
    stock.save_pretrained(tmp_path)

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.idefics2.configuration_idefics2.Idefics2Config",
        model_class="gptqmodel.models.ports.native.idefics2.modeling_idefics2.Idefics2ForConditionalGeneration",
    )
    loaded = loader.from_pretrained(tmp_path)
    for role in ("gate", "up", "down"):
        prefix = f"model.connector.modality_projection.{role}"
        torch.testing.assert_close(loaded.get_parameter(prefix + ".weight"),
                                   stock.get_parameter(prefix + "_proj.weight"), rtol=0, atol=0)
