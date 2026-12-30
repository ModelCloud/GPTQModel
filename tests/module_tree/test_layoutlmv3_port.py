# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.layoutlmv3 import LayoutLMv3QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.layoutlmv3.configuration import LayoutLMv3Config
from gptqmodel.models.ports.layoutlmv3.modeling import LayoutLMv3Model
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


TARGETS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
           "intermediate.up", "output.down"}


def test_layoutlmv3_release():
    config = LayoutLMv3Config.load(Path(__file__).parents[1] / "fixtures/ports/layoutlmv3")
    with torch.device("meta"):
        model = LayoutLMv3Model(config)
    assert model.layoutlmv3.pos_embed.shape == (1, 197, 768)
    assert len(model.layoutlmv3.encoder.layer) == 12
    plan = ModulePlan.from_tree(LayoutLMv3QModel.module_tree)
    for layer in model.layoutlmv3.encoder.layer:
        owners = {k.rpartition(".")[0] for k in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"attention.output.LayerNorm", "output.LayerNorm"}


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_layoutlmv3_reload(tmp_path, recipe):
    config = LayoutLMv3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                              num_hidden_layers=2, input_size=32, coordinate_size=12, shape_size=8,
                              max_2d_position_embeddings=1024, rel_pos_bins=32, max_rel_pos=128,
                              rel_2d_pos_bins=64, max_rel_2d_pos=256)
    native = LayoutLMv3Model(config).eval()
    state = native.state_dict()
    state["layoutlmv3.encoder.layer.0.attention.self.query.weight"] = state.pop(
        "layoutlmv3.encoder.layer.0.attention.self.q.weight"
    )
    native.save(tmp_path, state_dict=state)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(), "backend": BACKEND.TORCH,
               "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, device="cpu", fallback=None, offload_to_disk=recipe is GPTQConfig)
    loaded = GPTQModel.load(tmp_path, quant=quant, **options)
    rows = [{"input_ids": torch.tensor([[0, i, 2, 1]]), "attention_mask": torch.tensor([[1, 1, 1, 0]]),
             "pixel_values": torch.randn(1, 3, 32, 32),
             "bbox": torch.tensor([[[0,0,0,0],[10,20,30,40],[0,0,0,0],[0,0,0,0]]])}
            for i in range(8, 12)]
    row = rows[0]
    with torch.inference_mode():
        changed = dict(row, input_ids=torch.tensor([[0, 8, 2, 7]]))
        torch.testing.assert_close(native(**row).last_hidden_state[:, :3], native(**changed).last_hidden_state[:, :3])
        assert native(input_ids=row["input_ids"]).last_hidden_state.size(1) == 4
        assert native(pixel_values=row["pixel_values"]).last_hidden_state.size(1) == 5
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, device="cpu", **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"layoutlmv3.encoder.layer.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        result = packed.model(**row).last_hidden_state
        assert result.shape == (1, 9, 64) and result.isfinite().all()
        torch.testing.assert_close(result, loaded.model(**row).last_hidden_state, rtol=0, atol=0)


def test_layoutlmv3_rejects_task_head():
    with pytest.raises(ValueError, match="base encoder"):
        LayoutLMv3Config(architectures=["LayoutLMv3ForTokenClassification"])
