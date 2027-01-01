# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.layoutlmv3 import LayoutLMv3QModel, LayoutLMv3SequenceQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.layoutlmv3.configuration import LayoutLMv3Config
from gptqmodel.models.ports.layoutlmv3.modeling import (
    LayoutLMv3ForQuestionAnswering,
    LayoutLMv3ForSequenceClassification,
    LayoutLMv3ForTokenClassification,
    LayoutLMv3Model,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


TARGETS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
           "intermediate.up", "output.down"}


@pytest.mark.parametrize("task", [LayoutLMv3Model, LayoutLMv3ForSequenceClassification])
def test_layoutlmv3_release(task):
    config = LayoutLMv3Config.load(Path(__file__).parents[1] / "fixtures/ports/layoutlmv3")
    config.architectures = [task.__name__]
    config.num_labels = 16
    definition = select_model_definition(config.model_type, config)
    with torch.device("meta"):
        model = task(config)
    if task is LayoutLMv3ForSequenceClassification:
        assert definition is LayoutLMv3SequenceQModel
        assert len(model.state_dict()) == 216
        assert model.classifier.dense.weight.shape == (768, 768)
        assert model.classifier.out_proj.weight.shape == (16, 768)
    else:
        assert definition is LayoutLMv3QModel
    assert model.layoutlmv3.pos_embed.shape == (1, 197, 768)
    assert len(model.layoutlmv3.encoder.layer) == 12
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in model.layoutlmv3.encoder.layer:
        owners = {k.rpartition(".")[0] for k in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"attention.output.LayerNorm", "output.LayerNorm"}


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("task", [
    LayoutLMv3Model, LayoutLMv3ForTokenClassification, LayoutLMv3ForQuestionAnswering, LayoutLMv3ForSequenceClassification,
])
def test_layoutlmv3_reload(tmp_path, recipe, task):
    config = LayoutLMv3Config(vocab_size=64, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                              num_hidden_layers=2, input_size=32, coordinate_size=12, shape_size=8,
                              max_2d_position_embeddings=1024, rel_pos_bins=32, max_rel_pos=128,
                              rel_2d_pos_bins=64, max_rel_2d_pos=256)
    qa = task is LayoutLMv3ForQuestionAnswering
    sequence = task is LayoutLMv3ForSequenceClassification
    config.num_labels = 2 if qa else 16 if sequence else 7
    native = task(config).eval()
    field = "last_hidden_state" if task is LayoutLMv3Model else "logits"
    if qa:
        field = "start_logits"
    state = native.state_dict()
    state["layoutlmv3.encoder.layer.0.attention.self.query.weight"] = state.pop(
        "layoutlmv3.encoder.layer.0.attention.self.q.weight"
    )
    native.save(tmp_path, state_dict=state)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(), "backend": BACKEND.TORCH,
               "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [{"input_ids": torch.tensor([[0, i, 2, 1]]), "attention_mask": torch.tensor([[1, 1, 1, 0]]),
             "pixel_values": torch.randn(1, 3, 32, 32),
             "bbox": torch.tensor([[[0,0,0,0],[10,20,30,40],[0,0,0,0],[0,0,0,0]]])}
            for i in range(8, 12)]
    row = rows[0]
    with torch.inference_mode():
        changed = dict(row, input_ids=torch.tensor([[0, 8, 2, 7]]))
        width = config.num_labels if sequence else 3
        torch.testing.assert_close(native(**row)[field][:, :width], native(**changed)[field][:, :width])
        assert native(input_ids=row["input_ids"])[field].size(1) == (16 if sequence else 4)
        if task is LayoutLMv3Model:
            assert native(pixel_values=row["pixel_values"]).last_hidden_state.size(1) == 5
        elif sequence:
            for inputs in (row, {"pixel_values": row["pixel_values"]}, {"input_ids": row["input_ids"]}):
                first = LayoutLMv3Model.forward(native, **inputs).last_hidden_state[:, 0]
                expected = native.classifier.out_proj(native.classifier.dense(first).tanh())
                torch.testing.assert_close(native(**inputs).logits, expected)
        elif qa:
            encoded = LayoutLMv3Model.forward(native, **row).last_hidden_state
            scores = native.qa_outputs.out_proj(native.qa_outputs.dense(encoded).tanh())
            answer = native(**row)
            torch.testing.assert_close(answer.start_logits, scores[..., 0])
            torch.testing.assert_close(answer.end_logits, scores[..., 1])
        else:
            with pytest.raises(ValueError, match="input_ids"):
                native(pixel_values=row["pixel_values"])
            encoded = LayoutLMv3Model.forward(native, **row).last_hidden_state
            torch.testing.assert_close(native(**row).logits, native.classifier(encoded[:, :4]))
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"layoutlmv3.encoder.layer.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        assert isinstance(packed.model, task)
        if task is LayoutLMv3ForTokenClassification:
            torch.testing.assert_close(packed.model.classifier.weight, native.classifier.weight.bfloat16(), rtol=0, atol=0)
        result = packed.model(**row)[field]
        if qa:
            assert result.shape == (1, 9)
            torch.testing.assert_close(packed.model.qa_outputs.state_dict(), native.qa_outputs.bfloat16().state_dict())
            torch.testing.assert_close(packed.model(**row).end_logits, loaded.model(**row).end_logits, atol=0, rtol=0)
        elif sequence:
            assert result.shape == (1, 16)
            torch.testing.assert_close(
                packed.model.classifier.state_dict(), native.classifier.bfloat16().state_dict(), rtol=0, atol=0
            )
        else:
            assert result.shape == ((1, 4, 7) if field == "logits" else (1, 9, 64))
        assert result.isfinite().all()
        torch.testing.assert_close(result, loaded.model(**row)[field], rtol=0, atol=0)


def test_layoutlmv3_rejects_task_head():
    with pytest.raises(ValueError, match="base encoder"):
        LayoutLMv3Config(architectures=["LayoutLMv3ForMaskedLM"])


def test_layoutlmv3_rejects_nonlinear_head():
    with pytest.raises(ValueError, match="linear token head"):
        LayoutLMv3ForTokenClassification(LayoutLMv3Config(num_labels=11))
