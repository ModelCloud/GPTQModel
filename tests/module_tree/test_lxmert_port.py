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
from gptqmodel.models.definitions.lxmert import LxmertQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.lxmert.configuration import LxmertConfig
from gptqmodel.models.ports.lxmert.modeling import LxmertForPreTraining, LxmertForQuestionAnswering
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


TARGETS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
           "intermediate.up", "output.down"}


def test_lxmert_release():
    config = LxmertConfig.load(Path(__file__).parents[1] / "fixtures/ports/lxmert")
    with torch.device("meta"):
        model = LxmertForQuestionAnswering(config)
    assert model.answer_head[-1].out_features == 3129
    assert len(model.lxmert.encoder.layer) == 9
    plan = ModulePlan.from_tree(LxmertQModel.module_tree)
    for layer in model.lxmert.encoder.layer:
        owners = {k.rpartition(".")[0] for k in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"attention.output.LayerNorm", "output.LayerNorm"}


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls", [LxmertForPreTraining, LxmertForQuestionAnswering])
def test_lxmert_reload(tmp_path, recipe, model_cls):
    config = LxmertConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                              l_layers=2, r_layers=1, x_layers=1, visual_feat_dim=32, num_qa_labels=7)
    native = model_cls(config).eval()
    state = native.state_dict()
    state["lxmert.encoder.layer.0.attention.self.query.weight"] = state.pop(
        "lxmert.encoder.layer.0.attention.self.q.weight"
    )
    native.save(tmp_path, state_dict=state)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(), "backend": BACKEND.TORCH,
               "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [{"input_ids": torch.tensor([[2, i, 4, 5, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
             "visual_pos": torch.rand(1, 4, 4), "visual_feats": torch.randn(1, 4, 32),
             "visual_attention_mask": torch.tensor([[1, 1, 1, 0]])}
            for i in range(8, 12)]
    with torch.inference_mode():
        row = rows[0]
        logits = native(**row).question_answering_score
        short = native(visual_pos=row["visual_pos"][:, :-1], input_ids=row["input_ids"][:, :-1], visual_feats=row["visual_feats"][:, :-1])
        torch.testing.assert_close(logits, short.question_answering_score, atol=1e-5, rtol=1e-5)
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"lxmert.encoder.layer.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        assert type(packed.model) is model_cls
        if model_cls is LxmertForPreTraining:
            assert packed.model.get_output_embeddings().weight is packed.model.get_input_embeddings().weight
            torch.testing.assert_close(dict(packed.model(**row)), dict(loaded.model(**row)), rtol=0, atol=0)
            for key, weight in native.obj_predict_head.state_dict().items():
                torch.testing.assert_close(packed.model.obj_predict_head.state_dict()[key], weight.bfloat16(), atol=0, rtol=0)
        result = packed.model(**row).question_answering_score
        assert result.shape == (1, 7) and result.isfinite().all()
        torch.testing.assert_close(result, loaded.model(**row).question_answering_score, rtol=0, atol=0)
        torch.testing.assert_close(packed.model.answer_head[-1].weight, native.answer_head[-1].weight.bfloat16())


@pytest.mark.parametrize(("source", "target"), [
    ("visual_attention.att.value", "exchange.self.v"),
    ("visual_attention.output.dense", "exchange.output.out"),
    ("lang_self_att.self.query", "language.attention.self.q"),
    ("visn_inter.dense", "vision.intermediate.up"),
    ("lang_output.dense", "language.output.down"),
])
def test_exchange_names(source, target):
    key = LxmertQModel.checkpoint_key_for_load
    prefix = "lxmert.encoder.x_layers.0."
    converted = key(prefix + source + ".weight")
    assert converted == prefix + target + ".weight"
    assert key(converted) == converted


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_lxmert_features(tmp_path, recipe):
    config = LxmertConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                          l_layers=2, r_layers=1, x_layers=1, visual_feat_dim=32, num_qa_labels=7)
    qa = LxmertForQuestionAnswering(config).eval()
    features = qa.lxmert
    state = features.state_dict()
    state["encoder.layer.0.attention.self.query.weight"] = state.pop("encoder.layer.0.attention.self.q.weight")
    features.save(tmp_path, state_dict=state)
    cpu = PlacementConfig(device="cpu")
    options = {"attn": EagerAttn(), "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    dense = GPTQModel.load(tmp_path, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), **options)
    torch.testing.assert_close(dense.model.state_dict(), features.state_dict(), atol=0, rtol=0)
    rows = [{"input_ids": torch.tensor([[2, i, 4, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 0]]),
                 "visual_pos": torch.rand(1, 3, 4), "visual_feats": torch.randn(1, 3, 32),
                 "visual_attention_mask": torch.tensor([[1, 1, 0]])} for i in range(8, 12)]
    with torch.inference_mode():
        result = dense.model(**rows[0])
        assert result.language_output.shape == (1, 4, 64)
        assert result.vision_output.shape == (1, 3, 64)
        torch.testing.assert_close(qa.answer_head(result.pooled_output), qa(**rows[0]).question_answering_score)
    quant = recipe(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    options["dtypes"] = DtypeConfig(compute=torch.bfloat16)
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    with torch.inference_mode():
        expected = loaded.model(**rows[0])
    loaded.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert {k for k, v in packed.model.named_modules() if isinstance(v, BaseQuantLinear)} == {
        f"encoder.layer.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        actual = packed.model(**rows[0])
        for key in ("language_output", "vision_output", "pooled_output"):
            assert actual[key].isfinite().all()
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


@torch.inference_mode()
def test_lxmert_pretraining_heads():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = {"vocab_size": 64, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
               "l_layers": 2, "r_layers": 1, "x_layers": 1, "visual_feat_dim": 32, "num_qa_labels": 7,
               "num_attr_labels": 3, "num_object_labels": 5, "pad_token_id": 0}
    oracle = reference.LxmertForPreTraining(reference.LxmertConfig(**options, attn_implementation="eager")).eval()
    model = LxmertForPreTraining(LxmertConfig(**options)).eval()
    model.load_state_dict({LxmertQModel.checkpoint_key_for_load(k): v for k, v in oracle.state_dict().items()})
    inputs = {"input_ids": torch.tensor([[2, 3, 4, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 0]]),
              "visual_feats": torch.randn(1, 4, 32), "visual_pos": torch.rand(1, 4, 4),
              "visual_attention_mask": torch.tensor([[1, 1, 1, 0]])}
    torch.testing.assert_close(dict(model(**inputs)), dict(oracle(**inputs)))
    with pytest.raises(ValueError, match="inference"):
        model(**inputs, labels=inputs["input_ids"])
