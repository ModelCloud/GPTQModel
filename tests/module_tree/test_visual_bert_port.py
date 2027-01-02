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
from gptqmodel.models.definitions.visual_bert import VisualBertPreTrainingQModel, VisualBertQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.visual_bert.configuration import VisualBertConfig
from gptqmodel.models.ports.visual_bert.modeling import (
    VisualBertForMultipleChoice,
    VisualBertForPreTraining,
    VisualBertForQuestionAnswering,
    VisualBertForVisualReasoning,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


TARGETS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
           "intermediate.up", "output.down"}


def test_visual_bert_release():
    config = VisualBertConfig.load(Path(__file__).parents[1] / "fixtures/ports/visual_bert")
    with torch.device("meta"):
        model = VisualBertForQuestionAnswering(config)
    assert model.cls.out_features == 3129
    assert len(model.visual_bert.encoder.layer) == 12
    assert VisualBertPreTrainingQModel.module_tree == VisualBertQModel.module_tree
    plan = ModulePlan.from_tree(VisualBertQModel.module_tree)
    for layer in model.visual_bert.encoder.layer:
        owners = {k.rpartition(".")[0] for k in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"attention.output.LayerNorm", "output.LayerNorm"}


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("head", [VisualBertForQuestionAnswering, VisualBertForVisualReasoning, VisualBertForMultipleChoice, VisualBertForPreTraining])
def test_visual_bert_reload(tmp_path, recipe, head):
    labels = 2 if head is VisualBertForVisualReasoning else 7
    config = VisualBertConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                              num_hidden_layers=2, visual_embedding_dim=32, num_labels=labels)
    native = head(config).eval()
    state = native.state_dict()
    state["visual_bert.encoder.layer.0.attention.self.query.weight"] = state.pop(
        "visual_bert.encoder.layer.0.attention.self.q.weight"
    )
    native.save(tmp_path, state_dict=state)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(), "backend": BACKEND.TORCH,
               "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [{"input_ids": torch.tensor([[2, i, 4, 5, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
             "visual_embeds": torch.randn(1, 4, 32), "visual_attention_mask": torch.tensor([[1, 1, 1, 0]])}
            for i in range(8, 12)]
    if head is VisualBertForMultipleChoice:
        rows = [{k: torch.stack([row[k], other[k]], dim=1) for k in row}
                for row, other in zip(rows, reversed(rows))]
    with torch.inference_mode():
        row = rows[0]
        full = native(**row)
        short = native(input_ids=row["input_ids"][..., :-1], visual_embeds=row["visual_embeds"][..., :-1, :])
        if head is VisualBertForPreTraining:
            # Removing a masked text token shifts the region slots one position left.
            kept = full.prediction_logits[:, [0, 1, 2, 3, 5, 6, 7]]
            torch.testing.assert_close(kept, short.prediction_logits, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(full.seq_relationship_logits, short.seq_relationship_logits)
        else:
            torch.testing.assert_close(full.logits, short.logits, atol=1e-5, rtol=1e-5)
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"visual_bert.encoder.layer.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        assert isinstance(packed.model, head)
        if head is VisualBertForPreTraining:
            assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
            before, after = loaded.model(**row), packed.model(**row)
            assert after.prediction_logits.shape == (1, 9, 64)
            assert after.seq_relationship_logits.shape == (1, 2)
            for key in ("prediction_logits", "seq_relationship_logits"):
                torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)
            return
        result = packed.model(**row).logits
        assert result.shape == (1, 2 if head is VisualBertForMultipleChoice else labels)
        assert result.isfinite().all()
        torch.testing.assert_close(result, loaded.model(**row).logits, rtol=0, atol=0)
        torch.testing.assert_close(packed.model.cls.weight, native.cls.weight.bfloat16())


@pytest.mark.parametrize("mask", [[1, 0, 0], [0, 1, 1]])
def test_question_index_never_wraps_into_region_states(mask):
    config = VisualBertConfig(vocab_size=16, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                              num_hidden_layers=1, visual_embedding_dim=8, num_labels=2)
    model = VisualBertForQuestionAnswering(config).eval()
    with pytest.raises(ValueError, match="right padding"):
        model(input_ids=torch.ones(1, 3, dtype=torch.long), attention_mask=torch.tensor([mask]),
              visual_embeds=torch.ones(1, 2, 8))


def test_visual_reasoning_classifies_pooled_first_token():
    config = VisualBertConfig(vocab_size=16, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                              num_hidden_layers=1, visual_embedding_dim=8, num_labels=2)
    model = VisualBertForVisualReasoning(config).eval()
    inputs = {"input_ids": torch.tensor([[2, 3, 4], [5, 6, 7]]), "visual_embeds": torch.randn(2, 4, 8)}
    encoded = []
    model.visual_bert.encoder.register_forward_hook(
        lambda _model, _inputs, output: encoded.append(output.last_hidden_state)
    )
    with torch.inference_mode():
        logits = model(**inputs).logits
        expected = model.cls(model.visual_bert.pooler.dense(encoded[0][:, 0]).tanh())
        torch.testing.assert_close(logits, expected)


def test_visual_bert_vcr_scores_choices_independently():
    config = VisualBertConfig(vocab_size=16, hidden_size=32, intermediate_size=64, num_attention_heads=4,
                              num_hidden_layers=1, visual_embedding_dim=8)
    model = VisualBertForMultipleChoice(config).eval()
    assert model.cls.out_features == 1
    inputs = {
        "input_ids": torch.randint(0, 16, (2, 3, 5)),
        "attention_mask": torch.tensor([1, 1, 1, 1, 0]).expand(2, 3, 5),
        "visual_embeds": torch.randn(2, 1, 4, 8).expand(2, 3, 4, 8),
        "visual_token_type_ids": torch.randint(0, 2, (2, 3, 4)),
        "visual_attention_mask": torch.tensor([1, 1, 1, 0]).expand(2, 3, 4),
    }
    with torch.inference_mode():
        expected = torch.cat([
            VisualBertForVisualReasoning.forward(model, **{k: v[:, i] for k, v in inputs.items()}).logits
            for i in range(3)
        ], dim=1)
        torch.testing.assert_close(model(**inputs).logits, expected)

    with pytest.raises(ValueError, match="matching"):
        model(**dict(inputs, visual_embeds=inputs["visual_embeds"].reshape(3, 2, 4, 8)))
    with pytest.raises(ValueError, match="per-choice"):
        model(**dict(inputs, attention_mask=inputs["attention_mask"].reshape(3, 2, 5)))
    with pytest.raises(ValueError, match="nonempty"):
        model(**{k: v[:, :0] for k, v in inputs.items()})


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_visual_bert_features(tmp_path, recipe):
    from gptqmodel.models.ports.visual_bert.modeling import VisualBertModel

    config = VisualBertConfig(vocab_size=64, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                              num_hidden_layers=2, visual_embedding_dim=32)
    native = VisualBertModel(config).eval()
    prefix = "visual_bert." if recipe is GPTQConfig else ""
    state = {prefix + k.replace(".self.q.", ".self.query."): v for k, v in native.state_dict().items()}
    native.save(tmp_path, state_dict=state)
    cpu = PlacementConfig(device="cpu")
    options = {"attn": EagerAttn(), "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    dense = GPTQModel.load(tmp_path, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), **options)
    torch.testing.assert_close(native.state_dict(), dense.model.state_dict(), rtol=0, atol=0)
    rows = [{"input_ids": torch.tensor([[2, i, 4, 0]]), "attention_mask": torch.tensor([[1, 1, 1, 0]]),
             "visual_embeds": torch.randn(1, 4, 32), "visual_attention_mask": torch.tensor([[1, 1, 0, 0]])}
            for i in range(8, 12)]
    row = rows[0]
    with torch.inference_mode():
        features = dense.model(**row)
        short = native(input_ids=row["input_ids"][:, :3], visual_embeds=row["visual_embeds"][:, :2])
        torch.testing.assert_close(features.last_hidden_state[:, [0, 1, 2, 4, 5]], short.last_hidden_state)
        torch.testing.assert_close(features.pooler_output, short.pooler_output)
    options["dtypes"] = DtypeConfig(compute=torch.bfloat16)
    quant = recipe(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    loaded.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, VisualBertModel)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"encoder.layer.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        expected, actual = loaded.model(**row), packed.model(**row)
        assert actual.last_hidden_state.shape == (1, 8, 64)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=0, atol=0)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, rtol=0, atol=0)
        torch.testing.assert_close(packed.model.embeddings.visual_projection.weight,
                                   native.embeddings.visual_projection.weight.bfloat16())
        torch.testing.assert_close(packed.model.pooler.dense.weight, native.pooler.dense.weight.bfloat16())


@torch.inference_mode()
def test_visual_bert_pretraining_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4,
               "num_hidden_layers": 1, "visual_embedding_dim": 8, "attn_implementation": "eager"}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        oracle = reference.VisualBertForPreTraining(reference.VisualBertConfig(**options)).eval()
        model = VisualBertForPreTraining(VisualBertConfig(**options)).eval()
        regions = torch.randn(2, 3, 8)
    translate = VisualBertPreTrainingQModel.checkpoint_key_for_load
    model.load_state_dict({translate(k): v for k, v in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[2, 3, 4, 5], [2, 6, 5, 0]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "visual_embeds": regions,
             "visual_attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]])}
    expected = oracle(**batch)
    actual = model(**batch)
    torch.testing.assert_close(actual.prediction_logits, expected.prediction_logits)
    torch.testing.assert_close(actual.seq_relationship_logits, expected.seq_relationship_logits)
