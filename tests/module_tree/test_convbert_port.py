# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.convbert import ConvBertMaskedQModel, ConvBertQModel, checkpoint_key
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.convbert import ConvBertConfig, ConvBertForMaskedLM, ConvBertModel


_TINY = {
    "vocab_size": 72, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
    "num_hidden_layers": 2, "conv_kernel_size": 5, "architectures": ["ConvBertModel"],
}


def test_convbert_plan_preserves_dynamic_branch():
    config = ConvBertConfig(**_TINY, embedding_size=32)
    assert select_model_definition("convbert", config) is ConvBertQModel
    model = ConvBertModel(config)
    plan = ModulePlan.from_tree(ConvBertQModel.module_tree)
    for layer in model.encoder.layer:
        linears = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in linears if plan.find(name).quantize} == {
            "attention.self.q", "attention.self.k", "attention.self.v",
            "attention.output.out", "intermediate.up", "output.down",
        }


@pytest.mark.parametrize(("attention", "width"), [("eager", 32), ("sdpa", 64)])
@torch.inference_mode()
def test_convbert_span_parity(attention, width):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(60)
        oracle = reference.ConvBertModel(reference.ConvBertConfig(**_TINY, embedding_size=width)).eval()
        model = ConvBertModel(ConvBertConfig(**_TINY, embedding_size=width, attn_implementation=attention)).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[2, 3, 1, 0, 0], [0, 4, 1, 3, 5]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "output_hidden_states": True}
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@pytest.mark.parametrize("invalid", [{"num_groups": 2}, {"conv_kernel_size": 2}, {"is_decoder": True}])
def test_convbert_rejects_unsupported_layouts(invalid):
    with pytest.raises(ValueError, match="ConvBERT"):
        ConvBertModel(ConvBertConfig(**(_TINY | invalid)))


@pytest.mark.parametrize(("tied", "width"), [(True, 32), (False, 64)])
@torch.inference_mode()
def test_convbert_masked_prediction(tied, width):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {
        "architectures": ["ConvBertForMaskedLM"], "tie_word_embeddings": tied, "embedding_size": width,
        "hidden_act": "relu" if tied else "gelu",
    }
    config = ConvBertConfig(**options)
    assert select_model_definition("convbert", config) is ConvBertMaskedQModel
    assert ConvBertMaskedQModel.module_tree == ["convbert", *ConvBertQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(61)
        oracle = reference.ConvBertForMaskedLM(reference.ConvBertConfig(**options)).eval()
        model = ConvBertForMaskedLM(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) is tied
    ids = torch.tensor([[2, 4, 1, 0, 0], [3, 7, 2, 4, 1]])
    labels = torch.where(ids == 4, 6, -100)
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": labels, "output_hidden_states": True}
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@pytest.mark.parametrize("labels", [1, 3])
@torch.inference_mode()
def test_convbert_sentence_scores(labels):
    from gptqmodel.models.definitions.convbert import ConvBertSequenceQModel
    from gptqmodel.models.ports.convbert import ConvBertForSequenceClassification

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {
        "architectures": ["ConvBertForSequenceClassification"], "num_labels": labels,
        "embedding_size": 32, "hidden_act": "relu", "classifier_dropout": 0.2,
    }
    config = ConvBertConfig(**options)
    assert select_model_definition("convbert", config) is ConvBertSequenceQModel
    assert ConvBertSequenceQModel.module_tree == ["convbert", *ConvBertQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(62)
        oracle = reference.ConvBertForSequenceClassification(reference.ConvBertConfig(**options)).eval()
        model = ConvBertForSequenceClassification(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[2, 4, 1, 0, 0], [2, 7, 2, 4, 1]])
    targets = torch.tensor([0.3, 0.6]) if labels == 1 else torch.tensor([0, 2])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": targets, "output_hidden_states": True}
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@torch.inference_mode()
def test_convbert_token_scores_and_ignored_labels():
    from gptqmodel.models.definitions.convbert import ConvBertTokenQModel
    from gptqmodel.models.ports.convbert import ConvBertForTokenClassification

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {
        "architectures": ["ConvBertForTokenClassification"], "num_labels": 7,
        "embedding_size": 32, "classifier_dropout": 0.0,
    }
    config = ConvBertConfig(**options)
    assert select_model_definition("convbert", config) is ConvBertTokenQModel
    assert ConvBertTokenQModel.module_tree == ["convbert", *ConvBertQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(63)
        oracle = reference.ConvBertForTokenClassification(reference.ConvBertConfig(**options)).eval()
        model = ConvBertForTokenClassification(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    assert model.dropout.p == oracle.dropout.p
    ids = torch.tensor([[2, 4, 1, 0, 0], [2, 7, 2, 4, 1]])
    labels = torch.tensor([[-100, 1, -100, -100, -100], [-100, 5, 6, 0, -100]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": labels, "output_hidden_states": True}
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@torch.inference_mode()
def test_convbert_question_answering_spans():
    from gptqmodel.models.definitions.convbert import ConvBertQuestionAnsweringQModel
    from gptqmodel.models.ports.convbert import ConvBertForQuestionAnswering

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"architectures": ["ConvBertForQuestionAnswering"], "embedding_size": 32}
    config = ConvBertConfig(**options)
    assert select_model_definition("convbert", config) is ConvBertQuestionAnsweringQModel
    assert ConvBertQuestionAnsweringQModel.module_tree == ["convbert", *ConvBertQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(64)
        oracle = reference.ConvBertForQuestionAnswering(reference.ConvBertConfig(**options)).eval()
        model = ConvBertForQuestionAnswering(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[2, 4, 1, 3, 6, 1, 0], [2, 7, 2, 1, 4, 5, 1]])
    segments = torch.tensor([[0, 0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 1, 1, 1]])
    batch = {
        "input_ids": ids, "attention_mask": ids.ne(0).long(), "token_type_ids": segments,
        "start_positions": torch.tensor([3, 4]), "end_positions": torch.tensor([3, 5]), "output_hidden_states": True,
    }
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.start_logits, expected.start_logits)
    torch.testing.assert_close(actual.end_logits, expected.end_logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@pytest.mark.parametrize("summary", [{}, {"summary_type": "first", "summary_use_proj": True, "summary_activation": "tanh"}])
@torch.inference_mode()
def test_convbert_choice_order_and_loss(summary):
    from gptqmodel.models.definitions.convbert import ConvBertMultipleChoiceQModel
    from gptqmodel.models.ports.convbert import ConvBertForMultipleChoice

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"architectures": ["ConvBertForMultipleChoice"], "embedding_size": 32} | summary
    config = ConvBertConfig(**options)
    assert select_model_definition("convbert", config) is ConvBertMultipleChoiceQModel
    assert ConvBertMultipleChoiceQModel.module_tree == ["convbert", *ConvBertQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(65)
        oracle = reference.ConvBertForMultipleChoice(reference.ConvBertConfig(**options)).eval()
        model = ConvBertForMultipleChoice(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.arange(1, 31).reshape(2, 3, 5)
    ids[0, 1, -1] = 0
    batch = {
        "input_ids": ids, "attention_mask": ids.ne(0).long(),
        "token_type_ids": torch.tensor([0, 0, 0, 1, 1]).expand_as(ids).contiguous(),
        "labels": torch.tensor([2, 0]), "output_hidden_states": True,
    }
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    with pytest.raises(ValueError, match="choices"):
        model(ids.flatten(0, 1))


def test_convbert_choice_summary_width():
    from gptqmodel.models.ports.convbert import ConvBertForMultipleChoice

    config = ConvBertConfig(**_TINY, summary_use_proj=True, summary_proj_to_labels=True)
    with pytest.raises(ValueError, match="hidden-width summary"):
        ConvBertForMultipleChoice(config)
