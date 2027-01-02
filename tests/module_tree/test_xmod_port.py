# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.bert_decoders import XmodDecoderQModel
from gptqmodel.models.definitions.xmod import XmodEncoderQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.xmod import XmodConfig, XmodModel


_TINY = {
    "vocab_size": 72, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
    "num_hidden_layers": 2, "languages": ["de_CH", "fr_CH"], "architectures": ["XmodModel"],
}


def test_xmod_encoder_routes_and_preserves_adapters():
    config = XmodConfig(**_TINY)
    assert select_model_definition("xmod", config) is XmodEncoderQModel
    assert local_model_loader_for_config(config.to_dict()) is XmodEncoderQModel.loader
    decoder = XmodConfig(architectures=["XmodForCausalLM"], is_decoder=True)
    assert select_model_definition("xmod", decoder) is XmodDecoderQModel
    assert local_model_loader_for_config(decoder.to_dict()) is XmodDecoderQModel.loader
    plan = ModulePlan.from_tree(XmodEncoderQModel.module_tree)
    model = XmodModel(config)
    for layer in model.encoder.layer:
        assert not plan.find("output.adapter_modules").quantize
        linears = {name for name, module in layer.named_modules()
                   if isinstance(module, torch.nn.Linear) and not name.startswith("output.adapter_modules.")}
        assert {name for name in linears if plan.find(name).quantize} == {
            "attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
            "intermediate.up", "output.down",
        }


@pytest.mark.parametrize(("attention", "pre_norm"), [("eager", False), ("sdpa", True)])
@torch.inference_mode()
def test_xmod_mixed_language_batches(attention, pre_norm):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"pre_norm": pre_norm, "adapter_layer_norm": pre_norm, "default_language": "de_CH"}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(66)
        oracle = reference.XmodModel(reference.XmodConfig(**options)).eval()
        model = XmodModel(XmodConfig(**options, attn_implementation=attention)).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[0, 4, 2, 1], [0, 5, 7, 2], [0, 6, 2, 1]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(1).long(), "output_hidden_states": True}
    routes = torch.tensor([0, 1, 0])
    expected = oracle(**batch, lang_ids=routes)
    for lang_ids in (routes, routes[:, None]):
        actual = model(**batch, lang_ids=lang_ids)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(model(**batch).last_hidden_state, oracle(**batch).last_hidden_state)
    with pytest.raises(ValueError, match="language ID"):
        model(**batch, lang_ids=torch.tensor([0, -1, 0]))


@pytest.mark.parametrize("tied", [False, True])
@torch.inference_mode()
def test_xmod_masked_language_routing_and_loss(tied):
    from gptqmodel.models.definitions.xmod import XmodMaskedLMQModel
    from gptqmodel.models.ports.xmod import XmodForMaskedLM

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"architectures": ["XmodForMaskedLM"], "tie_word_embeddings": tied}
    config = XmodConfig(**options)
    assert local_model_loader_for_config(config.to_dict()) is XmodMaskedLMQModel.loader
    assert select_model_definition("xmod", config) is XmodMaskedLMQModel
    assert XmodMaskedLMQModel.module_tree == ["roberta", *XmodEncoderQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(67)
        oracle = reference.XmodForMaskedLM(reference.XmodConfig(**options)).eval()
        model = XmodForMaskedLM(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) is tied
    ids = torch.tensor([[0, 4, 2, 1], [0, 5, 4, 2], [0, 4, 2, 1]])
    batch = {
        "input_ids": ids, "attention_mask": ids.ne(1).long(), "lang_ids": torch.tensor([0, 1, 1]),
        "labels": torch.where(ids == 4, 7, -100), "output_hidden_states": True,
    }
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@pytest.mark.parametrize("labels", [1, 3])
@torch.inference_mode()
def test_xmod_sequence_scores_and_loss(labels):
    from gptqmodel.models.definitions.xmod import XmodSequenceQModel
    from gptqmodel.models.ports.xmod import XmodForSequenceClassification

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"architectures": ["XmodForSequenceClassification"], "num_labels": labels}
    config = XmodConfig(**options)
    assert local_model_loader_for_config(config.to_dict()) is XmodSequenceQModel.loader
    assert select_model_definition("xmod", config) is XmodSequenceQModel
    assert XmodSequenceQModel.module_tree == ["roberta", *XmodEncoderQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(68)
        oracle = reference.XmodForSequenceClassification(reference.XmodConfig(**options)).eval()
        model = XmodForSequenceClassification(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[0, 4, 2, 1], [0, 5, 4, 2], [0, 4, 2, 1]])
    batch = {
        "input_ids": ids, "attention_mask": ids.ne(1).long(), "lang_ids": torch.tensor([0, 1, 1]),
        "labels": torch.tensor([0.2, 0.8, 0.3]) if labels == 1 else torch.tensor([2, 0, 1]),
        "output_hidden_states": True,
    }
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@torch.inference_mode()
def test_xmod_token_scores_and_ignored_labels():
    from gptqmodel.models.definitions.xmod import XmodTokenQModel
    from gptqmodel.models.ports.xmod import XmodForTokenClassification

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"architectures": ["XmodForTokenClassification"], "num_labels": 9, "classifier_dropout": 0.0}
    config = XmodConfig(**options)
    assert local_model_loader_for_config(config.to_dict()) is XmodTokenQModel.loader
    assert select_model_definition("xmod", config) is XmodTokenQModel
    assert XmodTokenQModel.module_tree == ["roberta", *XmodEncoderQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(69)
        oracle = reference.XmodForTokenClassification(reference.XmodConfig(**options)).eval()
        model = XmodForTokenClassification(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    assert model.dropout.p == oracle.dropout.p
    ids = torch.tensor([[0, 4, 2, 1], [0, 5, 4, 2], [0, 4, 2, 1]])
    batch = {
        "input_ids": ids, "attention_mask": ids.ne(1).long(), "lang_ids": torch.tensor([0, 1, 1]),
        "labels": torch.tensor([[-100, 8, -100, -100], [-100, 3, 7, -100], [-100, 0, -100, -100]]),
        "output_hidden_states": True,
    }
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@torch.inference_mode()
def test_xmod_span_scores_and_loss():
    from gptqmodel.models.definitions.xmod import XmodQuestionAnsweringQModel
    from gptqmodel.models.ports.xmod import XmodForQuestionAnswering

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"architectures": ["XmodForQuestionAnswering"]}
    config = XmodConfig(**options)
    assert local_model_loader_for_config(config.to_dict()) is XmodQuestionAnsweringQModel.loader
    assert select_model_definition("xmod", config) is XmodQuestionAnsweringQModel
    assert XmodQuestionAnsweringQModel.module_tree == ["roberta", *XmodEncoderQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(70)
        oracle = reference.XmodForQuestionAnswering(reference.XmodConfig(**options)).eval()
        model = XmodForQuestionAnswering(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[0, 4, 2, 2, 6, 2, 1], [0, 5, 2, 2, 4, 7, 2]])
    batch = {
        "input_ids": ids, "attention_mask": ids.ne(1).long(), "lang_ids": torch.tensor([1, 0]),
        "start_positions": torch.tensor([4, 4]), "end_positions": torch.tensor([4, 5]), "output_hidden_states": True,
    }
    actual, expected = model(**batch), oracle(**batch)
    torch.testing.assert_close(actual.start_logits, expected.start_logits)
    torch.testing.assert_close(actual.end_logits, expected.end_logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    with pytest.raises(ValueError, match="start and end"):
        XmodForQuestionAnswering(XmodConfig(**options, num_labels=3))


@torch.inference_mode()
def test_xmod_choice_language_expansion():
    from gptqmodel.models.definitions.xmod import XmodMultipleChoiceQModel
    from gptqmodel.models.ports.xmod import XmodForMultipleChoice

    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _TINY | {"architectures": ["XmodForMultipleChoice"]}
    config = XmodConfig(**options)
    assert local_model_loader_for_config(config.to_dict()) is XmodMultipleChoiceQModel.loader
    assert select_model_definition("xmod", config) is XmodMultipleChoiceQModel
    assert XmodMultipleChoiceQModel.module_tree == ["roberta", *XmodEncoderQModel.module_tree]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        oracle = reference.XmodForMultipleChoice(reference.XmodConfig(**options)).eval()
        model = XmodForMultipleChoice(config).eval()
    model.load_state_dict({checkpoint_key(k): t for k, t in oracle.state_dict().items()}, strict=True)
    ids = torch.arange(2, 32).reshape(2, 3, 5)
    ids[1, 0, -1] = 1
    mask = ids.ne(1).long()
    labels = torch.tensor([2, 1])
    # Score each language separately to avoid relying on reference batch expansion.
    scores = []
    for i, language in enumerate(config.languages):
        oracle.config.default_language = language
        scores.append(oracle(input_ids=ids[i:i+1], attention_mask=mask[i:i+1]).logits)
    expected = torch.cat(scores)
    routes = torch.arange(2)
    for langs in (routes, routes[:, None], routes[:, None].expand(-1, 3), routes.repeat_interleave(3)):
        actual = model(ids, attention_mask=mask, labels=labels, lang_ids=langs)
        torch.testing.assert_close(actual.logits, expected)
        torch.testing.assert_close(actual.loss, torch.nn.functional.cross_entropy(expected, labels))
    mixed = model(ids.transpose(0, 1), attention_mask=mask.transpose(0, 1), lang_ids=routes.expand(3, -1))
    torch.testing.assert_close(mixed.logits, expected.T)
    with pytest.raises(ValueError, match="question or candidate"):
        model(ids, lang_ids=torch.tensor([0, 1, 0]))
