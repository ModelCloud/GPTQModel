# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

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
    PlacementConfig,
)
from gptqmodel.models.definitions.luke import LukeQModel, luke_definition


def checkpoint(path, aware=True, architecture="LukeModel", tied=True, **kwargs):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.LukeConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=2,
        entity_vocab_size=16, entity_emb_size=16, use_entity_aware_attention=aware,
        max_position_embeddings=32, tie_word_embeddings=tied, attn_implementation="eager", **kwargs,
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(path)
    (path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[0, 5, 6, 5, 2, 1], [0, 6, 5, 6, 5, 2]])
    entities = {
        "entity_ids": torch.tensor([[4, 8], [3, 0]]),
        "entity_attention_mask": torch.tensor([[1, 1], [1, 0]]),
        "entity_position_ids": torch.tensor([[[1, 2], [3, -1]], [[2, -1], [-1, -1]]]),
    }
    if architecture == "LukeForMultipleChoice":
        ids = torch.stack((ids, ids.flip(0), ids.roll(1, dims=1)), dim=1)
        entities = {name: torch.stack((value, value.flip(0), value), dim=1) for name, value in entities.items()}
    return reference, {"input_ids": ids, "attention_mask": ids.ne(1).long()}, entities


@torch.inference_mode()
@pytest.mark.parametrize("aware", [True, False])
def test_luke_entity_attention(tmp_path, aware):
    reference, words, entities = checkpoint(tmp_path, aware)
    model = LukeQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    for inputs in (words, words | entities):
        opts = {"output_attentions": True, "output_hidden_states": True}
        actual, expected = model(**inputs, **opts), reference(**inputs, **opts)
        for name in ("last_hidden_state", "hidden_states", "pooler_output", "entity_last_hidden_state",
                     "entity_hidden_states", "attentions"):
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [
    "LukeModel", "LukeForMaskedLM", "LukeForSequenceClassification", "LukeForTokenClassification",
    "LukeForQuestionAnswering", "LukeForMultipleChoice",
])
def test_luke_reloads_dense_entity_queries(tmp_path, method, architecture):
    _, words, entities = checkpoint(tmp_path, architecture=architecture)
    prefix = "" if architecture == "LukeModel" else "luke."
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    wrapped.quantize(CalibrationConfig(dataset=[words], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert targets == {
        f"{prefix}encoder.layer.{i}.{projection}" for i in range(2)
        for projection in ("attention.self.q", "attention.self.k", "attention.self.v",
                           "attention.output.out", "intermediate.up", "output.down")
    }
    with torch.inference_mode():
        actual, expected = packed(**words, **entities), wrapped(**words, **entities)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple(), atol=0, rtol=0)
    if architecture == "LukeForMaskedLM":
        assert packed.model.entity_predictions.decoder.weight is packed.model.luke.entity_embeddings.entity_embeddings.weight
        assert packed.model.lm_head.decoder.weight is not packed.model.get_input_embeddings().weight


@torch.inference_mode()
@pytest.mark.parametrize("tied", [True, False])
def test_luke_word_and_entity_predictions(tmp_path, tied):
    architecture = "LukeForMaskedLM"
    reference, words, entities = checkpoint(tmp_path, architecture=architecture, tied=tied)
    model = luke_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.entity_predictions.decoder.weight is model.luke.entity_embeddings.entity_embeddings.weight) is tied
    assert model.lm_head.decoder.weight is not model.get_input_embeddings().weight
    labels = words["input_ids"].masked_fill(words["attention_mask"] == 0, -100)
    entity_labels = entities["entity_ids"].masked_fill(entities["entity_attention_mask"] == 0, -100)
    for inputs in (words, words | entities | {"entity_labels": entity_labels}):
        actual, expected = model(**inputs, labels=labels), reference(**inputs, labels=labels)
        torch.testing.assert_close(actual.logits, expected.logits)
        torch.testing.assert_close(actual.entity_logits, expected.entity_logits)
        torch.testing.assert_close(actual.loss, expected.loss)


@torch.inference_mode()
@pytest.mark.parametrize("labels", [torch.tensor([0, 2]), torch.tensor([0.4, -0.5])])
def test_luke_sequence_predictions(tmp_path, labels):
    architecture = "LukeForSequenceClassification"
    reference, words, entities = checkpoint(tmp_path, architecture=architecture, num_labels=3 if labels.dtype == torch.long else 1)
    model = luke_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    for inputs in (words, words | entities):
        actual = model(**inputs, labels=labels, output_hidden_states=True, output_attentions=True)
        expected = reference(**inputs, labels=labels, output_hidden_states=True, output_attentions=True)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())


@torch.inference_mode()
def test_luke_token_predictions_exclude_entity_rows(tmp_path):
    architecture = "LukeForTokenClassification"
    reference, words, entities = checkpoint(tmp_path, architecture=architecture, num_labels=3)
    model = luke_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    labels = (words["input_ids"] % 3).masked_fill(words["attention_mask"] == 0, -100)
    for inputs in (words, words | entities):
        actual = model(**inputs, labels=labels, output_hidden_states=True, output_attentions=True)
        expected = reference(**inputs, labels=labels, output_hidden_states=True, output_attentions=True)
        assert actual.logits.shape == (*labels.shape, 3)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())


@torch.inference_mode()
def test_luke_answer_spans_index_word_states(tmp_path):
    architecture = "LukeForQuestionAnswering"
    reference, words, entities = checkpoint(tmp_path, architecture=architecture)
    model = luke_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    for inputs in (words, words | entities):
        batch = inputs | {
            "start_positions": torch.tensor([1, 2]), "end_positions": torch.tensor([2, 3]),
            "output_hidden_states": True, "output_attentions": True,
        }
        actual, expected = model(**batch), reference(**batch)
        assert actual.start_logits.shape == actual.end_logits.shape == words["input_ids"].shape
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())


@torch.inference_mode()
def test_luke_choices_preserve_entity_assignments(tmp_path):
    architecture = "LukeForMultipleChoice"
    reference, words, entities = checkpoint(tmp_path, architecture=architecture)
    model = luke_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    for inputs in (words, words | entities):
        batch = inputs | {"labels": torch.tensor([1, 2]), "output_hidden_states": True, "output_attentions": True}
        actual, expected = model(**batch), reference(**batch)
        assert actual.logits.shape == (2, 3)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())
        reversed_choices = model(**{name: value.flip(1) for name, value in inputs.items()})
        torch.testing.assert_close(reversed_choices.logits, expected.logits.flip(1))
    with pytest.raises(ValueError, match="choice axes"):
        model(**words, entity_ids=entities["entity_ids"].transpose(0, 1))
