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
from gptqmodel.models.definitions.distilbert import (
    DistilBertMaskedQModel,
    DistilBertMultipleChoiceQModel,
    DistilBertQAQModel,
    DistilBertQModel,
    DistilBertSequenceQModel,
    DistilBertTokenQModel,
    distilbert_definition,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.distilbert.checkpoint import checkpoint_key
from gptqmodel.models.ports.distilbert.modeling import (
    DistilBertConfig,
    DistilBertForMaskedLM,
    DistilBertForMultipleChoice,
    DistilBertForQuestionAnswering,
    DistilBertForSequenceClassification,
    DistilBertForTokenClassification,
    DistilBertModel,
)
from gptqmodel.models.ports.native.auto import NativeModel


def test_distilbert_plan():
    assert distilbert_definition(["DistilBertModel"]) is DistilBertQModel
    with pytest.raises(ValueError, match="Unsupported"):
        distilbert_definition(["DistilBertForCausalLM"])
    with pytest.raises(ValueError, match="bidirectional"):
        DistilBertModel(DistilBertConfig(is_decoder=True))
    with torch.device("meta"):
        model = DistilBertModel(DistilBertConfig())
    assert len(model.state_dict()) == 100
    plan = ModulePlan.from_tree(DistilBertQModel.module_tree)
    for layer in model.transformer.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {
            "attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
            "intermediate.up", "output.down",
        }


def checkpoint(tmp_path, architecture="DistilBertModel", **settings):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.DistilBertConfig(
        vocab_size=32, dim=32, hidden_dim=64, n_layers=2, n_heads=4, max_position_embeddings=32,
        attn_implementation="eager", **settings,
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"do_lower_case": True}))
    ids = torch.tensor([[2, 5, 6, 3], [2, 5, 3, 0]])
    if architecture == "DistilBertForMultipleChoice":
        ids = torch.stack((ids, ids.flip(0), torch.tensor([[2, 6, 3, 0], [2, 6, 5, 3]])), dim=1)
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@torch.inference_mode()
def test_distilbert_features(tmp_path):
    reference, batch = checkpoint(tmp_path)
    model = DistilBertQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    sdpa = NativeModel.load(tmp_path, attn_implementation="sdpa").eval()
    torch.testing.assert_close(sdpa(**batch).last_hidden_state, expected.last_hidden_state)
    embeds = model.get_input_embeddings()(batch["input_ids"])
    result = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result[0], expected.last_hidden_state)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture, definition, prefix, field", [
    (DistilBertModel, DistilBertQModel, "", "last_hidden_state"),
    (DistilBertForMaskedLM, DistilBertMaskedQModel, "distilbert.", "logits"),
    (DistilBertForMultipleChoice, DistilBertMultipleChoiceQModel, "distilbert.", "logits"),
    (DistilBertForSequenceClassification, DistilBertSequenceQModel, "distilbert.", "logits"),
    (DistilBertForTokenClassification, DistilBertTokenQModel, "distilbert.", "logits"),
    (DistilBertForQuestionAnswering, DistilBertQAQModel, "distilbert.", "start_logits"),
])
def test_distilbert_packed(tmp_path, method, architecture, definition, prefix, field):
    reference, batch = checkpoint(tmp_path, architecture.__name__)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, definition)
    assert wrapped.tokenizer("Hello world")["input_ids"] == [2, 5, 6, 3]
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, architecture)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 12
    assert all(name.startswith(prefix + "transformer.layer.") for name in targets)
    if architecture is DistilBertForMaskedLM:
        assert packed.model.get_output_embeddings().weight is packed.model.get_input_embeddings().weight
    for key, value in reference.base_model.embeddings.state_dict().items():
        torch.testing.assert_close(packed.model.state_dict()[checkpoint_key(prefix + "embeddings." + key)], value.bfloat16())
    with torch.inference_mode():
        actual, expected = packed(**batch), wrapped(**batch)
        torch.testing.assert_close(actual[field], expected[field], atol=0, rtol=0)
        if architecture is DistilBertForQuestionAnswering:
            torch.testing.assert_close(actual.end_logits, expected.end_logits, atol=0, rtol=0)


@pytest.mark.parametrize("tied", [True, False])
@torch.inference_mode()
def test_distilbert_masked_prediction(tmp_path, tied):
    reference, batch = checkpoint(tmp_path, "DistilBertForMaskedLM", tie_word_embeddings=tied)
    model = DistilBertMaskedQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tied
    labels = batch["input_ids"].masked_fill(batch["input_ids"].ne(5), -100)
    batch["input_ids"] = batch["input_ids"].masked_fill(labels.ne(-100), 4)
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), model(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    torch.testing.assert_close(model(**batch, return_dict=False)[0], expected.logits)


@pytest.mark.parametrize("count, labels", [
    (1, torch.tensor([0.2, -0.6])),
    (3, torch.tensor([2, 0])),
    (2, torch.tensor([[1.0, 1.0], [0.0, 1.0]])),
])
@torch.inference_mode()
def test_distilbert_sequence_classification(tmp_path, count, labels):
    reference, batch = checkpoint(tmp_path, "DistilBertForSequenceClassification", num_labels=count)
    model = DistilBertSequenceQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), model(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch["input_ids"])
    result = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result[0], expected.logits)


@torch.inference_mode()
def test_distilbert_token_classification(tmp_path):
    reference, batch = checkpoint(tmp_path, "DistilBertForTokenClassification", num_labels=5)
    model = DistilBertTokenQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    labels = torch.tensor([[-100, 4, 3, -100], [-100, 1, -100, -100]])
    options = {"labels": labels, "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), model(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch["input_ids"])
    result = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], labels=labels, return_dict=False)
    torch.testing.assert_close(result, (expected.loss, expected.logits))


@torch.inference_mode()
def test_distilbert_question_answering(tmp_path):
    reference, batch = checkpoint(tmp_path, "DistilBertForQuestionAnswering", sinusoidal_pos_embds=True)
    model = DistilBertQAQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    options = {
        "start_positions": torch.tensor([[1], [8]]), "end_positions": torch.tensor([[2], [9]]),
        "output_hidden_states": True, "output_attentions": True,
    }
    expected, actual = reference(**batch, **options), model(**batch, **options)
    for key in ("start_logits", "end_logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch["input_ids"])
    result = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result, (expected.start_logits, expected.end_logits))


@torch.inference_mode()
def test_distilbert_multiple_choice(tmp_path):
    reference, batch = checkpoint(tmp_path, "DistilBertForMultipleChoice")
    model = DistilBertMultipleChoiceQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    options = {"labels": torch.tensor([2, 0]), "output_hidden_states": True, "output_attentions": True}
    expected, actual = reference(**batch, **options), model(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch["input_ids"])
    result = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
    torch.testing.assert_close(result[0], expected.logits)
    smaller = {key: value[:, ::2] for key, value in batch.items()}
    torch.testing.assert_close(model(**smaller).logits, expected.logits[:, ::2])
    with pytest.raises(ValueError, match="choices"):
        model(batch["input_ids"][:, 0])
