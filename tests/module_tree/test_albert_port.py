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
from gptqmodel.models.definitions.albert import AlbertQModel, albert_definition
from gptqmodel.models.ports.albert.checkpoint import checkpoint_key
from gptqmodel.models.ports.albert.modeling import AlbertConfig, AlbertModel
from gptqmodel.models.ports.native.auto import NativeModel


def checkpoint(path, groups=1, inner=1, *, architecture="AlbertModel", tied=True, num_labels=2):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.AlbertConfig(
        num_labels=num_labels, vocab_size=32, embedding_size=16, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, max_position_embeddings=32, num_hidden_layers=4,
        tie_word_embeddings=tied, num_hidden_groups=groups, inner_group_num=inner, attn_implementation="eager",
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (path / "vocab.txt").write_text("\n".join(words) + "\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[2, 5, 3, 6, 3], [2, 5, 3, 0, 0]])
    batch = {
        "input_ids": ids, "attention_mask": ids.ne(0).long(),
        "token_type_ids": torch.tensor([[0, 0, 0, 1, 1], [0, 0, 0, 0, 0]]),
    }
    if architecture == "AlbertForMultipleChoice":
        batch = {k: torch.stack((v, v.flip(0)), dim=1) for k, v in batch.items()}
    return reference, batch


def test_albert_encoder_selection():
    assert albert_definition(["AlbertModel"]) is AlbertQModel
    with pytest.raises(ValueError, match="Unsupported"):
        albert_definition(["AlbertForCausalLM"])
    with pytest.raises(ValueError, match="groups"):
        AlbertModel(AlbertConfig(num_hidden_groups=0))


@pytest.mark.parametrize("groups, inner", [(1, 1), (2, 2)])
@torch.inference_mode()
def test_albert_shared_features(tmp_path, groups, inner):
    reference, batch = checkpoint(tmp_path, groups, inner)
    model = AlbertQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "pooler_output", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    sdpa = NativeModel.load(tmp_path, attn_implementation="sdpa").eval()
    embeds = sdpa.get_input_embeddings()(batch.pop("input_ids"))
    result = sdpa(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, (expected.last_hidden_state, expected.pooler_output))


@pytest.mark.parametrize("tied", [True, False])
@torch.inference_mode()
def test_albert_masked_lm(tmp_path, tied):
    reference, batch = checkpoint(tmp_path, architecture="AlbertForMaskedLM", tied=tied)
    batch["input_ids"][:, 1] = 4
    labels = torch.full_like(batch["input_ids"], -100)
    labels[:, 1] = 5
    model = albert_definition(["AlbertForMaskedLM"]).loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tied
    options = {"output_hidden_states": True, "output_attentions": True, "labels": labels}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch.pop("input_ids"))
    result = model(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, (expected.logits,))


@pytest.mark.parametrize("architecture, num_labels, labels", [
    ("AlbertForTokenClassification", 3, torch.tensor([[-100, 2, -100, 1, -100], [-100, 0, -100, -100, -100]])),
    ("AlbertForSequenceClassification", 1, torch.tensor([0.1, -0.5])),
    ("AlbertForSequenceClassification", 3, torch.tensor([2, 0])),
    ("AlbertForSequenceClassification", 3, torch.tensor([[1., 0., 1.], [0., 0., 1.]])),
])
@torch.inference_mode()
def test_albert_classification(tmp_path, architecture, num_labels, labels):
    reference, batch = checkpoint(tmp_path, architecture=architecture, num_labels=num_labels)
    model = albert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    options = {"output_hidden_states": True, "output_attentions": True, "labels": labels}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch.pop("input_ids"))
    result = model(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, (expected.logits,))


@torch.inference_mode()
def test_albert_question_answering(tmp_path):
    architecture = "AlbertForQuestionAnswering"
    reference, batch = checkpoint(tmp_path, architecture=architecture)
    model = albert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    options = {
        "output_hidden_states": True, "output_attentions": True,
        "start_positions": torch.tensor([[1], [9]]), "end_positions": torch.tensor([[3], [9]]),
    }
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("start_logits", "end_logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch.pop("input_ids"))
    result = model(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, (expected.start_logits, expected.end_logits))


@torch.inference_mode()
def test_albert_multiple_choice(tmp_path):
    architecture = "AlbertForMultipleChoice"
    reference, batch = checkpoint(tmp_path, architecture=architecture)
    model = albert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    options = {"output_hidden_states": True, "output_attentions": True, "labels": torch.tensor([0, 1])}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    embeds = model.get_input_embeddings()(batch.pop("input_ids"))
    result = model(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, (expected.logits,))


@pytest.mark.parametrize("architecture", [
    "AlbertForMultipleChoice",
    "AlbertForQuestionAnswering",
    "AlbertModel", "AlbertForPreTraining", "AlbertForMaskedLM", "AlbertForSequenceClassification", "AlbertForTokenClassification",
])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_albert_group_replay_and_packing(tmp_path, method, monkeypatch, architecture):
    reference, batch = checkpoint(tmp_path, groups=2, inner=2, architecture=architecture)
    prefix = "" if architecture == "AlbertModel" else "albert."
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, AlbertQModel)
    capture = wrapped._capture_looped_layer_invocations
    counts = []

    def record(*args, **kwargs):
        buckets = capture(*args, **kwargs)
        for bucket in buckets.values():
            states = bucket["layer_inputs"]
            counts.append(len(states))
            assert not torch.equal(states[0][0], states[1][0])
        return buckets

    monkeypatch.setattr(wrapped, "_capture_looped_layer_invocations", record)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    assert counts == [2, 2]
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 2 * 2 * 6
    assert all(name.startswith(prefix + "encoder.groups.") for name in targets)
    encoder = packed.model.albert.encoder if prefix else packed.model.encoder
    calls = []
    handles = [group.register_forward_pre_hook(lambda module, args: calls.append(module))
               for group in encoder.groups]
    with torch.inference_mode():
        actual, expected = packed(**batch), wrapped(**batch)
        torch.testing.assert_close(actual.to_tuple(), expected.to_tuple(), atol=0, rtol=0)
        if architecture in {"AlbertForMaskedLM", "AlbertForPreTraining"}:
            assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    for handle in handles:
        handle.remove()
    first, second = encoder.groups
    assert calls == [first, first, second, second]
    for key, value in reference.state_dict().items():
        if not key.startswith(prefix + "encoder.albert_layer_groups"):
            torch.testing.assert_close(packed.model.state_dict()[checkpoint_key(key)], value.bfloat16(), atol=0, rtol=0)


def test_albert_pretraining_joint_loss(tmp_path):
    reference, batch = checkpoint(tmp_path, architecture="AlbertForPreTraining")
    model = albert_definition(["AlbertForPreTraining"]).loader.load(tmp_path, attn_implementation="eager").eval()
    batch["labels"] = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
    assert model(**batch).loss is None
    batch["sentence_order_label"] = torch.tensor([0, 1])
    with torch.inference_mode():
        expected, actual = reference(**batch), model(**batch)
    torch.testing.assert_close(actual.prediction_logits, expected.prediction_logits)
    torch.testing.assert_close(actual.sop_logits, expected.sop_logits)
    torch.testing.assert_close(actual.loss, expected.loss)
