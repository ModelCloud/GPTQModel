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
from gptqmodel.models.definitions.longformer import LongformerQModel, longformer_definition
from gptqmodel.models.ports.longformer.checkpoint import checkpoint_key
from gptqmodel.models.ports.native.auto import NativeModel


def checkpoint(path, architecture="LongformerModel", tied=True, num_labels=2):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.LongformerConfig(
        num_labels=num_labels, tie_word_embeddings=tied, vocab_size=32, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        max_position_embeddings=64, num_hidden_layers=2, attention_window=[4, 8], attn_implementation="eager",
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(path)
    words = ["[CLS]", "[PAD]", "[SEP]", "[UNK]", "[MASK]", "hello", "world"]
    (path / "vocab.txt").write_text("\n".join(words) + "\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[0, 5, 6, 5, 6, 5, 6, 5, 6, 2], [0, 6, 5, 6, 5, 6, 2, 1, 1, 1]])
    global_mask = torch.zeros_like(ids)
    global_mask[:, 0] = 1
    global_mask[0, 8] = 1
    if architecture == "LongformerForMultipleChoice":
        ids[0, 3:5] = 2
        ids[1, 2:4] = 2
        ids = torch.stack((ids, ids.flip(0)), dim=1)
        global_mask = torch.stack((global_mask, global_mask.flip(0)), dim=1)
    return reference, {
        "input_ids": ids, "attention_mask": ids.ne(1).long(), "global_attention_mask": global_mask,
    }


def test_longformer_selection():
    assert longformer_definition(["LongformerModel"]) is LongformerQModel
    with pytest.raises(ValueError, match="Unsupported"):
        longformer_definition(["Unknown"])


@pytest.mark.parametrize("use_global", [True, False])
@torch.inference_mode()
def test_longformer_sparse_features(tmp_path, use_global):
    reference, batch = checkpoint(tmp_path)
    model = NativeModel.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    if not use_global:
        batch.pop("global_attention_mask")
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "pooler_output", "hidden_states", "attentions", "global_attentions"):
        torch.testing.assert_close(getattr(actual, key), getattr(expected, key))


@pytest.mark.parametrize("tied", [True, False])
@torch.inference_mode()
def test_longformer_masked_prediction(tmp_path, tied):
    architecture = "LongformerForMaskedLM"
    reference, batch = checkpoint(tmp_path, architecture, tied)
    model = longformer_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tied
    labels = torch.full_like(batch["input_ids"], -100)
    labels[:, 3] = batch["input_ids"][:, 3]
    batch["input_ids"][:, 3] = 4
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions", "global_attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("num_labels, labels, use_default", [
    (1, torch.tensor([0.2, 0.8]), False),
    (3, torch.tensor([2, 0]), True),
    (2, torch.tensor([[1., 1.], [0., 1.]]), False),
])
@torch.inference_mode()
def test_longformer_sequence_scores(tmp_path, num_labels, labels, use_default):
    architecture = "LongformerForSequenceClassification"
    reference, batch = checkpoint(tmp_path, architecture, num_labels=num_labels)
    model = longformer_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    if use_default:
        batch.pop("global_attention_mask")
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions", "global_attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("use_global", [True, False])
@torch.inference_mode()
def test_longformer_token_scores(tmp_path, use_global):
    architecture = "LongformerForTokenClassification"
    reference, batch = checkpoint(tmp_path, architecture, num_labels=3)
    model = longformer_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    if not use_global:
        batch.pop("global_attention_mask")
    labels = (batch["input_ids"] % 3).masked_fill(batch["attention_mask"] == 0, -100)
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions", "global_attentions"):
        torch.testing.assert_close(getattr(actual, key), getattr(expected, key))


@pytest.mark.parametrize("use_default", [True, False])
@torch.inference_mode()
def test_longformer_qa_global_question(tmp_path, use_default):
    architecture = "LongformerForQuestionAnswering"
    reference, batch = checkpoint(tmp_path, architecture)
    model = longformer_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    if use_default:
        batch.pop("global_attention_mask")
        with pytest.raises(ValueError, match="three separators"):
            model(**batch)
        batch["input_ids"][0, 3:5] = 2
        batch["input_ids"][1, 2:4] = 2
    batch.update(start_positions=torch.tensor([5, 4]), end_positions=torch.tensor([7, 5]),
                 output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "start_logits", "end_logits", "hidden_states", "attentions", "global_attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("use_default", [True, False])
@torch.inference_mode()
def test_longformer_choice_scores(tmp_path, use_default):
    architecture = "LongformerForMultipleChoice"
    reference, batch = checkpoint(tmp_path, architecture)
    model = longformer_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    if use_default:
        batch.pop("global_attention_mask")
    options = {"labels": torch.tensor([1, 0]), "output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("loss", "logits", "hidden_states", "attentions", "global_attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    swapped = model(**{key: value.flip(1) for key, value in batch.items()})
    torch.testing.assert_close(swapped.logits, actual.logits.flip(1))


@pytest.mark.parametrize("architecture", [
    "LongformerForMultipleChoice",
    "LongformerForQuestionAnswering",
    "LongformerForTokenClassification",
    "LongformerModel", "LongformerForMaskedLM", "LongformerForSequenceClassification",
])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_longformer_packing(tmp_path, method, architecture):
    reference, batch = checkpoint(tmp_path, architecture)
    prefix = "" if architecture == "LongformerModel" else "longformer."
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert len(targets) == 12
    assert all(name.startswith(prefix + "encoder.layer.") and "_global" not in name for name in targets)
    for name, value in reference.state_dict().items():
        if "_global" in name:
            torch.testing.assert_close(packed.model.state_dict()[checkpoint_key(name)], value.bfloat16())
    if architecture == "LongformerForMaskedLM":
        assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).to_tuple(), wrapped(**batch).to_tuple(), atol=0, rtol=0)
