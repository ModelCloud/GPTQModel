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
from gptqmodel.models.definitions.mpnet import MPNetQModel, mpnet_definition
from gptqmodel.models.ports.mpnet.checkpoint import checkpoint_key
from gptqmodel.models.ports.native.auto import NativeModel


def checkpoint(path, architecture="MPNetModel", tied=True, num_labels=2):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.MPNetConfig(
        num_labels=num_labels, tie_word_embeddings=tied, vocab_size=32, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        max_position_embeddings=180, num_hidden_layers=2, attn_implementation="eager",
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(path)
    words = ["<s>", "<pad>", "</s>", "[UNK]", "<mask>", "hello", "world"]
    (path / "vocab.txt").write_text("\n".join(words) + "\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "MPNetTokenizer"}))
    ids = torch.tensor([[0, 5, 6, 2, 1], [0, 6, 2, 1, 1]])
    if architecture == "MPNetForMultipleChoice":
        ids = torch.stack((ids, ids.flip(0)), dim=1)
    return reference, {"input_ids": ids, "attention_mask": ids.ne(1).long()}


def test_mpnet_selection():
    assert mpnet_definition(["MPNetModel"]) is MPNetQModel
    with pytest.raises(ValueError, match="Unsupported"):
        mpnet_definition(["Unknown"])


@torch.inference_mode()
def test_mpnet_relative_bias(tmp_path):
    reference, batch = checkpoint(tmp_path)
    model = MPNetQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    batch = {key: value.repeat(1, 30) for key, value in batch.items()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**batch, **options), reference(**batch, **options)
    for key in ("last_hidden_state", "pooler_output", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    sdpa = NativeModel.load(tmp_path, attn_implementation="sdpa").eval()
    embeds = sdpa.get_input_embeddings()(batch.pop("input_ids"))
    result = sdpa(inputs_embeds=embeds, **batch, return_dict=False)
    torch.testing.assert_close(result, reference(inputs_embeds=embeds, **batch, return_dict=False))


@pytest.mark.parametrize("tied", [True, False])
@torch.inference_mode()
def test_mpnet_masked_prediction(tmp_path, tied):
    reference, batch = checkpoint(tmp_path, "MPNetForMaskedLM", tied)
    model = mpnet_definition(["MPNetForMaskedLM"]).loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tied
    labels = torch.full_like(batch["input_ids"], -100)
    labels[:, 1] = batch["input_ids"][:, 1]
    batch["input_ids"][:, 1] = 4
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("num_labels, labels", [
    (1, torch.tensor([0.2, 0.8])),
    (3, torch.tensor([2, 0])),
    (2, torch.tensor([[1., 1.], [0., 1.]])),
])
@torch.inference_mode()
def test_mpnet_sequence_scores(tmp_path, num_labels, labels):
    architecture = "MPNetForSequenceClassification"
    reference, batch = checkpoint(tmp_path, architecture, num_labels=num_labels)
    model = mpnet_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@torch.inference_mode()
def test_mpnet_token_scores(tmp_path):
    architecture = "MPNetForTokenClassification"
    reference, batch = checkpoint(tmp_path, architecture, num_labels=3)
    model = mpnet_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    labels = torch.tensor([[-100, 1, 2, 0, -100], [-100, 0, 1, -100, -100]])
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@torch.inference_mode()
def test_mpnet_answer_positions(tmp_path):
    architecture = "MPNetForQuestionAnswering"
    reference, batch = checkpoint(tmp_path, architecture)
    model = mpnet_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    batch.update(start_positions=torch.tensor([1, 1]), end_positions=torch.tensor([2, 1]),
                 output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "start_logits", "end_logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@torch.inference_mode()
def test_mpnet_choice_order(tmp_path):
    architecture = "MPNetForMultipleChoice"
    reference, batch = checkpoint(tmp_path, architecture)
    model = mpnet_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    actual = model(**batch, labels=torch.tensor([0, 1]), output_hidden_states=True, output_attentions=True)
    expected = reference(**batch, labels=torch.tensor([0, 1]), output_hidden_states=True, output_attentions=True)
    for key in ("loss", "logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    swapped = model(**{key: value.flip(1) for key, value in batch.items()})
    torch.testing.assert_close(swapped.logits, actual.logits.flip(1))


@pytest.mark.parametrize("architecture", [
    "MPNetForMultipleChoice",
    "MPNetForQuestionAnswering",
    "MPNetModel", "MPNetForMaskedLM", "MPNetForSequenceClassification", "MPNetForTokenClassification",
])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_mpnet_packing(tmp_path, method, architecture):
    reference, batch = checkpoint(tmp_path, architecture)
    prefix = "" if architecture == "MPNetModel" else "mpnet."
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
    assert all(name.startswith(prefix + "encoder.layer.") for name in targets)
    torch.testing.assert_close(
        packed.model.get_submodule(prefix + "encoder").relative_attn_bias.weight,
        reference.get_submodule(prefix + "encoder").relative_attention_bias.weight.bfloat16(),
    )
    if architecture == "MPNetForMaskedLM":
        assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).to_tuple(), wrapped(**batch).to_tuple(), atol=0, rtol=0)
