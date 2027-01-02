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
from gptqmodel.models.definitions.modernbert import ModernBertQModel, modernbert_definition


def checkpoint(path, architecture="ModernBertModel", **kwargs):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.ModernBertConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=3,
        local_attention=4, pad_token_id=0, bos_token_id=2, eos_token_id=3, cls_token_id=2, sep_token_id=3,
        attn_implementation="eager", **kwargs,
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(path)
    (path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[2, 5, 3, 6, 3, 0, 0], [2, 5, 3, 5, 6, 5, 3]])
    if architecture == "ModernBertForMultipleChoice":
        ids = torch.stack((ids, ids.flip(0), ids.roll(1, dims=1)), dim=1)
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@torch.inference_mode()
def test_modernbert_bidirectional_windows(tmp_path):
    reference, batch = checkpoint(tmp_path)
    model = ModernBertQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    expected = reference(**batch, output_hidden_states=True, output_attentions=True)
    actual = model(**batch, output_hidden_states=True, output_attentions=True)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.attentions, expected.attentions)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [
    "ModernBertModel", "ModernBertForMaskedLM", "ModernBertForSequenceClassification", "ModernBertForTokenClassification",
    "ModernBertForQuestionAnswering", "ModernBertForMultipleChoice",
])
def test_modernbert_packed_encoder(tmp_path, method, architecture):
    _, batch = checkpoint(tmp_path, architecture)
    prefix = "" if architecture == "ModernBertModel" else "model."
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert isinstance(wrapped, ModernBertQModel)
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert targets == {
        f"{prefix}layers.{i}.{projection}" for i in range(3)
        for projection in ("self_attn.fused_qkv", "self_attn.out", "mlp.fused_gate_up", "mlp.down")
    }
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).to_tuple(), wrapped(**batch).to_tuple(), atol=0, rtol=0)
    if architecture == "ModernBertForMaskedLM":
        assert packed.model.decoder.weight is packed.model.get_input_embeddings().weight


@torch.inference_mode()
@pytest.mark.parametrize("tied,sparse", [(True, False), (False, True)])
def test_modernbert_masked_predictions(tmp_path, tied, sparse):
    architecture = "ModernBertForMaskedLM"
    reference, batch = checkpoint(tmp_path, architecture, tie_word_embeddings=tied, sparse_prediction=sparse)
    model = modernbert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.decoder.weight is model.get_input_embeddings().weight) is tied
    labels = batch["input_ids"].masked_fill(batch["input_ids"] != 5, -100)
    expected = reference(**batch, labels=labels)
    actual = model(**batch, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


@torch.inference_mode()
@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_modernbert_sequence_pooling(tmp_path, pooling):
    architecture = "ModernBertForSequenceClassification"
    reference, batch = checkpoint(tmp_path, architecture, classifier_pooling=pooling, num_labels=3)
    model = modernbert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    labels = torch.tensor([0, 2])
    expected = reference(**batch, labels=labels)
    actual = model(**batch, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    left = {key: value.roll(2, dims=1) for key, value in batch.items()}
    torch.testing.assert_close(model(**left).logits, reference(**left).logits)
    unpadded = model(input_ids=batch["input_ids"][:1, :5])
    torch.testing.assert_close(actual.logits[:1], unpadded.logits)


@torch.inference_mode()
def test_modernbert_token_predictions(tmp_path):
    architecture = "ModernBertForTokenClassification"
    reference, batch = checkpoint(tmp_path, architecture, num_labels=5)
    model = modernbert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    labels = (batch["input_ids"] % 5).masked_fill(batch["attention_mask"] == 0, -100)
    expected = reference(**batch, labels=labels, output_hidden_states=True)
    actual = model(**batch, labels=labels, output_hidden_states=True)
    assert actual.logits.shape == (*labels.shape, 5)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)


@torch.inference_mode()
def test_modernbert_span_predictions(tmp_path):
    architecture = "ModernBertForQuestionAnswering"
    reference, batch = checkpoint(tmp_path, architecture)
    model = modernbert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    batch.update(start_positions=torch.tensor([1, 2]), end_positions=torch.tensor([3, 5]))
    expected = reference(**batch)
    actual = model(**batch)
    torch.testing.assert_close(actual.start_logits, expected.start_logits)
    torch.testing.assert_close(actual.end_logits, expected.end_logits)
    torch.testing.assert_close(actual.loss, expected.loss)


@torch.inference_mode()
@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_modernbert_multiple_choice(tmp_path, pooling):
    architecture = "ModernBertForMultipleChoice"
    reference, batch = checkpoint(tmp_path, architecture, classifier_pooling=pooling)
    model = modernbert_definition([architecture]).loader.load(tmp_path, attn_implementation="eager").eval()
    labels = torch.tensor([2, 0])
    expected = reference(**batch, labels=labels)
    actual = model(**batch, labels=labels)
    assert actual.logits.shape == (2, 3)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    embeds = model.get_input_embeddings()(batch.pop("input_ids"))
    reversed_choices = model(inputs_embeds=embeds.flip(1), attention_mask=batch["attention_mask"].flip(1))
    torch.testing.assert_close(reversed_choices.logits, expected.logits.flip(1))
