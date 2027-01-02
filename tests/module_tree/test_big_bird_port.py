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
from gptqmodel.models.definitions.bert_decoders import BigBirdDecoderQModel
from gptqmodel.models.definitions.big_bird import BigBirdEncoderQModel
from gptqmodel.models.ports.native.auto import NativeModel


def checkpoint(path, architecture="BigBirdModel", *, num_labels=2, tied=True, mode="block_sparse", bias=True, rescale=False):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.BigBirdConfig(
        vocab_size=64, sep_token_id=4, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        max_position_embeddings=64, num_hidden_layers=2, block_size=2, num_random_blocks=2,
        num_labels=num_labels, tie_word_embeddings=tied, attention_type=mode, use_bias=bias, rescale_embeddings=rescale, attn_implementation="eager",
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (path / "vocab.txt").write_text("\n".join(words) + "\n")
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.arange(1, 24).repeat(2, 1)
    ids[1, -4:] = 0
    return reference, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


def test_big_bird_encoder_selection():
    select = BigBirdDecoderQModel.for_architecture
    assert select(["BigBirdModel"]) is BigBirdEncoderQModel
    assert select(["BigBirdForCausalLM"]) is BigBirdDecoderQModel
    assert select(["BigBirdModel"], is_decoder=True) is BigBirdDecoderQModel
    assert select(["BigBirdModel"], add_cross_attention=True) is BigBirdDecoderQModel


@pytest.mark.parametrize("mode,length,bias,rescale", [
    ("original_full", 23, True, False), ("block_sparse", 18, True, False),
    ("block_sparse", 23, True, False), ("block_sparse", 23, False, True),
])
@torch.inference_mode()
def test_big_bird_encoder_features(tmp_path, mode, length, bias, rescale):
    reference, batch = checkpoint(tmp_path, mode=mode, bias=bias, rescale=rescale)
    model = NativeModel.load(tmp_path, attn_implementation="eager").eval()
    inputs = {key: value[:, :length] for key, value in batch.items()}
    options = {"output_hidden_states": True, "output_attentions": True}
    actual, expected = model(**inputs, **options), reference(**inputs, **options)
    # A reference model switching kernels at runtime drops attention hooks.
    # Compare against its equivalent explicit full-attention path in that case.
    if mode == "block_sparse" and length == 18:
        reference.config.attention_type = "original_full"
        full = type(reference)(reference.config).eval()
        full.load_state_dict(reference.state_dict())
        expected = full(**inputs, **options)
    for key in ("last_hidden_state", "pooler_output", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("tied", [True, False])
@torch.inference_mode()
def test_big_bird_masked_prediction(tmp_path, tied):
    architecture = "BigBirdForMaskedLM"
    reference, batch = checkpoint(tmp_path, architecture, tied=tied)
    definition = BigBirdDecoderQModel.for_architecture([architecture])
    model = definition.loader.load(tmp_path, attn_implementation="eager").eval()
    assert (model.get_input_embeddings().weight is model.get_output_embeddings().weight) == tied
    torch.testing.assert_close(model.bert.pooler.weight, reference.bert.pooler.weight)
    labels = torch.full_like(batch["input_ids"], -100)
    labels[:, 8] = batch["input_ids"][:, 8]
    batch["input_ids"][:, 8] = 4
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
def test_big_bird_sequence_scores(tmp_path, num_labels, labels):
    architecture = "BigBirdForSequenceClassification"
    reference, batch = checkpoint(tmp_path, architecture, num_labels=num_labels)
    definition = BigBirdDecoderQModel.for_architecture([architecture])
    model = definition.loader.load(tmp_path, attn_implementation="eager").eval()
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


def test_big_bird_token_scores(tmp_path):
    architecture = "BigBirdForTokenClassification"
    reference, batch = checkpoint(tmp_path, architecture, num_labels=3)
    definition = BigBirdDecoderQModel.for_architecture([architecture])
    model = definition.loader.load(tmp_path, attn_implementation="eager").eval()
    labels = (batch["input_ids"] % 3).masked_fill(batch["attention_mask"] == 0, -100)
    batch.update(labels=labels, output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("explicit", [True, False])
def test_big_bird_answer_spans(tmp_path, explicit):
    architecture = "BigBirdForQuestionAnswering"
    reference, batch = checkpoint(tmp_path, architecture)
    definition = BigBirdDecoderQModel.for_architecture([architecture])
    model = definition.loader.load(tmp_path, attn_implementation="eager").eval()
    if explicit:
        batch.update(question_lengths=torch.tensor([[6], [8]]), token_type_ids=torch.zeros_like(batch["input_ids"]))
    batch.update(start_positions=torch.tensor([9, 10]), end_positions=torch.tensor([11, 11]),
                 output_hidden_states=True, output_attentions=True)
    actual, expected = model(**batch), reference(**batch)
    for key in ("loss", "start_logits", "end_logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("architecture", [
    "BigBirdModel", "BigBirdForMaskedLM", "BigBirdForQuestionAnswering",
    "BigBirdForSequenceClassification", "BigBirdForTokenClassification",
])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_big_bird_packing(tmp_path, method, architecture):
    _, batch = checkpoint(tmp_path, architecture)
    prefix = "" if architecture == "BigBirdModel" else "bert."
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
    if architecture == "BigBirdForMaskedLM":
        assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).to_tuple(), wrapped(**batch).to_tuple(), atol=0, rtol=0)
