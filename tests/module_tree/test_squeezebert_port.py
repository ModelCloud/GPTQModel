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
from gptqmodel.models.definitions.squeezebert import squeezebert_definition
from gptqmodel.models.ports.squeezebert.checkpoint import prepare_squeezebert, split_projections


def checkpoint(path, architecture="SqueezeBertModel", **kwargs):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.SqueezeBertConfig(
        vocab_size=32, hidden_size=128, embedding_size=128, intermediate_size=256,
        num_attention_heads=4, num_hidden_layers=1, max_position_embeddings=32,
        attn_implementation="eager", **kwargs,
    )
    reference = getattr(oracle, architecture)(config).eval()
    original = path / "original"
    reference.save_pretrained(original)
    (original / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n")
    (original / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    prepared = prepare_squeezebert(original, path / "prepared")
    ids = torch.tensor([[2, 5, 6, 5, 3, 0], [2, 6, 5, 6, 5, 3]])
    return reference, prepared, {"input_ids": ids, "attention_mask": ids.ne(0).long(), "token_type_ids": ids.eq(6).long()}


def test_invalid_kernel():
    with pytest.raises(ValueError, match="pointwise"):
        list(split_projections({"encoder.layers.0.attention.query.weight": torch.ones(8, 2, 3)}))


@torch.inference_mode()
def test_dense(tmp_path):
    reference, prepared, words = checkpoint(tmp_path)
    model = squeezebert_definition(["SqueezeBertModel"]).loader.load(prepared, attn_implementation="eager").eval()
    torch.testing.assert_close(model(**words).to_tuple(), reference(**words).to_tuple())


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [
    "SqueezeBertModel", "SqueezeBertForMaskedLM", "SqueezeBertForSequenceClassification",
    "SqueezeBertForTokenClassification", "SqueezeBertForQuestionAnswering",
])
def test_reloads(tmp_path, method, architecture):
    _, prepared, words = checkpoint(tmp_path, architecture)
    prefix = "" if architecture == "SqueezeBertModel" else "transformer."
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(prepared, quantization=quant, **options)
    wrapped.quantize(CalibrationConfig(dataset=[words], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    projections = ("attention.self.q", "attention.self.k", "attention.self.v", "intermediate.up", "output.down")
    assert targets == {f"{prefix}encoder.layer.0.attention.output.out"} | {
        f"{prefix}encoder.layer.0.{projection}.{i}" for projection in projections for i in range(4)
    }
    with torch.inference_mode():
        torch.testing.assert_close(packed(**words).to_tuple(), wrapped(**words).to_tuple(), atol=0, rtol=0)

    if architecture == "SqueezeBertForMaskedLM":
        assert packed.model.lm_head.decoder.weight is packed.model.transformer.embeddings.token_embedding.weight


@torch.inference_mode()
@pytest.mark.parametrize("tied", [True, False])
def test_masked_lm(tmp_path, tied):
    architecture = "SqueezeBertForMaskedLM"
    reference, prepared, words = checkpoint(tmp_path, architecture, tie_word_embeddings=tied)
    model = squeezebert_definition([architecture]).loader.load(prepared, attn_implementation="eager").eval()
    assert (model.lm_head.decoder.weight is model.transformer.embeddings.token_embedding.weight) is tied
    labels = words["input_ids"].masked_fill(words["attention_mask"] == 0, -100)
    actual, expected = model(**words, labels=labels), reference(**words, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


def test_original_pretraining_layout(tmp_path):
    from gptqmodel.utils.safe import safetensors_load_file, safetensors_save_file

    _, prepared, _ = checkpoint(tmp_path, "SqueezeBertForMaskedLM")
    source = tmp_path / "original"
    path = source / "config.json"
    payload = json.loads(path.read_text())
    del payload["architectures"]
    path.write_text(json.dumps(payload))
    weights = safetensors_load_file(source / "model.safetensors")
    weights["cls.predictions.decoder.weight"] = weights.pop("transformer.embeddings.word_embeddings.weight")
    weights["cls.seq_relationship.weight"] = torch.zeros(2, 128)
    weights["cls.seq_relationship.bias"] = torch.zeros(2)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "config.json").write_text(path.read_text())
    safetensors_save_file(weights, legacy / "model.safetensors")
    result = prepare_squeezebert(legacy, tmp_path / "converted")
    assert json.loads((result / "config.json").read_text())["architectures"] == ["SqueezeBertForMaskedLM"]
    torch.testing.assert_close(
        safetensors_load_file(result / "model.safetensors"),
        safetensors_load_file(prepared / "model.safetensors"), atol=0, rtol=0,
    )


@torch.inference_mode()
@pytest.mark.parametrize(("classes", "labels"), [
    (1, torch.tensor([0.2, -0.3])),
    (3, torch.tensor([0, 2])),
    (3, torch.tensor([[1., 0., 1.], [0., 0., 1.]])),
])
def test_sequence_classifier(tmp_path, classes, labels):
    architecture = "SqueezeBertForSequenceClassification"
    reference, prepared, words = checkpoint(tmp_path, architecture, num_labels=classes)
    model = squeezebert_definition([architecture]).loader.load(prepared, attn_implementation="eager").eval()
    actual, expected = model(**words, labels=labels), reference(**words, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


@torch.inference_mode()
def test_token_classifier(tmp_path):
    architecture = "SqueezeBertForTokenClassification"
    reference, prepared, words = checkpoint(tmp_path, architecture, num_labels=3)
    model = squeezebert_definition([architecture]).loader.load(prepared, attn_implementation="eager").eval()
    labels = torch.tensor([[-100, 1, 0, 2, -100, -100], [-100, 2, 1, 0, 2, -100]])
    actual, expected = model(**words, labels=labels), reference(**words, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)


@torch.inference_mode()
def test_span_prediction(tmp_path):
    architecture = "SqueezeBertForQuestionAnswering"
    reference, prepared, words = checkpoint(tmp_path, architecture)
    model = squeezebert_definition([architecture]).loader.load(prepared, attn_implementation="eager").eval()
    positions = {"start_positions": torch.tensor([[1], [2]]), "end_positions": torch.tensor([[3], [4]])}
    actual, expected = model(**words, **positions), reference(**words, **positions)
    torch.testing.assert_close(actual.start_logits, expected.start_logits)
    torch.testing.assert_close(actual.end_logits, expected.end_logits)
    torch.testing.assert_close(actual.loss, expected.loss)
