# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel import capabilities as caps
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.bert_decoders import Data2VecTextDecoderQModel
from gptqmodel.models.definitions.data2vec_text import (
    Data2VecTextEncoderQModel,
    Data2VecTextMaskedLMQModel,
    Data2VecTextMultipleChoiceQModel,
    Data2VecTextQAQModel,
    Data2VecTextSequenceQModel,
    Data2VecTextTokenQModel,
)
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.data2vec_text.modeling import (
    Data2VecTextConfig,
    Data2VecTextForMaskedLM,
    Data2VecTextForMultipleChoice,
    Data2VecTextForQuestionAnswering,
    Data2VecTextForSequenceClassification,
    Data2VecTextForTokenClassification,
    Data2VecTextModel,
)
from tests.module_tree.test_roberta_encoder_port import _PROJECTIONS, _options


_LABELS = {
    "Data2VecTextForSequenceClassification": ("entailment", "neutral", "contradiction"),
    "Data2VecTextForTokenClassification": ("O", "B-ORG", "I-ORG", "B-LOC", "I-LOC"),
}

_CASES = [
    (Data2VecTextModel, Data2VecTextEncoderQModel, 199),
    (Data2VecTextForMaskedLM, Data2VecTextMaskedLMQModel, 204),
    (Data2VecTextForSequenceClassification, Data2VecTextSequenceQModel, 201),
    (Data2VecTextForTokenClassification, Data2VecTextTokenQModel, 199),
    (Data2VecTextForQuestionAnswering, Data2VecTextQAQModel, 199),
    (Data2VecTextForMultipleChoice, Data2VecTextMultipleChoiceQModel, 201),
]


@pytest.mark.parametrize("architecture, wrapper, count", _CASES)
def test_data2vec_text_routes(architecture, wrapper, count):
    config = Data2VecTextConfig(architectures=[architecture.__name__])
    definition = select_model_definition("data2vec-text", config)
    assert definition is wrapper
    assert caps.capabilities_for(definition, "data2vec-text").traits == {caps.TRAIT.TEXT}
    with torch.device("meta"):
        assert len(architecture(config).state_dict()) == count
    for overrides in ({"is_decoder": True}, {"add_cross_attention": True},
                      {"architectures": ["Data2VecTextForCausalLM"]}, {"architectures": None}):
        payload = {"architectures": [architecture.__name__], **overrides}
        assert select_model_definition("data2vec-text", Data2VecTextConfig(**payload)) is Data2VecTextDecoderQModel
        assert local_model_loader_for_config({"model_type": "data2vec-text", **payload}) is Data2VecTextDecoderQModel.loader


@pytest.fixture(params=[architecture.__name__ for architecture, _, _ in _CASES])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.Data2VecTextConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, type_vocab_size=1, attn_implementation="eager",
    )
    if request.param in _LABELS:
        config.classifier_dropout = 0.0
        config.id2label = dict(enumerate(_LABELS[request.param]))
        config.label2id = {label: index for index, label in config.id2label.items()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        reference = getattr(oracle, request.param)(config).eval()
    reference.save_pretrained(tmp_path)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "<mask>": 6}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "RobertaTokenizer"}))
    return reference


def _batch(model):
    if isinstance(model, Data2VecTextMultipleChoiceQModel):
        pairs = model.tokenizer(
            ["a"] * 3 + ["b"] * 3, text_pair=["aba", "b", "ab", "ba", "a", "b"], padding=True, return_tensors="pt",
        )
        return {key: value.reshape(2, 3, -1) for key, value in pairs.items()}
    return model.tokenizer(["a", "b"], text_pair=["aba", "b"], padding=True, return_tensors="pt")


@torch.inference_mode()
def test_data2vec_text_reference(tmp_path, checkpoint):
    model = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert type(model) is Data2VecTextDecoderQModel.for_architecture(checkpoint.config.architectures)
    batch = _batch(model)
    flags = {"output_hidden_states": True, "output_attentions": True}
    if checkpoint.config.architectures == ["Data2VecTextForMaskedLM"]:
        labels = torch.full_like(batch["input_ids"], -100)
        labels[:, 1] = batch["input_ids"][:, 1]
        batch["input_ids"][:, 1] = 6
        flags["labels"] = labels
        assert model.model.get_input_embeddings().weight is model.model.get_output_embeddings().weight
    elif checkpoint.config.architectures == ["Data2VecTextForSequenceClassification"]:
        flags["labels"] = torch.tensor([0, 2])
        assert model.model.config.id2label == checkpoint.config.id2label
    elif checkpoint.config.architectures == ["Data2VecTextForTokenClassification"]:
        assert model.model.dropout.p == 0.0
        flags["labels"] = torch.tensor([
            [-100, 0, -100, -100, 1, 2, 0, -100],
            [-100, 3, -100, -100, 4, -100, -100, -100],
        ])
    elif checkpoint.config.architectures == ["Data2VecTextForQuestionAnswering"]:
        flags["start_positions"] = torch.tensor([[4], [4]])
        assert model.model(**batch, **flags).loss is None
        flags["end_positions"] = torch.tensor([[6], [99]])
    elif checkpoint.config.architectures == ["Data2VecTextForMultipleChoice"]:
        flags["labels"] = torch.tensor([1, 2])
        with pytest.raises(ValueError, match="choices"):
            model.model(input_ids=batch["input_ids"][:, 0])
    actual = model.model(**batch, **flags)
    expected = checkpoint(**batch, **flags)
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    if checkpoint.config.architectures == ["Data2VecTextForSequenceClassification"]:
        checkpoint.config.problem_type = model.model.config.problem_type = "multi_label_classification"
        targets = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
        torch.testing.assert_close(model(**batch, labels=targets).loss, checkpoint(**batch, labels=targets).loss)
    if checkpoint.config.architectures == ["Data2VecTextForMultipleChoice"]:
        assert actual.logits.shape == (2, 3)
        embeds = model.model.get_input_embeddings()(batch["input_ids"])
        values = model.model(inputs_embeds=embeds, attention_mask=batch["attention_mask"], return_dict=False)
        torch.testing.assert_close(values, (expected.logits,))
    assert actual.attentions[0][0, :, 0, -1].min() > 0
    assert actual.attentions[0][1, :, :, -1].count_nonzero() == 0


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_data2vec_text_reload(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert packed.model.config.architectures == checkpoint.config.architectures
    prefix = "" if checkpoint.config.architectures == ["Data2VecTextModel"] else "data2vec_text."
    if checkpoint.config.architectures == ["Data2VecTextForMaskedLM"]:
        head = packed.model.lm_head
        assert head.decoder.weight is packed.model.get_input_embeddings().weight
        assert head.decoder.bias is head.bias
    elif checkpoint.config.architectures[0] in _LABELS:
        assert packed.model.config.id2label == checkpoint.config.id2label
        assert packed.model.config.label2id == checkpoint.config.label2id
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {key for key, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_batch(packed)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)


def test_data2vec_text_regression():
    config = Data2VecTextConfig(
        hidden_size=16, intermediate_size=32, num_attention_heads=2, num_hidden_layers=1, vocab_size=32, num_labels=1,
    )
    model = Data2VecTextForSequenceClassification(config).eval()
    labels = torch.tensor([0.25, -0.5])
    out = model(torch.tensor([[0, 7, 2], [0, 9, 2]]), labels=labels)
    torch.testing.assert_close(out.loss, torch.nn.functional.mse_loss(out.logits.squeeze(-1), labels))
