# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file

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
from gptqmodel.models.definitions.bert import (
    BertEncoderQModel,
    BertMaskedLMQModel,
    BertMultipleChoiceQModel,
    BertNSPQModel,
    BertPreTrainingQModel,
    BertQuestionAnsweringQModel,
    BertSequenceClassificationQModel,
    BertTokenClassificationQModel,
    bert_definition,
)
from gptqmodel.models.definitions.bert_decoders import BertDecoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.bert.modeling import (
    BertConfig,
    BertForMaskedLM,
    BertForMultipleChoice,
    BertForNextSentencePrediction,
    BertForPreTraining,
    BertForQuestionAnswering,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
)


_PROJECTIONS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
                "intermediate.up", "output.down"}


@pytest.mark.parametrize("architecture, definition, tensors", [
    (BertModel, BertEncoderQModel, 199),
    (BertForMaskedLM, BertMaskedLMQModel, 204),
    (BertForMultipleChoice, BertMultipleChoiceQModel, 201),
    (BertForNextSentencePrediction, BertNSPQModel, 201),
    (BertForPreTraining, BertPreTrainingQModel, 208),
    (BertForQuestionAnswering, BertQuestionAnsweringQModel, 199),
    (BertForSequenceClassification, BertSequenceClassificationQModel, 201),
    (BertForTokenClassification, BertTokenClassificationQModel, 199),
])
def test_bert_encoder_plan(architecture, definition, tensors):
    assert bert_definition(["BertLMHeadModel"]) is BertDecoderQModel
    assert bert_definition([architecture.__name__]) is definition
    with torch.device("meta"):
        model = architecture(BertConfig())
    assert len(model.state_dict()) == tensors
    plan = ModulePlan.from_tree(definition.module_tree)
    backbone = model if architecture is BertModel else model.bert
    for layer in backbone.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Bidirectional"):
        architecture(BertConfig(is_decoder=True))


@pytest.mark.parametrize("labels, count, dropout", [
    (torch.tensor([1.5, -0.25]), 1, 0.0),
    (torch.tensor([[1., 0., 1.], [0., 1., 1.]]), 3, None),
])
def test_bert_sequence_loss(labels, count, dropout):
    config = BertConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                        num_hidden_layers=1, num_labels=count, hidden_dropout_prob=0.2, classifier_dropout=dropout)
    model = BertForSequenceClassification(config).eval()
    assert model.dropout.p == (0.2 if dropout is None else dropout)
    output = model(input_ids=torch.tensor([[2, 5, 3], [2, 6, 3]]), labels=labels)
    if count == 1:
        expected = torch.nn.functional.mse_loss(output.logits.squeeze(-1), labels)
    else:
        expected = torch.nn.functional.binary_cross_entropy_with_logits(output.logits, labels)
    torch.testing.assert_close(output.loss, expected)


@pytest.fixture(params=[
    "BertModel", "BertForMaskedLM", "BertForNextSentencePrediction", "BertForPreTraining", "BertForSequenceClassification",
    "BertForTokenClassification", "BertForQuestionAnswering", "BertForMultipleChoice",
])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {"vocab_size": 32, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                "intermediate_size": 64, "max_position_embeddings": 32, "attn_implementation": "eager"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(46)
        reference = getattr(oracle, request.param)(oracle.BertConfig(**settings)).eval()
    if request.param != "BertForNextSentencePrediction":
        reference.save_pretrained(tmp_path)
    else:
        reference.config.architectures = ["BertForNextSentencePrediction"]
        reference.config.save_pretrained(tmp_path)
        state = {key.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): value
                 for key, value in reference.state_dict().items()}
        save_file(state, tmp_path / "model.safetensors")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "today", "tomorrow"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    return reference


def _options(dtype):
    return {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=dtype), "attn": EagerAttn(), "hub": HubConfig(offline=True)}


def _pair(model):
    if isinstance(model.model, BertForMultipleChoice):
        batch = model.tokenizer(["hello world"] * 3 + ["today"] * 3,
                                text_pair=["today", "hello", "world", "hello", "tomorrow", "world"],
                                padding=True, return_tensors="pt")
        return {key: value.reshape(2, 3, -1) for key, value in batch.items()}
    return model.tokenizer(["hello world", "today"], text_pair=["today", "tomorrow"], padding=True, return_tensors="pt")


@torch.inference_mode()
def test_bert_encoder_reference(tmp_path, checkpoint):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    pretraining = checkpoint.config.architectures == ["BertForPreTraining"]
    standalone = checkpoint.config.architectures == ["BertModel"]
    assert type(wrapper) is bert_definition(checkpoint.config.architectures)
    batch = _pair(wrapper)
    segments = batch["token_type_ids"]
    if isinstance(wrapper.model, BertForMultipleChoice):
        segments = segments[:, 0]
        batch["position_ids"] = torch.arange(6).expand_as(batch["input_ids"]).contiguous()
    assert segments.tolist() == [[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0]]
    options = {"output_hidden_states": True, "output_attentions": True}
    outputs = ("logits",)
    if standalone:
        outputs = ("last_hidden_state", "pooler_output")
    elif pretraining or checkpoint.config.architectures == ["BertForMaskedLM"]:
        options["labels"] = torch.full_like(batch["input_ids"], -100)
        options["labels"][:, 1] = batch["input_ids"][:, 1]
        batch["input_ids"][:, 1] = 4
        if pretraining:
            outputs = ("prediction_logits", "seq_relationship_logits")
            options["next_sentence_label"] = torch.tensor([0, 1])
            assert wrapper.model(**batch, labels=options["labels"]).loss is None
    elif checkpoint.config.architectures == ["BertForTokenClassification"]:
        assert wrapper.model.bert.pooler is None
        options["labels"] = torch.tensor([[-100, 0, 1, -100, 0, -100], [-100, 1, -100, 0, -100, -100]])
    elif checkpoint.config.architectures == ["BertForQuestionAnswering"]:
        outputs = ("start_logits", "end_logits")
        assert wrapper.model.bert.pooler is None
        options["start_positions"] = torch.tensor([[4], [9]])
        assert wrapper.model(**batch, **options).loss is None
        options["end_positions"] = torch.tensor([[4], [10]])
    else:
        options["labels"] = torch.tensor([0, 1])
    actual = wrapper.model(**batch, **options)
    expected = checkpoint(**batch, **options)
    if not standalone:
        torch.testing.assert_close(actual.loss, expected.loss)
    for name in (*outputs, "attentions", "hidden_states"):
        torch.testing.assert_close(actual[name], expected[name])
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, tuple(actual[name] for name in outputs))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_bert_encoder_round_trip(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _pair(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    prefix = "" if checkpoint.config.architectures == ["BertModel"] else "bert."
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {key for key, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    if checkpoint.config.architectures in (["BertForPreTraining"], ["BertForMaskedLM"]):
        assert packed.model.get_output_embeddings().weight is packed.model.get_input_embeddings().weight
        assert packed.model.get_output_embeddings().bias is packed.model.cls.predictions.bias
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_pair(packed)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)


def test_bert_choice_shape_validation():
    config = BertConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_attention_heads=2, num_hidden_layers=1)
    model = BertForMultipleChoice(config).eval()
    tokens = torch.ones(2, 3, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="choices"):
        model(input_ids=tokens[:, 0])
    with pytest.raises(ValueError, match="attention_mask"):
        model(input_ids=tokens, attention_mask=tokens.transpose(0, 1))
    with pytest.raises(ValueError, match="exactly one"):
        model(input_ids=tokens, inputs_embeds=model.get_input_embeddings()(tokens))
