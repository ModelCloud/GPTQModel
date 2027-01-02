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
    SDPAttn,
)
from gptqmodel.models.definitions.bert_decoders import RoFormerDecoderQModel
from gptqmodel.models.definitions.roformer import (
    RoFormerEncoderQModel,
    RoFormerMaskedLMQModel,
    RoFormerMultipleChoiceQModel,
    RoFormerQuestionAnsweringQModel,
    RoFormerSequenceClassificationQModel,
    RoFormerTokenClassificationQModel,
    roformer_definition,
)
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.bert_decoders.roformer import RoFormerConfig, RoFormerModel


_PROJECTIONS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
                "intermediate.up", "output.down"}


def test_roformer_encoder_plan():
    assert roformer_definition(["RoFormerForCausalLM"]) is RoFormerDecoderQModel
    assert roformer_definition(["RoFormerModel"]) is RoFormerEncoderQModel
    with torch.device("meta"):
        model = RoFormerModel(RoFormerConfig())
    plan = ModulePlan.from_tree(RoFormerEncoderQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Bidirectional"):
        RoFormerModel(RoFormerConfig(is_decoder=True))


def _checkpoint(tmp_path, architecture, **settings):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.RoFormerConfig(
        vocab_size=32, hidden_size=32, embedding_size=16, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, rotary_value=True, **settings,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "today", "tomorrow"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    return reference


def _options(dtype):
    return {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=dtype), "attn": EagerAttn(), "hub": HubConfig(offline=True)}


def _pair(model):
    return model.tokenizer(["hello world", "today"], text_pair=["today", "tomorrow"], padding=True, return_tensors="pt")


@pytest.mark.parametrize("attn", [EagerAttn(), SDPAttn()])
@torch.inference_mode()
def test_roformer_encoder_reference(tmp_path, attn):
    checkpoint = _checkpoint(tmp_path, "RoFormerModel")
    options = _options(torch.float32)
    options["attn"] = attn
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **options)
    assert type(wrapper) is RoFormerEncoderQModel
    assert local_model_loader_for_config(json.loads((tmp_path / "config.json").read_text())) is wrapper.loader
    batch = _pair(wrapper)
    outputs = {"output_hidden_states": True, "output_attentions": isinstance(attn, EagerAttn)}
    actual = wrapper.model(**batch, use_cache=True, **outputs)
    expected = checkpoint(**batch, **outputs)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    ids = batch["input_ids"][:1]
    torch.testing.assert_close(wrapper.model(ids).last_hidden_state, checkpoint(ids).last_hidden_state)
    assert actual.cache is None
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, (actual.last_hidden_state,))


@pytest.mark.parametrize("attn", [EagerAttn(), SDPAttn()])
@torch.inference_mode()
def test_roformer_masked_lm_reference(tmp_path, attn):
    checkpoint = _checkpoint(tmp_path, "RoFormerForMaskedLM")
    options = _options(torch.float32)
    options["attn"] = attn
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **options)
    assert type(wrapper) is RoFormerMaskedLMQModel
    assert local_model_loader_for_config(json.loads((tmp_path / "config.json").read_text())) is wrapper.loader
    batch = _pair(wrapper)
    labels = torch.full_like(batch["input_ids"], -100)
    labels[:, 1] = batch["input_ids"][:, 1]
    batch["input_ids"][:, 1] = 4
    outputs = {"output_hidden_states": True, "output_attentions": isinstance(attn, EagerAttn)}
    actual = wrapper.model(**batch, labels=labels, **outputs)
    expected = checkpoint(**batch, labels=labels, **outputs)
    for name in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, (actual.logits,))


@pytest.mark.parametrize("attn", [EagerAttn(), SDPAttn()])
@pytest.mark.parametrize("architecture, activation, count, labels", [
    ("RoFormerForTokenClassification", "silu", 4, None),
    ("RoFormerForSequenceClassification", "relu", 3, torch.tensor([2, 1])),
    ("RoFormerForSequenceClassification", "gelu", 1, torch.tensor([0.25, -0.25])),
    ("RoFormerForSequenceClassification", "gelu", 2, torch.tensor([[0., 1.], [1., 1.]])),
])
@torch.inference_mode()
def test_roformer_classifiers(tmp_path, attn, architecture, activation, count, labels):
    token_task = architecture == "RoFormerForTokenClassification"
    reference = _checkpoint(
        tmp_path, architecture, hidden_act=activation, num_labels=count,
        classifier_dropout=0.3, hidden_dropout_prob=0.15,
    )
    options = _options(torch.float32)
    options["attn"] = attn
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **options)
    assert type(wrapper) is (RoFormerTokenClassificationQModel if token_task else RoFormerSequenceClassificationQModel)
    assert local_model_loader_for_config(json.loads((tmp_path / "config.json").read_text())) is wrapper.loader
    batch = _pair(wrapper)
    if token_task:
        assert wrapper.model.dropout.p == reference.dropout.p
        labels = (batch["input_ids"] % count).masked_fill(batch["attention_mask"] == 0, -100)
    else:
        assert wrapper.model.classifier.dropout.p == reference.classifier.dropout.p
    outputs = {"output_hidden_states": True, "output_attentions": isinstance(attn, EagerAttn)}
    actual = wrapper.model(**batch, labels=labels, **outputs)
    expected = reference(**batch, labels=labels, **outputs)
    for name in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, (actual.logits,))


@pytest.mark.parametrize("attn", [EagerAttn(), SDPAttn()])
@torch.inference_mode()
def test_roformer_question_answering(tmp_path, attn):
    reference = _checkpoint(tmp_path, "RoFormerForQuestionAnswering")
    options = _options(torch.float32)
    options["attn"] = attn
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **options)
    assert type(wrapper) is RoFormerQuestionAnsweringQModel
    assert local_model_loader_for_config(json.loads((tmp_path / "config.json").read_text())) is wrapper.loader
    batch = _pair(wrapper)
    outputs = {"output_hidden_states": True, "output_attentions": isinstance(attn, EagerAttn)}
    start = torch.tensor([[4], [99]])
    end = torch.tensor([[4], [99]])
    actual = wrapper.model(**batch, start_positions=start, end_positions=end, **outputs)
    expected = reference(**batch, start_positions=start, end_positions=end, **outputs)
    for name in ("start_logits", "end_logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
    assert wrapper.model(**batch, start_positions=start).loss is None
    values = wrapper.model(batch["input_ids"], batch["attention_mask"], batch["token_type_ids"], return_dict=False)
    torch.testing.assert_close(values, (expected.start_logits, expected.end_logits))


def _choices(wrapper):
    tokens = wrapper.tokenizer(
        ["hello", "hello", "world", "world"], text_pair=["today", "tomorrow", "hello world", "today"],
        padding=True, return_tensors="pt",
    )
    return {key: value.reshape(2, 2, -1) for key, value in tokens.items()}


@pytest.mark.parametrize("attn", [EagerAttn(), SDPAttn()])
@pytest.mark.parametrize("settings", [{}, {"summary_type": "mean", "summary_use_proj": True, "summary_activation": "tanh"}])
@torch.inference_mode()
def test_roformer_multiple_choice(tmp_path, attn, settings):
    reference = _checkpoint(tmp_path, "RoFormerForMultipleChoice", **settings)
    options = _options(torch.float32)
    options["attn"] = attn
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **options)
    assert type(wrapper) is RoFormerMultipleChoiceQModel
    assert local_model_loader_for_config(json.loads((tmp_path / "config.json").read_text())) is wrapper.loader
    batch = _choices(wrapper)
    outputs = {"output_hidden_states": True, "output_attentions": isinstance(attn, EagerAttn)}
    labels = torch.tensor([0, 1])
    actual = wrapper.model(**batch, labels=labels, **outputs)
    expected = reference(**batch, labels=labels, **outputs)
    for name in ("logits", "loss", "hidden_states", "attentions"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, (expected.logits,))
    with pytest.raises(ValueError, match="attention_mask"):
        wrapper.model(inputs_embeds=embeddings, attention_mask=batch["attention_mask"][:, 0])


@pytest.mark.parametrize("architecture", [
    "RoFormerForMultipleChoice", "RoFormerForQuestionAnswering",
    "RoFormerModel", "RoFormerForMaskedLM", "RoFormerForSequenceClassification", "RoFormerForTokenClassification",
])
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_roformer_encoder_round_trip(tmp_path, architecture, recipe):
    checkpoint = _checkpoint(tmp_path, architecture)
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    make_batch = _choices if architecture == "RoFormerForMultipleChoice" else _pair
    batch = make_batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    prefix = "" if architecture == "RoFormerModel" else "roformer."
    if architecture == "RoFormerForMaskedLM":
        assert type(packed) is RoFormerMaskedLMQModel
        assert packed.model.get_output_embeddings().weight is packed.model.get_input_embeddings().weight
        assert packed.model.get_output_embeddings().bias is packed.model.cls.predictions.bias
    elif architecture == "RoFormerForSequenceClassification":
        assert type(packed) is RoFormerSequenceClassificationQModel
    elif architecture == "RoFormerForTokenClassification":
        assert type(packed) is RoFormerTokenClassificationQModel
    elif architecture == "RoFormerForQuestionAnswering":
        assert type(packed) is RoFormerQuestionAnsweringQModel
    elif architecture == "RoFormerForMultipleChoice":
        assert type(packed) is RoFormerMultipleChoiceQModel
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {key for key, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**make_batch(packed)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)
