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
from gptqmodel.models.definitions.bert_decoders import RobertaDecoderQModel
from gptqmodel.models.definitions.roberta import (
    RobertaEncoderQModel,
    RobertaMaskedLMQModel,
    RobertaMultipleChoiceQModel,
    RobertaQuestionAnsweringQModel,
    RobertaSequenceClassificationQModel,
    RobertaTokenClassificationQModel,
    roberta_definition,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.native.roberta.modeling_roberta import (
    RobertaConfig,
    RobertaForMaskedLM,
    RobertaForMultipleChoice,
    RobertaForQuestionAnswering,
    RobertaForSequenceClassification,
    RobertaForTokenClassification,
    RobertaModel,
)


_PROJECTIONS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
                "intermediate.up", "output.down"}


_LABELS = {
    "RobertaForSequenceClassification": ("negative", "neutral", "positive"),
    "RobertaForTokenClassification": ("O", "B-ORG", "I-ORG"),
}

_CASES = [
    (RobertaModel, RobertaEncoderQModel, 199),
    (RobertaForMaskedLM, RobertaMaskedLMQModel, 204),
    (RobertaForMultipleChoice, RobertaMultipleChoiceQModel, 201),
    (RobertaForQuestionAnswering, RobertaQuestionAnsweringQModel, 199),
    (RobertaForSequenceClassification, RobertaSequenceClassificationQModel, 201),
    (RobertaForTokenClassification, RobertaTokenClassificationQModel, 199),
]


@pytest.mark.parametrize("architecture, definition, tensors", _CASES)
def test_roberta_encoder_plan(architecture, definition, tensors):
    names = [architecture.__name__]
    assert roberta_definition(names) is definition
    assert roberta_definition(["RobertaForCausalLM"], is_decoder=True) is RobertaDecoderQModel
    assert roberta_definition(names, is_decoder=True) is RobertaDecoderQModel
    assert roberta_definition(names, add_cross_attention=True) is RobertaDecoderQModel
    with torch.device("meta"):
        model = architecture(RobertaConfig())
    assert len(model.state_dict()) == tensors
    plan = ModulePlan.from_tree(definition.module_tree)
    backbone = getattr(model, "roberta", model)
    for layer in backbone.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS


@pytest.fixture(params=[architecture.__name__ for architecture, _, _ in _CASES])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.RobertaConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, type_vocab_size=1, attn_implementation="eager",
    )
    if request.param in _LABELS:
        config.id2label = dict(enumerate(_LABELS[request.param]))
        config.label2id = {label: index for index, label in config.id2label.items()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        reference = getattr(oracle, request.param)(config).eval()
    reference.save_pretrained(tmp_path)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "<mask>": 6}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "RobertaTokenizer"}))
    return reference


def _options(dtype):
    return {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=dtype), "attn": EagerAttn(), "hub": HubConfig(offline=True)}


def _batch(model):
    if isinstance(model, RobertaMultipleChoiceQModel):
        pairs = model.tokenizer(
            ["a"] * 3 + ["b"] * 3, text_pair=["a", "b", "ab", "ba", "a", "b"], padding=True, return_tensors="pt",
        )
        return {key: value.reshape(2, 3, -1) for key, value in pairs.items()}
    if isinstance(model, RobertaQuestionAnsweringQModel):
        return model.tokenizer(["a", "b"], text_pair=["aba", "b"], padding=True, return_tensors="pt")
    return model.tokenizer(["aba", "b"], padding=True, return_tensors="pt")


@torch.inference_mode()
def test_roberta_encoder_reference(tmp_path, checkpoint):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    architecture = checkpoint.config.architectures[0]
    assert type(wrapper) is roberta_definition([architecture])
    batch = _batch(wrapper)
    if architecture == "RobertaForMultipleChoice":
        assert batch["input_ids"].shape == (2, 3, 7)
        assert batch["input_ids"][1, 0].tolist() == [0, 5, 2, 2, 5, 4, 2]
    elif architecture == "RobertaForQuestionAnswering":
        assert batch["input_ids"].tolist() == [[0, 4, 2, 2, 4, 5, 4, 2], [0, 5, 2, 2, 5, 2, 1, 1]]
    else:
        assert batch["input_ids"].tolist() == [[0, 4, 5, 4, 2], [0, 5, 2, 1, 1]]
    options = {"output_hidden_states": True, "output_attentions": True}
    if architecture in _LABELS:
        assert wrapper.model.config.id2label == checkpoint.config.id2label
    if architecture == "RobertaForMultipleChoice":
        options["labels"] = torch.tensor([2, 1])
    elif architecture == "RobertaForQuestionAnswering":
        options["start_positions"] = torch.tensor([4, 0])
        options["end_positions"] = torch.tensor([5, 0])
    elif architecture == "RobertaForTokenClassification":
        options["labels"] = torch.tensor([[-100, 1, 2, 0, -100], [-100, 0, -100, -100, -100]])
    elif architecture == "RobertaForSequenceClassification":
        options["labels"] = torch.tensor([2, 0])
    elif architecture == "RobertaForMaskedLM":
        labels = torch.full_like(batch["input_ids"], -100)
        labels[:, 1] = batch["input_ids"][:, 1]
        batch["input_ids"][:, 1] = 6
        options["labels"] = labels
    actual = wrapper.model(**batch, **options)
    expected = checkpoint(**batch, **options)
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_roberta_encoder_round_trip(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    architecture = checkpoint.config.architectures[0]
    if architecture in _LABELS:
        assert packed.model.config.id2label == checkpoint.config.id2label
        assert packed.model.config.label2id == checkpoint.config.label2id
    prefix = "" if architecture == "RobertaModel" else "roberta."
    if architecture == "RobertaForMaskedLM":
        head = packed.model.lm_head
        assert head.decoder.weight is packed.model.roberta.get_input_embeddings().weight
        assert head.decoder.bias is head.bias
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {key for key, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_batch(packed)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)
