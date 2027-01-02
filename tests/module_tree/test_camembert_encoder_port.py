# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel.models.definitions.bert_decoders import CamembertDecoderQModel
from gptqmodel.models.definitions.camembert import (
    CamembertEncoderQModel,
    CamembertMaskedLMQModel,
    CamembertMultipleChoiceQModel,
    CamembertQuestionAnsweringQModel,
    CamembertSequenceClassificationQModel,
    CamembertTokenClassificationQModel,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.camembert.modeling import (
    CamembertConfig,
    CamembertForMaskedLM,
    CamembertForMultipleChoice,
    CamembertForQuestionAnswering,
    CamembertForSequenceClassification,
    CamembertForTokenClassification,
    CamembertModel,
)
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import CONTROL, NORMAL, UNKNOWN, ModelProto
from tests.module_tree.test_roberta_encoder_port import _PROJECTIONS, _options


_LABELS = {
    "CamembertForSequenceClassification": ("culture", "sport", "économie"),
    "CamembertForTokenClassification": ("O", "I-PER", "I-LOC"),
}

_CASES = [
    (CamembertModel, CamembertEncoderQModel, 199),
    (CamembertForMaskedLM, CamembertMaskedLMQModel, 204),
    (CamembertForMultipleChoice, CamembertMultipleChoiceQModel, 201),
    (CamembertForQuestionAnswering, CamembertQuestionAnsweringQModel, 199),
    (CamembertForSequenceClassification, CamembertSequenceClassificationQModel, 201),
    (CamembertForTokenClassification, CamembertTokenClassificationQModel, 199),
]


@pytest.mark.parametrize("architecture, definition, tensors", _CASES)
def test_camembert_plan(architecture, definition, tensors):
    names = [architecture.__name__]
    select = CamembertDecoderQModel.for_architecture
    assert select(names) is definition
    assert select(["CamembertForCausalLM"]) is CamembertDecoderQModel
    assert select(names, is_decoder=True) is CamembertDecoderQModel
    assert select(names, add_cross_attention=True) is CamembertDecoderQModel
    assert select(None) is CamembertDecoderQModel
    with torch.device("meta"):
        model = architecture(CamembertConfig())
    assert len(model.state_dict()) == tensors
    plan = ModulePlan.from_tree(definition.module_tree)
    backbone = getattr(model, "roberta", model)
    for layer in backbone.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS


@pytest.fixture(params=[architecture.__name__ for architecture, _, _ in _CASES])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.CamembertConfig(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, type_vocab_size=1, attn_implementation="eager",
        bos_token_id=5, eos_token_id=6, pad_token_id=1,
    )
    if request.param in _LABELS:
        config.id2label = dict(enumerate(_LABELS[request.param]))
        config.label2id = {label: index for index, label in config.id2label.items()}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        reference = getattr(oracle, request.param)(config).eval()
    reference.save_pretrained(tmp_path)
    proto = ModelProto()
    proto.trainer_spec.unk_id = 0
    for piece, kind in (
        ("<unk>", UNKNOWN), ("<s>", CONTROL), ("</s>", CONTROL),
        ("▁bonjour", NORMAL), ("▁monde", NORMAL), ("▁été", NORMAL),
    ):
        proto.pieces.add(piece=piece, score=-1.0, type=kind)
    (tmp_path / "sentencepiece.bpe.model").write_bytes(proto.SerializeToString())
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "CamembertTokenizer"}))
    return reference


def _batch(model):
    if isinstance(model, CamembertMultipleChoiceQModel):
        pairs = model.tokenizer(
            ["bonjour"] * 3 + ["été"] * 3,
            text_pair=["monde", "été", "bonjour monde", "été monde", "bonjour", "monde"],
            padding=True, return_tensors="pt",
        )
        return {key: value.reshape(2, 3, -1) for key, value in pairs.items()}
    if isinstance(model, CamembertQuestionAnsweringQModel):
        return model.tokenizer(
            ["bonjour", "été"], text_pair=["bonjour monde", "monde"], padding=True, return_tensors="pt",
        )
    return model.tokenizer(["bonjour monde", "été"], padding=True, return_tensors="pt")


@torch.inference_mode()
def test_camembert_reference(tmp_path, checkpoint):
    model = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert type(model) is CamembertDecoderQModel.for_architecture(checkpoint.config.architectures)
    batch = _batch(model)
    options = {"output_hidden_states": True, "output_attentions": True}
    if isinstance(model, CamembertMultipleChoiceQModel):
        assert batch["input_ids"].shape == (2, 3, 7)
        assert batch["input_ids"][1, 0].tolist() == [5, 9, 6, 6, 9, 8, 6]
        options["labels"] = torch.tensor([2, 1])
    elif isinstance(model, CamembertQuestionAnsweringQModel):
        assert batch["input_ids"].tolist() == [[5, 7, 6, 6, 7, 8, 6], [5, 9, 6, 6, 8, 6, 1]]
        options["start_positions"] = torch.tensor([4, 4])
        options["end_positions"] = torch.tensor([5, 4])
    else:
        assert batch["input_ids"].tolist() == [[5, 7, 8, 6], [5, 9, 6, 1]]
    if checkpoint.config.architectures[0] in _LABELS:
        assert model.model.config.id2label == checkpoint.config.id2label
    if isinstance(model, CamembertMaskedLMQModel):
        labels = torch.full_like(batch["input_ids"], -100)
        labels[:, 1] = batch["input_ids"][:, 1]
        batch["input_ids"][:, 1] = model.tokenizer.mask_token_id
        options["labels"] = labels
    elif isinstance(model, CamembertTokenClassificationQModel):
        options["labels"] = torch.tensor([[-100, 0, 2, -100], [-100, 1, -100, -100]])
    elif isinstance(model, CamembertSequenceClassificationQModel):
        options["labels"] = torch.tensor([2, 0])
    actual = model.model(**batch, **options)
    expected = checkpoint(**batch, **options)
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_camembert_round_trip(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed) is CamembertDecoderQModel.for_architecture(checkpoint.config.architectures)
    prefix = "" if isinstance(packed, CamembertEncoderQModel) else "roberta."
    if checkpoint.config.architectures[0] in _LABELS:
        assert packed.model.config.id2label == checkpoint.config.id2label
        assert packed.model.config.label2id == checkpoint.config.label2id
    if isinstance(packed, CamembertMaskedLMQModel):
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
