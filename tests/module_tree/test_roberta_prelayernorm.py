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
from gptqmodel.models.definitions.bert_decoders import RobertaPreLayerNormDecoderQModel, XLMRobertaXLDecoderQModel
from gptqmodel.models.definitions.roberta_prelayernorm import (
    RobertaPreLayerNormEncoderQModel,
    RobertaPreLayerNormMaskedLMQModel,
    RobertaPreLayerNormMultipleChoiceQModel,
    RobertaPreLayerNormQuestionAnsweringQModel,
    RobertaPreLayerNormSequenceClassificationQModel,
    RobertaPreLayerNormTokenClassificationQModel,
    roberta_prelayernorm_definition,
)
from gptqmodel.models.definitions.xlm_roberta_xl import (
    XLMRobertaXLEncoderQModel,
    XLMRobertaXLMaskedLMQModel,
    XLMRobertaXLMultipleChoiceQModel,
    XLMRobertaXLQuestionAnsweringQModel,
    XLMRobertaXLSequenceClassificationQModel,
    XLMRobertaXLTokenClassificationQModel,
    xlm_roberta_xl_definition,
)
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.bert_decoders.roberta_prelayernorm import (
    RobertaPreLayerNormConfig,
    RobertaPreLayerNormModel,
    XLMRobertaXLConfig,
    XLMRobertaXLModel,
)


_PROJECTIONS = {"attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out",
                "intermediate.up", "output.down"}


_TASKS = {
    "RobertaPreLayerNormModel": RobertaPreLayerNormEncoderQModel,
    "RobertaPreLayerNormForMaskedLM": RobertaPreLayerNormMaskedLMQModel,
    "RobertaPreLayerNormForMultipleChoice": RobertaPreLayerNormMultipleChoiceQModel,
    "RobertaPreLayerNormForQuestionAnswering": RobertaPreLayerNormQuestionAnsweringQModel,
    "RobertaPreLayerNormForSequenceClassification": RobertaPreLayerNormSequenceClassificationQModel,
    "RobertaPreLayerNormForTokenClassification": RobertaPreLayerNormTokenClassificationQModel,
}


def test_xlm_roberta_xl_encoder_plan():
    architecture = ["XLMRobertaXLModel"]
    assert xlm_roberta_xl_definition(architecture) is XLMRobertaXLEncoderQModel
    assert xlm_roberta_xl_definition(architecture, is_decoder=True) is XLMRobertaXLDecoderQModel
    assert xlm_roberta_xl_definition(architecture, add_cross_attention=True) is XLMRobertaXLDecoderQModel
    assert xlm_roberta_xl_definition(["XLMRobertaXLForCausalLM"]) is XLMRobertaXLDecoderQModel
    with torch.device("meta"):
        model = XLMRobertaXLModel(XLMRobertaXLConfig())
    assert len(model.state_dict()) == 583
    plan = ModulePlan.from_tree(XLMRobertaXLEncoderQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS


def test_prelayernorm_encoder_plan():
    for architecture, definition in _TASKS.items():
        assert roberta_prelayernorm_definition([architecture]) is definition
        assert roberta_prelayernorm_definition([architecture], is_decoder=True) is RobertaPreLayerNormDecoderQModel
        assert roberta_prelayernorm_definition([architecture], add_cross_attention=True) is RobertaPreLayerNormDecoderQModel
    assert roberta_prelayernorm_definition(["RobertaPreLayerNormForCausalLM"]) is RobertaPreLayerNormDecoderQModel
    with torch.device("meta"):
        model = RobertaPreLayerNormModel(RobertaPreLayerNormConfig())
    assert len(model.state_dict()) == 201
    plan = ModulePlan.from_tree(RobertaPreLayerNormEncoderQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Bidirectional"):
        RobertaPreLayerNormModel(RobertaPreLayerNormConfig(is_decoder=True))


_XL_TASKS = {
    "XLMRobertaXLModel": XLMRobertaXLEncoderQModel,
    "XLMRobertaXLForMaskedLM": XLMRobertaXLMaskedLMQModel,
    "XLMRobertaXLForMultipleChoice": XLMRobertaXLMultipleChoiceQModel,
    "XLMRobertaXLForQuestionAnswering": XLMRobertaXLQuestionAnsweringQModel,
    "XLMRobertaXLForTokenClassification": XLMRobertaXLTokenClassificationQModel,
    "XLMRobertaXLForSequenceClassification": XLMRobertaXLSequenceClassificationQModel,
}
_ENCODER_TASKS = {**_TASKS, **_XL_TASKS}


@pytest.fixture(params=list(_ENCODER_TASKS))
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config_cls = oracle.XLMRobertaXLConfig if request.param in _XL_TASKS else oracle.RobertaPreLayerNormConfig
    config = config_cls(
        vocab_size=32, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, type_vocab_size=1, attn_implementation="eager",
    )
    labels = {
        "XLMRobertaXLForSequenceClassification": ("negative", "neutral", "positive"),
        "RobertaPreLayerNormForSequenceClassification": ("negative", "neutral", "positive"),
        "XLMRobertaXLForTokenClassification": ("O", "B-ORG", "I-ORG"),
        "RobertaPreLayerNormForTokenClassification": ("O", "B-ORG", "I-ORG"),
    }
    if request.param in labels:
        config.id2label = dict(enumerate(labels[request.param]))
        config.label2id = {label: idx for idx, label in config.id2label.items()}
        config.classifier_dropout = 0.2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        reference = getattr(oracle, request.param)(config).eval()
    reference.save_pretrained(tmp_path)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "<mask>": 6}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    (tmp_path / "merges.txt").write_text("#version: 0.2\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "RobertaTokenizer"}))
    return reference


def _options(dtype):
    return {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=dtype), "attn": EagerAttn(), "hub": HubConfig(offline=True)}


def _batch(wrapper):
    if isinstance(wrapper, (RobertaPreLayerNormMultipleChoiceQModel, XLMRobertaXLMultipleChoiceQModel)):
        pairs = wrapper.tokenizer(
            ["a"] * 3 + ["b"] * 3, text_pair=["a", "b", "ab", "ba", "a", "b"], padding=True, return_tensors="pt",
        )
        return {key: value.reshape(2, 3, -1) for key, value in pairs.items()}
    return wrapper.tokenizer(["ab", "a"], text_pair=["ba", "b"], padding=True, return_tensors="pt")


@pytest.mark.parametrize("attn", [EagerAttn(), SDPAttn()])
@torch.inference_mode()
def test_prelayernorm_encoder_reference(tmp_path, checkpoint, attn):
    options = _options(torch.float32)
    options["attn"] = attn
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **options)
    architecture = checkpoint.config.architectures[0]
    assert type(wrapper) is _ENCODER_TASKS[architecture]
    assert local_model_loader_for_config(json.loads((tmp_path / "config.json").read_text())) is wrapper.loader
    batch = _batch(wrapper)
    outputs = {"output_hidden_states": True, "output_attentions": isinstance(attn, EagerAttn)}
    if architecture in {"RobertaPreLayerNormForMaskedLM", "XLMRobertaXLForMaskedLM"}:
        labels = torch.full_like(batch["input_ids"], -100)
        labels[:, 1] = batch["input_ids"][:, 1]
        batch["input_ids"][:, 1] = 6
        outputs["labels"] = labels
    elif architecture in {"RobertaPreLayerNormForSequenceClassification", "XLMRobertaXLForSequenceClassification"}:
        assert wrapper.model.classifier.dropout.p == checkpoint.classifier.dropout.p
        outputs["labels"] = torch.tensor([0, 2])
    elif architecture in {"RobertaPreLayerNormForTokenClassification", "XLMRobertaXLForTokenClassification"}:
        assert wrapper.model.dropout.p == checkpoint.dropout.p
        labels = batch["input_ids"] % 3
        outputs["labels"] = labels.masked_fill(batch["attention_mask"] == 0, -100)
    elif architecture in {"RobertaPreLayerNormForQuestionAnswering", "XLMRobertaXLForQuestionAnswering"}:
        assert wrapper.model.base_model.pooler is None
        outputs["start_positions"] = torch.tensor([[5], [99]])
        outputs["end_positions"] = torch.tensor([[6], [99]])
        assert wrapper.model(**batch, start_positions=outputs["start_positions"]).loss is None
    elif architecture in {"RobertaPreLayerNormForMultipleChoice", "XLMRobertaXLForMultipleChoice"}:
        assert wrapper.model.base_model.pooler is not None
        outputs["labels"] = torch.tensor([0, 2])
        with pytest.raises(ValueError, match="attention_mask"):
            wrapper.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"][:, 0])
    actual = wrapper.model(**batch, **outputs)
    expected = checkpoint(**batch, **outputs)
    assert actual.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key])
    if architecture in {"RobertaPreLayerNormForQuestionAnswering", "XLMRobertaXLForQuestionAnswering"}:
        values = wrapper.model(
            batch["input_ids"], batch["attention_mask"], torch.zeros_like(batch["input_ids"]), return_dict=False,
        )
        torch.testing.assert_close(values, (expected.start_logits, expected.end_logits))
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, checkpoint(**batch, inputs_embeds=embeddings, return_dict=False))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_prelayernorm_encoder_round_trip(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    for layer in model.model.base_model.encoder.layer:
        folds = model.awq_fold_declarations(layer)
        assert [(fold.source, fold.targets) for fold in folds] == [("attention.self.v", ("attention.output.out",))]
    batch = _batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    architecture = checkpoint.config.architectures[0]
    assert type(packed) is _ENCODER_TASKS[architecture]
    prefix = "roberta." if architecture in _XL_TASKS else "roberta_prelayernorm."
    if architecture in {"RobertaPreLayerNormModel", "XLMRobertaXLModel"}:
        prefix = ""
    if architecture in {"RobertaPreLayerNormForMaskedLM", "XLMRobertaXLForMaskedLM"}:
        assert packed.model.get_output_embeddings().weight is packed.model.get_input_embeddings().weight
        assert packed.model.get_output_embeddings().bias is packed.model.lm_head.bias
    elif architecture in {
        "RobertaPreLayerNormForSequenceClassification", "XLMRobertaXLForSequenceClassification",
        "RobertaPreLayerNormForTokenClassification", "XLMRobertaXLForTokenClassification",
    }:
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
