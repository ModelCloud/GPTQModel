# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel.models.definitions.bert_decoders import RoCBertDecoderQModel
from gptqmodel.models.definitions.roc_bert import RoCBertEncoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.roc_bert.modeling import RoCBertConfig, RoCBertModel
from tests.module_tree.test_bert_encoder_port import _PROJECTIONS, _options, _pair


def test_roc_bert_encoder_plan():
    assert RoCBertDecoderQModel.for_architecture(["RoCBertForCausalLM"]) is RoCBertDecoderQModel
    assert RoCBertDecoderQModel.for_architecture(None) is RoCBertDecoderQModel
    assert RoCBertDecoderQModel.for_architecture(["RoCBertModel"], is_decoder=True) is RoCBertDecoderQModel
    assert RoCBertDecoderQModel.for_architecture(["RoCBertModel"], add_cross_attention=True) is RoCBertDecoderQModel
    with torch.device("meta"):
        model = RoCBertModel(RoCBertConfig())
    assert len(model.state_dict()) == 203
    assert RoCBertDecoderQModel.for_architecture(["RoCBertModel"]) is RoCBertEncoderQModel
    plan = ModulePlan.from_tree(RoCBertEncoderQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="bidirectional"):
        RoCBertModel(RoCBertConfig(is_decoder=True))


@pytest.fixture(params=[
    "RoCBertModel", "RoCBertForMaskedLM", "RoCBertForSequenceClassification",
    "RoCBertForTokenClassification", "RoCBertForQuestionAnswering",
])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.RoCBertConfig(
        vocab_size=32, hidden_size=32, shape_embed_dim=16, pronunciation_embed_dim=24, intermediate_size=64,
        shape_vocab_size=32, pronunciation_vocab_size=32, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72)
        if request.param.endswith("Classification"):
            config.num_labels = 3
            config.classifier_dropout = 0.25
        reference = getattr(oracle, request.param)(config).eval()
        with torch.no_grad():
            for layer in reference.base_model.encoder.layer:
                layer.attention.self.value.bias.uniform_(-0.1, 0.1)
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "today", "tomorrow"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    return reference


def _batch(wrapper):
    batch = _pair(wrapper)
    return {**batch, "input_shape_ids": batch["input_ids"] + 1, "input_pronunciation_ids": batch["input_ids"] + 2}


@torch.inference_mode()
def test_roc_bert_encoder_reference(tmp_path, checkpoint):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert type(wrapper) is RoCBertDecoderQModel.for_architecture(checkpoint.config.architectures)
    batch = _batch(wrapper)
    flags = {"output_attentions": True, "output_hidden_states": True}
    ids = batch["input_ids"]
    if checkpoint.config.architectures == ["RoCBertForMaskedLM"]:
        labels = torch.full_like(ids, -100)
        labels[:, 1] = ids[:, 1]
        ids[:, 1] = 4
        flags["labels"] = labels
    elif checkpoint.config.architectures == ["RoCBertForSequenceClassification"]:
        assert wrapper.model.dropout.p == 0.25
        flags["labels"] = torch.tensor([0, 2])
    elif checkpoint.config.architectures == ["RoCBertForTokenClassification"]:
        assert wrapper.model.dropout.p == 0.25
        flags["labels"] = (ids % 3).masked_fill(batch["attention_mask"] == 0, -100)
    elif checkpoint.config.architectures == ["RoCBertForQuestionAnswering"]:
        flags.update(start_positions=torch.tensor([1, 1]), end_positions=torch.tensor([3, 2]))
    actual = wrapper.model(ids, batch["input_shape_ids"], batch["input_pronunciation_ids"],
                           batch["attention_mask"], batch["token_type_ids"], **flags)
    expected = checkpoint(**batch, **flags)
    torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())
    assert actual.attentions[0][0, :, 0, -1].min() > 0
    assert actual.attentions[0][1, :, :, -1].count_nonzero() == 0
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    if "start_positions" in flags:
        outputs = (expected.start_logits, expected.end_logits)
    elif "labels" in flags:
        outputs = (expected.logits,)
    else:
        outputs = (expected.last_hidden_state, expected.pooler_output)
    torch.testing.assert_close(values, outputs)
    torch.testing.assert_close(wrapper.model(ids).to_tuple(), checkpoint(ids).to_tuple())


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_roc_bert_encoder_reload(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    prefix = "" if checkpoint.config.architectures == ["RoCBertModel"] else "roc_bert."
    if checkpoint.config.architectures == ["RoCBertForMaskedLM"]:
        decoder = packed.model.get_output_embeddings()
        assert decoder.weight is packed.model.get_input_embeddings().weight
        assert decoder.bias is packed.model.cls.predictions.bias
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {k for k, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if recipe is AWQConfig and owner.endswith(".attention.self.v.bias"):
            torch.testing.assert_close(weights[owner], model.model.state_dict()[owner], atol=0, rtol=0)
        elif owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_batch(packed)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)
