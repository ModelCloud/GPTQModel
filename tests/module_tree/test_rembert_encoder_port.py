# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel.models.definitions.bert_decoders import RemBertDecoderQModel
from gptqmodel.models.definitions.rembert import RemBertEncoderQModel, rembert_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.rembert.modeling import RemBertConfig, RemBertModel
from tests.module_tree.test_bert_encoder_port import _PROJECTIONS, _options, _pair


def test_rembert_encoder_plan():
    assert rembert_definition(["RemBertForCausalLM"]) is RemBertDecoderQModel
    assert rembert_definition(None) is RemBertEncoderQModel
    assert rembert_definition(["RemBertModel"], is_decoder=True) is RemBertDecoderQModel
    assert rembert_definition(["RemBertModel"], add_cross_attention=True) is RemBertDecoderQModel
    with torch.device("meta"):
        model = RemBertModel(RemBertConfig())
    assert len(model.state_dict()) == 521
    assert model.encoder.embedding_hidden_mapping_in.weight.shape == (1152, 256)
    plan = ModulePlan.from_tree(RemBertEncoderQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="bidirectional"):
        RemBertModel(RemBertConfig(is_decoder=True))


@pytest.fixture(params=[
    "RemBertModel", "RemBertForMaskedLM", "RemBertForSequenceClassification",
    "RemBertForTokenClassification", "RemBertForQuestionAnswering", "RemBertForMultipleChoice",
])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.RemBertConfig(
        vocab_size=32, bos_token_id=2, eos_token_id=3, hidden_size=32, input_embedding_size=16, output_embedding_size=48, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=32, attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(66)
        if request.param in ("RemBertForSequenceClassification", "RemBertForTokenClassification"):
            config.num_labels = 3
            config.classifier_dropout_prob = 0.25
        reference = getattr(oracle, request.param)(config).eval()
        with torch.no_grad():
            for layer in reference.base_model.encoder.layer:
                layer.attention.self.value.bias.uniform_(-0.1, 0.1)
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "today", "tomorrow"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    return reference


def _batch(wrapper, checkpoint):
    batch = _pair(wrapper)
    if checkpoint.config.architectures == ["RemBertForMultipleChoice"]:
        return {key: torch.stack((value, value.flip(0))) for key, value in batch.items()}
    return batch


@pytest.mark.parametrize("checkpoint, bare_config", [
    ("RemBertModel", True), ("RemBertModel", False), ("RemBertForMaskedLM", False),
    ("RemBertForSequenceClassification", False), ("RemBertForTokenClassification", False),
    ("RemBertForQuestionAnswering", False), ("RemBertForMultipleChoice", False),
], indirect=["checkpoint"])
@torch.inference_mode()
def test_rembert_encoder_reference(tmp_path, checkpoint, bare_config):
    masked = checkpoint.config.architectures == ["RemBertForMaskedLM"]
    if bare_config:
        path = tmp_path / "config.json"
        payload = json.loads(path.read_text())
        del payload["architectures"]
        path.write_text(json.dumps(payload))
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert type(wrapper) is rembert_definition(checkpoint.config.architectures)
    batch = _batch(wrapper, checkpoint)
    flags = {"output_attentions": True, "output_hidden_states": True}
    if masked:
        labels = torch.full_like(batch["input_ids"], -100)
        labels[:, 1] = batch["input_ids"][:, 1]
        batch["input_ids"][:, 1] = 4
        flags["labels"] = labels
    elif checkpoint.config.architectures == ["RemBertForSequenceClassification"]:
        assert wrapper.model.dropout.p == 0.25
        flags["labels"] = torch.tensor([1, 2])
    elif checkpoint.config.architectures == ["RemBertForTokenClassification"]:
        assert wrapper.model.dropout.p == 0.25
        assert wrapper.model.rembert.pooler is None
        flags["labels"] = torch.tensor([[-100, 1, 2, -100, 0, -100], [-100, 0, -100, 2, -100, -100]])
    elif checkpoint.config.architectures == ["RemBertForQuestionAnswering"]:
        assert wrapper.model.rembert.pooler is None
        flags["start_positions"] = torch.tensor([[1], [2]])
        assert wrapper.model(**batch, **flags).loss is None
        flags["end_positions"] = torch.tensor([[2], [99]])
    elif checkpoint.config.architectures == ["RemBertForMultipleChoice"]:
        with pytest.raises(ValueError, match="choices"):
            wrapper.model(**_pair(wrapper))
        flags["labels"] = torch.tensor([0, 1])
    actual = wrapper.model(**batch, **flags)
    expected = checkpoint(**batch, **flags)
    torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())
    assert actual.attentions[0][0, :, 0, -1].min() > 0
    assert actual.attentions[0][1, :, :, -1].count_nonzero() == 0
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    if "start_positions" in flags:
        outputs = (expected.start_logits, expected.end_logits)
    else:
        outputs = (expected.logits,) if "labels" in flags else (expected.last_hidden_state, expected.pooler_output)
    torch.testing.assert_close(values, outputs)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_rembert_encoder_reload(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model, checkpoint)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    prefix = "" if checkpoint.config.architectures == ["RemBertModel"] else "rembert."
    if checkpoint.config.architectures == ["RemBertForMaskedLM"]:
        assert packed.model.get_output_embeddings().weight.shape == (32, 48)
        assert packed.model.get_input_embeddings().weight.shape == (32, 16)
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
        torch.testing.assert_close(packed(**_batch(packed, checkpoint)).to_tuple(), model(**batch).to_tuple(), atol=0, rtol=0)
