# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel, PlacementConfig
from gptqmodel.models.definitions.bert_decoders import ElectraDecoderQModel
from gptqmodel.models.definitions.electra import ElectraFeaturesQModel, electra_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.electra.modeling import ElectraConfig, ElectraModel
from tests.module_tree.test_bert_encoder_port import _PROJECTIONS, _options, _pair


def test_electra_encoder_plan():
    assert electra_definition(["ElectraForCausalLM"]) is ElectraDecoderQModel
    assert electra_definition(None) is ElectraDecoderQModel
    with torch.device("meta"):
        model = ElectraModel(ElectraConfig())
    assert len(model.state_dict()) == 199
    assert model.embeddings_project.weight.shape == (256, 128)
    plan = ModulePlan.from_tree(ElectraFeaturesQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
    with pytest.raises(ValueError, match="Bidirectional"):
        ElectraModel(ElectraConfig(is_decoder=True))


@pytest.fixture(params=[
    ("ElectraModel", 16), ("ElectraModel", 32),
    ("ElectraForMaskedLM", 16), ("ElectraForMaskedLM", 32),
    ("ElectraForSequenceClassification", 16), ("ElectraForSequenceClassification", 32),
    ("ElectraForPreTraining", 16), ("ElectraForPreTraining", 32),
    ("ElectraForTokenClassification", 16), ("ElectraForTokenClassification", 32),
    ("ElectraForQuestionAnswering", 16), ("ElectraForQuestionAnswering", 32),
    ("ElectraForMultipleChoice", 16), ("ElectraForMultipleChoice", 32),
])
def checkpoint(tmp_path, request):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    architecture, width = request.param
    config = oracle.ElectraConfig(
        vocab_size=32, hidden_size=32, embedding_size=width, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=32, attn_implementation="eager",
    )
    if architecture == "ElectraForSequenceClassification":
        config.num_labels = 3 if width == 16 else 1
        config.classifier_dropout = 0.2
    elif architecture == "ElectraForTokenClassification":
        config.num_labels = 5
        config.classifier_dropout = 0.0 if width == 16 else None
    elif architecture == "ElectraForMultipleChoice" and width == 32:
        config.summary_type = "mean"
        config.summary_use_proj = False
        config.summary_activation = "tanh"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        reference = getattr(oracle, architecture)(config).eval()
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
    if checkpoint.config.architectures == ["ElectraForMultipleChoice"]:
        return {key: torch.stack((value, value.flip(0))) for key, value in batch.items()}
    return batch


def _outputs(checkpoint):
    if checkpoint.config.architectures == ["ElectraModel"]:
        return ("last_hidden_state",)
    if checkpoint.config.architectures == ["ElectraForQuestionAnswering"]:
        return ("start_logits", "end_logits")
    return ("logits",)


@torch.inference_mode()
def test_electra_encoder_reference(tmp_path, checkpoint):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **_options(torch.float32))
    assert type(wrapper) is electra_definition(checkpoint.config.architectures)
    masked = checkpoint.config.architectures == ["ElectraForMaskedLM"]
    batch = _batch(wrapper, checkpoint)
    flags = {"output_attentions": True, "output_hidden_states": True}
    if masked:
        assert wrapper.model.get_input_embeddings().weight is wrapper.model.get_output_embeddings().weight
        labels = torch.full_like(batch["input_ids"], -100)
        labels[:, 1] = batch["input_ids"][:, 1]
        batch["input_ids"][:, 1] = 4
        flags["labels"] = labels
    elif checkpoint.config.architectures == ["ElectraForSequenceClassification"]:
        assert wrapper.model.classifier.dropout.p == 0.2
        flags["labels"] = torch.tensor([0, 2]) if checkpoint.config.num_labels == 3 else torch.tensor([0.5, -0.1])
    elif checkpoint.config.architectures == ["ElectraForPreTraining"]:
        flags["labels"] = torch.tensor([[0, 0, 1, 0, 1, 0], [0, 1, 0, 0, 0, -100]])
        unmasked = {"input_ids": batch["input_ids"], "labels": flags["labels"].clamp_min(0)}
        torch.testing.assert_close(wrapper.model(**unmasked).loss, checkpoint(**unmasked).loss)
    elif checkpoint.config.architectures == ["ElectraForTokenClassification"]:
        dropout = checkpoint.config.classifier_dropout
        assert wrapper.model.dropout.p == (checkpoint.config.hidden_dropout_prob if dropout is None else dropout)
        flags["labels"] = torch.tensor([[-100, 1, 2, -100, 3, -100], [-100, 0, -100, 4, -100, -100]])
    elif checkpoint.config.architectures == ["ElectraForQuestionAnswering"]:
        flags["start_positions"] = torch.tensor([[4], [3]])
        assert wrapper.model(**batch, **flags).loss is None
        flags["end_positions"] = torch.tensor([[4], [99]])
    elif checkpoint.config.architectures == ["ElectraForMultipleChoice"]:
        flags["labels"] = torch.tensor([0, 1])
        with pytest.raises(ValueError, match="choices"):
            wrapper.model(**_pair(wrapper))
    actual = wrapper.model(**batch, **flags)
    expected = checkpoint(**batch, **flags)
    outputs = _outputs(checkpoint)
    if "labels" in flags or "start_positions" in flags:
        torch.testing.assert_close(actual.loss, expected.loss)
    else:
        assert actual.cache is None
    for key in (*outputs, "hidden_states", "attentions"):
        torch.testing.assert_close(actual[key], expected[key])
    if checkpoint.config.architectures == ["ElectraForSequenceClassification"] and checkpoint.config.num_labels == 3:
        checkpoint.config.problem_type = wrapper.model.config.problem_type = "multi_label_classification"
        labels = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
        torch.testing.assert_close(wrapper.model(**batch, labels=labels).loss, checkpoint(**batch, labels=labels).loss)
    assert actual.attentions[0][0, :, 0, -1].min() > 0
    assert actual.attentions[0][1, :, :, -1].count_nonzero() == 0
    embeddings = wrapper.model.get_input_embeddings()(batch.pop("input_ids"))
    values = wrapper.model(**batch, inputs_embeds=embeddings, return_dict=False)
    torch.testing.assert_close(values, tuple(expected[key] for key in outputs))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_electra_encoder_reload(tmp_path, checkpoint, recipe):
    cpu = PlacementConfig(device="cpu")
    options = _options(torch.bfloat16)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    batch = _batch(model, checkpoint)
    model.quantize(CalibrationConfig(dataset=[dict(batch)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    masked = checkpoint.config.architectures == ["ElectraForMaskedLM"]
    prefix = "" if checkpoint.config.architectures == ["ElectraModel"] else "electra."
    if masked:
        assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    targets = {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in _PROJECTIONS}
    assert {k for k, layer in packed.model.named_modules() if hasattr(layer, "qweight")} == targets
    weights = packed.model.state_dict()
    for key, value in checkpoint.state_dict().items():
        owner = checkpoint_key(key)
        if recipe is AWQConfig and owner.endswith(".attention.self.v.bias"):
            # The value to output scale fold also scales the value bias.
            torch.testing.assert_close(weights[owner], model.model.state_dict()[owner], atol=0, rtol=0)
        elif owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        actual = packed(**_batch(packed, checkpoint))
        expected = model(**batch)
        for key in _outputs(checkpoint):
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
