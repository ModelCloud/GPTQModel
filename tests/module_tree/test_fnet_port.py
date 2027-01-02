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
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.fnet import FNetQModel, fnet_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.fnet.modeling import (
    FNetConfig,
    FNetForMaskedLM,
    FNetForMultipleChoice,
    FNetForQuestionAnswering,
    FNetForSequenceClassification,
    FNetForTokenClassification,
    FNetModel,
)
from gptqmodel.models.ports.native.auto import NativeModel


def test_fnet_plan():
    assert fnet_definition(["FNetModel"]) is FNetQModel
    with pytest.raises(ValueError, match="Unsupported"):
        fnet_definition(["FNetForCausalLM"])
    with pytest.raises(ValueError, match="TPU"):
        FNetModel(FNetConfig(use_tpu_fourier_optimizations=True))
    with torch.device("meta"):
        model = FNetModel(FNetConfig())
    assert len(model.state_dict()) == 105
    plan = ModulePlan.from_tree(FNetQModel.module_tree)
    for layer in model.encoder.layer:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == {"intermediate.up", "output.down"}


def checkpoint(tmp_path, architecture="FNetModel", **settings):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.FNetConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        max_position_embeddings=32, **settings,
    )
    reference = getattr(oracle, architecture)(config).eval()
    reference.save_pretrained(tmp_path)
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    (tmp_path / "vocab.txt").write_text("\n".join(words) + "\n")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "BertTokenizer"}))
    ids = torch.tensor([[2, 5, 6, 8, 3], [2, 5, 9, 3, 3]])
    if architecture == "FNetForMultipleChoice":
        ids = torch.stack((ids, ids.flip(0), ids.flip(1)), dim=1)
    return reference, {"input_ids": ids, "token_type_ids": ids.remainder(2)}


@torch.inference_mode()
def test_fnet_features(tmp_path):
    reference, batch = checkpoint(tmp_path)
    model = NativeModel.load(tmp_path).eval()
    assert model.state_dict().keys() == {checkpoint_key(k) for k in reference.state_dict()}
    actual = model(**batch, output_hidden_states=True)
    expected = reference(**batch, output_hidden_states=True)
    for key in ("last_hidden_state", "pooler_output", "hidden_states"):
        torch.testing.assert_close(actual[key], expected[key])
    with pytest.raises(ValueError, match="exactly one"):
        model(**batch, inputs_embeds=model.get_input_embeddings()(batch["input_ids"]))
    batch["inputs_embeds"] = model.get_input_embeddings()(batch.pop("input_ids"))
    batch["position_ids"] = torch.arange(5).flip(0).unsqueeze(0)
    torch.testing.assert_close(model(**batch, return_dict=False), reference(**batch, return_dict=False))


@torch.inference_mode()
def test_fnet_masked_lm(tmp_path):
    reference, batch = checkpoint(tmp_path, "FNetForMaskedLM")
    model = fnet_definition(["FNetForMaskedLM"]).loader.load(tmp_path).eval()
    labels = torch.full_like(batch["input_ids"], -100)
    labels[:, 1] = batch["input_ids"][:, 1]
    batch["input_ids"][:, 1] = 4
    expected = reference(**batch, labels=labels, output_hidden_states=True)
    actual = model(**batch, labels=labels, output_hidden_states=True, return_dict=False)
    torch.testing.assert_close(actual, expected.to_tuple())


@pytest.mark.parametrize("architecture, labels, count", [
    ("FNetForSequenceClassification", torch.tensor([1, 2]), 3),
    ("FNetForSequenceClassification", torch.tensor([0.25, 0.75]), 1),
    ("FNetForSequenceClassification", torch.tensor([[1., 0.], [1., 1.]]), 2),
    ("FNetForTokenClassification", torch.tensor([[-100, 1, 2, 3, -100], [-100, 0, 2, -100, -100]]), 4),
])
@torch.inference_mode()
def test_fnet_classification(tmp_path, architecture, labels, count):
    reference, batch = checkpoint(tmp_path, architecture, num_labels=count)
    model = fnet_definition([architecture]).loader.load(tmp_path).eval()
    expected = reference(**batch, labels=labels, output_hidden_states=True)
    actual = model(**batch, labels=labels, output_hidden_states=True)
    torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())
    batch["inputs_embeds"] = model.get_input_embeddings()(batch.pop("input_ids"))
    torch.testing.assert_close(model(**batch, return_dict=False), (expected.logits,))


@torch.inference_mode()
def test_fnet_question_answering(tmp_path):
    reference, batch = checkpoint(tmp_path, "FNetForQuestionAnswering")
    model = fnet_definition(["FNetForQuestionAnswering"]).loader.load(tmp_path).eval()
    starts = torch.tensor([[1], [2]])
    assert model(**batch, start_positions=starts).loss is None
    options = {"start_positions": starts, "end_positions": torch.tensor([[2], [99]]), "output_hidden_states": True}
    expected = reference(**batch, **options)
    actual = model(**batch, **options)
    torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())
    embeds = model.get_input_embeddings()(batch["input_ids"])
    scores = model(inputs_embeds=embeds, token_type_ids=batch["token_type_ids"], return_dict=False)
    torch.testing.assert_close(scores, (expected.start_logits, expected.end_logits))


@torch.inference_mode()
def test_fnet_multiple_choice(tmp_path):
    reference, batch = checkpoint(tmp_path, "FNetForMultipleChoice")
    model = fnet_definition(["FNetForMultipleChoice"]).loader.load(tmp_path).eval()
    labels = torch.tensor([2, 0])
    expected = reference(**batch, labels=labels, output_hidden_states=True)
    actual = model(**batch, labels=labels, output_hidden_states=True)
    torch.testing.assert_close(actual.to_tuple(), expected.to_tuple())
    with pytest.raises(ValueError, match="choices"):
        model(input_ids=batch["input_ids"][:, 0])
    batch["inputs_embeds"] = model.get_input_embeddings()(batch.pop("input_ids"))
    torch.testing.assert_close(model(**batch, return_dict=False), (expected.logits,))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [
    FNetModel, FNetForMaskedLM, FNetForMultipleChoice, FNetForQuestionAnswering,
    FNetForSequenceClassification, FNetForTokenClassification,
])
def test_fnet_packed(tmp_path, method, architecture):
    reference, batch = checkpoint(tmp_path, architecture.__name__)
    cpu = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
    }
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(wrapped) is fnet_definition([architecture.__name__])
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, architecture)
    prefix = "" if architecture is FNetModel else "fnet."
    if architecture is FNetForMaskedLM:
        decoder = packed.model.get_output_embeddings()
        assert decoder.weight is packed.model.get_input_embeddings().weight
        assert decoder.bias is packed.model.cls.predictions.bias
    targets = {name for name, mod in packed.model.named_modules() if hasattr(mod, "qweight")}
    assert targets == {f"{prefix}encoder.layer.{i}.{leaf}" for i in range(2) for leaf in ("intermediate.up", "output.down")}
    weights = packed.model.state_dict()
    for key, value in reference.state_dict().items():
        owner = checkpoint_key(key)
        if owner.rpartition(".")[0] not in targets:
            torch.testing.assert_close(weights[owner], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch).to_tuple(), wrapped(**batch).to_tuple(), atol=0, rtol=0)
