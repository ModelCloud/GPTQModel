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
from gptqmodel.models.definitions.biogpt import BioGptSequenceClassificationQModel, BioGptTokenClassificationQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.biogpt import BioGptConfig, BioGptForSequenceClassification, BioGptForTokenClassification
from tests.test_biogpt_local_port import _biogpt_options


_HEADS = pytest.mark.parametrize("model_cls", [BioGptForSequenceClassification, BioGptForTokenClassification])


def _batch():
    ids = torch.tensor([[2, 5, 6, 1, 1], [1, 1, 2, 5, 6]])
    return {"input_ids": ids, "attention_mask": ids.ne(1).long()}


@_HEADS
def test_biogpt_classification_plan(model_cls):
    with torch.device("meta"):
        model = model_cls(BioGptConfig(num_labels=3))
    token_head = model_cls is BioGptForTokenClassification
    definition = BioGptTokenClassificationQModel if token_head else BioGptSequenceClassificationQModel
    assert len(model.state_dict()) == (390 if token_head else 389)
    assert (model.score.bias is not None) == token_head
    assert model.score.weight.shape == (3, 1024)
    plan = ModulePlan.from_tree(definition.module_tree)
    assert len(model.biogpt.layers) == 24
    for layer in model.biogpt.layers:
        for name, module in layer.named_modules():
            if name and list(module.parameters(recurse=False)):
                assert plan.find(name).quantize == isinstance(module, torch.nn.Linear)


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@torch.inference_mode()
@_HEADS
def test_biogpt_classification_outputs(tmp_path, implementation, model_cls):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = {**_biogpt_options(), "num_labels": 3, "attn_implementation": implementation}
    ref = getattr(oracle, model_cls.__name__)(oracle.BioGptConfig(**options)).eval()
    ref.save_pretrained(tmp_path)
    model = model_cls.load(tmp_path, attn_implementation=implementation).eval()
    batch = {**_batch(), "labels": torch.tensor([1, 2]), "output_hidden_states": True, "use_cache": False}
    if model_cls is BioGptForTokenClassification:
        batch["labels"] = batch["input_ids"].remainder(3).masked_fill(batch["attention_mask"] == 0, -100)
        assert model.dropout.p == 0.0
    expected = ref(**batch)
    actual = model(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(model(**batch, return_dict=False)[1], expected.logits)


def test_biogpt_token_classifier_dropout_override():
    config = BioGptConfig(**_biogpt_options(), classifier_dropout=0.35)
    assert BioGptForTokenClassification(config).dropout.p == 0.35


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@_HEADS
def test_biogpt_classification_offline_reload(tmp_path, method, model_cls):
    pytest.importorskip("sacremoses")
    model = model_cls(BioGptConfig(**_biogpt_options(), num_labels=3)).eval()
    weights = {k.replace(".up.", ".fc1.").replace(".down.", ".fc2."): v for k, v in model.state_dict().items()}
    model.save(tmp_path, state_dict=weights)
    letters = list("abcdefghijklmnopqrstuvwxyz")
    tokens = ["<s>", "<pad>", "</s>", "<unk>", *letters, *(letter + "</w>" for letter in letters)]
    (tmp_path / "vocab.json").write_text(json.dumps({word: i for i, word in enumerate(tokens)}))
    (tmp_path / "merges.txt").write_text("t h 100\n")
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    recipe = method(bits=4, group_size=32, placement=cpu, fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=recipe, **options)
    wrapper.quantize(CalibrationConfig(dataset=[_batch()], min_length=1, batch_size=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert isinstance(packed.model, model_cls)
    targets = {name for name, mod in model.biogpt.named_modules() if isinstance(mod, torch.nn.Linear)}
    assert len(targets) == 12
    assert {name for name, mod in packed.model.biogpt.named_modules() if hasattr(mod, "qweight")} == targets
    restored = packed.model.state_dict()
    for name, weight in model.state_dict().items():
        if name.removeprefix("biogpt.").removesuffix(".weight") not in targets:
            torch.testing.assert_close(restored[name], weight.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**_batch()).logits, wrapper(**_batch()).logits, atol=0, rtol=0)
