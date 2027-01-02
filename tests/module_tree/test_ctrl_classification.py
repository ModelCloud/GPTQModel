# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.ctrl import CTRLClassificationQModel, CTRLQModel, classification_key
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.ctrl import CTRLConfig, CTRLForSequenceClassification
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.test_ctrl_tokenicer_provider import _checkpoint


_TINY = {"vocab_size": 64, "n_layer": 2, "n_head": 4, "n_embd": 64, "dff": 128, "n_positions": 32,
         "num_labels": 3, "pad_token_id": 0, "architectures": ["CTRLForSequenceClassification"]}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.0", "mlp.2"}


def test_ctrl_classification_plan():
    config = CTRLConfig(architectures=_TINY["architectures"], num_labels=3)
    assert select_model_definition("ctrl", config) is CTRLClassificationQModel
    assert select_model_definition("ctrl", CTRLConfig(architectures=["CTRLLMHeadModel"])) is CTRLQModel
    assert local_model_loader_for_config(config.to_dict()) is CTRLClassificationQModel.loader
    with torch.device("meta"):
        model = CTRLForSequenceClassification(config)
    assert len(model.transformer.h) == 48
    assert model.score.weight.shape == (3, 1280)
    assert len(model.state_dict()) == 772
    plan = ModulePlan.from_tree(CTRLClassificationQModel.module_tree)
    for layer in model.transformer.h:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _TARGETS
        assert CTRLClassificationQModel.awq_fold_declarations(None, layer) == []


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_ctrl_pooling_reference(attention):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(45)
        oracle = reference.CTRLForSequenceClassification(reference.CTRLConfig(**_TINY)).eval()
        native = CTRLForSequenceClassification(CTRLConfig(**_TINY, attn_implementation=attention)).eval()
    native.load_state_dict({classification_key(k): v for k, v in oracle.state_dict().items()}, strict=True)
    ids = torch.tensor([[2, 4, 3, 0, 0], [0, 0, 1, 4, 2]])
    batch = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": torch.tensor([1, 2])}
    actual, expected = native(**batch), oracle(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    native.config.pad_token_id = None
    with pytest.raises(ValueError, match="padding token"):
        native(ids)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_ctrl_classifier_reload(tmp_path, method):
    _checkpoint(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(45)
        native = CTRLForSequenceClassification(CTRLConfig(**_TINY)).eval()
    state = native.state_dict()
    for key in ("classifier.weight", "transformer.h.0.multi_head_attention.Wq.weight", "transformer.h.1.ffn.2.bias"):
        state[key] = state.pop(classification_key(key))
    native.save(tmp_path, state_dict=state)
    cpu = PlacementConfig(device="cpu")
    opts = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(),
            "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    quant = method(bits=4, group_size=32, placement=cpu, fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, **opts)
    rows = [working.tokenizer(text, return_tensors="pt") for text in ("a b ab", "ab a", "b ab b", "a a b")]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    working.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **opts)
    assert isinstance(packed.model, CTRLForSequenceClassification)
    assert {k for k, v in packed.model.named_modules() if isinstance(v, BaseQuantLinear)} == {
        f"transformer.h.{i}.{target}" for i in range(2) for target in _TARGETS
    }
    torch.testing.assert_close(packed.model.score.weight, native.score.weight.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        before, after = working.model(**rows[0]), packed.model(**rows[0])
        assert after.logits.shape == (1, 3)
        torch.testing.assert_close(before.logits, after.logits, rtol=0, atol=0)
