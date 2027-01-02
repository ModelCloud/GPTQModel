# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from test_llama_local_port import save_tokenizer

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
from gptqmodel.models.definitions.jetmoe import JetMoeClassificationQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.jetmoe import JetMoeForSequenceClassification
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_TARGETS = {"self_attn.kv_proj"} | {
    f"{bank}.{projection}.{i}.linear"
    for bank in ("self_attn.experts", "mlp")
    for projection in ("input_linear", "output_linear")
    for i in range(2)
}


@pytest.fixture
def classifier(tmp_path):
    model_cls, wrapper_cls = JetMoeForSequenceClassification, JetMoeClassificationQModel
    hf = pytest.importorskip("transformers", minversion="5.26.0")
    config = hf.JetMoeConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_key_value_heads=2,
        rms_norm_eps=1e-5, kv_channels=16, num_local_experts=2, num_experts_per_tok=2,
        vocab_size=64, num_labels=3, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        reference = getattr(hf, model_cls.__name__)(config).eval()
    source = tmp_path / "source"
    reference.save_pretrained(source)
    save_tokenizer(source)
    ids = torch.tensor([[1, 5, 6, 2, 0, 0], [0, 0, 1, 6, 5, 2]])
    return source, reference, model_cls, wrapper_cls, {"input_ids": ids, "attention_mask": ids.ne(0).long()}


@pytest.mark.parametrize("attention", [EagerAttn(), SDPAttn()])
@torch.no_grad()
def test_jetmoe_classification_pooling_and_loss(classifier, attention):
    source, reference, model_cls, wrapper_cls, batch = classifier
    wrapped = GPTQModel.load(
        source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32),
        hub=HubConfig(offline=True), backend=BACKEND.TORCH, attn=attention,
    )
    assert type(wrapped) is wrapper_cls
    assert local_model_loader_for_config(json.loads((source / "config.json").read_text())) is wrapped.loader
    model = wrapped.model.eval()
    assert type(model) is model_cls
    labels = torch.tensor([0, 2])
    # Fully masked left-padding rows have backend-specific attention outputs.
    if isinstance(attention, SDPAttn):
        reference.set_attn_implementation("sdpa")
    expected = reference(**batch, labels=labels)
    actual = model(**batch, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    hidden = model.model(**batch).last_hidden_state
    torch.testing.assert_close(actual.logits, model.score(hidden[[0, 1], [3, 5]]))
    tokens = batch["input_ids"][:1, :4]
    prefix = model(input_ids=tokens[:, :-1], use_cache=True)
    resumed = model(input_ids=tokens[:, -1:], cache=prefix.cache, use_cache=True)
    assert resumed.cache.get_seq_length() == tokens.shape[1]
    torch.testing.assert_close(resumed.logits, model(input_ids=tokens, use_cache=False).logits)
    model.config.pad_token_id = None
    with pytest.raises(ValueError, match="padding token"):
        model(**batch)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_jetmoe_classifier_packed_reload(classifier, method, tmp_path):
    source, reference, model_cls, wrapper_cls, batch = classifier
    cpu = PlacementConfig(device="cpu")
    opts = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH,
            "hub": HubConfig(offline=True), "attn": EagerAttn()}
    recipe = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(source, quantization=recipe, **opts)
    plan = ModulePlan.from_tree(wrapped.module_tree)
    for layer in wrapped.model.model.layers:
        owners = {k.rsplit(".", 1)[0] for k in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _TARGETS
    rows = [{"input_ids": ids} for ids in batch["input_ids"].split(1)]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    loaded = GPTQModel.load(tmp_path / "packed", placement=cpu, **opts)
    assert type(loaded) is wrapper_cls
    assert {name for name, module in loaded.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"model.layers.{i}.{name}" for i in range(2) for name in _TARGETS
    }
    torch.testing.assert_close(loaded.model.score.weight, reference.score.weight.to(loaded.model.score.weight))
    with torch.inference_mode():
        before, after = wrapped(**batch).logits, loaded(**batch).logits
        assert after.shape == (2, 3) and after.isfinite().all()
        torch.testing.assert_close(after, before, atol=0, rtol=0)
