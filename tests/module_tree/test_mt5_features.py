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
    PlacementConfig,
)
from gptqmodel.models.definitions.mt5 import MT5EncoderQModel, MT5FeaturesQModel, MT5TokenQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.ports.t5.mt5 import MT5EncoderModel, MT5ForTokenClassification, MT5Model
from tests.module_tree.test_t5_local_port import checkpoint, example, tiny_settings


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_mt5_decoder_features_reload(tmp_path, method):
    original = checkpoint(tmp_path, True, "mt5", encoder_class=MT5Model)
    config = json.loads((tmp_path / "config.json").read_text())
    assert local_model_loader_for_config(config) is MT5FeaturesQModel.loader
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(wrapped) is MT5FeaturesQModel
    assert wrapped.awq_fold_declarations(wrapped.model.decoder.layers[0]) == []
    batch = example()
    batch["decoder_input_ids"] = original.prepare_decoder_input_ids_from_labels(batch.pop("labels"))
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed.model) is MT5Model
    assert not hasattr(packed.model, "lm_head")
    projections = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "cross_attn.q",
                   "cross_attn.k", "cross_attn.v", "cross_attn.out", "mlp.gate", "mlp.up", "mlp.down")
    expected = {f"decoder.layers.{i}.{leaf}" for i in range(3) for leaf in projections}
    assert {k for k, m in packed.model.named_modules() if hasattr(m, "qweight")} == expected
    for name, value in packed.model.encoder.state_dict().items():
        torch.testing.assert_close(value, original.encoder.state_dict()[name].to(value), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(dict(packed(**batch, use_cache=False)), dict(wrapped(**batch, use_cache=False)),
                                   atol=0, rtol=0)


@torch.inference_mode()
def test_mt5_feature_cache(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    reference = oracle.MT5Model(oracle.MT5Config(**tiny_settings(True), attn_implementation="eager")).eval()
    reference.save_pretrained(tmp_path)
    from tests.tiny_tokenizer import write_tiny_tokenizer

    write_tiny_tokenizer(tmp_path)
    model = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                           dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn()).model
    batch = example()
    ids = model.prepare_decoder_input_ids_from_labels(batch.pop("labels"))
    expected = reference(**batch, decoder_input_ids=ids, use_cache=False)
    first = model(**batch, decoder_input_ids=ids[:, :-1], use_cache=True)
    torch.testing.assert_close(first.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    torch.testing.assert_close(first.last_hidden_state, expected.last_hidden_state[:, :-1])
    keys = first.cache.cross_attention_cache.layers[0].keys
    step = model(attention_mask=batch["attention_mask"], decoder_input_ids=ids[:, -1:],
                 encoder_outputs=(first.encoder_last_hidden_state,), cache=first.cache, use_cache=True)
    assert step.cache.cross_attention_cache.layers[0].keys is keys
    torch.testing.assert_close(step.last_hidden_state, expected.last_hidden_state[:, -1:])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls,definition,field", [
    (MT5EncoderModel, MT5EncoderQModel, "last_hidden_state"),
    (MT5ForTokenClassification, MT5TokenQModel, "logits"),
])
def test_mt5_encoder_features_reload(tmp_path, method, model_cls, definition, field):
    original = checkpoint(tmp_path, True, "mt5", encoder_class=model_cls)
    config = json.loads((tmp_path / "config.json").read_text())
    assert local_model_loader_for_config(config) is definition.loader
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(wrapped) is definition
    assert wrapped.awq_fold_declarations(wrapped.model.encoder.layers[0]) == []
    batch = example()
    batch.pop("labels")
    wrapped.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed.model) is model_cls
    assert not packed.model.config.is_encoder_decoder
    assert not packed.model.config.use_cache
    assert not hasattr(packed.model, "decoder")
    projections = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down")
    expected = {f"encoder.layers.{i}.{leaf}" for i in range(2) for leaf in projections}
    assert {k for k, m in packed.model.named_modules() if hasattr(m, "qweight")} == expected
    state = packed.model.state_dict()
    for name, value in original.state_dict().items():
        if name.removesuffix(".weight") not in expected:
            torch.testing.assert_close(state[name], value.to(state[name]), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**batch)[field], wrapped(**batch)[field], atol=0, rtol=0)


@torch.inference_mode()
def test_mt5_token_classifier_reference(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.MT5Config(**tiny_settings(True), num_labels=4, attn_implementation="eager")
    reference = oracle.MT5ForTokenClassification(config).eval()
    reference.save_pretrained(tmp_path)
    from tests.tiny_tokenizer import write_tiny_tokenizer

    write_tiny_tokenizer(tmp_path)
    model = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                           dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn()).model
    batch = example()
    batch["labels"] = batch["input_ids"].remainder(4).masked_fill(batch["attention_mask"] == 0, -100)
    flags = {"output_hidden_states": True, "output_attentions": True}
    torch.testing.assert_close(dict(model(**batch, **flags)), dict(reference(**batch, **flags)))
