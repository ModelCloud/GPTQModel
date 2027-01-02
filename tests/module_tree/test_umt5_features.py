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
    PlacementConfig,
)
from gptqmodel.models.definitions.t5_token import token_checkpoint_key
from gptqmodel.models.definitions.umt5 import (
    UMT5EncoderQModel,
    UMT5FeaturesQModel,
    UMT5SequenceClassificationQModel,
    UMT5TokenQModel,
)
from gptqmodel.models.ports.t5.checkpoint import checkpoint_key, classification_checkpoint_key
from gptqmodel.models.ports.t5.configuration import UMT5Config
from gptqmodel.models.ports.t5.umt5 import (
    UMT5EncoderModel,
    UMT5ForSequenceClassification,
    UMT5ForTokenClassification,
    UMT5Model,
)
from tests.module_tree.test_t5_local_port import checkpoint, example, tiny_settings


def inputs():
    row = example()
    row.pop("labels")
    row["decoder_input_ids"] = torch.tensor([[0, 3, 6], [0, 7, 1]])
    return row


@torch.inference_mode()
def test_umt5_base_reference_and_cache():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    settings = tiny_settings(True)
    reference = transformers.UMT5Model(transformers.UMT5Config(**settings, attn_implementation="eager")).eval()
    native = UMT5Model(UMT5Config(**settings)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    row = inputs()
    expected = reference(**row, use_cache=False)
    actual = native(**row, use_cache=False)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    tokens = row.pop("decoder_input_ids")
    prefix = native(**row, decoder_input_ids=tokens[:, :-1], use_cache=True)
    resumed = native(
        encoder_outputs=(prefix.encoder_last_hidden_state,), attention_mask=row["attention_mask"],
        decoder_input_ids=tokens[:, -1:], cache=prefix.cache, use_cache=True,
    )
    torch.testing.assert_close(resumed.last_hidden_state, expected.last_hidden_state[:, -1:])


@torch.inference_mode()
def test_umt5_encoder_reference():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    settings = tiny_settings(True)
    config = transformers.UMT5Config(**settings, attn_implementation="eager")
    reference = transformers.UMT5EncoderModel(config).eval()
    native = UMT5EncoderModel(UMT5Config(**settings, architectures=["UMT5EncoderModel"])).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    row = example()
    row.pop("labels")
    expected = reference(**row, output_hidden_states=True)
    actual = native(**row, output_hidden_states=True)
    for observed, target in zip(actual.hidden_states, expected.hidden_states, strict=True):
        torch.testing.assert_close(observed, target)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)


@pytest.mark.parametrize(("model_cls", "definition"), [
    (UMT5Model, UMT5FeaturesQModel), (UMT5EncoderModel, UMT5EncoderQModel),
])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_umt5_features_round_trip(tmp_path, method, model_cls, definition):
    original = checkpoint(tmp_path, True, "umt5", encoder_class=model_cls)
    if method is AWQConfig:
        path = tmp_path / "config.json"
        config = json.loads(path.read_text())
        config.pop("model_type")
        path.write_text(json.dumps(config))
    cpu = PlacementConfig(device="cpu")
    dense = GPTQModel.load(tmp_path, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert type(dense) is definition
    row = inputs()
    if model_cls is UMT5EncoderModel:
        row.pop("decoder_input_ids")
    with torch.inference_mode():
        torch.testing.assert_close(dense.model(**row).last_hidden_state, original(**row).last_hidden_state)
    opts = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    source = GPTQModel.load(tmp_path, quantization=quant, **opts)
    source.quantize(CalibrationConfig(dataset=[row], batch_size=1), backend=BACKEND.TORCH)
    source.save(tmp_path / "packed")
    model = GPTQModel.load(tmp_path / "packed", placement=cpu, **opts).model
    assert type(model) is model_cls
    assert not hasattr(model, "lm_head")
    if model_cls is UMT5EncoderModel:
        assert not model.config.is_encoder_decoder and not model.config.use_cache
        assert not hasattr(model, "decoder")
        assert sum(hasattr(module, "qweight") for module in model.encoder.modules()) == 14
        for layer, original_layer in zip(model.encoder.layers, original.encoder.layers, strict=True):
            torch.testing.assert_close(
                layer.self_attn.relative_attn_bias.weight, original_layer.self_attn.relative_attn_bias.weight.bfloat16(),
                atol=0, rtol=0,
            )
    else:
        assert sum(hasattr(module, "qweight") for module in model.decoder.modules()) == 33
        assert not any(hasattr(module, "qweight") for module in model.encoder.modules())
    with torch.inference_mode():
        torch.testing.assert_close(model(**row).last_hidden_state, source.model(**row).last_hidden_state, atol=0, rtol=0)


@torch.inference_mode()
def test_umt5_classifier_final_eos():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {**tiny_settings(True), "num_labels": 3, "attn_implementation": "eager"}
    reference = transformers.UMT5ForSequenceClassification(transformers.UMT5Config(**settings)).eval()
    native = UMT5ForSequenceClassification(UMT5Config(**settings)).eval()
    native.load_state_dict({classification_checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    tokens = torch.tensor([[3, 1, 4, 1, 0], [8, 1, 1, 0, 0]])
    batch = {"input_ids": tokens, "attention_mask": tokens.ne(0).long(), "labels": torch.tensor([1, 2])}
    actual = native(**batch)
    expected = reference(**batch)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    with pytest.raises(ValueError, match="EOS"):
        native(input_ids=tokens[:, :3])


@torch.inference_mode()
def test_umt5_token_classifier_reference():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    settings = {**tiny_settings(True), "num_labels": 3, "attn_implementation": "eager"}
    reference = transformers.UMT5ForTokenClassification(transformers.UMT5Config(**settings)).eval()
    native = UMT5ForTokenClassification(UMT5Config(**settings, architectures=["UMT5ForTokenClassification"])).eval()
    native.load_state_dict({token_checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    batch = example()
    batch["labels"] = torch.tensor([[0, 2, 1, -100, -100], [1, 2, 2, 0, -100]])
    actual = native(**batch, output_hidden_states=True)
    expected = reference(**batch, output_hidden_states=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states[-1], expected.hidden_states[-1])


@pytest.mark.parametrize(("model_cls", "definition", "head"), [
    (UMT5ForSequenceClassification, UMT5SequenceClassificationQModel, "classification_head"),
    (UMT5ForTokenClassification, UMT5TokenQModel, "classifier"),
])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_umt5_classifier_packed_reload(tmp_path, method, model_cls, definition, head):
    original = checkpoint(tmp_path, True, "umt5", encoder_class=model_cls)
    weights = {
        key if key.startswith(head + ".") else "transformer." + key: value
        for key, value in original.state_dict().items()
    }
    weights["transformer.shared.weight"] = weights.pop("transformer.encoder.token_embedding.weight")
    original.save(tmp_path, state_dict=weights)
    if method is GPTQConfig:
        path = tmp_path / "config.json"
        config = json.loads(path.read_text())
        config.pop("model_type")
        path.write_text(json.dumps(config))
    cpu = PlacementConfig(device="cpu")
    opts = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=cpu, fallback=None)
    source = GPTQModel.load(tmp_path, quantization=quant, **opts)
    assert type(source) is definition
    row = example()
    row.pop("labels")
    source.quantize(CalibrationConfig(dataset=[row], batch_size=1), backend=BACKEND.TORCH)
    source.save(tmp_path / "packed")
    model = GPTQModel.load(tmp_path / "packed", placement=cpu, **opts).model
    assert type(model) is model_cls
    if model_cls is UMT5ForTokenClassification:
        assert not model.config.is_encoder_decoder and not model.config.use_cache
        assert not hasattr(model, "decoder")
        assert sum(hasattr(module, "qweight") for module in model.encoder.modules()) == 14
    else:
        assert sum(hasattr(module, "qweight") for module in model.decoder.modules()) == 33
        assert not any(hasattr(module, "qweight") for module in model.encoder.modules())
    restored = model.get_submodule(head).state_dict()
    for key, value in original.get_submodule(head).state_dict().items():
        torch.testing.assert_close(restored[key], value.bfloat16(), atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(model(**row).logits, source.model(**row).logits, atol=0, rtol=0)
