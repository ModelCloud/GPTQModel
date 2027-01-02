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
from gptqmodel.models.definitions.umt5 import UMT5EncoderQModel, UMT5FeaturesQModel
from gptqmodel.models.ports.t5.checkpoint import checkpoint_key
from gptqmodel.models.ports.t5.configuration import UMT5Config
from gptqmodel.models.ports.t5.umt5 import UMT5EncoderModel, UMT5Model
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
