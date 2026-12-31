# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.wav2vec2 import Wav2Vec2EncoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.wav2vec2.checkpoint import encoder_checkpoint_key
from gptqmodel.models.ports.wav2vec2.configuration import Wav2Vec2Config
from gptqmodel.models.ports.wav2vec2.modeling import Wav2Vec2Model
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor

from .test_wav2vec2_ctc_port import settings, waveforms


def check_encoder_round_trip(tmp_path, method, model_class, definition, prefix, config):
    with torch.random.fork_rng():
        torch.manual_seed(53)
        model = model_class(config).eval()
    plan = ModulePlan.from_tree(definition.module_tree)
    assert definition.awq_fold_declarations(None, model.encoder.layers[0]) == []
    for key in model.encoder.layers[0].state_dict():
        spec = plan.find(key.rsplit(".", 1)[0])
        assert spec is not None and (spec.quantize or "!" in spec.flags)
    weights = {}
    for name, weight in model.state_dict().items():
        name = name.replace(".self_attn_layer_norm.", ".layer_norm.").replace(".self_attn.q.", ".attention.q_proj.")
        if name == "mask_embedding.weight":
            name = "masked_spec_embed"
        weights[f"{prefix}.{name}" if method is GPTQConfig else name] = weight
    model.save(tmp_path, state_dict=weights)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(wrapped) is definition
    assert wrapped.tokenizer is None
    rows = [dict(wrapped.processor(signal, sampling_rate=16000)) for signal in waveforms()]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapped.save(saved)
    packed = GPTQModel.load(saved, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    assert type(packed) is definition
    assert type(packed.model) is model_class
    for layer in packed.model.encoder.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 6
    for name, weight in model.feature_encoder.state_dict().items():
        actual = packed.model.feature_encoder.state_dict()[name]
        torch.testing.assert_close(actual, weight.to(actual), rtol=0, atol=0)
    batch = packed.processor(waveforms(), sampling_rate=16000)
    with torch.no_grad():
        actual = packed(**batch)
        assert torch.isfinite(actual.last_hidden_state).all()
        torch.testing.assert_close(actual.last_hidden_state, wrapped(**batch).last_hidden_state, atol=0, rtol=0)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_wav2vec2_encoder_round_trip(tmp_path, method):
    config = Wav2Vec2Config(**settings(architectures=["Wav2Vec2Model"]))
    check_encoder_round_trip(tmp_path, method, Wav2Vec2Model, Wav2Vec2EncoderQModel, "wav2vec2", config)


@torch.no_grad()
def test_wav2vec2_bare_features():
    model = Wav2Vec2Model(Wav2Vec2Config(**settings(architectures=["Wav2Vec2Model"]))).eval()
    batch = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms())
    output = model(**batch, output_hidden_states=True)
    features = model.feature_projection.layernorm(model.feature_encoder(batch.input_values))
    torch.testing.assert_close(output.extract_features, features)
    assert len(output.hidden_states) == 3
    torch.testing.assert_close(model(**batch, return_dict=False), (output.last_hidden_state, features))
    key = "encoder.layers.1.self_attn_layer_norm.weight"
    for prefix in ("", "wav2vec2."):
        assert encoder_checkpoint_key(prefix + "encoder.layers.1.layer_norm.weight") == key
        assert encoder_checkpoint_key(prefix + key) == key
