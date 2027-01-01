# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import numpy as np
import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.speech_to_text import Speech2TextQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.speech_to_text.configuration import Speech2TextConfig
from gptqmodel.models.ports.speech_to_text.modeling import Speech2TextForConditionalGeneration
from gptqmodel.models.ports.speech_to_text.processing import Speech2TextFeatureExtractor, Speech2TextProcessor
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.mark.parametrize(("width", "vocab", "head_saved", "digest"), [
    (256, 10000, False, "2993039a9fac93c66c8c624eb99ff8b973a40a5af287b9006e83201659b89f90"),
    (512, 10000, False, "1cb51fc139b6368cfef8d04fbad73030c4a6f9548a5b87d5770cd606522b2621"),
    (1024, 10000, True, "cf3c56e54427cfaf31c4b7fc2523855761afe491c278c822e7c04695a0b70e54"),
    (256, 8000, True, "f14b7b4ad5b7a665bdc8dbe673c5de5e22cbf192654ce6e86f97ceb2ade03790"),
    (512, 10000, True, "1684213adad63d4e8014af49ace6d29b28b8d002a11780b7ed7f2065eaf9bd61"),
])
def test_released_owner_geometry_and_decoder_plan(width, vocab, head_saved, digest):
    config = ModelConfig.build(
        "speech_to_text", d_model=width, vocab_size=vocab, encoder_attention_heads=width // 64,
        decoder_attention_heads=width // 64, encoder_ffn_dim=max(2048, 4 * width), decoder_ffn_dim=max(2048, 4 * width),
    )
    assert config.get_text_config(decoder=True).layers_hidden == 6
    with torch.device("meta"):
        model = Speech2TextForConditionalGeneration(config)
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()
              if head_saved or key != "lm_head.weight"}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(Speech2TextQModel.module_tree)
    owners = {key.rsplit(".", 1)[0] for key in model.model.decoder.layers[0].state_dict()}
    dense = {"input_layernorm", "cross_attn_layer_norm", "pre_mlp_layernorm"}
    packed = {"mlp.up", "mlp.down"} | {
        f"{attn}.{projection}" for attn in ("self_attn", "cross_attn") for projection in ("q", "k", "v", "out")
    }
    assert owners == dense | packed
    assert all(plan.find(name).quantize for name in packed)
    assert all(not plan.find(name).quantize for name in dense)


@pytest.fixture
def checkpoint(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["transcribe this utterance"])
    tokenizer = TokenizersBackend.load(tmp_path)
    config = Speech2TextConfig(
        vocab_size=len(tokenizer), d_model=32, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
        input_feat_per_channel=24, conv_channels=32, pad_token_id=tokenizer.pad_token_id,
        decoder_start_token_id=tokenizer.eos_token_id,
    )
    extractor = Speech2TextFeatureExtractor(feature_size=24, num_mel_bins=24)
    processor = Speech2TextProcessor(extractor, tokenizer)
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(957)
        model = Speech2TextForConditionalGeneration(config).eval()
    norm = model.model.decoder.layers[0].cross_attn_layer_norm
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.4, 1.1, 32))
    weights = dict(model.state_dict())
    for native, released in (
        ("model.encoder.subsampler.layers.0.weight", "model.encoder.conv.conv_layers.0.weight"),
        ("model.decoder.layers.0.cross_attn_layer_norm.weight", "model.decoder.layers.0.encoder_attn_layer_norm.weight"),
        ("model.decoder.layers.0.mlp.up.weight", "model.decoder.layers.0.fc1.weight"),
    ):
        weights[released] = weights.pop(native)
    model.save(tmp_path, state_dict=weights)
    return model


def waveform(samples):
    time = torch.arange(samples, dtype=torch.float32)
    noise = torch.randn(samples, generator=torch.Generator().manual_seed(samples))
    return 0.25 * torch.sin(time * (0.019 + time * 5e-7)) + 0.08 * torch.cos(time * 0.69) + 0.01 * noise


def test_feature_padding_normalization_and_short_audio():
    feature = Speech2TextFeatureExtractor()
    encoded = feature([waveform(1400), waveform(2033)], sampling_rate=16000, return_tensors="np")
    assert encoded.attention_mask.sum(1).tolist() == [7, 11]
    assert encoded.input_features.shape == (2, 11, 80)
    assert not np.any(encoded.input_features[0, 7:])
    np.testing.assert_allclose(encoded.input_features[1].mean(axis=0), 0, atol=5e-5)
    np.testing.assert_allclose(encoded.input_features[1].std(axis=0), 1, atol=1e-5)
    assert torch.isfinite(feature(torch.zeros(1600)).input_features).all()
    with pytest.raises(ValueError, match="at least 400"):
        feature(torch.zeros(399))


@torch.no_grad()
def test_labeled_speech_uses_all_decoder_positions(checkpoint):
    features = torch.randn(2, 15, 24)
    labels = torch.tensor([[4, 6, 3], [5, 7, -100]])
    output = checkpoint(input_features=features, labels=labels, logits_to_keep=1)
    assert output.logits.shape[:2] == labels.shape
    expected = torch.nn.functional.cross_entropy(output.logits.double().flatten(0, 1), labels.flatten())
    torch.testing.assert_close(output.loss.double(), expected, rtol=1e-6, atol=1e-7)
    ids = checkpoint.prepare_decoder_input_ids_from_labels(labels)
    last = checkpoint(input_features=features, decoder_input_ids=ids, logits_to_keep=1)
    torch.testing.assert_close(last.logits, output.logits[:, -1:])


@torch.no_grad()
def test_padded_encoder_memory_and_decoder_cache(tmp_path, checkpoint):
    wrapped = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    model = wrapped.model
    batch = wrapped.processor([waveform(1400), waveform(4633)], sampling_rate=16000)
    encoded = model.get_encoder()(**batch)
    assert encoded.attention_mask.sum(1).tolist() == [2, 7]
    ids = torch.tensor([[2, 19, 8, 10], [2, 14, 7, 9]])
    full = model(**batch, decoder_input_ids=ids, use_cache=False)
    replay = model(encoder_outputs=encoded.to_tuple(), decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(replay.logits, full.logits)
    traced = model.get_encoder()(**batch, output_hidden_states=True)
    replay = model(encoder_outputs=traced.to_tuple(), decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(replay.logits, full.logits)
    torch.testing.assert_close(replay.encoder_hidden_states, traced.hidden_states)
    replay = model(encoder_outputs=(encoded.last_hidden_state,), attention_mask=batch.attention_mask,
                   decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(replay.logits, full.logits)
    torch.testing.assert_close(full.logits, checkpoint(**batch, decoder_input_ids=ids, use_cache=False).logits)
    first = model(encoder_outputs=encoded, decoder_input_ids=ids[:, :-1], use_cache=True)
    memory = first.cache.cross_attention_cache.layers[0].keys
    step = model(encoder_outputs=encoded, decoder_input_ids=ids[:, -1:], cache=first.cache, use_cache=True)
    torch.testing.assert_close(step.logits, full.logits[:, -1:])
    assert step.cache.cross_attention_cache.layers[0].keys is memory
    generation = {"max_new_tokens": 3, "num_beams": 3, "suppress_tokens": [2]}
    beams = model.generate(**batch, **generation)
    torch.testing.assert_close(beams, model.generate(**batch, **generation, use_cache=False))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_speech_recognition_round_trip(tmp_path, checkpoint, method):
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        config.fallback = None
    wrapper = GPTQModel.load(tmp_path, quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    signal = waveform(4633)
    original = wrapper.processor(signal, text="transcribe this utterance", sampling_rate=16000)
    wrapper.quantize(CalibrationConfig(dataset=[original], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    data = loaded.processor(signal, sampling_rate=16000)
    for name in ("input_features", "attention_mask"):
        torch.testing.assert_close(data[name], original[name])
    for layer in loaded.model.model.decoder.layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 10
    norm = loaded.model.model.decoder.layers[0].cross_attn_layer_norm
    torch.testing.assert_close(norm.weight, checkpoint.model.decoder.layers[0].cross_attn_layer_norm.weight.bfloat16())
    assert loaded.generate(**data, max_new_tokens=2).shape[1] > 1
