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
    GPTQConfig,
    GPTQModel,
    HubConfig,
    ModelConfig,
    OffloadConfig,
    SDPAttn,
)
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.parakeet.tokenization_parakeet import ParakeetTokenizer
from gptqmodel.models.ports.nemotron_asr_streaming.checkpoint import checkpoint_key_for_load
from gptqmodel.models.ports.nemotron_asr_streaming.processing import (
    NemotronAsrStreamingFeatureExtractor,
    NemotronAsrStreamingProcessor,
)
from gptqmodel.utils.load_policy import PlacementConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


_MODEL_TYPE = "nemotron_asr_streaming"
_QUANTIZED = {"mlp_before.up", "mlp_before.down", "self_attn.q", "self_attn.k", "self_attn.v",
              "self_attn.out", "mlp.up", "mlp.down"}


def test_nemotron_release_tensor_ownership_and_plan():
    definition = MODEL_MAP[_MODEL_TYPE]
    config = ModelConfig.build(_MODEL_TYPE)
    with torch.device("meta"):
        model = definition.loader.build(config)

    # NVIDIA's 0.6B release at ebe59e5a817142986528bbbee5dba8db7b38ed50.
    inventory = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert inventory["encoder.subsampling.projection.weight"] == [1024, 4352]
    assert len(inventory) == 651
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() == (
        "c14feb1189eee6d455d78df3d16472aedcdfa485764339dfd0e51fa6909f2f77"
    )
    plan = ModulePlan.from_tree(definition.module_tree)
    for key in model.encoder.layers[0].state_dict():
        owner = key.rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None and spec.quantize == (owner in _QUANTIZED)
    for key, canonical in {
        "encoder.layers.0.feed_forward1.linear1.weight": "encoder.layers.0.mlp_before.up.weight",
        "encoder.layers.0.feed_forward2.linear2.weight": "encoder.layers.0.mlp.down.weight",
        "encoder.layers.0.self_attn.o_proj.weight": "encoder.layers.0.self_attn.out.weight",
        "encoder.layers.0.norm_self_att.weight": "encoder.layers.0.self_attn_layer_norm.weight",
        "encoder.subsampling.linear.weight": "encoder.subsampling.projection.weight",
    }.items():
        assert checkpoint_key_for_load(key) == canonical
        assert checkpoint_key_for_load(canonical) == canonical
        assert canonical in inventory


@pytest.fixture
def source(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["speech test", "last speaker"])
    tokenizer = ParakeetTokenizer.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<blank>"]})
    blank = tokenizer.convert_tokens_to_ids("<blank>")
    processor = NemotronAsrStreamingProcessor(
        NemotronAsrStreamingFeatureExtractor(feature_size=16), tokenizer, default_num_lookahead_tokens=1,
    )
    processor.save(tmp_path)
    config = ModelConfig.build(
        _MODEL_TYPE,
        vocab_size=len(tokenizer),
        blank_token_id=blank,
        pad_token_id=tokenizer.pad_token_id,
        decoder_start_token_id=blank,
        decoder_hidden_size=32,
        max_symbols_per_step=3,
        encoder_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_mel_bins": 16,
            "subsampling_conv_channels": 8,
            "conv_kernel_size": 5,
            "sliding_window": 5,
            "default_num_lookahead_tokens": 1,
        },
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(83)
        model = MODEL_MAP[_MODEL_TYPE].loader.build(config).eval()
        model.joint.head.bias[blank] = 4
    state = model.state_dict()
    state["encoder.layers.0.feed_forward1.linear1.weight"] = state.pop("encoder.layers.0.mlp_before.up.weight")
    state["encoder.layers.0.self_attn.q_proj.weight"] = state.pop("encoder.layers.0.self_attn.q.weight")
    state["encoder.subsampling.linear.weight"] = state.pop("encoder.subsampling.projection.weight")
    model.save(tmp_path, state_dict=state)
    return tmp_path


def _load(path, **kwargs):
    return GPTQModel.load(path, hub=HubConfig(offline=True), attn=SDPAttn(), backend=BACKEND.TORCH, **kwargs)


def _waveform(length):
    return np.random.default_rng(114).standard_normal(length).astype(np.float32) * 0.03


@torch.inference_mode()
def test_processor_and_chunked_recognition_match_batch(source):
    wrapped = _load(source, device="cpu", dtype=torch.float32)
    processor = wrapped.processor
    assert isinstance(processor, NemotronAsrStreamingProcessor) and processor.decoder_type == "rnnt"
    assert processor.default_num_lookahead_tokens == 1
    waveform = _waveform(12000)
    inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
    first_size = processor.num_mel_frames_first_audio_chunk
    chunk_size = processor.num_mel_frames_per_audio_chunk
    assert (first_size, chunk_size) == (9, 16)
    first = processor(
        waveform[:processor.num_samples_first_audio_chunk], sampling_rate=16000, is_streaming=True,
    )
    offset = first_size * processor.feature_extractor.hop_length - processor.feature_extractor.n_fft // 2
    second = processor(
        waveform[offset:offset + processor.num_samples_per_audio_chunk],
        sampling_rate=16000,
        is_streaming=True,
        is_first_audio_chunk=False,
    )
    torch.testing.assert_close(
        torch.cat((first.input_features, second.input_features), dim=1),
        inputs.input_features[:, :first_size + chunk_size],
    )

    mel = inputs.input_features[:, :first_size + 4 * chunk_size]

    def chunks():
        yield mel[:, :first_size]
        yield from mel[:, first_size:].split(chunk_size, dim=1)

    cache = None
    frames = []
    for chunk in chunks():
        encoded = wrapped.model.get_audio_features(chunk, num_lookahead_tokens=1, cache=cache, use_cache=True)
        frames.append(encoded.pooler_output)
        cache = encoded.cache
    whole = wrapped.model.get_audio_features(mel, num_lookahead_tokens=1)
    torch.testing.assert_close(torch.cat(frames, dim=1), whole.pooler_output, atol=1e-5, rtol=1e-5)
    assert cache.get_seq_length() == whole.pooler_output.shape[1]
    assert {layer.keys.size(-2) for layer in cache.layers} == {4}
    assert len(cache.convolution_context) == 5

    before = cache.get_seq_length()
    with pytest.raises(ValueError, match="requires 16 mel frames"):
        wrapped.model.encoder(mel[:, :first_size], num_lookahead_tokens=1, cache=cache)
    assert cache.get_seq_length() == before

    stream = wrapped.generate(input_features=chunks(), num_lookahead_tokens=1)
    batch = wrapped.generate(input_features=mel, num_lookahead_tokens=1)
    torch.testing.assert_close(stream.sequences, batch.sequences)
    torch.testing.assert_close(stream.durations, batch.durations)
    assert stream.durations.sum() == whole.pooler_output.shape[1]

    with pytest.raises(ValueError, match="at least one mel chunk"):
        wrapped.generate(input_features=iter(()), num_lookahead_tokens=1)

    cache.reset()
    assert cache.get_seq_length() == 0 and not cache.convolution_context
    restarted = wrapped.model.get_audio_features(mel[:, :first_size], num_lookahead_tokens=1, cache=cache)
    torch.testing.assert_close(restarted.pooler_output, frames[0])


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_nemotron_packs_dense_and_reloads_greedy_transducer(source, quantizer):
    quant = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=quantizer is GPTQConfig))
    if quantizer is AWQConfig:
        quant.fallback = None
    wrapped = _load(source, quantization=quant, dtype=torch.bfloat16)
    processor = wrapped.processor
    inputs = processor([_waveform(7200), _waveform(5550)], sampling_rate=16000, return_tensors="pt")
    wrapped.quantize(CalibrationConfig(dataset=[inputs], batch_size=1), backend=BACKEND.TORCH)
    destination = source / "packed"
    wrapped.save(destination)
    loaded = _load(destination, dtype=torch.bfloat16, device="cpu")
    assert isinstance(loaded.processor, NemotronAsrStreamingProcessor)
    for layer in loaded.model.encoder.layers:
        assert {name for name, module in layer.named_modules() if hasattr(module, "qweight")} == _QUANTIZED
    assert not hasattr(loaded.model.joint.head, "qweight")
    with torch.no_grad():
        start = torch.full((2, 1), loaded.model.config.blank_token_id)
        output = loaded.model(**inputs, decoder_input_ids=start)
        result = loaded.generate(**inputs)
    assert output.logits.ndim == 3 and torch.isfinite(output.logits).all()
    assert result.sequences.shape == result.durations.shape
    assert loaded.processor.batch_decode(result.sequences, skip_special_tokens=True) == ["", ""]
