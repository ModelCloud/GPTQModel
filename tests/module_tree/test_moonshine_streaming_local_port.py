# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.moonshine_streaming import MoonshineStreamingQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.moonshine_streaming.checkpoint import checkpoint_key
from gptqmodel.models.ports.moonshine_streaming.configuration import MoonshineStreamingConfig
from gptqmodel.models.ports.moonshine_streaming.modeling import MoonshineStreamingForConditionalGeneration
from gptqmodel.models.ports.moonshine_streaming.processing import (
    MoonshineStreamingFeatureExtractor,
    MoonshineStreamingProcessor,
)
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.mark.parametrize(("encoder_width", "width", "depth", "heads", "head_dim", "digest"), [
    (320, 320, 6, 8, 40, "59522160ae6f8b1cc132393b0b45b9382a6f353b6b27a09c27cbfd29ed59aaa1"),
    (620, 512, 10, 8, 64, "f837224610ab9c479c2f5be7c2e8cb3506159dc3eedf9e773ac5e5d04d072e0b"),
    (768, 640, 14, 10, 64, "51c8e31f04674d9197568f61c29417927442b91e898e47b3a2f3cdde841725c7"),
])
def test_released_geometry_and_decoder_plan(encoder_width, width, depth, heads, head_dim, digest):
    config = MoonshineStreamingConfig(
        hidden_size=width, intermediate_size=4 * width, num_hidden_layers=depth,
        num_attention_heads=heads, head_dim=head_dim,
        encoder_config={
            "hidden_size": encoder_width, "intermediate_size": 4 * encoder_width,
            "num_hidden_layers": depth, "num_attention_heads": heads, "head_dim": head_dim,
        },
    )
    with torch.device("meta"):
        model = MoonshineStreamingForConditionalGeneration(config)
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    # Preserve the original geometry digest and verify released encoder aliases.
    released = {key.replace(".post_attn_layernorm.", ".post_attention_layernorm."): value for key, value in shapes.items()}
    assert {checkpoint_key(key): value for key, value in released.items()} == shapes
    assert hashlib.sha256(json.dumps(released, sort_keys=True).encode()).hexdigest() == digest
    assert config.encoder_config.head_dim == head_dim
    plan = ModulePlan.from_tree(MoonshineStreamingQModel.module_tree)
    for layer in model.model.decoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        quantizable = {f"{attn}.{leaf}" for attn in ("self_attn", "cross_attn") for leaf in ("q", "k", "v", "out")}
        quantizable |= {"mlp.fused_gate_up", "mlp.down"}
        dense = {"input_layernorm", "cross_attn_layer_norm", "pre_mlp_layernorm"}
        assert owners == quantizable | dense
        assert all(plan.find(owner).quantize for owner in quantizable)
        assert all(not plan.find(owner).quantize for owner in dense)
    assert plan.find("self_attn.q.extra") is None


@pytest.fixture
def checkpoint(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["transcribe this clip", "ready to test"])
    tokenizer = TokenizersBackend.load(tmp_path)
    config = MoonshineStreamingConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=128, pad_head_dim_to_multiple_of=16,
        encoder_config={
            "hidden_size": 48, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "head_dim": 8, "sliding_windows": [[4, 3], [4, 0]],
        },
    )
    processor = MoonshineStreamingProcessor(MoonshineStreamingFeatureExtractor(), tokenizer)
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(215)
        model = MoonshineStreamingForConditionalGeneration(config).eval()
        with torch.no_grad():
            model.get_encoder().layers[0].input_layernorm.weight.copy_(torch.linspace(-0.4, 0.8, 48))
    state = dict(model.state_dict())
    for runtime, released in (
        ("model.encoder.layers.0.input_layernorm.weight", "model.encoder.layers.0.input_layernorm.gamma"),
        ("model.encoder.waveform_frontend.compression.log_k", "model.encoder.embedder.comp.log_k"),
        ("model.decoder.encoder_position_embedding.weight", "model.decoder.pos_emb.weight"),
        ("model.decoder.encoder_projection.weight", "model.decoder.proj.weight"),
        ("lm_head.weight", "proj_out.weight"),
    ):
        state[released] = state.pop(runtime)
    model.save(tmp_path, state_dict=state)
    return model, processor


def signal(length):
    return torch.sin(torch.arange(length, dtype=torch.float32) * 0.067) * torch.linspace(0.08, 0.41, length)


@torch.no_grad()
def test_frame_boundaries_attention_windows_and_cached_generation(tmp_path, checkpoint):
    source, _ = checkpoint
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    model = wrapper.model
    encoder = model.get_encoder()
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    torch.testing.assert_close(encoder.layers[0].input_layernorm.weight,
                               source.get_encoder().layers[0].input_layernorm.weight)
    audio = wrapper.processor([signal(639), signal(3253)], sampling_rate=16000)
    assert audio.input_values.shape == (2, 3280)
    assert audio.attention_mask.sum(-1).tolist() == [639, 3253]
    encoded = encoder(**audio)
    assert encoded.last_hidden_state.shape == (2, 11, 48)
    # Seven complete input frames leave five valid outputs after both causal convolutions.
    assert encoded.attention_mask.sum(1).tolist() == [5, 11]

    # Compare visible keys directly, including the asymmetric right bound and the padded row.
    encoder.config._attn_implementation = "eager"
    weights = encoder(**audio, output_attentions=True).attentions
    keys = torch.arange(11)
    for idx, last_future in enumerate((2, 0)):
        visible = (keys >= keys[:, None] - 3) & (keys <= keys[:, None] + last_future)
        expected = visible[None, None] & encoded.attention_mask[:, None, None]
        has_visible_key = expected.any(-1, keepdim=True)
        torch.testing.assert_close((weights[idx] > 0) & has_visible_key, expected.expand_as(weights[idx]))
    encoder.config._attn_implementation = "sdpa"

    ids = torch.tensor([[1, 8, 7, 19], [1, 17, 20, 9]])
    before = encoded.last_hidden_state.clone()
    expected = source(**audio, decoder_input_ids=ids, use_cache=False)
    dense = model(encoder_outputs=encoded, decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(dense.logits, expected.logits)
    labeled = model(encoder_outputs=encoded, decoder_input_ids=ids, labels=ids, logits_to_keep=1, use_cache=False)
    torch.testing.assert_close(labeled.logits, dense.logits)
    torch.testing.assert_close(labeled.loss, torch.nn.functional.cross_entropy(dense.logits.transpose(1, 2), ids))
    replay = model(encoder_outputs=encoded.to_tuple(), decoder_input_ids=ids, use_cache=False, logits_to_keep=1)
    torch.testing.assert_close(replay.logits, dense.logits[:, -1:])
    prefill = model(encoder_outputs=encoded, decoder_input_ids=ids[:, :-1], use_cache=True)
    cross = prefill.cache.cross_attention_cache.layers[0].keys
    step = model(encoder_outputs=encoded, decoder_input_ids=ids[:, -1:], cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(step.logits, dense.logits[:, -1:])
    torch.testing.assert_close(encoded.last_hidden_state, before, atol=0, rtol=0)
    assert step.cache.cross_attention_cache.layers[0].keys is cross

    generation = {"max_new_tokens": 3, "suppress_tokens": [2]}
    cached = model.generate(**audio, **generation)
    torch.testing.assert_close(cached, model.generate(**audio, **generation, use_cache=False))
    torch.testing.assert_close(cached, model.generate(
        **audio, **generation, cache_implementation="static", disable_compile=True,
    ))
    with pytest.raises(ValueError, match="multiple of 80"):
        encoder(torch.zeros(1, 79))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_gptq_and_plain_awq_round_trip(tmp_path, checkpoint, method):
    original, processor = checkpoint
    audio = signal(3253)
    calibration = processor(audio, text="transcribe this clip", sampling_rate=16000)
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        config.fallback = None
    wrapped = GPTQModel.load(tmp_path, quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    wrapped.quantize(CalibrationConfig(dataset=[calibration], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    path = tmp_path / "packed"
    wrapped.save(path)
    loaded = GPTQModel.load(path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    features = loaded.processor(audio, sampling_rate=16000)
    for key in ("input_values", "attention_mask"):
        torch.testing.assert_close(features[key], calibration[key])
    for layer in loaded.model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    for module in ("model.encoder.waveform_frontend.conv1", "model.decoder.encoder_projection",
                   "model.decoder.encoder_position_embedding", "model.decoder.layers.0.cross_attn_layer_norm"):
        torch.testing.assert_close(loaded.model.get_submodule(module).weight,
                                   original.get_submodule(module).weight.to(torch.bfloat16))
    transcript = loaded.generate(**features, max_new_tokens=2, suppress_tokens=[2])
    assert transcript.shape == (1, 3)
