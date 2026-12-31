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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.moonshine import MoonshineQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.moonshine.checkpoint import checkpoint_key
from gptqmodel.models.ports.moonshine.configuration import MoonshineConfig
from gptqmodel.models.ports.moonshine.modeling import MoonshineForConditionalGeneration
from gptqmodel.models.ports.moonshine.processing import MoonshineFeatureExtractor, MoonshineProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.mark.parametrize(("width", "depth", "digest"), [
    (288, 6, "60d30dee8462bdbadf84368324fd6ed7b965a4ce95f83d2bd3d02f8ffb7661fd"),
    (416, 8, "becd2184b8b81e92ff7718e257d6b363b4406deec9f9a0be41f6477738131c86"),
])
def test_moonshine_release_geometry_and_plan(width, depth, digest):
    config = MoonshineConfig(hidden_size=width, intermediate_size=4 * width, encoder_num_hidden_layers=depth,
                             decoder_num_hidden_layers=depth, pad_head_dim_to_multiple_of=8, pad_token_id=2)
    with torch.device("meta"):
        model = MoonshineForConditionalGeneration(config)
    # Both released checkpoints omit the tied output head.
    shapes = {key: tuple(value.shape) for key, value in model.state_dict().items() if key != "lm_head.weight"}
    # Preserve the original geometry digest and verify released encoder aliases.
    released = {key.replace(".post_attn_layernorm.", ".post_attention_layernorm."): value for key, value in shapes.items()}
    assert {checkpoint_key(key): value for key, value in released.items()} == shapes
    assert hashlib.sha256(json.dumps(released, sort_keys=True).encode()).hexdigest() == digest

    plan = ModulePlan.from_tree(MoonshineQModel.module_tree)
    layer = model.model.decoder.layers[0]
    owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
    quantizable = {f"{container}.{name}" for container in ("self_attn", "cross_attn")
                   for name in ("q", "k", "v", "out")} | {"mlp.fused_gate_up", "mlp.down"}
    dense = {"input_layernorm", "cross_attn_layer_norm", "pre_mlp_layernorm"}
    assert owners == quantizable | dense
    assert all(plan.find(key).quantize for key in quantizable)
    assert all(not plan.find(key).quantize for key in dense)
    assert plan.find("self_attn.q.extra") is None


@pytest.fixture(params=["post_attn_layernorm", "post_attention_layernorm"])
def checkpoint(tmp_path, request):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["transcribe this clip", "ready to test"])
    tokenizer = TokenizersBackend.load(tmp_path)
    config = MoonshineConfig(
        vocab_size=len(tokenizer), hidden_size=48, intermediate_size=64, encoder_num_hidden_layers=2,
        decoder_num_hidden_layers=2, encoder_num_attention_heads=4, decoder_num_attention_heads=6,
        pad_head_dim_to_multiple_of=16, pad_token_id=2,
        rope_parameters={"rope_type": "default", "rope_theta": 20000.0, "partial_rotary_factor": 0.5},
    )
    processor = MoonshineProcessor(MoonshineFeatureExtractor(), tokenizer)
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(543)
        model = MoonshineForConditionalGeneration(config).eval()
        layer = model.model.decoder.layers[0]
        with torch.no_grad():
            layer.cross_attn_layer_norm.weight.copy_(torch.linspace(0.5, 1.25, 48))
            layer.pre_mlp_layernorm.weight.copy_(torch.linspace(1.25, 0.5, 48))
    state = dict(model.state_dict())
    for original, target in (("cross_attn_layer_norm", request.param),
                             ("pre_mlp_layernorm", "final_layernorm"), ("mlp.fused_gate_up", "mlp.fc1")):
        original, target = ("model.decoder.layers.0." + name for name in (original, target))
        for name in tuple(state):
            if name.startswith(original + "."):
                state[target + name.removeprefix(original)] = state.pop(name)
    model.save(tmp_path, state_dict=state)
    return model, processor


def wave(length):
    return torch.sin(torch.arange(length, dtype=torch.float32) * 0.052) * torch.linspace(0.07, 0.40, length)


@torch.no_grad()
def test_moonshine_waveform_masks_and_cache(tmp_path, checkpoint):
    source, processor = checkpoint
    wrapper = GPTQModel.load(str(tmp_path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    model = wrapper.model
    audio = processor([wave(2471), wave(3700)], sampling_rate=16000)
    encoded = model.get_encoder()(**audio)
    assert encoded.last_hidden_state.shape == (2, 8, 48)
    assert encoded.attention_mask.sum(1).tolist() == [7, 8]
    ids = torch.tensor([[1, 8, 7, 19], [1, 17, 20, 9]])
    dense = model(**audio, decoder_input_ids=ids, use_cache=False)
    expected = source(**audio, decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(dense.logits, expected.logits)
    labeled = model(encoder_outputs=encoded, decoder_input_ids=ids, labels=ids, logits_to_keep=1, use_cache=False)
    torch.testing.assert_close(labeled.logits, dense.logits)
    torch.testing.assert_close(labeled.loss, torch.nn.functional.cross_entropy(dense.logits.transpose(1, 2), ids))
    replay = model(encoder_outputs=encoded.to_tuple(), decoder_input_ids=ids, use_cache=False, logits_to_keep=1)
    torch.testing.assert_close(replay.logits, dense.logits[:, -1:])
    prefill = model(encoder_outputs=encoded, decoder_input_ids=ids[:, :-1], use_cache=True)
    cross_cache = prefill.cache.cross_attention_cache.layers[0].keys
    step = model(encoder_outputs=encoded, decoder_input_ids=ids[:, -1:], cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(step.logits, dense.logits[:, -1:])
    assert step.cache.cross_attention_cache.layers[0].keys is cross_cache
    generated = model.generate(**audio, max_new_tokens=3, suppress_tokens=[2])
    torch.testing.assert_close(generated, model.generate(
        **audio, max_new_tokens=3, suppress_tokens=[2], use_cache=False,
    ))
    torch.testing.assert_close(generated, model.generate(
        **audio, max_new_tokens=3, suppress_tokens=[2], cache_implementation="static", disable_compile=True,
    ))
    with pytest.raises(ValueError, match="at least"):
        model.get_encoder()(**processor(wave(894)))
    ragged = processor([wave(800), wave(3700)], text=["this", "transcribe this clip"], padding=False, return_tensors=None)
    assert [len(row) for row in ragged.input_values] == [800, 3700]
    assert len(ragged.labels[0]) < len(ragged.labels[1])
    padded = processor([wave(800), wave(3700)], text=["this", "transcribe this clip"], return_tensors="np")
    assert isinstance(padded.labels, np.ndarray)
    assert (padded.labels[0] == -100).any()
    mask = model.get_encoder()(**processor([wave(800), wave(3700)])).attention_mask
    assert mask.sum(1).tolist() == [3, 8]


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_moonshine_decoder_quantization_and_reload(tmp_path, checkpoint, method):
    initial, processor = checkpoint
    calibration = processor(wave(3230), text="transcribe this clip", sampling_rate=16000)
    assert int(calibration.labels.max()) < initial.config.vocab
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    wrapper = GPTQModel.load(str(tmp_path), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    wrapper.quantize(CalibrationConfig(dataset=[calibration], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapper.save(str(dest))
    loaded = GPTQModel.load(str(dest), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    audio = loaded.processor(wave(3230), sampling_rate=16000)
    torch.testing.assert_close(audio.input_values, calibration.input_values)
    for layer in loaded.model.model.decoder.layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 10
    torch.testing.assert_close(loaded.model.model.encoder.conv1.weight, initial.model.encoder.conv1.weight.bfloat16())
    for name in ("cross_attn_layer_norm", "pre_mlp_layernorm"):
        expected = initial.model.decoder.layers[0].get_submodule(name).weight.bfloat16()
        torch.testing.assert_close(loaded.model.model.decoder.layers[0].get_submodule(name).weight, expected)
    assert loaded.generate(**audio, max_new_tokens=2).shape[1] > 1
