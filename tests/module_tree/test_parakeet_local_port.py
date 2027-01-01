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
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.parakeet.feature_extraction_parakeet import ParakeetFeatureExtractor
from gptqmodel.models.ports.native.parakeet.processing_parakeet import ParakeetProcessor
from gptqmodel.models.ports.native.parakeet.tokenization_parakeet import ParakeetTokenizer
from tests.tiny_tokenizer import write_tiny_tokenizer


TYPES = ("ctc", "rnnt", "tdt")
ENCODER_LINEARS = {
    "feed_forward1.linear1", "feed_forward1.linear2",
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
    "feed_forward2.linear1", "feed_forward2.linear2",
}


# NVIDIA's published CTC and RNN-T 0.6B and 1.1B releases, and TDT 0.6B v3.
@pytest.mark.parametrize(("family", "layers", "count", "digest"), [
    ("ctc", 24, 974, "111e6e5cae5b53ecbbecfbe09e677ac303c07d709e17f9ff9e704659a92b866f"),
    ("ctc", 42, 1694, "8d2a1c06cdec3fb462f3d69e6a3433eefd2826d8a1315f1025669cf9fd56ccf2"),
    ("rnnt", 24, 987, "36f72193292776f0076b39c30f0497b8bd49db317b8f1a0c311f4d22064516bd"),
    ("rnnt", 42, 1707, "fee5a95b0d2d04b69e3055c95d2416064e346eb5ae5aefe85014c2cc449465fa"),
    ("tdt", 24, 723, "3e456f02d78b1c3a9f90817c561ef9dcbdc4a6dead1837a00ba94eb6df0fc7d2"),
])
def test_parakeet_released_inventory_and_encoder_plan(family, layers, count, digest):
    definition = MODEL_MAP[f"parakeet_{family}"]
    encoder = {"num_hidden_layers": layers}
    if family == "tdt":
        encoder.update(num_mel_bins=128, attention_bias=False, convolution_bias=False, scale_input=False)
    config = ModelConfig.build(
        f"parakeet_{family}", encoder_config=encoder, vocab_size=8193 if family == "tdt" else 1025,
    )
    with torch.device("meta"):
        model = definition.loader.build(config)
    shapes = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(definition.module_tree)
    layer = model.encoder.layers[0]
    for name in layer.state_dict():
        owner = name.rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None
        assert spec.quantize == (owner in ENCODER_LINEARS)


def checkpoint(tmp_path, family):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["a test recording", "speaker"])
    tokenizer = ParakeetTokenizer.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<blank>"]})
    blank = tokenizer.convert_tokens_to_ids("<blank>")
    processor = ParakeetProcessor(
        ParakeetFeatureExtractor(feature_size=16), tokenizer, decoder_type=family,
    )
    processor.save(tmp_path)
    definition = MODEL_MAP[f"parakeet_{family}"]
    config_kwargs = {
        "vocab_size": len(tokenizer), "pad_token_id": tokenizer.pad_token_id,
        "encoder_config": {
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_mel_bins": 16, "subsampling_conv_channels": 8, "conv_kernel_size": 5,
        },
    }
    if family != "ctc":
        config_kwargs.update(
            blank_token_id=blank, decoder_start_token_id=blank, decoder_hidden_size=32,
            max_symbols_per_step=2, eos_token_id=tokenizer.eos_token_id,
        )
    if family == "tdt":
        config_kwargs["durations"] = [0, 1, 2]
    config = ModelConfig.build(f"parakeet_{family}", **config_kwargs)
    with torch.random.fork_rng():
        torch.manual_seed(83)
        model = definition.loader.build(config).eval()
    if family == "tdt":
        model.generation_config.suppress_tokens = list(range(config.vocab, config.vocab + len(config.durations)))
        with torch.no_grad():
            model.joint.head.bias[-1] = 4
    state = model.state_dict()
    state["encoder.layers.0.self_attn.q_proj.weight"] = state.pop("encoder.layers.0.self_attn.q.weight")
    model.save(tmp_path, state_dict=state)
    return model


def audio(num_samples=7200, frequency=420):
    return np.sin(np.arange(num_samples, dtype=np.float32) * (2 * np.pi * frequency / 16000))


def generate(model, family, batch):
    output = model.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape[0] == batch.input_features.shape[0]
    if family != "ctc":
        assert output.durations.shape == output.sequences.shape
        assert (output.durations >= 0).all()
    return output


@pytest.mark.parametrize("family", TYPES)
@torch.no_grad()
def test_parakeet_acoustic_and_generation_entry_points(tmp_path, family):
    expected = checkpoint(tmp_path, family)
    wrapped = GPTQModel.load(tmp_path, dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    assert type(wrapped.processor) is ParakeetProcessor
    assert wrapped.processor.decoder_type == family
    batch = wrapped.processor(audio=[audio(), audio(4020, 850)], sampling_rate=16000, return_tensors="pt")
    encoded = wrapped.model.encoder(**batch)
    expected_encoded = expected.encoder(**batch)
    torch.testing.assert_close(encoded.last_hidden_state, expected_encoded.last_hidden_state)
    valid_frames = batch.attention_mask.sum(-1)
    torch.testing.assert_close(encoded.attention_mask.sum(-1), (valid_frames + 7) // 8)
    observed = generate(wrapped, family, batch)
    reference = generate(expected, family, batch)
    torch.testing.assert_close(observed.sequences, reference.sequences)
    if family == "ctc":
        positional = wrapped.generate(batch.input_features, attention_mask=batch.attention_mask)
        torch.testing.assert_close(positional, observed.sequences)
    else:
        torch.testing.assert_close(observed.durations, reference.durations)


@pytest.mark.parametrize(("family", "quantizer"), [
    ("ctc", GPTQConfig), ("rnnt", AWQConfig), ("tdt", GPTQConfig), ("tdt", AWQConfig),
])
def test_parakeet_packs_acoustic_encoder_without_transcripts(tmp_path, family, quantizer):
    expected = checkpoint(tmp_path, family)
    quant = quantizer(bits=4, group_size=16, offload=OffloadConfig(enabled=quantizer is GPTQConfig), placement=PlacementConfig(device="cpu"))
    if quantizer is AWQConfig:
        quant.fallback = None
    source = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    if quantizer is GPTQConfig:
        assert source.checkpoint_source is not None
    batch = source.processor(audio=[audio(), audio(4020, 850)], sampling_rate=16000, return_tensors="pt")
    source.quantize(CalibrationConfig(dataset=[batch], batch_size=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    source.save(dst)
    loaded = GPTQModel.load(dst, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    for layer in loaded.model.encoder.layers:
        assert {name for name, module in layer.named_modules() if hasattr(module, "qweight")} == ENCODER_LINEARS
    for name, child in loaded.model.named_children():
        if name != "encoder":
            for key, tensor in child.state_dict().items():
                torch.testing.assert_close(tensor, expected.get_submodule(name).state_dict()[key].to(tensor.dtype))
    with torch.no_grad():
        actual = loaded.model.encoder(**batch)
        assert torch.isfinite(actual.last_hidden_state).all()
        generate(loaded, family, batch)
