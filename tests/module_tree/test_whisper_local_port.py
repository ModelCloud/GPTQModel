# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import numpy as np
import pytest
import torch
from tokenizers.pre_tokenizers import ByteLevel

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
from gptqmodel.models.ports.native.whisper.configuration_whisper import WhisperConfig
from gptqmodel.models.ports.native.whisper.feature_extraction_whisper import WhisperFeatureExtractor
from gptqmodel.models.ports.native.whisper.modeling_whisper import WhisperForConditionalGeneration
from gptqmodel.models.ports.native.whisper.processing_whisper import WhisperProcessor
from gptqmodel.models.ports.native.whisper.tokenization_whisper import WhisperTokenizer


# Inventories from openai/whisper-tiny@169d4a4341b33bc18d8881c4b69c2e104e1cc0af,
# whisper-tiny.en@87c7102498dcde7456f24cfd30239ca606ed9063, and
# whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9.
@pytest.mark.parametrize(("dims", "count", "digest"), [
    ({"vocab_size": 51865}, 167, "6c9275c1ccc84507bf34f34ec31bdcc8c199802f5ce86916dd4e50f5057fdd25"),
    ({"vocab_size": 51864}, 167, "cf7647d0974fc18ccedda22d1bc386fde9ed00311530c1eb3cb182a5d66dd2e2"),
    ({
        "vocab_size": 51866, "d_model": 1280, "num_mel_bins": 128, "encoder_layers": 32,
        "encoder_attention_heads": 20, "decoder_attention_heads": 20,
        "encoder_ffn_dim": 5120, "decoder_ffn_dim": 5120,
    }, 587, "3f8c2f9cba449d3cb2ce18d8c5e28e80ad5820b0bd408c75a5b516e02fefbb22"),
])
def test_released_whisper_tensor_owners(dims, count, digest):
    config = ModelConfig.build("whisper", **dims)
    with torch.device("meta"):
        native = WhisperForConditionalGeneration(config)
    owners = {name: list(tensor.shape) for name, tensor in native.state_dict().items()}
    assert owners.pop("proj_out.weight") == owners["model.decoder.token_embedding.weight"]
    assert len(owners) == count
    assert hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest() == digest


@pytest.fixture
def checkpoint(tmp_path):
    special = ["<|pad|>", "<|startoftranscript|>", "<|endoftext|>", "<|notimestamps|>"]
    vocab = {token: index for index, token in enumerate(special + sorted(ByteLevel.alphabet()))}
    tokenizer = WhisperTokenizer(vocab=vocab, merges=[], pad_token=special[0], additional_special_tokens=special[1:])
    processor = WhisperProcessor(WhisperFeatureExtractor(feature_size=16, chunk_length=1), tokenizer)
    processor.save(tmp_path)
    config = WhisperConfig(
        vocab_size=len(tokenizer), d_model=32, num_mel_bins=16,
        encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_ffn_dim=64, decoder_ffn_dim=64, max_source_positions=50, max_target_positions=64,
        pad_token_id=0, bos_token_id=2, eos_token_id=2, decoder_start_token_id=1,
        suppress_tokens=[], begin_suppress_tokens=[],
    )
    with torch.random.fork_rng():
        torch.manual_seed(23)
        model = WhisperForConditionalGeneration(config).eval()
    model.generation_config.no_timestamps_token_id = 3
    state = model.state_dict()
    for source, runtime in (
        ("model.encoder.layers.0.self_attn.q_proj.weight", "model.encoder.layers.0.self_attn.q.weight"),
        ("model.decoder.layers.0.encoder_attn.k_proj.weight", "model.decoder.layers.0.cross_attn.k.weight"),
        ("model.decoder.layers.0.fc1.weight", "model.decoder.layers.0.up.weight"),
    ):
        state[source] = state.pop(runtime)
    model.save(tmp_path, state_dict=state)
    return model


def audio(frequency=380):
    return np.sin(np.arange(9000, dtype=np.float32) * (2 * np.pi * frequency / 16000))


@torch.no_grad()
def test_whisper_processor_and_generation_entry_points(checkpoint, tmp_path):
    wrapped = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    source = wrapped.processor(audio=audio(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    assert type(wrapped.processor) is WhisperProcessor
    assert source.input_features.shape == (1, 16, 100)
    decoder_ids = torch.tensor([[1, 7, 12, 17]])
    expected = checkpoint(**source, decoder_input_ids=decoder_ids, use_cache=False).logits
    torch.testing.assert_close(wrapped.model(**source, input_ids=decoder_ids, use_cache=False).logits, expected)
    encoded = wrapped.model.get_encoder()(**source)
    prefill = wrapped.model(encoder_outputs=encoded, decoder_input_ids=decoder_ids[:, :-1], use_cache=True)
    step = wrapped.model(
        encoder_outputs=encoded, decoder_input_ids=decoder_ids[:, -1:], cache=prefill.cache, use_cache=True,
    )
    torch.testing.assert_close(step.logits, expected[:, -1:])
    assert wrapped.model.proj_out.weight is wrapped.model.model.decoder.token_embedding.weight
    options = {"max_new_tokens": 3, "min_new_tokens": 3, "do_sample": False}
    tokens = wrapped.generate(**source, **options)
    assert tokens.shape == (1, 3)
    torch.testing.assert_close(wrapped.generate(source, **options), tokens)
    torch.testing.assert_close(wrapped.generate(source.input_features, attention_mask=source.attention_mask, **options), tokens)
    with pytest.raises(ValueError, match="audio features once"):
        wrapped.generate(source.input_features, input_features=source.input_features, **options)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_whisper_quantizes_and_reloads_with_audio(checkpoint, tmp_path, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    if method is GPTQConfig:
        assert wrapped.checkpoint_source is not None
    processor = wrapped.processor
    labeled = processor(audio=audio(), text="some words", sampling_rate=16000, return_tensors="pt")
    labeled.labels[0, 2] = -100
    target = torch.cat((torch.tensor([[1]]), labeled.labels[:, :-1].masked_fill(labeled.labels[:, :-1] == -100, 0)), dim=-1)
    explicit = {
        **processor(audio=audio(760), sampling_rate=16000, return_tensors="pt"),
        "decoder_input_ids": torch.tensor([[1, 13, 7, 17]]),
    }
    labels_batch, explicit_batch = wrapped.prepare_dataset([labeled, explicit], min_length=1)
    torch.testing.assert_close(labels_batch["input_ids"], target)
    torch.testing.assert_close(explicit_batch["input_ids"], explicit["decoder_input_ids"])
    wrapped.quantize(CalibrationConfig(dataset=[labeled, explicit], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(output)
    loaded = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    native = loaded.model.model
    assert sum(hasattr(module, "qweight") for module in native.decoder.modules()) == 12
    for name, tensor in native.encoder.state_dict().items():
        torch.testing.assert_close(tensor, checkpoint.model.encoder.state_dict()[name].bfloat16())
    assert all(not hasattr(layer.cross_attn.q, "qweight") for layer in native.decoder.layers)
    options = {"audio": audio(1200), "sampling_rate": 16000, "return_tensors": "pt"}
    batch = loaded.processor(**options)
    torch.testing.assert_close(batch.input_features, processor(**options).input_features)
    with torch.no_grad():
        logits = loaded.model(**batch, decoder_input_ids=target, use_cache=False).logits
        tokens = loaded.generate(**batch, max_new_tokens=3, min_new_tokens=3, do_sample=False)
    assert torch.isfinite(logits).all()
    assert tokens.shape == (1, 3)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_whisper_classifier_without_tokenizer(tmp_path, recipe):
    from gptqmodel import DtypeConfig, EagerAttn, HubConfig
    from gptqmodel.models.ports.native.whisper.modeling_whisper import WhisperForAudioClassification
    from gptqmodel.weight_loader import safe_open

    config = WhisperConfig(
        d_model=32, num_mel_bins=16, encoder_layers=2, encoder_attention_heads=4,
        encoder_ffn_dim=64, max_source_positions=50, classifier_proj_size=32, num_labels=5,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1234)
        dense = WhisperForAudioClassification(config).eval().float()
    state = dense.state_dict()
    state["encoder.layers.0.fc1.weight"] = state.pop("encoder.layers.0.up.weight")
    dense.save(tmp_path, state_dict=state)
    WhisperFeatureExtractor(feature_size=16, chunk_length=1).save(tmp_path)
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "attn": EagerAttn(),
        "dtypes": DtypeConfig(compute=torch.bfloat16),
    }
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [dict(wrapped.processor(audio(f), sampling_rate=16000, return_tensors="pt")) for f in (300, 500)]
    dense_options = {**options, "dtypes": DtypeConfig(compute=torch.float32)}
    original = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **dense_options)
    with torch.inference_mode():
        features = rows[0]["input_features"].float()
        torch.testing.assert_close(original.model(input_features=features).logits, dense(features).logits, atol=0, rtol=0)
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    wrapped.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as file:
        assert {k for k in file.keys() if k.endswith(".qweight")} == {
            f"encoder.layers.{i}.{name}.qweight" for i in range(2)
            for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "up", "down")
        }
        torch.testing.assert_close(file.get_tensor("classifier.weight"), dense.classifier.weight.bfloat16())
    loaded = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    with torch.inference_mode():
        x = rows[0]["input_features"].bfloat16()
        restored = loaded.processor(audio(300), sampling_rate=16000, return_tensors="pt")
        torch.testing.assert_close(restored["input_features"], rows[0]["input_features"], atol=0, rtol=0)
        logits = loaded.model(input_features=x).logits
        assert logits.shape == (1, 5) and logits.isfinite().all()
        torch.testing.assert_close(logits, wrapped.model(input_features=x).logits, atol=0, rtol=0)


def test_whisper_fleurs_classifier_inventory():
    # sanchit-gandhi/whisper-medium-fleurs-lang-id@2925348db922759c0eb8857c38e6a393b8143110
    from gptqmodel.models.ports.native.whisper.modeling_whisper import WhisperForAudioClassification

    config = WhisperConfig(
        d_model=1024, encoder_layers=24, encoder_attention_heads=16, encoder_ffn_dim=4096,
        classifier_proj_size=256, num_labels=102,
    )
    with torch.device("meta"):
        native = WhisperForAudioClassification(config)
    owners = {name: list(tensor.shape) for name, tensor in native.state_dict().items()}
    assert len(owners) == 371
    assert hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest() == (
        "80ddaf8132668cdbcdc62a6fd95c4542e822412f1b6cdc6809abadb353523c91"
    )
