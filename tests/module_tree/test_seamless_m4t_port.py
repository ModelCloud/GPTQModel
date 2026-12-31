# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from tokenicer.compat.tokenization.legacy_seamless import SeamlessM4TTokenizer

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
from gptqmodel.models.definitions.seamless_m4t import SeamlessM4TQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.runtime import GenerationConfig
from gptqmodel.models.ports.seamless_m4t.checkpoint import checkpoint_key
from gptqmodel.models.ports.seamless_m4t.configuration import SeamlessM4TConfig
from gptqmodel.models.ports.seamless_m4t.modeling import SeamlessM4TForSpeechToText
from gptqmodel.models.ports.seamless_m4t.processing import SeamlessM4TFeatureExtractor
from tests.test_tokenization_legacy_batch15 import _write_seamless_checkpoint


@pytest.mark.parametrize(("layers", "vocab", "width", "count", "digest"), [
    (12, 256206, 4096, 794, "9c9833ba5117fc40dd0e55b7475a8fc96bf86b807b6c6360b95f08a33d8902f7"),
    (24, 256102, 8192, 1550, "877e9ebb308f9ae938f626b1cd29af5718997b0ac99c83a73906ebf97109357e"),
])
def test_released_inventory_and_plan(layers, vocab, width, count, digest):
    config = SeamlessM4TConfig(
        decoder_layers=layers, speech_encoder_layers=layers, vocab_size=vocab, decoder_ffn_dim=width,
    )
    with torch.device("meta"):
        model = SeamlessM4TForSpeechToText(config)
    shapes = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(SeamlessM4TQModel.module_tree)
    layer = model.get_decoder().layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 10
    assert SeamlessM4TQModel.awq_fold_declarations(None, layer) == []


def settings(**kwargs):
    return {
        "vocab_size": 64, "hidden_size": 32, "speech_encoder_layers": 2, "decoder_layers": 2,
        "speech_encoder_attention_heads": 4, "decoder_attention_heads": 4,
        "speech_encoder_intermediate_size": 48, "decoder_ffn_dim": 64, "feature_projection_input_dim": 32,
        "conv_depthwise_kernel_size": 5, "adaptor_kernel_size": 4, "adaptor_stride": 4,
        "attn_implementation": "eager", **kwargs,
    }


def waveforms():
    def wave(samples):
        points = torch.arange(samples, dtype=torch.float32)
        noise = torch.randn(samples, generator=torch.Generator().manual_seed(samples))
        return 0.25 * torch.sin(points * (0.019 + points * 5e-7)) + 0.01 * noise

    return [wave(4011), wave(2473)]


@pytest.mark.parametrize("normalize", [True, False])
def test_stacked_features_and_padding_match_reference(normalize):
    transformers = pytest.importorskip("transformers")
    config = {"feature_size": 16, "num_mel_bins": 16}
    clips = [waveform.numpy() for waveform in waveforms()]
    options = {"sampling_rate": 16000, "return_tensors": "pt", "do_normalize_per_mel_bins": normalize}
    expected = transformers.SeamlessM4TFeatureExtractor(**config)(clips, **options)
    actual = SeamlessM4TFeatureExtractor(**config)(clips, **options)
    assert actual.input_features.shape == (2, 12, 32)
    assert actual.attention_mask.sum(-1).tolist() == [11, 6]
    torch.testing.assert_close(dict(actual), dict(expected), atol=0, rtol=0)
    assert not actual.input_features[1, 7:].any()


@torch.no_grad()
def test_masked_adapter_decoder_and_cached_generation_match_reference():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(131)
    config = settings()
    reference = transformers.SeamlessM4TForSpeechToText(transformers.SeamlessM4TConfig(**config)).eval()
    native = SeamlessM4TForSpeechToText(SeamlessM4TConfig(**config)).eval()
    native.load_state_dict({checkpoint_key(key): tensor for key, tensor in reference.state_dict().items()}, strict=True)
    for model in (reference, native):
        model.generation_config.text_decoder_lang_to_code_id = {"fra": 10}
    features = torch.randn(2, 17, 32)
    mask = torch.tensor([[1] * 17, [1] * 11 + [0] * 6])
    batch = {"input_features": features, "attention_mask": mask}
    decoder_ids = torch.tensor([[3, 10, 4, 8], [3, 10, 2, 0]])
    options = {"decoder_input_ids": decoder_ids, "output_hidden_states": True, "output_attentions": True}
    result = native(**batch, **options)
    expected = reference(**batch, **options)
    for key in ("logits", "encoder_last_hidden_state", "encoder_attentions", "cross_attentions", "decoder_hidden_states"):
        torch.testing.assert_close(result[key], expected[key], atol=2e-6, rtol=1e-5)
    encoded = native.get_encoder()(**batch)
    assert encoded.attention_mask.tolist() == [[True] * 5, [True] * 3 + [False] * 2]
    prefill = native(encoder_outputs=encoded, decoder_input_ids=decoder_ids[:, :-1], use_cache=True)
    keys = prefill.cache.cross_attention_cache.layers[0].keys
    step = native(encoder_outputs=encoded, decoder_input_ids=decoder_ids[:, -1:], cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(step.logits, result.logits[:, -1:])
    assert step.cache.cross_attention_cache.layers[0].keys is keys
    params = {"max_new_tokens": 4, "num_beams": 2, "tgt_lang": "fra"}
    generated = native.generate(**batch, **params)
    assert generated[:, 1].tolist() == [10, 10]
    assert torch.equal(generated, native.generate(**batch, **params, use_cache=False))
    assert torch.equal(generated, reference.generate(**batch, **params))


@pytest.fixture
def checkpoint(tmp_path):
    path = _write_seamless_checkpoint(tmp_path / "dense")
    SeamlessM4TFeatureExtractor(feature_size=16, num_mel_bins=16).save(path)
    with torch.random.fork_rng():
        torch.manual_seed(765)
        model = SeamlessM4TForSpeechToText(SeamlessM4TConfig(**settings())).eval()
    model.generation_config = GenerationConfig(
        bos_token_id=2, eos_token_id=3, pad_token_id=0, decoder_start_token_id=3,
        text_decoder_lang_to_code_id={"fra": 5},
    )
    layer = model.get_encoder().encoder.layers[0]
    layer.conv.batchnorm.running_var.copy_(torch.linspace(0.5, 2, 32))
    weights = model.state_dict()
    renames = {
        "model.decoder.token_embedding.weight": "text_decoder.embed_tokens.weight",
        "model.decoder.layers.0.cross_attn.k.weight": "text_decoder.layers.0.cross_attention.k_proj.weight",
        "model.encoder.encoder.layers.0.conv.batchnorm.running_var":
            "speech_encoder.encoder.layers.0.conv_module.batch_norm.running_var",
    }
    for native, released in renames.items():
        weights[released] = weights.pop(native).clone()
    weights["shared.weight"] = weights["text_decoder.embed_tokens.weight"].clone()
    weights["text_encoder.layers.0.self_attn.q_proj.weight"] = torch.ones(32, 32)
    model.save(path, state_dict=weights)
    return path, model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_cpu_packed_translation_round_trip(checkpoint, tmp_path, method):
    source, dense = checkpoint
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    quant.fallback = None
    model = GPTQModel.load(source, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert isinstance(model.processor.tokenizer, SeamlessM4TTokenizer)
    if method is GPTQConfig:
        key, *_ = model.checkpoint_source.resolve_tensor_source("model.decoder.token_embedding", "weight")
        assert key == "text_decoder.embed_tokens.weight"
    waveform = waveforms()[0]
    batch = model.processor(waveform, sampling_rate=16000)
    decoder = model.processor.tokenizer(text_target="hello world", tgt_lang="fra", return_tensors="pt")
    sample = {**batch, "decoder_input_ids": decoder.input_ids, "decoder_attention_mask": decoder.attention_mask}
    model.quantize(CalibrationConfig(dataset=[sample], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    model.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    encoder = packed.model.get_encoder()
    assert not any(hasattr(layer, "qweight") for layer in encoder.modules())
    for layer in packed.model.get_decoder().layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 10
    for key, value in encoder.state_dict().items():
        torch.testing.assert_close(value, dense.get_encoder().state_dict()[key].to(value))
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    native_batch = packed.processor(waveform, sampling_rate=16000)
    torch.testing.assert_close(dict(native_batch), dict(batch))
    translated = packed.generate(**native_batch, tgt_lang="fra", max_new_tokens=4)
    assert translated[0, 1].item() == 5
