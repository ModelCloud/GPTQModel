# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from tokenicer.engines.sentencepiece_model_pb2 import CONTROL, NORMAL, UNKNOWN, ModelProto, TrainerSpec

from gptqmodel import (
    BACKEND,
    AttnConfig,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.speecht5 import SpeechT5QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.speecht5.checkpoint import checkpoint_key
from gptqmodel.models.ports.speecht5.configuration import SpeechT5Config
from gptqmodel.models.ports.speecht5.modeling import SpeechT5ForSpeechToText
from gptqmodel.models.ports.speecht5.processing import SpeechT5FeatureExtractor


def options(**kwargs):
    return {
        "architectures": ["SpeechT5ForSpeechToText"], "hidden_size": 32, "vocab_size": 64,
        "encoder_layers": 2, "decoder_layers": 1, "encoder_attention_heads": 4, "decoder_attention_heads": 2,
        "encoder_ffn_dim": 48, "decoder_ffn_dim": 64, "encoder_max_relative_position": 4,
        "conv_dim": (8, 8), "conv_kernel": (5, 3), "conv_stride": (2, 2), "num_conv_pos_embeddings": 6,
        "num_conv_pos_embedding_groups": 4, "feat_extract_norm": "layer", "layer_norm_eps": 1e-4,
        "attn_implementation": "eager",
    } | kwargs


def waveforms():
    return [torch.linspace(0, 10, 162).sin(), torch.linspace(0, 15, 107).cos()]


def test_released_model_inventory_and_plain_awq_plan():
    config = ModelConfig.build("speecht5", architectures=["SpeechT5ForSpeechToText"])
    assert type(config) is SpeechT5Config
    assert config.get_text_config(decoder=True).layers_hidden == 6
    with torch.device("meta"):
        model = SpeechT5ForSpeechToText(config)
    shapes = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(shapes) == 370
    layout = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(layout).hexdigest() == "23f994a3f1d7ccdf59abf0f97fa4868137f6789fe3e8049f317eea951a1ffde3"
    plan = ModulePlan.from_tree(SpeechT5QModel.module_tree)
    for block in model.get_decoder().layers:
        owners = {name.rsplit(".", 1)[0] for name in block.state_dict()}
        declarations = [plan.find(name) for name in owners]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in declarations)
        assert sum(spec.quantize for spec in declarations) == 10
        assert SpeechT5QModel.awq_fold_declarations(None, block) == []


def test_non_asr_architecture_is_rejected():
    with pytest.raises(ValueError, match="SpeechT5ForSpeechToText"):
        SpeechT5Config(architectures=["SpeechT5ForTextToSpeech"])


@torch.no_grad()
def test_masked_asr_matches_reference_and_reuses_cross_attention_cache():
    transformers = pytest.importorskip("transformers")
    reference = transformers.SpeechT5ForSpeechToText(transformers.SpeechT5Config(**options())).eval()
    model = SpeechT5ForSpeechToText(SpeechT5Config(**options(attn_implementation=None))).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    processor = SpeechT5FeatureExtractor()
    audio = [signal.numpy() for signal in waveforms()]
    reference_inputs = transformers.SpeechT5FeatureExtractor()(audio=audio, sampling_rate=16000, padding=True,
                                                              return_tensors="pt")
    inputs = processor(audio, sampling_rate=16000, padding=True)
    torch.testing.assert_close(dict(inputs), dict(reference_inputs), check_dtype=False)
    labels = torch.tensor([[9, 7, 11], [14, 15, -100]])
    kwargs = {"labels": labels, "use_cache": False, "output_attentions": True, "output_hidden_states": True}
    actual = model(**inputs, **kwargs)
    expected = reference(**reference_inputs, **kwargs)
    assert actual.keys() == expected.keys()
    for name in expected.keys():
        torch.testing.assert_close(actual[name], expected[name], msg=lambda message: f"{name}: {message}")
    encoded = model.get_encoder()(**inputs)
    assert encoded.attention_mask.sum(-1).tolist() == [39, 25]
    assert actual.cross_attentions[0][1, :, :, 25:].count_nonzero() == 0

    tokens = model.prepare_decoder_input_ids_from_labels(labels)
    last_logits = model(**inputs, decoder_input_ids=tokens, use_cache=False, logits_to_keep=1).logits
    assert last_logits.shape[1] == 1
    torch.testing.assert_close(last_logits, expected.logits[:, -1:])
    scored = model(**inputs, **kwargs, logits_to_keep=1)
    torch.testing.assert_close(scored.logits, expected.logits)
    torch.testing.assert_close(scored.loss, expected.loss)

    prefill = model(encoder_outputs=encoded, decoder_input_ids=tokens[:, :-1], use_cache=True)
    cross_keys = prefill.cache.cross_attention_cache.layers[0].keys
    assert cross_keys.shape[-2] == encoded.last_hidden_state.shape[1]
    step = model(encoder_outputs=encoded, decoder_input_ids=tokens[:, -1:], cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(step.logits, actual.logits[:, -1:])
    assert step.cache.cross_attention_cache.layers[0].keys is cross_keys
    generation = {"max_new_tokens": 3, "num_beams": 2, "suppress_tokens": [2]}
    ids = reference.generate(**reference_inputs, **generation)
    assert torch.equal(model.generate(**inputs, **generation), ids)
    assert torch.equal(model.generate(**inputs, **generation, use_cache=False), ids)


@torch.no_grad()
def test_decoder_causal_hint_preserves_source_visibility():
    transformers = pytest.importorskip("transformers")
    reference = transformers.SpeechT5ForSpeechToText(transformers.SpeechT5Config(**options())).eval()
    model = SpeechT5ForSpeechToText(SpeechT5Config(**options(attn_implementation=None))).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    inputs = {"input_values": waveforms()[0].unsqueeze(0), "decoder_input_ids": torch.tensor([[2, 9, 14]])}
    expected = reference(**inputs, use_cache=False)
    actual = model(**inputs, use_cache=False, is_causal=True, output_attentions=True)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    torch.testing.assert_close(actual.logits, expected.logits)
    assert (actual.encoder_attentions[0][..., 0, -1] > 0).all()
    assert (actual.cross_attentions[0][..., 0, -1] > 0).all()

    encoded = model.get_encoder()(inputs["input_values"])
    baseline = model(encoder_outputs=encoded, decoder_input_ids=inputs["decoder_input_ids"], is_causal=True).logits
    torch.testing.assert_close(baseline, expected.logits)
    edited_source = encoded.last_hidden_state.clone()
    edited_source[:, -1] += torch.linspace(-3, 3, edited_source.shape[-1])
    edited = model(encoder_outputs=type(encoded)(last_hidden_state=edited_source),
                   decoder_input_ids=inputs["decoder_input_ids"], is_causal=True).logits
    assert (edited[:, 0] - baseline[:, 0]).abs().max() > 1e-4

    keep = torch.arange(edited_source.shape[1])[None, :] < edited_source.shape[1] - 1
    masked = [model(encoder_outputs=type(encoded)(last_hidden_state=state, attention_mask=keep),
                    decoder_input_ids=inputs["decoder_input_ids"], is_causal=True).logits
              for state in (encoded.last_hidden_state, edited_source)]
    torch.testing.assert_close(*masked)

    edited_tokens = inputs["decoder_input_ids"].clone()
    edited_tokens[:, -1] = 30
    edited = model(encoder_outputs=encoded, decoder_input_ids=edited_tokens, is_causal=True).logits
    torch.testing.assert_close(edited[:, :-1], baseline[:, :-1])


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "speech"
    source.mkdir()
    tokenizer = ModelProto()
    tokenizer.trainer_spec.model_type = TrainerSpec.CHAR
    for piece in ("<s>", "<pad>", "</s>"):
        tokenizer.pieces.add(piece=piece, type=CONTROL)
    tokenizer.pieces.add(piece="<unk>", type=UNKNOWN)
    for piece in "▁abcdefghijklmnopqrstuvwxyz":
        tokenizer.pieces.add(piece=piece, type=NORMAL)
    (source / "spm_char.model").write_bytes(tokenizer.SerializeToString())
    (source / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "SpeechT5Tokenizer"}))
    SpeechT5FeatureExtractor().save(source)
    config = SpeechT5Config(**options(vocab_size=len(tokenizer.pieces)))
    with torch.random.fork_rng():
        torch.manual_seed(957)
        model = SpeechT5ForSpeechToText(config).eval()
    with torch.no_grad():
        model.get_encoder().relative_position_embedding.weight.copy_(torch.arange(64).reshape(8, 8) / 10)
        model.get_decoder().layers[0].cross_attn_layer_norm.weight.copy_(torch.linspace(0.4, 1.1, 32))
    weights = dict(model.state_dict())
    for native, published in (
        ("model.encoder.relative_position_embedding.weight", "speecht5.encoder.wrapped_encoder.embed_positions.pe_k.weight"),
        ("model.encoder.position_embedding.conv.parametrizations.weight.original0", "speecht5.encoder.prenet.pos_conv_embed.conv.weight_g"),
        ("model.encoder.position_embedding.conv.parametrizations.weight.original1", "speecht5.encoder.prenet.pos_conv_embed.conv.weight_v"),
        ("model.decoder.layers.0.cross_attn_layer_norm.weight", "speecht5.decoder.wrapped_decoder.layers.0.encoder_attn_layer_norm.weight"),
    ):
        weights[published] = weights.pop(native)
    model.save(source, state_dict=weights)
    return source, model


def test_public_load_requires_eager_attention(checkpoint):
    source, _ = checkpoint
    options = {'dtypes': DtypeConfig(compute=torch.float32), 'placement': PlacementConfig(device='cpu'), 'hub': HubConfig(offline=True)}
    model = GPTQModel.load(source, **options).model
    for component in (model, model.get_encoder(), model.get_decoder()):
        assert component.get_attn_implementation()[""] == "eager"
    for attn in (SDPAttn(), AttnConfig("paged|eager")):
        with pytest.raises(ValueError, match="SpeechT5 requires eager attention"):
            GPTQModel.load(source, attn=attn, **options)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_quantized_asr_round_trip(tmp_path, checkpoint, method):
    source, dense = checkpoint
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    quant.fallback = None
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH}
    wrapper = GPTQModel.load(source.parent, hub=HubConfig(offline=True, subfolder=source.name), quantization=quant, **options)
    assert type(wrapper.processor.tokenizer).__name__ == "SpeechT5Tokenizer"
    audio = waveforms()[0]
    row = wrapper.processor(audio, text_target="transcribe this utterance", sampling_rate=16000)
    direct = SpeechT5QModel.loader.load_processor(source, local_files_only=True)
    torch.testing.assert_close(dict(row), dict(direct(audio, text_target="transcribe this utterance", sampling_rate=16000)))
    wrapper.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    model = loaded.model
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    for layer in model.get_decoder().layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 10
    for name, original in dense.get_encoder().state_dict().items():
        value = model.get_encoder().state_dict()[name]
        torch.testing.assert_close(value, original.to(value), atol=0, rtol=0)
    inputs = loaded.processor(audio, sampling_rate=16000)
    with torch.no_grad():
        logits = model(**inputs, labels=row.labels).logits
        generated = loaded.generate(**inputs, max_new_tokens=2, suppress_tokens=[2])
    assert torch.isfinite(logits).all()
    assert generated.shape == (1, 3)
    assert len(loaded.processor.batch_decode(generated, skip_special_tokens=True)) == 1
