# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from tokenicer.compat.tokenization.legacy_wav2vec2 import Wav2Vec2PhonemeCTCTokenizer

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
from gptqmodel.models.definitions.unispeech import (
    UniSpeechClassificationQModel,
    UniSpeechCTCQModel,
    UniSpeechEncoderQModel,
    unispeech_definition,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.unispeech.configuration import UniSpeechConfig
from gptqmodel.models.ports.unispeech.modeling import UniSpeechForCTC, UniSpeechModel
from gptqmodel.models.ports.wav2vec2.checkpoint import checkpoint_key
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor
from gptqmodel.utils.loading import tokenizer_is_usable


def _release_config(vocab):
    return UniSpeechConfig(
        hidden_size=1024, intermediate_size=4096, num_attention_heads=16, num_hidden_layers=24,
        feat_extract_norm="layer", do_stable_layer_norm=True, vocab_size=vocab,
    )


@pytest.mark.parametrize(("vocab", "digest"), [
    (45, "5eac2b9a33ef297fbf23657fb3572c4a93892dc5326b4a8b807a785455c69f71"),
    (46, "95074fc8e7f5e3fb44a5fdbee69f6aab6cba675828f9ee81c0f0207a3d76fdae"),
])
def test_unispeech_released_inventory_and_encoder_plan(vocab, digest):
    config = _release_config(vocab)
    with torch.device("meta"):
        model = UniSpeechForCTC(config)
    shapes = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(shapes) == 417
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest

    _check_encoder_plan(model.unispeech, UniSpeechCTCQModel)


def test_spanish_unispeech_encoder_inventory():
    # The 415 unispeech.* tensors from microsoft/unispeech-1350-en-168-es-ft-1h.
    config = _release_config(45)
    with torch.device("meta"):
        encoder = UniSpeechModel(config)
    shapes = {name: list(value.shape) for name, value in encoder.state_dict().items()}
    assert len(shapes) == 415
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "d2699af4e2d81b6e6ee3e016208ee8e2e4d432b535892c0c2b197daa08718fe0"
    )
    _check_encoder_plan(encoder, UniSpeechEncoderQModel)


def _check_encoder_plan(encoder, definition):
    plan = ModulePlan.from_tree(definition.module_tree)
    layer = encoder.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(owner) for owner in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert definition.awq_fold_declarations(None, layer) == []


def _config(**kwargs):
    return {
        "architectures": ["UniSpeechForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 8, "num_conv_pos_embedding_groups": 4,
        "layerdrop": 0.0, "attn_implementation": "eager", "feat_extract_norm": "layer",
        "do_stable_layer_norm": True, "tokenizer_class": "Wav2Vec2CTCTokenizer", **kwargs,
    }


def _waves():
    return [torch.linspace(0, 12, 161).sin(), torch.linspace(0, 7, 101).cos()]


@torch.no_grad()
def test_unispeech_dense_oracle():
    transformers = pytest.importorskip("transformers")
    options = _config()
    reference = transformers.UniSpeechForCTC(transformers.UniSpeechConfig(**options)).eval()
    model = UniSpeechForCTC(UniSpeechConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    waveforms = [signal.numpy() for signal in _waves()]
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms, sampling_rate=16000)
    expected_inputs = transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True)(
        waveforms, sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(inputs), dict(expected_inputs), check_dtype=False)
    labels = torch.tensor([[4, 7, 5], [4, 5, -100]])
    actual = model(**inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    expected = reference(**expected_inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    for key in ("logits", "loss", "attentions", "hidden_states"):
        torch.testing.assert_close(actual[key], expected[key])
    lengths = reference._get_feat_extract_output_lengths(expected_inputs.attention_mask.sum(-1))
    ids = expected.logits.argmax(-1)
    expected_ids = ids.masked_fill(torch.arange(ids.size(1)) >= lengths[:, None], 0)
    assert torch.equal(model.generate(**inputs), expected_ids)


def test_phoneme_usability_requires_a_decodable_unit(tmp_path):
    vocabulary = {token: index for index, token in enumerate(["<pad>", "<s>", "</s>", "<unk>"])}
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps(vocabulary))
    tokenizer = Wav2Vec2PhonemeCTCTokenizer.load(tmp_path)
    assert tokenizer.do_phonemize
    assert not tokenizer_is_usable(tokenizer, UniSpeechConfig())
    assert tokenizer.do_phonemize


@pytest.fixture
def checkpoint(tmp_path):
    vocabulary = {token: index for index, token in enumerate(["<pad>", "<s>", "</s>", "<unk>", "a", "n", "tʃ", "ə"])}
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary, ensure_ascii=False))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "Wav2Vec2PhonemeCTCTokenizer", "phonemizer_lang": "fr-fr",
    }))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(79)
        model = UniSpeechForCTC(UniSpeechConfig(**_config())).eval()
    weights = model.state_dict()
    weights["unispeech.masked_spec_embed"] = weights.pop("unispeech.mask_embedding.weight")
    prefix = "unispeech.encoder"
    for slot, released in (("original0", "weight_g"), ("original1", "weight_v")):
        weights[f"{prefix}.pos_conv_embed.conv.{released}"] = weights.pop(
            f"{prefix}.position_embedding.conv.parametrizations.weight.{slot}"
        )
    model.save(tmp_path, state_dict=weights)
    return model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_unispeech_quantization_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    model = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(model) is UniSpeechCTCQModel
    tokenizer = model.processor.tokenizer
    assert isinstance(tokenizer, Wav2Vec2PhonemeCTCTokenizer)
    assert tokenizer.do_phonemize and tokenizer.phonemizer_lang == "fr-fr"
    assert tokenizer.decode([4, 4, 0, 6]) == "a tʃ"
    rows = [model.processor(signal, sampling_rate=16000) for signal in _waves()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed_path = tmp_path / "packed"
    model.save(packed_path)
    packed = GPTQModel.load(packed_path, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    assert isinstance(packed.processor.tokenizer, Wav2Vec2PhonemeCTCTokenizer)
    assert packed.processor.tokenizer.do_phonemize
    assert packed.processor.tokenizer.phonemizer_lang == "fr-fr"
    assert packed.processor.tokenizer.encode("a tʃ", do_phonemize=False) == [4, 6]
    batch = packed.processor(_waves(), sampling_rate=16000)
    result = packed.generate(**batch, return_dict_in_generate=True)
    assert result.sequences.shape == (2, 39)
    assert torch.isfinite(result.logits).all()
    assert len(packed.processor.batch_decode(result.sequences)) == 2
    encoder = packed.model.unispeech.encoder
    assert all(sum(hasattr(module, "qweight") for module in layer.modules()) == 6 for layer in encoder.layers)
    dense = checkpoint.unispeech.encoder.position_embedding.state_dict()
    torch.testing.assert_close(encoder.position_embedding.state_dict(), {
        name: value.to(torch.bfloat16) for name, value in dense.items()
    })


def test_unispeech_task_selection():
    assert unispeech_definition(["UniSpeechForSequenceClassification"]) is UniSpeechClassificationQModel
    assert unispeech_definition(None) is UniSpeechCTCQModel
    assert unispeech_definition(["UniSpeechForCTC", "UniSpeechModel"]) is UniSpeechCTCQModel
    assert unispeech_definition(["UniSpeechModel"]) is UniSpeechEncoderQModel


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_unispeech_encoder_round_trip(tmp_path, method):
    from .test_wav2vec2_encoder_port import check_encoder_round_trip

    config = UniSpeechConfig(**_config(architectures=["UniSpeechModel"]))
    check_encoder_round_trip(tmp_path, method, UniSpeechModel, UniSpeechEncoderQModel, "unispeech", config)


@torch.no_grad()
@pytest.mark.parametrize("definition", [UniSpeechEncoderQModel, UniSpeechClassificationQModel])
def test_unispeech_attention_routes(definition):
    from gptqmodel.capabilities import ATTN, TRAIT, capabilities_for

    caps = capabilities_for(definition, "unispeech")
    assert caps.traits == {TRAIT.AUDIO}
    assert caps.attention == {ATTN.EAGER, ATTN.SDPA}
    with pytest.raises(ValueError, match="does not support"):
        caps.validate("unispeech", ATTN.FLASH2)

    config = UniSpeechConfig(**_config(architectures=[definition.loader.model_class.split(".")[-1]]))
    encoder = definition.loader.build(config).eval()
    batch = Wav2Vec2FeatureExtractor(return_attention_mask=True)(_waves(), sampling_rate=16000)
    expected = encoder(**batch)
    encoder.set_attn_implementation("sdpa")
    assert encoder.config.resolved_attn == "sdpa"
    actual = encoder(**batch)
    if definition is UniSpeechClassificationQModel:
        torch.testing.assert_close(actual.logits, expected.logits)
        _check_encoder_plan(encoder.unispeech, definition)
        return
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.extract_features, expected.extract_features)
