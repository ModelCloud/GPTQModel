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
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions import unispeech_sat
from gptqmodel.models.definitions.unispeech_sat import UniSpeechSatFrameClassificationQModel, UniSpeechSatXVectorQModel
from gptqmodel.models.definitions.wav2vec2 import Wav2Vec2FrameClassificationQModel
from gptqmodel.models.definitions.wavlm import (
    WavLMCTCQModel,
    WavLMEncoderQModel,
    WavLMFrameClassificationQModel,
    WavLMSequenceClassificationQModel,
    WavLMXVectorQModel,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.unispeech_sat.configuration import UniSpeechSatConfig
from gptqmodel.models.ports.unispeech_sat.modeling import (
    UniSpeechSatForAudioFrameClassification,
    UniSpeechSatForSequenceClassification,
    UniSpeechSatForXVector,
    UniSpeechSatModel,
)
from gptqmodel.models.ports.wav2vec2.checkpoint import checkpoint_key as acoustic_checkpoint_key
from gptqmodel.models.ports.wav2vec2.modeling import Wav2Vec2ForAudioFrameClassification
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor
from gptqmodel.models.ports.wavlm.checkpoint import checkpoint_key, encoder_checkpoint_key
from gptqmodel.models.ports.wavlm.configuration import WavLMConfig
from gptqmodel.models.ports.wavlm.modeling import (
    WavLMForAudioFrameClassification,
    WavLMForCTC,
    WavLMForSequenceClassification,
    WavLMForXVector,
)


def test_released_base_ctc_checkpoint_inventory():
    config = WavLMConfig(vocab_size=31, pad_token_id=28)
    with torch.device("meta"):
        model = WavLMForCTC(config)
    # The inventory predates the relative bias rename.
    shapes = {name.replace("relative_attn_bias", "relative_attention_bias"): list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 250
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "e828d5a7b740d1043e9999687ead7ecf660be87adbc702b80dd50b9d3fcd0800"
    )
    plan = ModulePlan.from_tree(WavLMCTCQModel.module_tree)
    layer = model.wavlm.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert WavLMCTCQModel.awq_fold_declarations(None, layer) == []


def settings(**options):
    return {
        "architectures": ["WavLMForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 8, "num_conv_pos_embedding_groups": 4,
        "num_buckets": 16, "max_bucket_distance": 24, "layerdrop": 0.0, "attn_implementation": "eager", **options,
    }


def waveforms():
    return [torch.linspace(0, 12, 161).sin(), torch.linspace(0, 7, 101).cos()]


@pytest.mark.parametrize("stable", (False, True))
@torch.no_grad()
def test_gated_acoustic_attention_matches_reference(stable):
    transformers = pytest.importorskip("transformers")
    options = settings(do_stable_layer_norm=stable, feat_extract_norm="layer" if stable else "group")
    with torch.random.fork_rng():
        torch.manual_seed(207)
        reference = transformers.WavLMForCTC(transformers.WavLMConfig(**options)).eval()
        first = reference.wavlm.encoder.layers[0].attention
        first.rel_attn_embed.weight.normal_()
        for index, layer in enumerate(reference.wavlm.encoder.layers, 1):
            layer.attention.gru_rel_pos_const.mul_(index + 0.5)
            layer.attention.gru_rel_pos_linear.weight.normal_(std=0.5)
    model = WavLMForCTC(WavLMConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)

    rows = [signal.numpy() for signal in waveforms()]
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(rows, sampling_rate=16000)
    oracle_inputs = transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True)(
        rows, sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(inputs), dict(oracle_inputs), check_dtype=False)
    labels = torch.tensor([[4, 5, 6], [4, -100, -100]])
    actual = model(**inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    expected = reference(**oracle_inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.loss, expected.loss)
    lengths = reference._get_feat_extract_output_lengths(oracle_inputs.attention_mask.sum(-1))
    frame_ids = expected.logits.argmax(-1)
    frame_ids = frame_ids.masked_fill(torch.arange(frame_ids.size(1)) >= lengths[:, None], 0)
    assert torch.equal(model.generate(**inputs), frame_ids)


@pytest.fixture
def checkpoint(tmp_path):
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "A": 4, "B": 5, "|": 6, "C": 7}
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Wav2Vec2CTCTokenizer"}))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(181)
        model = WavLMForCTC(WavLMConfig(**settings())).eval()
        for index, layer in enumerate(model.wavlm.encoder.layers, 1):
            layer.self_attn.relative_position_gate.scale.data.mul_(index + 0.5)
    weights = model.state_dict()
    relative = weights.pop("wavlm.encoder.position_embedding.relative_attn_bias.weight")
    weights["wavlm.encoder.layers.0.attention.rel_attn_embed.weight"] = relative
    for index in range(model.config.layers_hidden):
        prefix = f"wavlm.encoder.layers.{index}."
        gate = prefix + "self_attn.relative_position_gate."
        external = prefix + "attention.gru_rel_pos_"
        weights[external + "const"] = weights.pop(gate + "scale")
        for slot in ("weight", "bias"):
            weights[external + "linear." + slot] = weights.pop(gate + "projection." + slot)
    model.save(tmp_path, state_dict=weights)
    return model


def test_wavlm_encoder_accepts_bare_and_task_prefixed_attention_weights():
    keys = {
        "encoder.layers.0.attention.rel_attn_embed.weight": "encoder.position_embedding.relative_attn_bias.weight",
        "encoder.layers.1.attention.gru_rel_pos_const": "encoder.layers.1.self_attn.relative_position_gate.scale",
        "encoder.layers.1.attention.gru_rel_pos_linear.weight":
            "encoder.layers.1.self_attn.relative_position_gate.projection.weight",
    }
    for source, target in keys.items():
        assert encoder_checkpoint_key("wavlm." + source) == encoder_checkpoint_key(source) == target
        assert encoder_checkpoint_key(target) == target


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@torch.no_grad()
def test_standalone_wavlm_round_trip(tmp_path, checkpoint, method):
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["architectures"] = ["WavLMModel"]
    config_path.write_text(json.dumps(config))
    options = {'placement': PlacementConfig(device='cpu'), 'backend': BACKEND.TORCH}
    dense = GPTQModel.load(tmp_path, dtypes=DtypeConfig(compute=torch.float32), **options)
    assert type(dense) is WavLMEncoderQModel
    inputs = dense.processor(waveforms(), sampling_rate=16000)
    expected = checkpoint.wavlm(**inputs)
    actual = dense(**inputs)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.extract_features, expected.extract_features)

    plan = dense.module_plan()
    projections = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
    for block in dense.model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in block.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == projections
        assert dense.awq_fold_declarations(block) == []

    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    rows = [dict(model.processor(signal, sampling_rate=16000)) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", dtypes=DtypeConfig(compute=torch.bfloat16), **options)
    assert type(packed) is WavLMEncoderQModel
    for block in packed.model.encoder.layers:
        assert {name for name, layer in block.named_modules() if hasattr(layer, "qweight")} == projections
    original = checkpoint.wavlm.state_dict()
    for name, value in packed.model.state_dict().items():
        if "relative_position_gate." in name or "relative_attn_bias." in name:
            torch.testing.assert_close(value, original[name].to(value), rtol=0, atol=0)
    batch = packed.processor(waveforms(), sampling_rate=16000).to(dtype=torch.bfloat16)
    restored = packed(**batch)
    assert torch.isfinite(restored.last_hidden_state).all()
    before = model(**batch)
    torch.testing.assert_close(restored.last_hidden_state, before.last_hidden_state, rtol=0, atol=0)
    torch.testing.assert_close(restored.extract_features, before.extract_features, rtol=0, atol=0)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_ctc_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    model = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(model) is WavLMCTCQModel
    assert model.processor.tokenizer.encode("A B") == [4, 6, 5]
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output_path = tmp_path / "packed"
    model.save(output_path)
    packed = GPTQModel.load(output_path, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    encoder = packed.model.wavlm.encoder
    assert all(sum(hasattr(module, "qweight") for module in block.modules()) == 6 for block in encoder.layers)
    dense = checkpoint.wavlm.encoder.state_dict()
    for name, parameter in encoder.state_dict().items():
        if "relative_position_gate." in name or "relative_attn_bias." in name:
            torch.testing.assert_close(parameter, dense[name].to(parameter))
    batch = packed.processor(waveforms(), sampling_rate=16000)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape == (2, 39)
    assert torch.isfinite(output.logits).all()
    assert len(packed.processor.batch_decode(output.sequences)) == 2


@pytest.mark.parametrize(("frame_model", "count", "digest"), [
    # Translated microsoft/wavlm-base-plus-sd at 5bd86f06 and microsoft/unispeech-sat-base-plus-sd at 5aba16d1.
    (WavLMForAudioFrameClassification, 251, "70e1c03caf9707008f72641a13e2f9c576e30f39c044924f22fce0257d4d844d"),
    (UniSpeechSatForAudioFrameClassification, 214, "1fbdeaa3d9a4c8c8720284cdbf41168c5d6723282f825a302b8a4999c8e7e841"),
])
def test_base_plus_diarization_checkpoint_inventory(frame_model, count, digest):
    with torch.device("meta"):
        model = frame_model(frame_model.config_class(use_weighted_layer_sum=True))
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest


def test_base_plus_speaker_checkpoint_inventory():
    config = WavLMConfig(num_labels=1211, use_weighted_layer_sum=True)
    with torch.device("meta"):
        model = WavLMForXVector(config)
    # Translated microsoft/wavlm-base-plus-sv tensor inventory at feb593a6.
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(shapes) == 266
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "5d57cba37c8e1fde40f642c836441886bffb238afe25841ea849f433e2e0e544"
    )


def test_unispeech_sat_base_plus_sv_inventory():
    # Canonical names and shapes from microsoft/unispeech-sat-base-plus-sv at a492b4b.
    with torch.device("meta"):
        model = UniSpeechSatForXVector(UniSpeechSatConfig(use_weighted_layer_sum=True, num_labels=1211))
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 229
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "ffd569f51349cd8653a0082ce763a9a3d07564ac3ca7060d748270c0e5a03cb3"

    _check_sat_plan(model.unispeech_sat, UniSpeechSatXVectorQModel)


def test_unispeech_sat_sequence_inventory():
    # Aniemore/unispeech-sat-emotion-russian-resd at 2d35506.
    config = UniSpeechSatConfig(
        hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16,
        feat_extract_norm="layer", do_stable_layer_norm=True, classifier_proj_size=768, num_labels=7,
    )
    with torch.device("meta"):
        model = UniSpeechSatForSequenceClassification(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 419
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "d9707ff9ce83434d82d61460da13ba5df45554f16ebb381830533f4e26e21c95"
    _check_sat_plan(model.unispeech_sat, unispeech_sat.UniSpeechSatSequenceClassificationQModel)


def test_unispeech_sat_base_plus_sv_encoder_inventory():
    # Only the 211 tensors under unispeech_sat in the same a492b4b release.
    with torch.device("meta"):
        encoder = UniSpeechSatModel(UniSpeechSatConfig())
    shapes = {name: list(weight.shape) for name, weight in encoder.state_dict().items()}
    assert len(shapes) == 211
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "0d02156be223d5b8e3c9165fadc61674e37c7d5683166bb83ff2c835ed6a9a02"
    _check_sat_plan(encoder, unispeech_sat.UniSpeechSatEncoderQModel)


def _check_sat_plan(encoder, definition):
    plan = ModulePlan.from_tree(definition.module_tree)
    expected = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
    for layer in encoder.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert owners == expected | {"self_attn_layer_norm", "final_layernorm"}
        assert {name for name in owners if plan.find(name).quantize} == expected
        assert definition.awq_fold_declarations(None, layer) == []


@pytest.fixture(params=[WavLMForXVector, UniSpeechSatForXVector])
def speaker_model(request):
    return request.param


def speaker_settings(model_class, **kwargs):
    options = settings(
        architectures=[model_class.__name__], tdnn_dim=(12, 16), tdnn_kernel=(3, 3),
        tdnn_dilation=(1, 2), xvector_output_dim=8, **kwargs,
    )
    if model_class.config_class is not WavLMConfig:
        options.pop("num_buckets")
        options.pop("max_bucket_distance")
    return options


def speaker_config(model_class, num_labels=5, **kwargs):
    return model_class.config_class(**speaker_settings(model_class, num_labels=num_labels, **kwargs))


@pytest.mark.parametrize("weighted", (False, True))
@torch.no_grad()
def test_speaker_vectors_match_explicit_dilated_windows(weighted, speaker_model):
    with torch.random.fork_rng():
        torch.manual_seed(4)
        model = speaker_model(speaker_config(speaker_model, use_weighted_layer_sum=weighted)).eval()
        if weighted:
            model.layer_weights.copy_(torch.tensor([-1., 0., 1.]))
    batch = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms(), sampling_rate=16000)
    result = model(**batch, output_hidden_states=True, labels=torch.tensor([1, 2]))
    state = result.hidden_states[-1]
    if weighted:
        state = sum(w * h for w, h in zip(model.layer_weights.softmax(0), result.hidden_states, strict=True))
    frames = model.projector(state)
    for layer, offset in zip(model.tdnn, (1, 2), strict=True):
        windows = torch.cat((frames[:, :-2 * offset], frames[:, offset:-offset], frames[:, 2 * offset:]), -1)
        frames = layer.kernel(windows).relu()
    # The acoustic frontend yields 39 and 24 frames. The TDNN emits 33,
    # and the shorter utterance pools 24 - (3 - 1) - (3 - 1) frames.
    stats = torch.stack([torch.cat((row.mean(0), row.std(0))) for row in (frames[0], frames[1, :20])])
    expected = model.embedding_projection(stats)
    torch.testing.assert_close(result.embeddings, expected)
    torch.testing.assert_close(result.logits, model.classifier(expected))
    assert torch.isfinite(result.loss)
    with pytest.raises(ValueError, match="two time-delay frames"):
        model(torch.ones(1, 33))


@pytest.fixture(params=[Wav2Vec2ForAudioFrameClassification, WavLMForAudioFrameClassification, UniSpeechSatForAudioFrameClassification])
def frame_model(request):
    return request.param


@torch.no_grad()
def test_frame_classifier_reference(frame_model):
    upstream = pytest.importorskip("transformers")
    options = speaker_settings(frame_model, use_weighted_layer_sum=True)
    if frame_model is Wav2Vec2ForAudioFrameClassification:
        config, reference_model = upstream.Wav2Vec2Config, upstream.Wav2Vec2ForAudioFrameClassification
        translate = acoustic_checkpoint_key
    elif frame_model is UniSpeechSatForAudioFrameClassification:
        config, reference_model = upstream.UniSpeechSatConfig, upstream.UniSpeechSatForAudioFrameClassification
        translate = acoustic_checkpoint_key
    else:
        config, reference_model = upstream.WavLMConfig, upstream.WavLMForAudioFrameClassification
        translate = checkpoint_key
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(21)
        reference = reference_model(config(**options)).eval()
        reference.layer_weights.copy_(torch.tensor([1., 2., -2.]))
    model = frame_model(frame_model.config_class(**options)).eval()
    model.load_state_dict({translate(name): value for name, value in reference.state_dict().items()}, strict=True)
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms(), sampling_rate=16000)
    labels = torch.nn.functional.one_hot(torch.arange(78).reshape(2, 39) % 2)
    expected = reference(**inputs, labels=labels, output_hidden_states=True, output_attentions=True)
    actual = model(**inputs, labels=labels, output_hidden_states=True, output_attentions=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.attentions, expected.attentions)


@pytest.mark.parametrize("weighted", [False, True])
@torch.no_grad()
def test_frame_logits(weighted, frame_model):
    model = frame_model(speaker_config(frame_model, num_labels=3, use_weighted_layer_sum=weighted)).eval()
    if weighted:
        model.layer_weights.copy_(torch.tensor([2., 0., -1.]))
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms(), sampling_rate=16000)
    labels = torch.nn.functional.one_hot(torch.arange(78).reshape(2, 39) % 3)
    output = model(**inputs, labels=labels, output_hidden_states=True)
    states = output.hidden_states
    frames = states[-1]
    if weighted:
        frames = sum(w * h for w, h in zip(model.layer_weights.softmax(0), states, strict=True))
    expected = frames @ model.classifier.weight.T + model.classifier.bias
    assert output.logits.shape == (2, 39, 3)
    torch.testing.assert_close(output.logits, expected)
    torch.testing.assert_close(output.loss, -(expected.log_softmax(-1) * labels).sum(-1).mean())
    assert model(**inputs).hidden_states is None


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize(("speaker_model", "definition"), [
    (WavLMForXVector, WavLMXVectorQModel),
    (UniSpeechSatForXVector, UniSpeechSatXVectorQModel),
    (Wav2Vec2ForAudioFrameClassification, Wav2Vec2FrameClassificationQModel),
    (WavLMForAudioFrameClassification, WavLMFrameClassificationQModel),
    (WavLMForSequenceClassification, WavLMSequenceClassificationQModel),
    (UniSpeechSatForAudioFrameClassification, UniSpeechSatFrameClassificationQModel),
    (UniSpeechSatForSequenceClassification, unispeech_sat.UniSpeechSatSequenceClassificationQModel),
])
def test_speaker_round_trip(tmp_path, method, speaker_model, definition):
    config = speaker_config(speaker_model, use_weighted_layer_sum=True)
    dense = speaker_model(config).eval()
    weights = dense.state_dict()
    xvector = "embedding_projection.weight" in weights
    if xvector:
        for slot in ("weight", "bias"):
            weights[f"feature_extractor.{slot}"] = weights.pop(f"embedding_projection.{slot}")
    source = tmp_path / "speaker"
    dense.save(source, state_dict=weights)
    Wav2Vec2FeatureExtractor(return_attention_mask=True, do_normalize=False).save(source)
    Wav2Vec2FeatureExtractor(do_normalize=True).save(tmp_path)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH}
    model = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="speaker", offline=True), **options)
    assert type(model) is definition
    plan = model.module_plan()
    for layer in model.model.base_model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == {
            "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down",
        }
        assert model.awq_fold_declarations(layer) == []
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    path = tmp_path / "packed"
    model.save(path)
    restored = GPTQModel.load(path, placement=PlacementConfig(device="cpu"), **options)
    assert type(restored) is definition
    assert sum(hasattr(module, "qweight") for module in restored.model.modules()) == 12
    for key, value in dense.state_dict().items():
        if not key.startswith(f"{dense.base_model_prefix}."):
            actual = restored.model.state_dict()[key]
            torch.testing.assert_close(actual, value.to(actual), rtol=0, atol=0)
    batch = restored.processor(waveforms(), sampling_rate=16000)
    torch.testing.assert_close(batch.input_values[0], waveforms()[0])
    assert batch.attention_mask.sum(-1).tolist() == [161, 101]
    batch.input_values = batch.input_values.bfloat16()
    output = restored(**batch)
    expected = model(**batch)
    torch.testing.assert_close(output.logits, expected.logits, atol=0, rtol=0)
    if not xvector:
        sequence = speaker_model in (WavLMForSequenceClassification, UniSpeechSatForSequenceClassification)
        assert output.logits.shape == ((2, 5) if sequence else (2, 39, 5))
        assert torch.isfinite(output.logits).all()
        return
    torch.testing.assert_close(output.embeddings, expected.embeddings, atol=0, rtol=0)
    assert output.embeddings.shape == (2, 8)
    assert torch.isfinite(output.embeddings).all()


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_unispeech_sat_encoder_round_trip(tmp_path, method):
    from .test_wav2vec2_ctc_port import settings as acoustic_settings
    from .test_wav2vec2_encoder_port import check_encoder_round_trip

    config = UniSpeechSatConfig(**acoustic_settings(architectures=["UniSpeechSatModel"]))
    check_encoder_round_trip(tmp_path, method, UniSpeechSatModel, unispeech_sat.UniSpeechSatEncoderQModel, "unispeech_sat", config)


@torch.no_grad()
@pytest.mark.parametrize("classifier", [WavLMForSequenceClassification, UniSpeechSatForSequenceClassification])
def test_sequence_classifier_pools_only_valid_frames(classifier):
    model = classifier(speaker_config(classifier)).eval()
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms(), sampling_rate=16000)
    output = model(**inputs, output_hidden_states=True)
    frames = model.projector(output.hidden_states[-1])
    # Two valid convolutions with kernels 5 and 3, both strided by two.
    pooled = torch.stack([frames[0, :39].mean(0), frames[1, :24].mean(0)])
    torch.testing.assert_close(output.logits, model.classifier(pooled))
