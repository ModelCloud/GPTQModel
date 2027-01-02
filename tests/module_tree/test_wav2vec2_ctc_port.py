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
from gptqmodel.models.definitions.hubert import HubertClassificationQModel, HubertCTCQModel
from gptqmodel.models.definitions.unispeech import UniSpeechClassificationQModel
from gptqmodel.models.definitions.unispeech_sat import UniSpeechSatCTCQModel
from gptqmodel.models.definitions.wav2vec2 import (
    Wav2Vec2ClassificationQModel,
    Wav2Vec2CTCQModel,
    Wav2Vec2XVectorQModel,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.hubert.configuration import HubertConfig
from gptqmodel.models.ports.hubert.modeling import HubertForCTC, HubertForSequenceClassification
from gptqmodel.models.ports.unispeech.modeling import UniSpeechForSequenceClassification
from gptqmodel.models.ports.unispeech_sat.configuration import UniSpeechSatConfig
from gptqmodel.models.ports.unispeech_sat.modeling import UniSpeechSatForCTC
from gptqmodel.models.ports.wav2vec2.checkpoint import checkpoint_key
from gptqmodel.models.ports.wav2vec2.configuration import Wav2Vec2Config
from gptqmodel.models.ports.wav2vec2.modeling import Wav2Vec2ForCTC, Wav2Vec2ForSequenceClassification
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor
from gptqmodel.models.ports.wav2vec2.xvector import Wav2Vec2ForXVector


@pytest.mark.parametrize(("stable", "count", "digest"), [
    (False, 212, "f00d4c329bf93a31baa03fcd58f7b2eb253343760d56811a241947b07c144d4a"),
    (True, 424, "5d074688b26e2739e6a6407e3c6acf8a737ef7ec73634b0fb6d94b4af6c5f34c"),
])
def test_wav2vec2_release_inventory_and_encoder_plan(stable, count, digest):
    width = 1024 if stable else 768
    cfg = Wav2Vec2Config(
        hidden_size=width, intermediate_size=4 * width, num_attention_heads=width // 64,
        num_hidden_layers=24 if stable else 12, do_stable_layer_norm=stable, conv_bias=stable,
        feat_extract_norm="layer" if stable else "group",
    )
    with torch.device("meta"):
        model = Wav2Vec2ForCTC(cfg)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    if not stable:
        assert shapes.pop("wav2vec2.mask_embedding.weight") == [768]
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(Wav2Vec2CTCQModel.module_tree)
    for name in model.base_model.encoder.layers[0].state_dict():
        owner = name.rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None and (spec.quantize or "!" in spec.flags)
    assert Wav2Vec2CTCQModel.awq_fold_declarations(None, model.base_model.encoder.layers[0]) == []


@pytest.mark.parametrize(("width", "layers", "count", "digest"), [
    (1024, 24, 424, "706f6b00193305bd5adc165a855fbd31823e6afa00dfebdea4dd15de630d6a2d"),
    (1280, 48, 808, "09f69800ac9c589e9b7414a12c5bcd4be44c0a23297cda4b05dbec45e1aa6092"),
])
def test_hubert_release_inventory_and_encoder_plan(width, layers, count, digest):
    config = HubertConfig(
        hidden_size=width, intermediate_size=4 * width, num_attention_heads=16,
        num_hidden_layers=layers, do_stable_layer_norm=True, conv_bias=True, feat_extract_norm="layer",
    )
    with torch.device("meta"):
        model = HubertForCTC(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(HubertCTCQModel.module_tree)
    leaves = {name.rsplit(".", 1)[0] for name in model.hubert.encoder.layers[0].state_dict()}
    specs = [plan.find(name) for name in leaves]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert HubertCTCQModel.awq_fold_declarations(None, model.hubert.encoder.layers[0]) == []


@pytest.mark.parametrize(("stable", "vocab_size", "count", "digest"), [
    (False, 32, 213, "c66455725f21828da547a3177f4e4d7552e833acec767a062495c4a987552c69"),
    (True, 31, 424, "47aecb5286560f7ded49ca2e1f111d6f324cb87cd0067412b1e2a3f957dac54c"),
])
def test_unispeech_sat_release_inventory_and_encoder_plan(stable, vocab_size, count, digest):
    width = 1024 if stable else 768
    config = UniSpeechSatConfig(
        hidden_size=width, intermediate_size=4 * width, num_attention_heads=width // 64,
        num_hidden_layers=24 if stable else 12, vocab_size=vocab_size,
        do_stable_layer_norm=stable, conv_bias=stable, feat_extract_norm="layer" if stable else "group",
    )
    with torch.device("meta"):
        model = UniSpeechSatForCTC(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(UniSpeechSatCTCQModel.module_tree)
    layer = model.unispeech_sat.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 6
    assert UniSpeechSatCTCQModel.awq_fold_declarations(None, layer) == []


def settings(**changes):
    return {
        "architectures": ["Wav2Vec2ForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 8, "num_conv_pos_embedding_groups": 4,
        "hidden_dropout": 0.0, "layerdrop": 0.0, "attn_implementation": "eager", **changes,
    }


def waveforms():
    first = torch.linspace(0, 10, 161).sin()
    second = torch.linspace(0, 6, 101).cos()
    return [first, second]


@pytest.mark.parametrize(("model_class", "stable", "projection_norm"), [
    (Wav2Vec2ForCTC, False, True),
    (Wav2Vec2ForCTC, True, True),
    (HubertForCTC, True, True),
    (HubertForCTC, False, False),
    (UniSpeechSatForCTC, False, True),
    (UniSpeechSatForCTC, True, True),
])
@torch.no_grad()
def test_ctc_independent_reference(model_class, stable, projection_norm):
    upstream = pytest.importorskip("transformers")
    variants = settings(
        architectures=[model_class.__name__], do_stable_layer_norm=stable,
        feat_extract_norm="layer" if stable else "group", conv_bias=stable,
    )
    if model_class is HubertForCTC:
        variants["feat_proj_layer_norm"] = projection_norm
    config_class = model_class.config_class
    reference_config = getattr(upstream, config_class.__name__)(**variants)
    reference = getattr(upstream, model_class.__name__)(reference_config).eval()
    model = model_class(config_class(**variants)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    inputs = waveforms()
    ours = Wav2Vec2FeatureExtractor(return_attention_mask=stable)(inputs, sampling_rate=16000)
    expected = upstream.Wav2Vec2FeatureExtractor(return_attention_mask=stable)(
        [signal.numpy() for signal in inputs], sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(ours), dict(expected), check_dtype=False)
    labels = torch.tensor([[4, 5, 6], [4, 6, -100]])
    output = model(**ours, labels=labels, output_attentions=True, output_hidden_states=True)
    oracle = reference(**expected, labels=labels, output_attentions=True, output_hidden_states=True)
    torch.testing.assert_close(output.logits, oracle.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(output.loss, oracle.loss)
    torch.testing.assert_close(output.attentions, oracle.attentions)
    torch.testing.assert_close(output.hidden_states, oracle.hidden_states, atol=1e-6, rtol=1e-5)
    tokens = oracle.logits.argmax(-1)
    if stable:
        lengths = reference._get_feat_extract_output_lengths(ours.attention_mask.sum(-1))
        tokens = tokens.masked_fill(torch.arange(tokens.size(1)) >= lengths[:, None], 0)
    assert torch.equal(model.generate(**ours), tokens)


def test_feature_padding_and_short_waveforms():
    rows = [[1.0, 2.0, 4.0], [1.0, 2.0]]
    extractor = Wav2Vec2FeatureExtractor()
    with_mask = extractor(rows, return_attention_mask=True)
    without_mask = extractor(rows)
    assert with_mask.attention_mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert with_mask.input_values[1, -1].item() == 0
    assert without_mask.input_values[1, -1].item() < -1
    with pytest.raises(ValueError, match="16000 Hz"):
        extractor(rows, sampling_rate=8000)
    with pytest.raises(ValueError, match="at least 9 samples"):
        Wav2Vec2ForCTC(Wav2Vec2Config(**settings()))(torch.zeros(1, 8))


@pytest.fixture(params=[Wav2Vec2ForCTC, HubertForCTC, UniSpeechSatForCTC])
def checkpoint(tmp_path, request):
    model_class = request.param
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "A": 4, "B": 5, "|": 6, "C": 7}
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Wav2Vec2CTCTokenizer"}))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(53)
        config = model_class.config_class(**settings(architectures=[model_class.__name__]))
        model = model_class(config).eval()
    weights = model.state_dict()
    prefix = model.base_model_prefix
    mask = weights.pop(f"{prefix}.mask_embedding.weight")
    if model_class in (HubertForCTC, UniSpeechSatForCTC):
        weights[f"{prefix}.masked_spec_embed"] = mask
    position = f"{prefix}.encoder.position_embedding.conv.parametrizations.weight"
    for part, legacy in (("original0", "weight_g"), ("original1", "weight_v")):
        weights[f"{prefix}.encoder.pos_conv_embed.conv.{legacy}"] = weights.pop(f"{position}.{part}")
    model.save(tmp_path, state_dict=weights)
    return model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_acoustic_ctc_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    definition = {
        Wav2Vec2ForCTC: Wav2Vec2CTCQModel,
        HubertForCTC: HubertCTCQModel,
        UniSpeechSatForCTC: UniSpeechSatCTCQModel,
    }[type(checkpoint)]
    assert type(wrapped) is definition
    assert wrapped.processor.tokenizer.encode("AB") == [4, 5]
    if method is GPTQConfig:
        owner = f"{checkpoint.base_model_prefix}.encoder.position_embedding.conv.parametrizations.weight"
        assert wrapped.checkpoint_source.resolve_tensor_source(owner, "original0")[0].endswith(".weight_g")
    inputs = [wrapped.processor(signal, sampling_rate=16000, text=text) for signal, text in zip(waveforms(), ["AB", "AC"])]
    assert inputs[0].labels.tolist() == [[4, 5]]
    wrapped.quantize(CalibrationConfig(dataset=inputs, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapped.save(saved)
    packed = GPTQModel.load(saved, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    model = packed.model
    actual = model.base_model.encoder.position_embedding.conv.parametrizations.weight
    original = checkpoint.base_model.encoder.position_embedding.conv.parametrizations.weight
    torch.testing.assert_close(actual.original0, original.original0.to(actual.original0))
    torch.testing.assert_close(actual.original1, original.original1.to(actual.original1))
    for layer in model.base_model.encoder.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 6
    for name, weight in model.base_model.feature_encoder.state_dict().items():
        torch.testing.assert_close(weight, checkpoint.base_model.feature_encoder.state_dict()[name].to(weight))
    batch = packed.processor([signal.numpy() for signal in waveforms()], sampling_rate=16000)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape == (2, 39)
    assert len(packed.processor.batch_decode(output.sequences)) == 2


@pytest.mark.parametrize("model_class,definition,labels,digest", [
    # superb/wav2vec2-base-superb-ks at 372e0486cd83e6f0c05c20a27262e9ca09450d24
    (Wav2Vec2ForSequenceClassification, Wav2Vec2ClassificationQModel, 12,
     "5a73baf3e9f05bca4b68e8e02068b36f81b67f9396995a2f03aa7aaac56cbd7e"),
    # anton-l/wav2vec2-base-superb-sv at eb0be47779dda10620d068ab579fca970ee7e417
    (Wav2Vec2ForXVector, Wav2Vec2XVectorQModel, 1211,
     "249d87d1273283364355facf5f68b14c742f278e761c9a9e349c164d0e78e666"),
    # superb/hubert-base-superb-er at bac0e14e92f7f9fd56671c5060e572e883cad667
    (HubertForSequenceClassification, HubertClassificationQModel, 4,
     "b305499f9d822175d95958f64e1d771ddf8c290ca37d94e752085dbdda10d44e"),
])
def test_audio_classification_release_inventory(model_class, definition, labels, digest):
    config = model_class.config_class(num_labels=labels, use_weighted_layer_sum=True)
    with torch.device("meta"):
        model = model_class(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    if model_class is Wav2Vec2ForXVector:
        from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

        name = "speaker_objective.weight"
        shapes[default_checkpoint_leaf(name)] = shapes.pop(name)
    assert len(shapes) == (229 if model_class is Wav2Vec2ForXVector else 216)
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(definition.module_tree)
    assert definition.awq_fold_declarations(None, model.base_model.encoder.layers[0]) == []
    owners = {name.rsplit(".", 1)[0] for name in model.base_model.encoder.layers[0].state_dict()}
    assert {name for name in owners if plan.find(name).quantize} == {
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down",
    }


@pytest.mark.parametrize("model_class,definition", [
    (Wav2Vec2ForSequenceClassification, Wav2Vec2ClassificationQModel),
    (HubertForSequenceClassification, HubertClassificationQModel),
    (UniSpeechForSequenceClassification, UniSpeechClassificationQModel),
])
@pytest.mark.parametrize("method,weighted", [(GPTQConfig, True), (AWQConfig, False)])
@torch.no_grad()
def test_audio_classification(tmp_path, method, weighted, model_class, definition):
    config = model_class.config_class(**settings(
        architectures=[model_class.__name__], num_labels=3, classifier_proj_size=16,
        use_weighted_layer_sum=weighted,
    ))
    with torch.random.fork_rng():
        torch.manual_seed(52)
        model = model_class(config).eval()
    if weighted:
        model.layer_weights.copy_(torch.tensor([-2., 3., 1.]))
    extractor = Wav2Vec2FeatureExtractor(return_attention_mask=True, do_normalize=False)
    batch = extractor([signal.numpy() for signal in waveforms()])
    states = model.base_model(**batch, output_hidden_states=True).hidden_states
    features = states[-1]
    if weighted:
        features = sum(w * state for w, state in zip(model.layer_weights.softmax(0), states, strict=True))
    # Two valid convolutions leave 39 and 24 frames for the two waveforms.
    means = torch.stack((features[0].mean(0), features[1, :24].mean(0)))
    expected = model.classifier(model.projector(means))
    labels = torch.tensor([1, 2])
    output = model(**batch, labels=labels)
    torch.testing.assert_close(output.logits, expected)
    torch.testing.assert_close(output.loss, torch.nn.functional.cross_entropy(expected, labels))

    check_classifier_reload(tmp_path, model, extractor, batch, method, definition)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@torch.no_grad()
def test_speaker_reload(tmp_path, method):
    config = Wav2Vec2Config(**settings(
        architectures=["Wav2Vec2ForXVector"], num_labels=3, use_weighted_layer_sum=True,
        tdnn_dim=(12, 16), tdnn_kernel=(3, 3), tdnn_dilation=(1, 2), xvector_output_dim=8,
    ))
    model = Wav2Vec2ForXVector(config).eval()
    extractor = Wav2Vec2FeatureExtractor(return_attention_mask=True, do_normalize=False)
    batch = extractor(waveforms())
    check_classifier_reload(tmp_path, model, extractor, batch, method, Wav2Vec2XVectorQModel)


def check_classifier_reload(tmp_path, model, extractor, batch, method, definition):
    source = tmp_path / "classifier"
    model.save(source)
    extractor.save(source)
    Wav2Vec2FeatureExtractor(do_normalize=True).save(tmp_path)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH}
    wrapped = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="classifier", offline=True), **options)
    torch.testing.assert_close(dict(wrapped.processor(waveforms())), dict(batch))
    assert type(wrapped) is definition
    rows = [wrapped.processor(signal) for signal in waveforms()]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=PlacementConfig(device="cpu"), **options)
    assert type(packed) is definition
    assert packed.processor.feature_extractor.do_normalize is False
    for layer in packed.model.base_model.encoder.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 6
    for name, param in packed.model.named_parameters():
        if not name.startswith(f"{model.base_model_prefix}."):
            torch.testing.assert_close(param, model.get_parameter(name).to(param), atol=0, rtol=0)
    batch.input_values = batch.input_values.bfloat16()
    restored, expected = packed(**batch), wrapped(**batch)
    torch.testing.assert_close(restored.logits, expected.logits, atol=0, rtol=0)
    if definition is Wav2Vec2XVectorQModel:
        assert restored.embeddings.shape == (2, 8)
        torch.testing.assert_close(restored.embeddings, expected.embeddings, atol=0, rtol=0)


@torch.no_grad()
def test_hubert_emotion_classifier_reference():
    upstream = pytest.importorskip("transformers")
    fields = settings(
        architectures=["HubertForSequenceClassification"], num_labels=4, classifier_proj_size=16,
        use_weighted_layer_sum=True,
    )
    with torch.random.fork_rng():
        torch.manual_seed(116)
        reference = upstream.HubertForSequenceClassification(upstream.HubertConfig(**fields)).eval()
        model = HubertForSequenceClassification(HubertConfig(**fields)).eval()
    reference.layer_weights.copy_(torch.tensor([-0.5, 0.75, 0.25]))
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    batch = Wav2Vec2FeatureExtractor(return_attention_mask=True, do_normalize=False)(waveforms())
    expected = reference(**batch, output_hidden_states=True)
    actual = model(**batch, output_hidden_states=True)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
