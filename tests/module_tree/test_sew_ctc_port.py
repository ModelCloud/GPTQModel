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
from gptqmodel.models.definitions.sew import SEWClassificationQModel, SEWCTCQModel, SEWEncoderQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.sew.checkpoint import checkpoint_key
from gptqmodel.models.ports.sew.configuration import SEWConfig
from gptqmodel.models.ports.sew.modeling import SEWForCTC, SEWForSequenceClassification, SEWModel
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


def settings(**overrides):
    return {
        "architectures": ["SEWForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 8, "num_conv_pos_embedding_groups": 4,
        "layerdrop": 0.0, "attn_implementation": "eager", **overrides,
    }


def waveforms():
    return [torch.linspace(0, 12, 161).sin(), torch.linspace(0, 7, 105).cos()]


def encoder_linears():
    return {
        f"encoder.layers.{index}.{path}" for index in range(2)
        for path in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down")
    }


def test_released_checkpoint_inventory():
    config = SEWConfig(hidden_size=512, intermediate_size=2048, num_attention_heads=8, num_conv_pos_embeddings=31)
    with torch.device("meta"):
        model = SEWForCTC(config)
    weights = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(weights) == 219
    assert hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest() == (
        "ef494e8074d362d8e11dd57b80b279d9843ef51c8845c12dd18363de642aadb1"
    )
    assert not any(".feature_projection.projection." in name for name in weights)
    verify_block_plan(SEWCTCQModel, model.sew)
    verify_block_plan(SEWEncoderQModel, model.sew)


def verify_block_plan(definition, encoder):
    plan = ModulePlan.from_tree(definition.module_tree)
    for block in encoder.encoder.layers:
        specs = [plan.find(name.rsplit(".", 1)[0]) for name in block.state_dict()]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        assert sum(spec.quantize for spec in specs) == 12
        assert definition.awq_fold_declarations(None, block) == []


@pytest.mark.parametrize(("feature_norm", "width", "kernel", "squeeze"), [("group", 8, 8, 2), ("layer", 32, 7, 4)])
@torch.no_grad()
def test_squeezed_attention_and_ctc_outputs_match_reference(feature_norm, width, kernel, squeeze):
    transformers = pytest.importorskip("transformers")
    options = settings(
        feat_extract_norm=feature_norm, conv_dim=(8, width), num_conv_pos_embeddings=kernel,
        squeeze_factor=squeeze, layer_norm_eps=3e-5,
    )
    with torch.random.fork_rng():
        torch.manual_seed(344)
        reference = transformers.SEWForCTC(transformers.SEWConfig(**options)).eval()
    model = SEWForCTC(SEWConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    torch.testing.assert_close(model.sew.encoder.upsample.weight, reference.sew.encoder.upsample.projection.weight)

    audio = [signal.numpy() for signal in waveforms()]
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(audio, sampling_rate=16000)
    reference_inputs = transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True)(
        audio, sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(inputs), dict(reference_inputs), check_dtype=False)
    mask_time_indices = torch.zeros((2, 39), dtype=torch.bool)
    mask_time_indices[:, 8] = True
    compute = {
        "output_attentions": True, "output_hidden_states": True, "labels": torch.tensor([[4, 5, 6], [4, -100, -100]]),
        "mask_time_indices": mask_time_indices,
    }
    actual = model(**inputs, **compute)
    expected = reference(**reference_inputs, **compute)
    assert actual.logits.shape == (2, 39, 8)
    assert actual.attentions[-1].shape[-2:] == (39 // squeeze,) * 2
    valid_windows = (25 + squeeze - 1) // squeeze
    assert torch.all(actual.attentions[-1][1, :, :, valid_windows - 1] > 0)
    assert actual.attentions[-1][1, :, :, valid_windows:].count_nonzero() == 0
    torch.testing.assert_close(actual.logits[:, -(39 % squeeze):], model.lm_head.bias.expand(2, 39 % squeeze, -1))
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.loss, expected.loss)
    expected_ids = expected.logits.argmax(dim=-1).masked_fill(torch.arange(39) >= torch.tensor([[39], [25]]), 0)
    assert torch.equal(model.generate(**inputs, mask_time_indices=mask_time_indices), expected_ids)


def test_short_waveform_requires_one_complete_attention_window():
    model = SEWForCTC(SEWConfig(**settings())).eval()
    with pytest.raises(ValueError, match="requires at least 2 convolutional feature frames"):
        model.generate(torch.ones(1, 12))


@pytest.fixture
def released_names(tmp_path, request):
    assets = tmp_path / "release"
    assets.mkdir()
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "A": 4, "B": 5, "|": 6, "C": 7}
    (assets / "vocab.json").write_text(json.dumps(vocab))
    (assets / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Wav2Vec2CTCTokenizer"}))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(assets)
    with torch.random.fork_rng():
        torch.manual_seed(361)
        model = SEWForCTC(SEWConfig(**settings())).eval()
    with torch.no_grad():
        model.sew.encoder.layers[0].self_attn_layer_norm.weight.fill_(0.625)
    weights = model.state_dict()
    renames = {
        "sew.feature_projection.layernorm.weight": "sew.layer_norm.weight",
        "sew.feature_projection.projection.bias": "sew.feature_projection.bias",
        "sew.encoder.upsample.weight": "sew.encoder.upsample.projection.weight",
        "sew.encoder.position_embedding.conv.parametrizations.weight.original0": "sew.encoder.pos_conv_embed.conv.weight_g",
        "sew.encoder.position_embedding.conv.parametrizations.weight.original1": "sew.encoder.pos_conv_embed.conv.weight_v",
        "sew.encoder.layers.0.self_attn_layer_norm.weight": "sew.encoder.layers.0.layer_norm.weight",
        "sew.encoder.layers.0.self_attn.q.weight": "sew.encoder.layers.0.attention.q_proj.weight",
    }
    for native, physical in renames.items():
        weights[physical] = weights.pop(native)
    if getattr(request, "param", None) == "bare":
        weights = {name.removeprefix("sew."): value for name, value in weights.items() if name.startswith("sew.")}
    model.save(assets, state_dict=weights)
    config = json.loads((assets / "config.json").read_text())
    config["auto_map"] = {"AutoModelForCTC": "untrusted.CustomModel"}
    (assets / "config.json").write_text(json.dumps(config))
    return model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_ctc_preserves_feature_projection_and_upsampling(tmp_path, released_names, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    quant.fallback = None
    loader = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH}
    wrapped = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="release"), quantization=quant, **loader)
    assert type(wrapped) is SEWCTCQModel
    assert wrapped.processor.tokenizer.encode("A B") == [4, 6, 5]
    assert wrapped.processor.batch_decode([[4, 4, 0, 4, 6, 5]]) == ["AA B"]
    batch = wrapped.processor(waveforms(), sampling_rate=16000)
    assert batch.attention_mask.sum(-1).tolist() == [161, 105]
    if wrapped.checkpoint_source is not None:
        assert wrapped.checkpoint_source.resolve_tensor_source("sew.encoder.upsample", "weight")[0] == (
            "sew.encoder.upsample.projection.weight"
        )
    rows = [wrapped.processor(signal, sampling_rate=16000) for signal in waveforms()]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapped.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), **loader)
    expected = {f"sew.{name}" for name in encoder_linears()}
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == expected
    for name in (
        "sew.feature_projection.projection.bias", "sew.feature_projection.layernorm.weight",
        "sew.encoder.upsample.weight", "sew.encoder.position_embedding.conv.parametrizations.weight.original1",
    ):
        value = packed.model.get_parameter(name)
        torch.testing.assert_close(value, released_names.get_parameter(name).to(value), atol=0, rtol=0)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape == (2, 39)
    assert output.sequences[1, 25:].count_nonzero() == 0
    assert torch.isfinite(output.logits).all()
    assert len(packed.processor.batch_decode(output.sequences)) == 2


@pytest.mark.parametrize(
    ("method", "released_names"), [(GPTQConfig, "prefixed"), (AWQConfig, "bare")], indirect=["released_names"],
)
def test_standalone_encoder_features_and_packed_reload(tmp_path, released_names, method):
    assets = tmp_path / "release"
    config_path = assets / "config.json"
    config = json.loads(config_path.read_text())
    config["architectures"] = ["SEWModel"]
    config_path.write_text(json.dumps(config))
    for name in ("vocab.json", "tokenizer_config.json"):
        (assets / name).unlink()

    assert local_model_loader_for_config(config) is SEWEncoderQModel.loader
    dense = GPTQModel.load(assets, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert type(dense) is SEWEncoderQModel
    assert type(dense.model) is SEWModel
    assert dense.tokenizer is None
    batch = dense.processor(waveforms(), sampling_rate=16000)
    torch.testing.assert_close(dense.model.state_dict(), released_names.sew.state_dict(), atol=0, rtol=0)
    features = dense(**batch)
    assert tuple(features.keys()) == ("last_hidden_state",)
    torch.testing.assert_close(features.last_hidden_state, released_names.sew(**batch).last_hidden_state)

    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    loader = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH}
    wrapped = GPTQModel.load(assets, quantization=quant, **loader)
    if method is GPTQConfig:
        assert wrapped.checkpoint_source.resolve_tensor_source("encoder.upsample", "weight")[0] == (
            "sew.encoder.upsample.projection.weight"
        )
    rows = [wrapped.processor(signal, sampling_rate=16000) for signal in waveforms()]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapped.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), **loader)
    assert type(packed) is SEWEncoderQModel
    expected = encoder_linears()
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == expected
    for name in ("feature_projection.projection.weight", "encoder.upsample.weight", "encoder.upsample.bias"):
        value = packed.model.get_parameter(name)
        torch.testing.assert_close(value, released_names.sew.get_parameter(name).to(value), atol=0, rtol=0)
    batch.input_values = batch.input_values.bfloat16()
    actual = packed(**batch).last_hidden_state
    assert actual.shape == (2, 39, 32)
    assert torch.isfinite(actual).all()
    assert actual[:, -1].count_nonzero() == 0
    torch.testing.assert_close(actual, wrapped(**batch).last_hidden_state, atol=0, rtol=0)


def test_keyword_checkpoint_inventory():
    config = SEWConfig(num_hidden_layers=24, num_conv_pos_embeddings=31, num_labels=12)
    with torch.device("meta"):
        model = SEWForSequenceClassification(config)
    weights = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(weights) == 415
    assert hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest() == (
        "1fa675b853839e4e43788fe25cfbfc83cdffdefcc8b1a396fb3d32732185d07a"
    )
    verify_block_plan(SEWClassificationQModel, model.sew)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_keyword_masked_pooling_and_packed_reload(tmp_path, method):
    config = SEWConfig(**settings(architectures=["SEWForSequenceClassification"], num_labels=3))
    model = SEWForSequenceClassification(config).eval()
    weights = model.state_dict()
    weights["sew.encoder.upsample.projection.weight"] = weights.pop("sew.encoder.upsample.weight")
    model.save(tmp_path, state_dict=weights)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    cpu = PlacementConfig(device="cpu")
    quant = method(bits=4, group_size=16, placement=cpu, offload=OffloadConfig(enabled=False), fallback=None)
    loader = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH}
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **loader)
    assert type(wrapped) is SEWClassificationQModel
    batch = wrapped.processor(waveforms(), sampling_rate=16000)
    with torch.no_grad():
        frames = model.projector(model.sew(**batch).last_hidden_state)
        expected = model.classifier(torch.stack([frames[0, :39].mean(0), frames[1, :25].mean(0)]))
        torch.testing.assert_close(model(**batch).logits, expected)
    rows = [wrapped.processor(signal, sampling_rate=16000) for signal in waveforms()]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapped.save(destination)
    packed = GPTQModel.load(destination, placement=cpu, **loader)
    assert type(packed) is SEWClassificationQModel
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"sew.{name}" for name in encoder_linears()
    }
    for name in ("classifier.weight", "projector.weight", "sew.encoder.upsample.weight"):
        value = packed.model.get_parameter(name)
        assert torch.equal(value, model.get_parameter(name).to(value))
    batch.input_values = batch.input_values.bfloat16()
    torch.testing.assert_close(packed(**batch).logits, wrapped(**batch).logits, atol=0, rtol=0)
