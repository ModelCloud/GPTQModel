# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import (
    ATTN,
    BACKEND,
    TRAIT,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.capabilities import capabilities_for
from gptqmodel.models.definitions.wav2vec2_bert import Wav2Vec2BertCTCQModel, Wav2Vec2BertEncoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.seamless_m4t.processing import SeamlessM4TFeatureExtractor
from gptqmodel.models.ports.wav2vec2_bert.checkpoint import checkpoint_key
from gptqmodel.models.ports.wav2vec2_bert.configuration import Wav2Vec2BertConfig
from gptqmodel.models.ports.wav2vec2_bert.modeling import (
    Wav2Vec2BertAttn,
    Wav2Vec2BertForCTC,
    Wav2Vec2BertModel,
    Wav2Vec2BertRelativePositions,
)


@pytest.mark.parametrize(("vocab", "digest"), [
    (33, "674c7419d77617e17606f9e1d422aa8f79a224d7b3d3b969ae5728bfe6bc525e"),
    (2699, "6ae4793c620a01fd4abf950bed4e78d8d57cd9e81c5911fa5a8c52a342e4de6a"),
])
def test_released_checkpoint_inventory(vocab, digest):
    config = Wav2Vec2BertConfig(vocab_size=vocab, add_adapter=True, mask_time_prob=0.0)
    with torch.device("meta"):
        model = Wav2Vec2BertForCTC(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 796
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest

    plan = ModulePlan.from_tree(Wav2Vec2BertCTCQModel.module_tree)
    layer = model.wav2vec2_bert.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 8
    assert not plan.find("self_attn.relative_key_embedding").quantize
    assert Wav2Vec2BertCTCQModel.awq_fold_declarations(None, layer) == []


def settings(**overrides):
    return {
        "architectures": ["Wav2Vec2BertForCTC"], "hidden_size": 32, "num_attention_heads": 4,
        "intermediate_size": 48, "num_hidden_layers": 2, "vocab_size": 8, "pad_token_id": 7,
        "feature_projection_input_dim": 16, "conv_depthwise_kernel_size": 5,
        "left_max_position_embeddings": 3, "right_max_position_embeddings": 1, "add_adapter": True,
        "ctc_loss_reduction": "mean", "ctc_zero_infinity": True, "mask_time_prob": 0.0, "layerdrop": 0.0, "attn_implementation": "eager", **overrides,
    }


def waveforms():
    return [torch.linspace(0, 200, 6411).sin().numpy(), torch.linspace(0, 170, 4299).cos().numpy()]


@pytest.mark.parametrize("layout", [
    {"add_adapter": False},
    {"add_adapter": True},
    {"add_adapter": True, "output_hidden_size": 48, "num_adapter_layers": 2, "use_intermediate_ffn_before_adapter": True},
])
@torch.no_grad()
def test_padded_features_relative_keys_adapter_and_ctc_match_reference(layout):
    transformers = pytest.importorskip("transformers")
    options = settings(**layout)
    ref_config = transformers.Wav2Vec2BertConfig(**options)
    ref_config._attn_implementation = "eager"
    reference = transformers.Wav2Vec2BertForCTC(ref_config).eval()
    model = Wav2Vec2BertForCTC(Wav2Vec2BertConfig(**options)).eval()
    weights = {checkpoint_key(name): tensor for name, tensor in reference.state_dict().items()}
    model.load_state_dict(weights, strict=True)

    fe_config = {"num_mel_bins": 8, "feature_size": 8, "padding_value": 1.0}
    inputs = SeamlessM4TFeatureExtractor(**fe_config)(waveforms(), sampling_rate=16000)
    reference_inputs = transformers.SeamlessM4TFeatureExtractor(**fe_config)(
        waveforms(), sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(inputs), dict(reference_inputs), check_dtype=False, rtol=0, atol=0)
    labels = torch.tensor([[4, 5], [5, -100]])
    actual = model(**inputs, labels=labels, output_hidden_states=True, output_attentions=True)
    expected = reference(**reference_inputs, labels=labels, output_hidden_states=True, output_attentions=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.loss, expected.loss)

    lengths = reference._get_feat_extract_output_lengths(reference_inputs.attention_mask.sum(-1))
    ids = expected.logits.argmax(-1)
    ids = ids.masked_fill(torch.arange(ids.size(1)) >= lengths[:, None], ref_config.pad_token_id)
    assert torch.equal(model.generate(**inputs), ids)
    assert ids[1, -1] == ref_config.pad_token_id

    conv = model.wav2vec2_bert.encoder.layers[0].conv
    state = torch.randn(1, 9, model.config.hidden_size)
    altered = state.clone()
    altered[:, 5:] += 5 * torch.arange(model.config.hidden_size)
    torch.testing.assert_close(conv(state)[:, :5], conv(altered)[:, :5], rtol=0, atol=0)


@torch.no_grad()
def test_sdpa_matches_reference():
    transformers = pytest.importorskip("transformers")
    options = settings(attn_implementation="sdpa")
    ref_config = transformers.Wav2Vec2BertConfig(**options)
    ref_config._attn_implementation = "sdpa"
    reference = transformers.Wav2Vec2BertForCTC(ref_config).eval()
    local_config = Wav2Vec2BertConfig(**options)
    local_config.resolved_attn = "sdpa"
    model = Wav2Vec2BertForCTC(local_config).eval()
    assert model.config.resolved_attn == "sdpa"
    weights = {checkpoint_key(name): tensor for name, tensor in reference.state_dict().items()}
    model.load_state_dict(weights, strict=True)

    fe_config = {"num_mel_bins": 8, "feature_size": 8, "padding_value": 1.0}
    inputs = SeamlessM4TFeatureExtractor(**fe_config)(waveforms(), sampling_rate=16000)
    reference_inputs = transformers.SeamlessM4TFeatureExtractor(**fe_config)(
        waveforms(), sampling_rate=16000, padding=True, return_tensors="pt",
    )
    labels = torch.tensor([[4, 5], [5, -100]])
    actual = model(**inputs, labels=labels, output_hidden_states=True)
    expected = reference(**reference_inputs, labels=labels, output_hidden_states=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.loss, expected.loss)


@torch.no_grad()
def test_relative_key_bias_matches_dense_embedding():
    config = Wav2Vec2BertConfig(
        hidden_size=16, num_attention_heads=2, intermediate_size=24, num_hidden_layers=1,
        vocab_size=8, feature_projection_input_dim=8, conv_depthwise_kernel_size=3,
        left_max_position_embeddings=2, right_max_position_embeddings=1,
        position_embeddings_type="relative_key",
    )
    attn = Wav2Vec2BertAttn(config)
    query = torch.randn(1, 2, 5, attn.head_dim)
    positions = Wav2Vec2BertRelativePositions(config)(torch.empty(1, 5, 16))
    expected = torch.einsum(
        "bhqd,qkd->bhqk", query, attn.relative_key_embedding(positions)
    ) * attn.scaling
    torch.testing.assert_close(attn.relative_bias(query, positions), expected)


@pytest.fixture
def checkpoint(tmp_path):
    vocabulary = {"<s>": 0, "</s>": 1, "<unk>": 2, "|": 3, "A": 4, "B": 5, "C": 6, "<pad>": 7}
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    (tmp_path / "special_tokens_map.json").write_text(json.dumps({"pad_token": "<pad>", "unk_token": "<unk>"}))
    SeamlessM4TFeatureExtractor(feature_size=8, num_mel_bins=8, padding_value=1.0).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(351)
        model = Wav2Vec2BertForCTC(Wav2Vec2BertConfig(**settings())).eval()
    weights = {}
    for name, tensor in model.state_dict().items():
        original = name.replace(".relative_key_embedding.", ".distance_embedding.")
        original = original.replace(".depth_layernorm.", ".depthwise_layer_norm.")
        original = original.replace(".subsampler.", ".adapter.").replace(".pre_mlp_layernorm.", ".ffn_layer_norm.")
        weights[original] = tensor
    model.save(tmp_path, state_dict=weights)
    return model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_ctc_quantize_save_and_reload(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    quant.fallback = None
    model = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(model) is Wav2Vec2BertCTCQModel
    assert model.processor.tokenizer.pad_token_id == 7
    assert model.processor.tokenizer.encode("A B") == [4, 3, 5]
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output_path = tmp_path / "packed"
    model.save(output_path)
    packed = GPTQModel.load(output_path, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    native = packed.model.wav2vec2_bert
    baseline = checkpoint.wav2vec2_bert
    for block, dense in zip(native.encoder.layers, baseline.encoder.layers, strict=True):
        assert sum(hasattr(module, "qweight") for module in block.modules()) == 8
        saved = block.self_attn.relative_key_embedding.weight
        torch.testing.assert_close(saved, dense.self_attn.relative_key_embedding.weight.to(saved), rtol=0, atol=0)
        norm = block.conv.depth_layernorm.weight
        torch.testing.assert_close(norm, dense.conv.depth_layernorm.weight.to(norm), rtol=0, atol=0)
    for name, value in native.subsampler.state_dict().items():
        torch.testing.assert_close(value, baseline.subsampler.state_dict()[name].to(value), rtol=0, atol=0)
    batch = packed.processor(waveforms(), sampling_rate=16000)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape == (2, 10)
    assert output.sequences[1, -1] == 7
    assert torch.isfinite(output.logits).all()
    assert len(packed.processor.batch_decode(output.sequences)) == 2


@pytest.mark.parametrize("adapter", [False, True])
@torch.no_grad()
def test_bert_encoder_masked_features_and_states(adapter):
    transformers = pytest.importorskip("transformers")
    options = settings(architectures=["Wav2Vec2BertModel"], add_adapter=adapter)
    config = transformers.Wav2Vec2BertConfig(**options)
    config.resolved_attn = "eager"
    reference = transformers.Wav2Vec2BertModel(config).eval()
    model = Wav2Vec2BertModel(Wav2Vec2BertConfig(**options)).eval()
    key = Wav2Vec2BertEncoderQModel.checkpoint_key_for_load
    model.load_state_dict({key(name): tensor for name, tensor in reference.state_dict().items()}, strict=True)
    inputs = SeamlessM4TFeatureExtractor(num_mel_bins=8, feature_size=8)(waveforms(), sampling_rate=16000)
    expected = reference(**inputs, output_hidden_states=True)
    actual = model(**inputs, output_hidden_states=True)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.extract_features, expected.extract_features)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(model(**inputs, return_dict=False), (actual.last_hidden_state, actual.extract_features))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_standalone_bert_encoder_round_trip(tmp_path, method):
    SeamlessM4TFeatureExtractor(feature_size=8, num_mel_bins=8).save(tmp_path)
    config = Wav2Vec2BertConfig(**settings(architectures=["Wav2Vec2BertModel"]))
    with torch.random.fork_rng():
        torch.manual_seed(67)
        baseline = Wav2Vec2BertModel(config).eval()
    plan = ModulePlan.from_tree(Wav2Vec2BertEncoderQModel.module_tree)
    layer = baseline.encoder.layers[0]
    assert Wav2Vec2BertEncoderQModel.awq_fold_declarations(None, layer) == []
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(owner) for owner in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 8

    weights = {}
    for name, tensor in baseline.state_dict().items():
        key = name.replace("subsampler.", "adapter.").replace(".relative_key_embedding.", ".distance_embedding.")
        key = key.replace(".mlp_before.", ".ffn1.").replace(".depth_layernorm.", ".depthwise_layer_norm.")
        weights["wav2vec2_bert." + key if method is GPTQConfig else key] = tensor
    baseline.save(tmp_path, state_dict=weights)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "attn": SDPAttn()}
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **options)
    assert type(wrapped) is Wav2Vec2BertEncoderQModel
    assert wrapped.tokenizer is None
    rows = [dict(wrapped.processor(signal, sampling_rate=16000)) for signal in waveforms()]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), **options)
    assert type(packed.model) is Wav2Vec2BertModel
    assert wrapped.attn is packed.attn is ATTN.SDPA
    assert packed.model.encoder.layers[0].self_attn.config.resolved_attn == "sdpa"
    assert packed.tokenizer is None
    for block in packed.model.encoder.layers:
        assert sum(hasattr(module, "qweight") for module in block.modules()) == 8
    for name, weight in baseline.subsampler.state_dict().items():
        actual = packed.model.subsampler.state_dict()[name]
        torch.testing.assert_close(actual, weight.to(actual), atol=0, rtol=0)
    batch = packed.processor(waveforms(), sampling_rate=16000)
    with torch.no_grad():
        result = packed(**batch)
        assert torch.isfinite(result.last_hidden_state).all()
        torch.testing.assert_close(result.to_tuple(), wrapped(**batch).to_tuple(), atol=0, rtol=0)


def test_standalone_bert_attention_capabilities():
    declared = capabilities_for(Wav2Vec2BertEncoderQModel, "wav2vec2-bert")
    assert declared.traits == {TRAIT.AUDIO}
    assert declared.attention == {ATTN.EAGER, ATTN.SDPA}
    with pytest.raises(ValueError, match="does not support"):
        declared.validate("wav2vec2-bert", ATTN.FLASH2)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@torch.no_grad()
@pytest.mark.parametrize("architecture", [
    "Wav2Vec2BertForSequenceClassification", "Wav2Vec2BertForAudioFrameClassification", "Wav2Vec2BertForXVector",
])
def test_bert_classifier(tmp_path, method, architecture):
    transformers = pytest.importorskip("transformers")
    options = settings(architectures=[architecture], add_adapter=False,
                       classifier_proj_size=12, num_labels=3, use_weighted_layer_sum=method is AWQConfig)
    speaker = architecture == "Wav2Vec2BertForXVector"
    if speaker:
        options.update(tdnn_dim=[12, 16], tdnn_kernel=[3, 1], tdnn_dilation=[2, 1], xvector_output_dim=8)
    reference = getattr(transformers, architecture)(transformers.Wav2Vec2BertConfig(**options)).eval()
    reference.save_pretrained(tmp_path)
    SeamlessM4TFeatureExtractor(feature_size=8, num_mel_bins=8).save(tmp_path)
    dense = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH,
                           attn=SDPAttn(), dtypes=DtypeConfig(compute=torch.float32))
    assert dense.tokenizer is None
    batch = dense.processor(waveforms(), sampling_rate=16000)
    expected, actual = reference(**batch), dense(**batch)
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-4)
    if speaker:
        torch.testing.assert_close(actual.embeddings, expected.embeddings, atol=1e-5, rtol=1e-4)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    runtime = {"backend": BACKEND.TORCH, "attn": SDPAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    wrapped = GPTQModel.load(tmp_path, quantization=quant, **runtime)
    rows = [wrapped.processor(signal, sampling_rate=16000) for signal in waveforms()]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapped.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=PlacementConfig(device="cpu"), **runtime)
    assert sum(hasattr(module, "qweight") for module in packed.model.modules()) == 16
    assert packed.tokenizer is None
    batch.input_features = batch.input_features.bfloat16()
    saved, original = packed(**batch), wrapped(**batch)
    torch.testing.assert_close(saved.logits, original.logits, atol=0, rtol=0)
    if speaker:
        torch.testing.assert_close(saved.embeddings, original.embeddings, atol=0, rtol=0)

    for key in ("layer_weights", "classifier.weight", "classifier.bias"):
        if key == "layer_weights" and not options["use_weighted_layer_sum"]:
            continue
        actual = packed.model.state_dict()[key]
        torch.testing.assert_close(actual, reference.state_dict()[key].to(actual), atol=0, rtol=0)


def test_bert_frame_classifier_rejects_adapter():
    from gptqmodel.models.ports.wav2vec2_bert.modeling import Wav2Vec2BertForAudioFrameClassification

    with pytest.raises(ValueError, match="add_adapter=False"):
        Wav2Vec2BertForAudioFrameClassification(Wav2Vec2BertConfig(**settings(add_adapter=True)))
