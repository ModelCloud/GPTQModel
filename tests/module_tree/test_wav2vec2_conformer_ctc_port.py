# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import (
    ATTN,
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    Flash2Attn,
    GPTQConfig,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.wav2vec2_conformer import (
    Wav2Vec2ConformerClassificationQModel,
    Wav2Vec2ConformerCTCQModel,
    Wav2Vec2ConformerEncoderQModel,
    Wav2Vec2ConformerFrameQModel,
    Wav2Vec2ConformerXVectorQModel,
    wav2vec2_conformer_definition,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor
from gptqmodel.models.ports.wav2vec2_conformer.checkpoint import checkpoint_key
from gptqmodel.models.ports.wav2vec2_conformer.configuration import Wav2Vec2ConformerConfig
from gptqmodel.models.ports.wav2vec2_conformer.modeling import Wav2Vec2ConformerForCTC


ROTARY_KEY = "wav2vec2_conformer.encoder.rotary_emb.inv_freq"
LEGACY_ROTARY_KEY = "wav2vec2_conformer.encoder.embed_positions.inv_freq"


@pytest.mark.parametrize(("mode", "count", "digest"), [
    ("relative", 928, "e6aed0391db02f981d46b8f4f84237f3ef824cab0153240f3630b18da28717cd"),
    ("rotary", 857, "ed3e6971672d8f25070fff3ef0542bdabd8faf1a4595896b6863b11d7594bfbe"),
])
def test_released_checkpoint_inventory(mode, count, digest):
    config = Wav2Vec2ConformerConfig(
        hidden_size=1024, intermediate_size=4096, num_attention_heads=16, num_hidden_layers=24,
        position_embeddings_type=mode, feat_extract_norm="layer", conv_bias=True, do_stable_layer_norm=True,
    )
    with torch.device("meta"):
        model = Wav2Vec2ConformerForCTC(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == count
    assert shapes.get(ROTARY_KEY) == ([32] if mode == "rotary" else None)
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest

    plan = ModulePlan.from_tree(Wav2Vec2ConformerCTCQModel.module_tree)
    layer = model.wav2vec2_conformer.encoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 8
    assert Wav2Vec2ConformerCTCQModel.awq_fold_declarations(None, layer) == []


def settings(mode, **options):
    return {
        "architectures": ["Wav2Vec2ConformerForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 6, "num_conv_pos_embedding_groups": 4,
        "conv_depthwise_kernel_size": 5, "position_embeddings_type": mode, "feat_extract_norm": "layer",
        "do_stable_layer_norm": True, "hidden_act": "swish", "layerdrop": 0.0, "attn_implementation": "eager", **options,
    }


def waveforms():
    return [torch.linspace(0, 12, 161).sin(), torch.linspace(0, 7, 101).cos()]


@pytest.mark.parametrize("mode", ("relative", "rotary"))
@torch.no_grad()
def test_masked_ctc_matches_reference(mode):
    transformers = pytest.importorskip("transformers")
    options = settings(mode, rotary_embedding_base=12000, activation_dropout=0.0, attention_dropout=0.0,
                       hidden_dropout=0.0, conformer_conv_dropout=0.0)
    reference = transformers.Wav2Vec2ConformerForCTC(transformers.Wav2Vec2ConformerConfig(**options)).eval()
    model = Wav2Vec2ConformerForCTC(Wav2Vec2ConformerConfig(**options)).eval()
    weights = {checkpoint_key(name): value for name, value in reference.state_dict().items()}
    if mode == "rotary" and ROTARY_KEY not in weights:
        weights[ROTARY_KEY] = reference.wav2vec2_conformer.encoder.embed_positions.inv_freq
    model.load_state_dict(weights, strict=True)

    rows = [signal.numpy() for signal in waveforms()]
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(rows, sampling_rate=16000)
    reference_inputs = transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True)(
        rows, sampling_rate=16000, padding=True, return_tensors="pt",
    )
    torch.testing.assert_close(dict(inputs), dict(reference_inputs), check_dtype=False)
    labels = torch.tensor([[4, 5, 6], [4, -100, -100]])
    actual = model(**inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    expected = reference(**reference_inputs, labels=labels, output_attentions=True, output_hidden_states=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.loss, expected.loss)
    lengths = reference._get_feat_extract_output_lengths(reference_inputs.attention_mask.sum(-1))
    tokens = expected.logits.argmax(-1)
    tokens = tokens.masked_fill(torch.arange(tokens.size(1)) >= lengths[:, None], 0)
    assert torch.equal(model.generate(**inputs), tokens)


@pytest.mark.parametrize("mode", ("relative", "rotary"))
@torch.no_grad()
def test_sdpa_matches_reference(mode):
    transformers = pytest.importorskip("transformers")
    options = settings(mode, rotary_embedding_base=12000, activation_dropout=0.0, attention_dropout=0.0,
                       hidden_dropout=0.0, conformer_conv_dropout=0.0)
    ref_config = transformers.Wav2Vec2ConformerConfig(**options)
    ref_config._attn_implementation = "sdpa"
    reference = transformers.Wav2Vec2ConformerForCTC(ref_config).eval()
    local_config = Wav2Vec2ConformerConfig(**options)
    local_config.resolved_attn = "sdpa"
    model = Wav2Vec2ConformerForCTC(local_config).eval()
    assert model.config.resolved_attn == "sdpa"
    weights = {checkpoint_key(name): value for name, value in reference.state_dict().items()}
    if mode == "rotary" and ROTARY_KEY not in weights:
        weights[ROTARY_KEY] = reference.wav2vec2_conformer.encoder.embed_positions.inv_freq
    model.load_state_dict(weights, strict=True)

    rows = [signal.numpy() for signal in waveforms()]
    inputs = Wav2Vec2FeatureExtractor(return_attention_mask=True)(rows, sampling_rate=16000)
    reference_inputs = transformers.Wav2Vec2FeatureExtractor(return_attention_mask=True)(
        rows, sampling_rate=16000, padding=True, return_tensors="pt",
    )
    labels = torch.tensor([[4, 5, 6], [4, -100, -100]])
    actual = model(**inputs, labels=labels, output_hidden_states=True)
    expected = reference(**reference_inputs, labels=labels, output_hidden_states=True)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.loss, expected.loss)


@pytest.fixture(params=["relative", "rotary", "rotary-default"])
def checkpoint(tmp_path, request):
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "A": 4, "B": 5, "|": 6, "C": 7}
    (tmp_path / "vocab.json").write_text(json.dumps(vocabulary))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Wav2Vec2CTCTokenizer"}))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(181)
        model = Wav2Vec2ConformerForCTC(Wav2Vec2ConformerConfig(**settings(request.param.removesuffix("-default")))).eval()
    for index, block in enumerate(model.wav2vec2_conformer.encoder.layers, start=1):
        block.conv.batchnorm.running_mean.fill_(0.25 * index)
        block.conv.batchnorm.running_var.fill_(1.5 * index)
        block.conv.batchnorm.num_batches_tracked.fill_(index)
    previous_names = {
        "mlp_before": "ffn1", "mlp_before_layernorm": "ffn1_layer_norm", "mlp": "ffn2", "mlp_layernorm": "ffn2_layer_norm",
        "up": "intermediate_dense", "down": "output_dense", "relative_k_proj": "linear_pos",
        "conv": "conv_module", "up_conv": "pointwise_conv1", "down_conv": "pointwise_conv2", "depth_conv": "depthwise_conv",
        "batchnorm": "batch_norm", "bias_u": "pos_bias_u", "bias_v": "pos_bias_v",
    }
    weights = {}
    for name, value in model.state_dict().items():
        if ".encoder.layers." in name:
            name = name.replace(".conv.layernorm.", ".conv.layer_norm.")
            name = ".".join(previous_names.get(part, part) for part in name.split("."))
        weights[name] = value
    if request.param == "rotary-default":
        weights.pop(ROTARY_KEY)
    elif request.param == "rotary":
        frequencies = model.wav2vec2_conformer.encoder.rotary_emb.inv_freq
        frequencies.copy_(torch.tensor([1.0, 0.28175, 0.07312, 0.01234]))
        weights.pop(ROTARY_KEY)
        weights[LEGACY_ROTARY_KEY] = frequencies
    model.save(tmp_path, state_dict=weights)
    return model


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_ctc_round_trip(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quant.fallback = None
    model = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(model) is Wav2Vec2ConformerCTCQModel
    if checkpoint.config.position_mode == "rotary":
        frequencies = checkpoint.state_dict()[ROTARY_KEY]
        dense = GPTQModel.load(tmp_path, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
        torch.testing.assert_close(dense.model.state_dict()[ROTARY_KEY], frequencies, rtol=0, atol=0)
        del dense
    assert model.processor.tokenizer.encode("A B") == [4, 6, 5]
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output_path = tmp_path / "packed"
    model.save(output_path)
    packed = GPTQModel.load(output_path, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    encoder = packed.model.wav2vec2_conformer.encoder
    if checkpoint.config.position_mode == "rotary":
        saved = load_file(output_path / "model.safetensors")
        torch.testing.assert_close(saved[ROTARY_KEY], frequencies, rtol=0, atol=0)
        torch.testing.assert_close(encoder.rotary_emb.inv_freq, frequencies, rtol=0, atol=0)
    assert all(sum(hasattr(module, "qweight") for module in block.modules()) == 8 for block in encoder.layers)
    for actual, expected in zip(encoder.layers, checkpoint.wav2vec2_conformer.encoder.layers, strict=True):
        assert actual.conv.state_dict().keys() == expected.conv.state_dict().keys()
        for name, value in actual.conv.state_dict().items():
            torch.testing.assert_close(value, expected.conv.state_dict()[name].to(value))
    batch = packed.processor(waveforms(), sampling_rate=16000)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert output.sequences.shape == (2, 39)
    assert torch.isfinite(output.logits).all()
    assert len(packed.processor.batch_decode(output.sequences)) == 2


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@torch.no_grad()
def test_standalone_conformer_features(tmp_path, checkpoint, method):
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["architectures"] = ["Wav2Vec2ConformerModel"]
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="does not support"):
        GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), attn=Flash2Attn())
    dense = GPTQModel.load(
        tmp_path, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn(),
    )
    assert dense.attn is ATTN.EAGER
    assert type(dense) is Wav2Vec2ConformerEncoderQModel
    inputs = dense.processor(waveforms(), sampling_rate=16000)
    expected = checkpoint.wav2vec2_conformer(**inputs)
    actual = dense(**inputs)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.extract_features, expected.extract_features)

    projections = {
        "mlp_before.up", "mlp_before.down", "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
        "mlp.up", "mlp.down",
    }
    plan = dense.module_plan()
    for block in dense.model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in block.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == projections
        assert dense.awq_fold_declarations(block) == []

    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "attn": SDPAttn()}
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=PlacementConfig(device="cpu"), **options)
    assert type(packed) is Wav2Vec2ConformerEncoderQModel
    assert packed.attn is model.attn is ATTN.SDPA
    for block in packed.model.encoder.layers:
        assert {name for name, layer in block.named_modules() if hasattr(layer, "qweight")} == projections
    if checkpoint.config.position_mode == "rotary":
        torch.testing.assert_close(packed.model.encoder.rotary_emb.inv_freq, checkpoint.state_dict()[ROTARY_KEY], rtol=0, atol=0)
    original = checkpoint.wav2vec2_conformer.state_dict()
    for name, tensor in packed.model.state_dict().items():
        if ".conv.batchnorm." in name or ".relative_k_proj." in name:
            torch.testing.assert_close(tensor, original[name].to(tensor), rtol=0, atol=0)
    batch = packed.processor(waveforms(), sampling_rate=16000).to(dtype=torch.bfloat16)
    before = model(**batch)
    after = packed(**batch)
    assert torch.isfinite(after.last_hidden_state).all()
    torch.testing.assert_close(after.last_hidden_state, before.last_hidden_state, atol=0, rtol=0)
    torch.testing.assert_close(after.extract_features, before.extract_features, atol=0, rtol=0)


@pytest.mark.parametrize(("mode", "method"), [("relative", GPTQConfig), ("rotary", AWQConfig)])
@pytest.mark.parametrize("architecture", [
    "Wav2Vec2ConformerForSequenceClassification",
    "Wav2Vec2ConformerForAudioFrameClassification",
    "Wav2Vec2ConformerForXVector",
])
def test_conformer_classifier(tmp_path, mode, method, architecture):
    transformers = pytest.importorskip("transformers")
    options = settings(mode, architectures=[architecture], num_labels=3,
                       classifier_proj_size=16, use_weighted_layer_sum=mode == "rotary")
    speaker = architecture == "Wav2Vec2ConformerForXVector"
    if speaker:
        options.update(tdnn_dim=(12, 16), tdnn_kernel=(3, 3), tdnn_dilation=(1, 2), xvector_output_dim=8)
    reference = getattr(transformers, architecture)(
        transformers.Wav2Vec2ConformerConfig(**options),
    ).eval()
    reference.save_pretrained(tmp_path)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    cpu = PlacementConfig(device="cpu")
    dense = GPTQModel.load(tmp_path, placement=cpu, dtypes=DtypeConfig(compute=torch.float32), attn=EagerAttn())
    inputs = dense.processor(waveforms(), sampling_rate=16000)
    fields = ("logits", "embeddings") if speaker else ("logits",)
    actual, expected = dense(**inputs), reference(**inputs)
    for field in fields:
        torch.testing.assert_close(actual[field], expected[field], atol=1e-5, rtol=1e-5)
    quant = method(bits=4, group_size=16, placement=cpu, offload=OffloadConfig(enabled=False), fallback=None)
    load = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH, "attn": SDPAttn()}
    model = GPTQModel.load(tmp_path, quantization=quant, **load)
    rows = [model.processor(signal, sampling_rate=16000) for signal in waveforms()]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    model.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **load)
    for block in packed.model.wav2vec2_conformer.encoder.layers:
        assert sum(hasattr(layer, "qweight") for layer in block.modules()) == 8
        assert packed.awq_fold_declarations(block) == []
    if reference.config.use_weighted_layer_sum:
        weights = packed.model.layer_weights
        torch.testing.assert_close(weights, reference.layer_weights.to(weights), atol=0, rtol=0)
    for name in ("projector", "classifier") if not architecture.endswith("FrameClassification") else ("classifier",):
        head = getattr(packed.model, name)
        torch.testing.assert_close(head.weight, getattr(reference, name).weight.to(head.weight), atol=0, rtol=0)
    batch = packed.processor(waveforms(), sampling_rate=16000).to(dtype=torch.bfloat16)
    restored, original = packed(**batch), model(**batch)
    for field in fields:
        torch.testing.assert_close(restored[field], original[field], atol=0, rtol=0)


@pytest.mark.parametrize(("architecture", "expected"), [
    ("Wav2Vec2ConformerForSequenceClassification", Wav2Vec2ConformerClassificationQModel),
    ("Wav2Vec2ConformerForAudioFrameClassification", Wav2Vec2ConformerFrameQModel),
    ("Wav2Vec2ConformerForXVector", Wav2Vec2ConformerXVectorQModel),
])
def test_conformer_classifier_plan(architecture, expected):
    definition = wav2vec2_conformer_definition([architecture])
    assert definition is expected
    assert definition.require_load_tokenizer is False
    assert definition.module_tree == Wav2Vec2ConformerCTCQModel.module_tree
    assert definition.lm_head == "classifier"
