# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import (
    ATTN,
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.sew_d import SEWDCTCQModel, SEWDEncoderQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForCTC
from gptqmodel.models.ports.sew_d.checkpoint import checkpoint_key
from gptqmodel.models.ports.sew_d.configuration import SEWDConfig
from gptqmodel.models.ports.sew_d.modeling import SEWDForCTC, SEWDModel
from gptqmodel.models.ports.wav2vec2.processing import Wav2Vec2FeatureExtractor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


def tiny_settings(**overrides):
    return {
        "architectures": ["SEWDForCTC"], "vocab_size": 8, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "conv_dim": (8, 8), "conv_kernel": (5, 3),
        "conv_stride": (2, 2), "num_conv_pos_embeddings": 7, "num_conv_pos_embedding_groups": 4,
        "max_position_embeddings": 16, "position_buckets": 8, "layerdrop": 0.0,
        "attn_implementation": "eager", **overrides,
    }


def waveforms():
    return [torch.linspace(0, 12, 161).sin(), torch.linspace(0, 7, 105).cos()]


@pytest.mark.parametrize(("width", "depth", "position_kernel", "count", "digest"), [
    (384, 12, 31, 222, "95bfbf73b8e4f2ccb1101e86bf057732f2d0b92c6125af110094dd4466a18947"),
    (512, 24, 127, 412, "a60a6d99b9fa238048b5571ade832552df16b2109b0eccf5cd124f8c004a2d99"),
])
def test_released_tensor_inventory_and_branch_roles(width, depth, position_kernel, count, digest):
    cfg = SEWDConfig(
        hidden_size=width, num_hidden_layers=depth, intermediate_size=4 * width,
        num_attention_heads=width // 64, num_conv_pos_embeddings=position_kernel,
    )
    with torch.device("meta"):
        model = SEWDForCTC(cfg)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    assert ("sew_d.feature_projection.projection.weight" in shapes) == (width == 384)
    plan = ModulePlan.from_tree(SEWDCTCQModel.module_tree)
    for block in model.sew_d.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in block.state_dict()}
        specs = [plan.find(owner) for owner in owners]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        assert sum(spec.quantize for spec in specs) == 6
        assert SEWDCTCQModel.awq_fold_declarations(None, block) == []


@pytest.mark.parametrize("overrides", [
    {},
    {"share_att_key": False, "squeeze_factor": 4, "num_conv_pos_embeddings": 8, "position_buckets": -1,
     "conv_dim": (8, 32), "feat_extract_norm": "layer", "feature_layer_norm_eps": 3e-5},
    {"relative_attention": False, "norm_rel_ebd": "none", "pos_att_type": []},
])
@torch.no_grad()
def test_disentangled_attention_ctc_loss_and_partial_tail_match_reference(overrides):
    transformers = pytest.importorskip("transformers")
    options = tiny_settings(**overrides)
    with torch.random.fork_rng():
        torch.manual_seed(604)
        reference = transformers.SEWDForCTC(transformers.SEWDConfig(**options)).eval()
    native = SEWDForCTC(SEWDConfig(**options)).eval()
    native.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    if overrides.get("share_att_key") is False:
        plan = ModulePlan.from_tree(SEWDCTCQModel.module_tree)
        for name in ("self_attn.q_position", "self_attn.k_position"):
            assert not plan.find(name).quantize and "!" in plan.find(name).flags

    features = Wav2Vec2FeatureExtractor(return_attention_mask=True)(waveforms(), sampling_rate=16_000)
    mask_time = torch.zeros(2, 39, dtype=torch.bool)
    mask_time[:, 8] = True
    options = {
        "output_attentions": True, "output_hidden_states": True, "mask_time_indices": mask_time,
        "labels": torch.tensor([[4, 5, 6], [4, -100, -100]]),
    }
    actual = native(**features, **options)
    expected = reference(**features, **options)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    torch.testing.assert_close(actual.loss, expected.loss)

    squeeze = native.config.squeeze_factor
    saved_attention = actual.attentions[-1]
    valid_windows = (25 + squeeze - 1) // squeeze
    assert saved_attention.shape[-2:] == (39 // squeeze,) * 2
    assert torch.all(saved_attention[1, :, :, valid_windows - 1] > 0)
    assert saved_attention[1, :, :, valid_windows:].count_nonzero() == 0
    tail = 39 % squeeze
    torch.testing.assert_close(actual.logits[:, -tail:], native.lm_head.bias.expand(2, tail, -1))
    ids = expected.logits.argmax(-1).masked_fill(torch.arange(39) >= torch.tensor([[39], [25]]), 0)
    assert torch.equal(native.generate(**features, mask_time_indices=mask_time), ids)

    features.attention_mask[1].zero_()
    masked_native = native(**features, output_attentions=True)
    masked_reference = reference(**features, output_attentions=True)
    torch.testing.assert_close(masked_native.logits, masked_reference.logits)
    assert masked_native.attentions[-1][1].count_nonzero() == 0


_RELEASED_NAMES = {
    "sew_d.feature_projection.layernorm.weight": "sew_d.layer_norm.weight",
    "sew_d.feature_projection.projection.bias": "sew_d.feature_projection.bias",
    "sew_d.encoder.upsample.weight": "sew_d.encoder.upsample.projection.weight",
    "sew_d.encoder.position_embedding.relative_embedding.weight": "sew_d.encoder.encoder.rel_embeddings.weight",
    "sew_d.encoder.position_embedding.relative_layernorm.bias": "sew_d.encoder.encoder.LayerNorm.bias",
    "sew_d.encoder.layers.0.self_attn.q.weight": "sew_d.encoder.encoder.layer.0.attention.self.query_proj.weight",
}


@pytest.fixture
def checkpoint(tmp_path):
    directory = tmp_path / "speech" / "released"
    directory.mkdir(parents=True)
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "A": 4, "B": 5, "|": 6, "C": 7}
    (directory / "vocab.json").write_text(json.dumps(vocab))
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Wav2Vec2CTCTokenizer"}))
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(directory)
    with torch.random.fork_rng():
        torch.manual_seed(605)
        model = SEWDForCTC(SEWDConfig(**tiny_settings())).eval()
    released = {_RELEASED_NAMES.get(name, name): tensor for name, tensor in model.state_dict().items()}
    model.save(directory, state_dict=released)
    config = json.loads((directory / "config.json").read_text())
    config["auto_map"] = {"AutoModelForCTC": "unsupported.CheckpointCode"}
    (directory / "config.json").write_text(json.dumps(config))
    return model


def test_native_ctc_loads_published_relative_weights(tmp_path, checkpoint):
    restored, info = NativeForCTC.load(
        tmp_path, subfolder="speech/released", local_files_only=True,
        dtype=torch.float32, output_loading_info=True,
    )
    assert not any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    for name in _RELEASED_NAMES:
        torch.testing.assert_close(restored.get_parameter(name), checkpoint.get_parameter(name), atol=0, rtol=0)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_nested_quantization_replays_shared_position_inputs(tmp_path, checkpoint, method):
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True), fallback=None)
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH}
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="speech/released"), quantization=config, **options)
    assert type(wrapper) is SEWDCTCQModel
    features = wrapper.processor(waveforms(), sampling_rate=16_000)
    assert features.attention_mask.sum(-1).tolist() == [161, 105]
    assert wrapper.processor.batch_decode([[4, 4, 0, 4, 6, 5]]) == ["AA B"]
    assert wrapper.checkpoint_source.resolve_tensor_source(
        "sew_d.encoder.position_embedding.relative_embedding", "weight",
    )[0] == "sew_d.encoder.encoder.rel_embeddings.weight"
    assert wrapper.checkpoint_source.resolve_tensor_source(
        "sew_d.encoder.layers.0.self_attn.q", "weight",
    )[0] == "sew_d.encoder.encoder.layer.0.attention.self.query_proj.weight"

    rows = [wrapper.processor(signal, sampling_rate=16_000) for signal in waveforms()]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=2, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), **options)
    expected = {
        f"sew_d.encoder.layers.{index}.{name}" for index in range(2)
        for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down")
    }
    assert {name for name, mod in packed.model.named_modules() if isinstance(mod, BaseQuantLinear)} == expected
    for name in _RELEASED_NAMES.keys() - {"sew_d.encoder.layers.0.self_attn.q.weight"}:
        weight = packed.model.get_parameter(name)
        torch.testing.assert_close(weight, checkpoint.get_parameter(name).to(weight), atol=0, rtol=0)
    actual = packed.generate(**features, return_dict_in_generate=True)
    assert actual.sequences.shape == (2, 39)
    assert actual.sequences[1, 25:].count_nonzero() == 0
    assert torch.isfinite(actual.logits).all()
    assert packed.processor.batch_decode([[4, 4, 0, 4, 6, 5]]) == ["AA B"]


@pytest.mark.parametrize("prefix", ["", "sew_d."])
@torch.no_grad()
def test_standalone_encoder_resolves_disentangled_weights(tmp_path, prefix):
    config = SEWDConfig(**tiny_settings(architectures=["SEWDModel"], share_att_key=False))
    with torch.random.fork_rng():
        torch.manual_seed(606)
        encoder = SEWDModel(config).eval()
    names = {
        **_RELEASED_NAMES,
        "sew_d.encoder.layers.0.self_attn.q_position.weight": (
            "sew_d.encoder.encoder.layer.0.attention.self.pos_query_proj.weight"
        ),
        "sew_d.encoder.layers.0.self_attn.k_position.bias": (
            "sew_d.encoder.encoder.layer.0.attention.self.pos_key_proj.bias"
        ),
    }
    weights = {}
    for key, tensor in encoder.state_dict().items():
        source = names.get(f"sew_d.{key}", key).removeprefix("sew_d.")
        weights[prefix + source] = tensor
    encoder.save(tmp_path, state_dict=weights)
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    metadata = json.loads((tmp_path / "config.json").read_text())
    assert local_model_loader_for_config(metadata) is SEWDEncoderQModel.loader
    with pytest.raises(ValueError, match="does not support sdpa"):
        GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), attn=SDPAttn())
    loaded = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH, attn=EagerAttn())
    assert loaded.attn is ATTN.EAGER
    assert type(loaded) is SEWDEncoderQModel
    assert loaded.tokenizer is None
    torch.testing.assert_close(loaded.model.state_dict(), encoder.state_dict(), rtol=0, atol=0)
    inputs = loaded.processor(waveforms(), sampling_rate=16_000)
    features = loaded(**inputs)
    assert tuple(features.keys()) == ("last_hidden_state",)
    assert features.last_hidden_state.shape == (2, 39, 32)
    assert features.last_hidden_state[:, -1].count_nonzero() == 0
    torch.testing.assert_close(features.last_hidden_state, encoder(**inputs).last_hidden_state)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_standalone_encoder_round_trip(tmp_path, method):
    from .test_wav2vec2_encoder_port import check_encoder_round_trip

    config = SEWDConfig(**tiny_settings(architectures=["SEWDModel"], share_att_key=method is GPTQConfig))
    check_encoder_round_trip(tmp_path, method, SEWDModel, SEWDEncoderQModel, "sew_d", config)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_sewd_keyword_classification(tmp_path, method):
    from gptqmodel.models.ports.sew_d.modeling import SEWDForSequenceClassification

    config = SEWDConfig(**tiny_settings(architectures=["SEWDForSequenceClassification"], num_labels=3))
    model = SEWDForSequenceClassification(config).eval()
    model.save(tmp_path, state_dict={_RELEASED_NAMES.get(k, k): v for k, v in model.state_dict().items()})
    Wav2Vec2FeatureExtractor(return_attention_mask=True).save(tmp_path)
    placement = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=16, placement=placement, offload=OffloadConfig(enabled=False), fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, **options)
    features = wrapper.processor(waveforms(), sampling_rate=16_000)
    assert wrapper.tokenizer is None
    frames = model.projector(model.sew_d(**features).last_hidden_state)
    pooled = torch.stack([frames[0, :39].mean(0), frames[1, :25].mean(0)])
    torch.testing.assert_close(model(**features).logits, model.classifier(pooled))
    rows = [wrapper.processor(signal, sampling_rate=16_000) for signal in waveforms()]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=2, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    packed = GPTQModel.load(destination, placement=placement, **options)
    assert sum(isinstance(m, BaseQuantLinear) for m in packed.model.modules()) == 12
    for name in ("classifier", "projector"):
        for key, tensor in getattr(model, name).state_dict().items():
            actual = getattr(packed.model, name).state_dict()[key]
            torch.testing.assert_close(actual, tensor.to(actual), atol=0, rtol=0)
    features.input_values = features.input_values.bfloat16()
    logits = packed(**features).logits
    assert logits.shape == (2, 3)
    torch.testing.assert_close(logits, wrapper(**features).logits, atol=0, rtol=0)
