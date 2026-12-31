# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.videomae import VideoMAEQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.videomae.checkpoint import checkpoint_key
from gptqmodel.models.ports.videomae.configuration import VideoMAEConfig
from gptqmodel.models.ports.videomae.modeling import (
    VideoMAEForPreTraining,
    VideoMAEForVideoClassification,
    VideoMAEModel,
)
from gptqmodel.weight_loader import safe_open


_TINY = {
    "image_size": 16,
    "num_frames": 4,
    "patch_size": 4,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_labels": 5,
}
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_videomae_released_projection_plan():
    config = VideoMAEConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "videomae")
    with torch.device("meta"):
        model = VideoMAEForVideoClassification(config)
        features = VideoMAEModel(config)
    assert len(features.state_dict()) == 182
    assert set(features.state_dict()) == {key for key in model.state_dict() if key.startswith("videomae.")}
    assert len(model.state_dict()) == 186
    assert model.classifier.weight.shape == (400, 768)
    plan = ModulePlan.from_tree(VideoMAEQModel.module_tree)
    for layer in model.videomae.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}


@torch.inference_mode()
def test_videomae_classifier_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        reference = oracle.VideoMAEForVideoClassification(oracle.VideoMAEConfig(**opts)).eval()
    native = VideoMAEForVideoClassification(VideoMAEConfig(**opts)).eval()
    assert native.fc_norm.eps == reference.fc_norm.eps
    weights = {checkpoint_key(key): value for key, value in reference.state_dict().items()}
    native.load_state_dict(weights, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 4 * 3 * 16 * 16).reshape(2, 4, 3, 16, 16)
    inputs = {"pixel_values": pixels, "output_hidden_states": True, "output_attentions": True}
    actual, expected = native(**inputs), reference(**inputs)
    for field in ("logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="frame count"):
        native(pixels[:, :-1])


@pytest.mark.parametrize("mean_pooling", [True, False])
@torch.inference_mode()
def test_videomae_features(mean_pooling):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager", use_mean_pooling=mean_pooling)
    with torch.random.fork_rng():
        torch.manual_seed(54)
        reference = oracle.VideoMAEModel(oracle.VideoMAEConfig(**opts)).eval()
    native = VideoMAEModel(VideoMAEConfig(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 4 * 3 * 16 * 16).reshape(2, 4, 3, 16, 16)
    mask = torch.arange(32)[None] % 4 != torch.tensor([[0], [3]])
    for positions in (None, mask):
        inputs = {"pixel_values": pixels, "bool_masked_pos": positions, "output_attentions": True, "output_hidden_states": True}
        actual, expected = native(**inputs), reference(**inputs)
        for field in ("last_hidden_state", "hidden_states", "attentions"):
            torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(native(pixels, torch.zeros_like(mask), return_dict=False)[0], native(pixels).last_hidden_state)


@torch.inference_mode()
def test_videomae_classifier_as_features(tmp_path):
    classifier = VideoMAEForVideoClassification(VideoMAEConfig(**_TINY)).eval()
    classifier.save(tmp_path, save_original_format=False)
    config = tmp_path / "config.json"
    data = json.loads(config.read_text())
    data["architectures"] = ["VideoMAEModel"]
    config.write_text(json.dumps(data))
    features = VideoMAEModel.load(tmp_path, local_files_only=True, dtype=torch.float32).eval()
    torch.testing.assert_close(features.videomae.state_dict(), classifier.videomae.state_dict(), rtol=0, atol=0)
    clips = torch.zeros(2, 4, 3, 16, 16)
    hidden = features(clips).last_hidden_state
    assert hidden.shape == (2, 32, 32)
    torch.testing.assert_close(classifier.classifier(classifier.fc_norm(hidden.mean(1))), classifier(clips).logits)
    with pytest.raises(ValueError, match="visible"):
        features(clips, torch.ones((2, 32), dtype=torch.bool))


def test_pretraining_decoder_inventory():
    config = VideoMAEConfig.load(Path(__file__).parents[1] / "fixtures/ports/videomae/pretraining")
    with torch.device("meta"):
        model = VideoMAEForPreTraining(config)
    assert len(model.state_dict()) == 250
    assert model.decoder.prediction.weight.shape == (1536, 384)
    assert model.decoder.input_projection.weight.shape == (384, 768)
    assert model.videomae.final_layernorm.eps == 1e-12


_PRETRAIN = dict(**_TINY, decoder_hidden_size=24, decoder_num_attention_heads=3, decoder_intermediate_size=48,
                 decoder_num_hidden_layers=1, use_mean_pooling=False)


@torch.inference_mode()
def test_pretraining_masked_tubelet_order():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_PRETRAIN, attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(39)
        reference = oracle.VideoMAEForPreTraining(oracle.VideoMAEConfig(**opts)).eval()
    native = VideoMAEForPreTraining(VideoMAEConfig(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 4 * 3 * 16 * 16).reshape(2, 4, 3, 16, 16)
    mask = torch.arange(32)[None] % 4 != torch.tensor([[0], [3]])
    expected = reference(pixels, bool_masked_pos=mask)
    actual = native(pixels, bool_masked_pos=mask)
    assert actual.logits.shape == (2, 24, 96)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-6, rtol=2e-5)
    for bad in (mask.long(), mask[:, :-1], torch.ones_like(mask), torch.zeros_like(mask), None):
        with pytest.raises(ValueError):
            native(pixels, bool_masked_pos=bad)
    mask[0, 0] = True
    with pytest.raises(ValueError, match="same positive"):
        native(pixels, bool_masked_pos=mask)


@pytest.mark.parametrize("architecture,options", [
    (VideoMAEForVideoClassification, _TINY), (VideoMAEForPreTraining, _PRETRAIN), (VideoMAEModel, _TINY),
])
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_videomae_nested_checkpoint_and_packed_reload(tmp_path, recipe, architecture, options):
    source = tmp_path / "variants/base"
    dense = architecture(VideoMAEConfig(**options)).eval().bfloat16()
    state = dense.state_dict()
    for leaf in ("q", "v"):
        state[f"videomae.encoder.layer.0.attention.attention.{leaf}_bias"] = state.pop(
            f"videomae.encoder.layers.0.self_attn.{leaf}.bias"
        )
    state["videomae.encoder.layer.0.attention.attention.query.weight"] = state.pop(
        "videomae.encoder.layers.0.self_attn.q.weight"
    )
    dense.save(source, state_dict=state, save_original_format=False)
    direct = architecture.load(source, local_files_only=True, dtype=torch.bfloat16)
    torch.testing.assert_close(direct.state_dict(), dense.state_dict(), rtol=0, atol=0)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 16, "crop_size": 16}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    clips = torch.randint(0, 256, (5, 4, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in clips[:4]]
    if architecture is VideoMAEForPreTraining:
        for idx, row in enumerate(rows):
            row["bool_masked_pos"] = torch.arange(32)[None] % 4 != idx
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"videomae.encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(clips[-1], return_tensors="pt")
    if architecture is VideoMAEForPreTraining:
        inputs["bool_masked_pos"] = torch.arange(32)[None] % 2 == 0
    assert inputs.pixel_values.shape == (1, 4, 3, 16, 16)
    with torch.inference_mode():
        field = "last_hidden_state" if architecture is VideoMAEModel else "logits"
        torch.testing.assert_close(packed(**inputs)[field], working(**inputs)[field], atol=0, rtol=0)


@torch.inference_mode()
def test_videomae_single_sample_tubelets_require_unnormalized_loss():
    opts = dict(
        _TINY, image_size=2, num_frames=2, patch_size=1, tubelet_size=1,
        decoder_hidden_size=32, decoder_num_attention_heads=4,
        decoder_intermediate_size=64, decoder_num_hidden_layers=1,
    )
    with pytest.raises(ValueError, match="two samples per channel"):
        VideoMAEForPreTraining(VideoMAEConfig(**opts))
    model = VideoMAEForPreTraining(VideoMAEConfig(**opts, norm_pix_loss=False)).eval()
    output = model(torch.randn(1, 2, 3, 2, 2), torch.arange(8)[None] % 2 == 0)
    assert torch.isfinite(output.loss)


@pytest.mark.parametrize("architectures", [None, ["VideoMAEForVideoClassification"]])
@torch.inference_mode()
def test_videomae_classifier_without_mean_pooling(architectures):
    config = VideoMAEConfig(**_TINY, use_mean_pooling=False, architectures=architectures)
    model = VideoMAEForVideoClassification(config).eval()
    assert model.fc_norm is None
    pixels = torch.randn(2, 4, 3, 16, 16)
    expected = model.classifier(model.videomae(pixels)[:, 0])
    torch.testing.assert_close(model(pixels).logits, expected)
