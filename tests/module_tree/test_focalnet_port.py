# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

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
    PlacementConfig,
)
from gptqmodel.models.definitions.focalnet import FocalNetQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.dinov2.processing import Dinov2ImageProcessor
from gptqmodel.models.ports.focalnet.checkpoint import checkpoint_key
from gptqmodel.models.ports.focalnet.configuration import FocalNetConfig
from gptqmodel.models.ports.focalnet.modeling import (
    FocalNetBackbone,
    FocalNetForImageClassification,
    FocalNetForMaskedImageModeling,
    FocalNetModel,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "focalnet"
_TINY = {"image_size": 64, "embed_dim": 32, "hidden_sizes": [64, 128, 256, 256], "num_labels": 5}
_TARGETS = {"mlp.up", "mlp.down", "modulation.projection_out"}


def test_focalnet_released_layout_and_plan():
    with torch.device("meta"):
        model = FocalNetForImageClassification(FocalNetConfig.load(_RELEASE))
        features = FocalNetModel(FocalNetConfig.load(_RELEASE))
    assert model.state_dict().keys() - features.state_dict().keys() == {"classifier.weight", "classifier.bias"}
    # Translated encoder tensors in microsoft/focalnet-tiny@20d638e48e9b0f915874420a937b55f0a104f85c.
    shapes = {key: list(value.shape) for key, value in features.state_dict().items()}
    assert len(shapes) == 210
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "9483f98d6b6e26192cd111ff49811fa5b0c97c51520f00f42be4beb9367a69eb"
    )
    assert len(model.state_dict()) == 212
    assert model.classifier.weight.shape == (1000, 768)
    assert len(model.encoder.layers) == 12
    plan = ModulePlan.from_tree(FocalNetQModel.module_tree)
    for index, layer in enumerate(model.encoder.layers):
        linear = {name for name, mod in layer.named_modules() if isinstance(mod, torch.nn.Linear)}
        assert linear == _TARGETS | {"modulation.projection_in"}
        assert {name for name in linear if plan.find(name).quantize} == _TARGETS
        assert layer.modulation.projection_in.out_features == 2 * layer.modulation.width + 3
        assert isinstance(layer.downsample, torch.nn.Identity) == (index not in {1, 3, 9})
    with pytest.raises(ValueError, match="depths"):
        FocalNetConfig(depths=[2, 2, 18, 2])


@torch.inference_mode()
def test_focalnet_reference_including_partial_patches():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    image = torch.arange(3 * 128 * 211).reshape(3, 128, 211).byte()
    processor = Dinov2ImageProcessor.load(_RELEASE)
    reference_processor = oracle.BitImageProcessor.from_pretrained(_RELEASE)
    torch.testing.assert_close(
        processor(image, return_tensors="pt").pixel_values,
        reference_processor(image, return_tensors="pt").pixel_values, rtol=0, atol=0,
    )
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.FocalNetForImageClassification(oracle.FocalNetConfig(**opts)).eval()
    native = FocalNetForImageClassification(FocalNetConfig(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    features = FocalNetModel(FocalNetConfig(**opts)).eval()
    features.load_state_dict({checkpoint_key(k): v for k, v in reference.focalnet.state_dict().items()}, strict=True)
    for width in (64, 81):
        pixels = torch.linspace(0, 1, 3 * 64 * width).reshape(1, 3, 64, width)
        actual = native(pixels, output_hidden_states=True)
        expected = reference(pixels, output_hidden_states=True)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
        encoded = features(pixels, output_hidden_states=True)
        oracle_output = reference.focalnet(pixels, output_hidden_states=True)
        for key in ("last_hidden_state", "pooler_output", "hidden_states", "reshaped_hidden_states"):
            torch.testing.assert_close(encoded[key], oracle_output[key], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(features(pixels, return_dict=False), (encoded.last_hidden_state, encoded.pooler_output))


def test_focalnet_feature_dispatch(tmp_path):
    from gptqmodel.models.ports.native.auto import MODEL_MAPPING

    assert MODEL_MAPPING["focalnet"] is FocalNetModel
    classifier = FocalNetForImageClassification(FocalNetConfig(**_TINY)).eval()
    classifier.save(tmp_path, state_dict={
        k if k.startswith("classifier.") else "focalnet." + k: v for k, v in classifier.state_dict().items()
    })
    Dinov2ImageProcessor.load(_RELEASE).save(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "architectures": ["FocalNetModel"]}))
    wrapper = GPTQModel.load(
        tmp_path, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float32),
    )
    assert type(wrapper.model) is FocalNetModel
    assert not hasattr(wrapper.model, "classifier")
    pixels = torch.randn(2, 3, 64, 81)
    with torch.inference_mode():
        output = wrapper(pixel_values=pixels)
        assert output.last_hidden_state.shape == (2, 6, 256)
        torch.testing.assert_close(classifier.classifier(output.pooler_output), classifier(pixels).logits)
    with pytest.raises(ValueError, match="FocalNetModel"):
        FocalNetConfig(architectures=["FocalNetForSemanticSegmentation"])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls", [FocalNetBackbone, FocalNetForImageClassification, FocalNetForMaskedImageModeling, FocalNetModel])
def test_focalnet_packed_reload(tmp_path, method, model_cls):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = model_cls(FocalNetConfig(**_TINY)).eval()
    state = model.state_dict()
    for source, target in (
        ("stages.2.downsample.projection.weight", "layers.9.downsample.projection.weight"),
        ("stages.3.layers.1.mlp.fc2.weight", "layers.11.mlp.down.weight"),
    ):
        state["focalnet.encoder." + source] = state.pop("encoder." + target)
    model.save(src, state_dict=state)
    Dinov2ImageProcessor.load(_RELEASE, size=72, crop_size=64).save(src)
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    assert type(loaded.model) is model_cls
    targets = {
        f"encoder.layers.{i}.{name}" for i in range(12) for name in _TARGETS
    }
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == targets
    restored = loaded.model.state_dict()
    for key, value in model.state_dict().items():
        if key.removesuffix(".weight") not in targets:
            expected = value.bfloat16() if value.is_floating_point() else value
            torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        if model_cls is FocalNetForMaskedImageModeling:
            pixels = dict(pixels, bool_masked_pos=torch.arange(256)[None] % 3 == 0)
        torch.testing.assert_close(dict(loaded(**pixels)), dict(wrapper(**pixels)), atol=0, rtol=0)


@torch.inference_mode()
def test_focalnet_masked_reconstruction():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    ref = oracle.FocalNetForMaskedImageModeling(oracle.FocalNetConfig(**_TINY)).eval()
    ref.focalnet.embeddings.mask_token.normal_()
    model = FocalNetForMaskedImageModeling(FocalNetConfig(**_TINY)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in ref.state_dict().items()})
    pixels = torch.randn(2, 3, 64, 64)
    mask = torch.arange(512).view(2, 256) % 3 == 0
    expected = ref(pixels, bool_masked_pos=mask, output_hidden_states=True)
    actual = model(pixels, bool_masked_pos=mask, output_hidden_states=True)
    torch.testing.assert_close(dict(actual), dict(expected))
    with pytest.raises(ValueError, match="boolean"):
        model(pixels, bool_masked_pos=mask[:, :-1])


@torch.inference_mode()
def test_focalnet_backbone_stage_selection():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = dict(_TINY, out_features=["stem", "stage2", "stage4"])
    ref = oracle.FocalNetBackbone(oracle.FocalNetConfig(**options)).eval()
    model = FocalNetBackbone(FocalNetConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in ref.state_dict().items()})
    pixels = torch.randn(2, 3, 64, 64)
    expected = ref(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.feature_maps, expected.feature_maps)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    assert model(pixels).hidden_states is None
