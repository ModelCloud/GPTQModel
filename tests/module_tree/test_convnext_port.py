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
from gptqmodel.models.definitions.convnext import ConvNextQModel, ConvNextV2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.convnext.checkpoint import checkpoint_key
from gptqmodel.models.ports.convnext.configuration import ConvNextConfig, ConvNextV2Config
from gptqmodel.models.ports.convnext.modeling import (
    ConvNextBackbone,
    ConvNextForImageClassification,
    ConvNextModel,
    ConvNextV2Backbone,
    ConvNextV2ForImageClassification,
    ConvNextV2Model,
    GlobalResponseNorm,
)
from gptqmodel.models.ports.convnext.processing import ConvNextImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_PORTS = Path(__file__).parents[1] / "fixtures" / "ports"
_VARIANTS = pytest.mark.parametrize(
    "config_cls,model_cls",
    [
        (ConvNextConfig, ConvNextForImageClassification),
        (ConvNextConfig, ConvNextModel),
        (ConvNextConfig, ConvNextBackbone),
        (ConvNextV2Config, ConvNextV2ForImageClassification),
        (ConvNextV2Config, ConvNextV2Model),
        (ConvNextV2Config, ConvNextV2Backbone),
    ],
    ids=["convnext", "features", "backbone", "convnextv2", "features-v2", "backbone-v2"],
)
_TINY = {"image_size": 64, "hidden_sizes": [32, 32, 64, 64], "num_labels": 5}
_TARGETS = {"mlp.up", "mlp.down"}


@_VARIANTS
def test_convnext_released_layout_and_plan(config_cls, model_cls):
    variant = ConvNextV2QModel if config_cls is ConvNextV2Config else ConvNextQModel
    with torch.device("meta"):
        model = model_cls(config_cls.load(_PORTS / config_cls.model_type))
    if model_cls in (ConvNextBackbone, ConvNextV2Backbone):
        assert len(model.state_dict()) == (198 if config_cls is ConvNextV2Config else 180)
        assert model.channels == [768]
    elif model_cls in (ConvNextModel, ConvNextV2Model):
        # The two Tiny checkpoint inventories without the classifier tensors.
        count, digest = {
            ConvNextModel: (180, "298ab9578a75b032070eac077350941b8e0353906eee89ed3d976c1ec26b5741"),
            ConvNextV2Model: (198, "0a18b00ba32f407b44860a9e28a671f707bd6dd28efa78f01058af45bfc92b80"),
        }[model_cls]
        shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
        assert len(shapes) == count
        assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == digest
    else:
        assert len(model.state_dict()) == (200 if config_cls is ConvNextV2Config else 182)
        assert model.classifier.weight.shape == (1000, 768)
    assert len(model.encoder.layers) == 18
    plan = ModulePlan.from_tree(variant.module_tree)
    for index, layer in enumerate(model.encoder.layers):
        linear = {name for name, mod in layer.named_modules() if isinstance(mod, torch.nn.Linear)}
        assert linear == _TARGETS
        assert all(plan.find(name).quantize for name in linear)
        if config_cls is ConvNextV2Config:
            assert layer.grn.weight.shape == (1, 1, 1, layer.mlp.up.out_features)
            assert not hasattr(layer, "layer_scale_parameter")
        assert layer.dwconv.groups == layer.dwconv.in_channels
        assert isinstance(layer.downsampling_layer, torch.nn.Sequential) == (index in {3, 6, 15})
    with pytest.raises(ValueError, match="depths"):
        config_cls(depths=[3, 3, 27, 3])


def test_convnextv2_global_response_uses_per_image_channel_norms():
    layer = GlobalResponseNorm(2)
    with torch.no_grad():
        layer.weight.fill_(1)
        layer.bias.fill_(0.5)
    tokens = torch.tensor([[[3., 0.], [4., 1.]], [[0., 0.], [0., 0.]]])
    # The first image has channel norms 5 and 1. The second image contributes no response.
    expected = tokens + 0.5
    expected[0] += tokens[0] * torch.tensor([5., 1.]) / (3 + 1e-6)
    torch.testing.assert_close(layer(tokens), expected)


@pytest.mark.parametrize("family", ["convnext", "convnextv2"])
def test_convnext_crops_resized_short_edge(family):
    image = torch.arange(3 * 128 * 211).reshape(3, 128, 211).byte()
    processor = ConvNextImageProcessor.load(_PORTS / family)
    assert processor.size.shortest_edge == 256
    pixels = processor(image, return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 224, 224)
    assert torch.isfinite(pixels).all()


@_VARIANTS
@torch.inference_mode()
def test_convnext_reference_including_partial_patches(config_cls, model_cls):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    if model_cls in (ConvNextBackbone, ConvNextV2Backbone):
        opts["out_indices"] = [0, 2, -1]
    reference = getattr(oracle, model_cls.__name__)(getattr(oracle, config_cls.__name__)(**opts)).eval()
    if config_cls is ConvNextV2Config:
        for name, parameter in reference.named_parameters():
            if ".grn." in name:
                parameter.uniform_(-0.5, 0.5)
    native = model_cls(config_cls(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    for width in (64, 81):
        pixels = torch.linspace(0, 1, 3 * 64 * width).reshape(1, 3, 64, width)
        actual = native(pixels, output_hidden_states=True)
        expected = reference(pixels, output_hidden_states=True)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=1e-5, atol=1e-6)
        if model_cls in (ConvNextBackbone, ConvNextV2Backbone):
            torch.testing.assert_close(actual.feature_maps, expected.feature_maps)
            torch.testing.assert_close(native(pixels, return_dict=False), (actual.feature_maps,))
        elif model_cls in (ConvNextModel, ConvNextV2Model):
            torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
            torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
            torch.testing.assert_close(native(pixels, return_dict=False), (actual.last_hidden_state, actual.pooler_output))
        else:
            torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@_VARIANTS
def test_convnext_packed_reload(tmp_path, method, config_cls, model_cls):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = model_cls(config_cls(**_TINY)).eval()
    state = model.state_dict()
    for source, target in (
        ("stages.2.downsampling_layer.1.weight", "layers.6.downsampling_layer.1.weight"),
        ("stages.3.layers.2.pwconv2.weight", "layers.17.mlp.down.weight"),
    ):
        state[config_cls.model_type + ".encoder." + source] = state.pop("encoder." + target)
    model.save(src, state_dict=state)
    ConvNextImageProcessor.load(_PORTS / config_cls.model_type, size=72, crop_size=64).save(src)
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    targets = {
        f"encoder.layers.{i}.{name}" for i in range(18) for name in _TARGETS
    }
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == targets
    assert type(loaded.model) is model_cls
    restored = loaded.model.state_dict()
    for key, value in model.state_dict().items():
        if key.removesuffix(".weight") not in targets:
            expected = value.bfloat16() if value.is_floating_point() else value
            torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        torch.testing.assert_close(dict(loaded(**pixels)), dict(wrapper(**pixels)), atol=0, rtol=0)


@pytest.mark.parametrize(
    "config_cls,classifier_cls,feature_cls",
    [
        (ConvNextConfig, ConvNextForImageClassification, ConvNextModel),
        (ConvNextV2Config, ConvNextV2ForImageClassification, ConvNextV2Model),
    ],
)
def test_convnext_feature_dispatch(tmp_path, caplog, config_cls, classifier_cls, feature_cls):
    from gptqmodel.models.ports.native.auto import MODEL_MAPPING

    assert MODEL_MAPPING[config_cls.model_type] is feature_cls
    classifier = classifier_cls(config_cls(**_TINY)).eval()
    if config_cls is ConvNextV2Config:
        for block in classifier.encoder.layers:
            assert not torch.count_nonzero(block.grn.weight)
            assert not torch.count_nonzero(block.grn.bias)
    classifier.save(tmp_path, state_dict={config_cls.model_type + "." + k: v for k, v in classifier.state_dict().items()})
    ConvNextImageProcessor.load(_PORTS / config_cls.model_type).save(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "architectures": [feature_cls.__name__]}))
    features = GPTQModel.load(
        tmp_path, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float32),
    )
    assert type(features.model) is feature_cls
    assert "classifier.weight" not in caplog.text
    assert "classifier.bias" not in caplog.text
    assert not hasattr(features.model, "classifier")
    image = torch.randn(2, 3, 64, 96)
    with torch.inference_mode():
        output = features(pixel_values=image)
        assert output.last_hidden_state.shape == (2, 64, 2, 3)
        torch.testing.assert_close(classifier.classifier(output.pooler_output), classifier(image).logits)


def test_convnext_rejects_mismatched_feature_architecture():
    with pytest.raises(ValueError, match="ConvNextForImageClassification"):
        ConvNextConfig(architectures=["ConvNextV2Model"])
    with pytest.raises(ValueError, match="ConvNextV2ForImageClassification"):
        ConvNextV2Config(architectures=["ConvNextModel"])


@pytest.mark.parametrize("side", [383, 384, 512])
def test_convnext_resize_preserves_edges_at_high_resolution(tmp_path, side):
    image = torch.zeros(3, 384, 768, dtype=torch.uint8)
    image[:, :, :128] = 255
    processor = ConvNextImageProcessor(size=side, do_rescale=False, do_normalize=False)
    processor.save(tmp_path)
    for candidate in (processor, ConvNextImageProcessor.load(tmp_path)):
        pixels = candidate(image, return_tensors="pt").pixel_values
        assert pixels.shape == (1, 3, side, side)
        assert (pixels[..., 0] == (255 if side >= 384 else 0)).all()
        assert (pixels[..., -1] == 0).all()


def test_convnext_backbone_selection():
    assert ConvNextConfig(out_features=["stem", "stage3"]).out_indices == [0, 3]
    for indices in ([], [2, 1], [1, -4], [5]):
        with pytest.raises(ValueError):
            ConvNextConfig(out_indices=indices)
    with pytest.raises(ValueError, match="disagree"):
        ConvNextConfig(out_indices=[2], out_features=["stage1"])
