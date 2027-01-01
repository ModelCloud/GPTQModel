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
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.mobilevit import (
    MobileViTFeaturesQModel,
    MobileViTQModel,
    MobileViTSegmentationQModel,
    mobilevit_definition,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.mobilevit.checkpoint import checkpoint_key
from gptqmodel.models.ports.mobilevit.configuration import MobileViTConfig
from gptqmodel.models.ports.mobilevit.modeling import (
    MobileViTForImageClassification,
    MobileViTForSemanticSegmentation,
    MobileViTModel,
)
from gptqmodel.models.ports.mobilevit.processing import MobileViTImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "mobilevit"
_TINY = {
    "image_size": 64, "hidden_sizes": [32, 32, 32], "neck_hidden_sizes": [8, 8, 16, 16, 24, 32, 64],
    "num_labels": 5, "expand_ratio": 2.0, "mlp_ratio": 2.0,
}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_mobilevit_released_layout_and_plan():
    config = MobileViTConfig.load(_RELEASE)
    with torch.device("meta"):
        model = MobileViTForImageClassification(config)
    assert len(model.state_dict()) == 347
    assert model.classifier.weight.shape == (1000, 320)
    assert [len(stage.encoder.layers) for stage in model.stages[2:]] == [2, 4, 3]
    plan = ModulePlan.from_tree(MobileViTQModel.module_tree)
    for layer in model.stages[4].encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _TARGETS
    with pytest.raises(ValueError, match="stride 32"):
        MobileViTConfig(output_stride=16)


def test_mobilevit_standalone_release():
    from gptqmodel.models.ports.native.auto import MODEL_MAPPING

    assert MODEL_MAPPING["mobilevit"] is MobileViTModel
    assert mobilevit_definition(["MobileViTModel"]) is MobileViTFeaturesQModel
    assert mobilevit_definition([]) is MobileViTQModel
    with pytest.raises(ValueError, match="architecture"):
        mobilevit_definition(["MobileViTModel", "MobileViTForImageClassification"])
    with torch.device("meta"):
        model = MobileViTModel(MobileViTConfig.load(_RELEASE))
    # apple/mobilevit-xx-small@6703997f9e940e312a04b8b7c26463d631c0d1f8, excluding the two classifier tensors.
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(shapes) == 345
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "400e4335611b6d914e5724185a997a8d9787bcbd8048296539ea027a103ff5ae"
    )


def test_mobilevit_segmentation_released_layout_and_plan():
    config = MobileViTConfig.load(_RELEASE / "segmentation")
    assert mobilevit_definition(config.architectures) is MobileViTSegmentationQModel
    with torch.device("meta"):
        model = MobileViTForSemanticSegmentation(config)
    assert len(model.state_dict()) == 377
    assert model.segmentation_head.classifier[0].weight.shape == (21, 256, 1, 1)
    assert model.stages[-1].downsampling_layer.conv_3x3[0].stride == (1, 1)
    assert [op[0].dilation for op in model.segmentation_head.aspp.convs[1:4]] == [(6, 6), (12, 12), (18, 18)]
    plan = ModulePlan.from_tree(MobileViTSegmentationQModel.module_tree)
    for layer in model.stages[4].encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _TARGETS
    with pytest.raises(ValueError, match="stride 16"):
        MobileViTConfig(architectures=["MobileViTForSemanticSegmentation"], output_stride=32)
    with pytest.raises(ValueError, match="architecture"):
        mobilevit_definition(["MobileViTForSemanticSegmentation", "MobileViTForImageClassification"])


@pytest.mark.parametrize("setting", ["do_flip_channel_order", "do_flip_channels"])
def test_mobilevit_channel_order_override(setting, tmp_path):
    processor = MobileViTImageProcessor(do_resize=False, do_center_crop=False, **{setting: False})
    processor.save(tmp_path)
    loaded = MobileViTImageProcessor.load(tmp_path)
    red = torch.zeros(3, 8, 8, dtype=torch.uint8)
    red[0] = 255
    rgb = red.float().unsqueeze(0) / 255
    flipped = loaded(red, do_flip_channel_order=True, return_tensors="pt").pixel_values
    torch.testing.assert_close(flipped, rgb.flip(1))
    torch.testing.assert_close(loaded(red, return_tensors="pt").pixel_values, rgb)


def test_mobilevit_channel_order_and_scale():
    red = torch.zeros(3, 288, 300, dtype=torch.uint8)
    red[0] = 255
    pixels = MobileViTImageProcessor.load(_RELEASE)(red, return_tensors="pt").pixel_values
    expected = torch.zeros(1, 3, 256, 256)
    expected[:, 2] = 1
    torch.testing.assert_close(pixels, expected, atol=0, rtol=0)


@torch.inference_mode()
@pytest.mark.parametrize("model_class", [MobileViTForImageClassification, MobileViTForSemanticSegmentation, MobileViTModel])
def test_mobilevit_reference_including_partial_patches(model_class):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    if model_class is MobileViTForSemanticSegmentation:
        opts.update(architectures=["MobileViTForSemanticSegmentation"], output_stride=16, aspp_out_channels=16)
    reference = getattr(oracle, model_class.__name__)(oracle.MobileViTConfig(**opts)).eval()
    native = model_class(MobileViTConfig(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    for width in (64, 81):
        pixels = torch.linspace(0, 1, 3 * 64 * width).reshape(1, 3, 64, width)
        actual = native(pixels, output_hidden_states=True)
        expected = reference(pixels, output_hidden_states=True)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=1e-5, atol=1e-6)
        if model_class is MobileViTModel:
            torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(actual.pooler_output, expected.pooler_output, rtol=1e-5, atol=1e-6)
        else:
            torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_class", [MobileViTForImageClassification, MobileViTForSemanticSegmentation, MobileViTModel])
def test_mobilevit_packed_reload(tmp_path, method, model_class):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        if model_class is MobileViTForSemanticSegmentation:
            config = MobileViTConfig(
                **_TINY, architectures=["MobileViTForSemanticSegmentation"], output_stride=16, aspp_out_channels=16
            )
            model = MobileViTForSemanticSegmentation(config).eval()
        else:
            model = MobileViTForImageClassification(MobileViTConfig(**_TINY)).eval()
    model.save(src)
    if model_class is MobileViTModel:
        # Select features from a classifier checkpoint, including its unused head.
        path = src / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "architectures": ["MobileViTModel"]}))
    MobileViTImageProcessor.load(_RELEASE, size=72, crop_size=64).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    targets = {
        f"stages.4.encoder.layers.{i}.{name}" for i in range(3) for name in _TARGETS
    }
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == targets
    assert type(loaded.model) is model_class
    restored = loaded.model.state_dict()
    if model_class is MobileViTModel:
        assert not any(k.startswith("classifier.") for k in restored)
        assert loaded.awq_fold_declarations(loaded.model.stages[4].encoder.layers[0]) == []
    for key, value in model.state_dict().items():
        if model_class is MobileViTModel and key.startswith("classifier."):
            continue
        if key.removesuffix(".weight") not in targets:
            expected = value.bfloat16() if value.is_floating_point() else value
            torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        torch.testing.assert_close(dict(loaded(**pixels)), dict(wrapper(**pixels)), atol=0, rtol=0)
        if model_class is MobileViTModel:
            grid, pooled = loaded(**pixels, return_dict=False)
            assert grid.shape == (1, 64, 2, 2)
            torch.testing.assert_close(pooled, grid.mean((-2, -1)), atol=0, rtol=0)
        if model_class is MobileViTForSemanticSegmentation:
            assert isinstance(loaded.model, MobileViTForSemanticSegmentation)
            output = loaded(**pixels)
            assert output.logits.shape == (1, 5, 4, 4)
            mask, = loaded.processor.post_process_semantic_segmentation(output, [(56, 70)])
            assert mask.shape == (56, 70)
