# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
from gptqmodel.models.definitions.dinov3_convnext import DINOv3ConvNextBackboneQModel, DINOv3ConvNextQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.dinov3_convnext.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.dinov3_convnext.configuration import DINOv3ConvNextConfig
from gptqmodel.models.ports.dinov3_convnext.modeling import DINOv3ConvNextBackbone, DINOv3ConvNextModel
from gptqmodel.models.ports.dinov3_vit.processing import DINOv3ViTImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "dinov3_convnext"
_TINY = {"image_size": 64, "hidden_sizes": [32, 32, 64, 64]}
_TARGETS = {"mlp.up", "mlp.down"}


def test_dinov3_convnext_released_layout_and_plan():
    with torch.device("meta"):
        model = DINOv3ConvNextModel(DINOv3ConvNextConfig.load(_RELEASE))
    assert len(model.state_dict()) == 180
    assert model.layernorm.weight.shape == (768,)
    assert len(model.encoder.layers) == 18
    plan = ModulePlan.from_tree(DINOv3ConvNextQModel.module_tree)
    for index, layer in enumerate(model.encoder.layers):
        linear = {name for name, mod in layer.named_modules() if isinstance(mod, torch.nn.Linear)}
        assert linear == _TARGETS
        assert all(plan.find(name).quantize for name in linear)
        assert layer.dwconv.groups == layer.dwconv.in_channels
        assert isinstance(layer.downsampling_layer, torch.nn.Sequential) == (index in {3, 6, 15})
    with pytest.raises(ValueError, match="depths"):
        DINOv3ConvNextConfig(depths=[3, 3, 27, 3])


def test_dinov3_processor_and_checkpoint_keys():
    image = torch.arange(3 * 128 * 211).reshape(3, 128, 211).byte()
    processor = DINOv3ViTImageProcessor.load(_RELEASE)
    pixels = processor(image, return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 224, 224)
    assert torch.isfinite(pixels).all()
    assert checkpoint_key("stages.0.downsample_layers.0.bias") == "embeddings.patch_embeddings.bias"
    assert checkpoint_key("stages.1.layers.0.gamma") == "encoder.layers.3.layer_scale_parameter"
    assert checkpoint_key("layer_norm.weight") == "layernorm.weight"


@torch.inference_mode()
def test_dinov3_convnext_reference_including_partial_patches():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.DINOv3ConvNextModel(oracle.DINOv3ConvNextConfig(**opts)).eval()
    native = DINOv3ConvNextModel(DINOv3ConvNextConfig(**opts)).eval()
    native.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)
    for width in (64, 81):
        pixels = torch.linspace(0, 1, 3 * 64 * width).reshape(1, 3, 64, width)
        actual = native(pixels, output_hidden_states=True)
        expected = reference(pixels, output_hidden_states=True)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.last_hidden_state[:, 0], actual.pooler_output, rtol=0, atol=0)


@torch.inference_mode()
def test_dinov3_backbone_stage_selection_and_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = DINOv3ConvNextConfig(**_TINY, out_features=["stem", "stage2", "stage4"])
    native = DINOv3ConvNextBackbone(config).eval()
    reference = oracle.DINOv3ConvNextBackbone(oracle.DINOv3ConvNextConfig(**_TINY, out_indices=[0, 2, 4])).eval()
    native.load_state_dict(normalize_checkpoint_state(reference.state_dict()), strict=True)
    assert len(native.state_dict()) == 178
    assert native.channels == reference.channels == [3, 32, 64]
    pixels = torch.linspace(0, 1, 3 * 64 * 81).reshape(1, 3, 64, 81)
    expected = reference(pixels, output_hidden_states=True)
    actual = native(pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.feature_maps, expected.feature_maps)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    assert actual.feature_maps[0] is pixels
    assert native(pixels).hidden_states is None
    assert DINOv3ConvNextConfig(**_TINY).out_indices == [4]


@pytest.mark.parametrize("model_cls", [DINOv3ConvNextModel, DINOv3ConvNextBackbone])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_dinov3_convnext_packed_reload(tmp_path, method, model_cls):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = model_cls(DINOv3ConvNextConfig(**_TINY)).eval()
    state = model.state_dict()
    for source, target in (
        ("stages.2.downsample_layers.1.weight", "layers.6.downsampling_layer.1.weight"),
        ("stages.3.layers.2.pointwise_conv2.weight", "layers.17.mlp.down.weight"),
    ):
        state[source] = state.pop("encoder." + target)
    model.save(src, state_dict=state)
    DINOv3ViTImageProcessor.load(_RELEASE, size={"height": 64, "width": 64}).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    assert type(loaded.model) is model_cls
    if model_cls is DINOv3ConvNextBackbone:
        assert type(loaded) is DINOv3ConvNextBackboneQModel
        assert loaded.awq_fold_declarations(loaded.model.encoder.layers[0]) == []
    targets = {
        f"encoder.layers.{i}.{name}" for i in range(18) for name in _TARGETS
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
        if model_cls is DINOv3ConvNextBackbone:
            maps = loaded(**pixels).feature_maps
            assert len(maps) == 1 and maps[0].shape == (1, 64, 2, 2)
            torch.testing.assert_close(maps, wrapper(**pixels).feature_maps, atol=0, rtol=0)
            return
        features = loaded(**pixels).last_hidden_state
        assert features.shape == (1, 5, 64)
        assert features.isfinite().all()
        torch.testing.assert_close(features, wrapper(**pixels).last_hidden_state, atol=0, rtol=0)
