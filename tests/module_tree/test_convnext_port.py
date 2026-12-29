# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.convnext import ConvNextQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.convnext.checkpoint import checkpoint_key
from gptqmodel.models.ports.convnext.configuration import ConvNextConfig
from gptqmodel.models.ports.convnext.modeling import ConvNextForImageClassification
from gptqmodel.models.ports.convnext.processing import ConvNextImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "convnext"
_TINY = {"image_size": 64, "hidden_sizes": [32, 32, 64, 64], "num_labels": 5}
_TARGETS = {"mlp.up", "mlp.down"}


def test_convnext_released_layout_and_plan():
    with torch.device("meta"):
        model = ConvNextForImageClassification(ConvNextConfig.load(_RELEASE))
    assert len(model.state_dict()) == 182
    assert model.classifier.weight.shape == (1000, 768)
    assert len(model.encoder.layers) == 18
    plan = ModulePlan.from_tree(ConvNextQModel.module_tree)
    for index, layer in enumerate(model.encoder.layers):
        linear = {name for name, mod in layer.named_modules() if isinstance(mod, torch.nn.Linear)}
        assert linear == _TARGETS
        assert all(plan.find(name).quantize for name in linear)
        assert layer.dwconv.groups == layer.dwconv.in_channels
        assert isinstance(layer.downsampling_layer, torch.nn.Sequential) == (index in {3, 6, 15})
    with pytest.raises(ValueError, match="depths"):
        ConvNextConfig(depths=[3, 3, 27, 3])


def test_convnext_crops_resized_short_edge():
    image = torch.arange(3 * 128 * 211).reshape(3, 128, 211).byte()
    processor = ConvNextImageProcessor.load(_RELEASE)
    assert processor.size.shortest_edge == 256
    pixels = processor(image, return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 224, 224)
    assert torch.isfinite(pixels).all()


@torch.inference_mode()
def test_convnext_reference_including_partial_patches():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.ConvNextForImageClassification(oracle.ConvNextConfig(**opts)).eval()
    native = ConvNextForImageClassification(ConvNextConfig(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    for width in (64, 81):
        pixels = torch.linspace(0, 1, 3 * 64 * width).reshape(1, 3, 64, width)
        actual = native(pixels, output_hidden_states=True)
        expected = reference(pixels, output_hidden_states=True)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_convnext_packed_reload(tmp_path, method):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = ConvNextForImageClassification(ConvNextConfig(**_TINY)).eval()
    state = model.state_dict()
    for source, target in (
        ("stages.2.downsampling_layer.1.weight", "layers.6.downsampling_layer.1.weight"),
        ("stages.3.layers.2.pwconv2.weight", "layers.17.mlp.down.weight"),
    ):
        state["convnext.encoder." + source] = state.pop("encoder." + target)
    model.save(src, state_dict=state)
    ConvNextImageProcessor.load(_RELEASE, size=72, crop_size=64).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, device="cpu", fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quant=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), device="cpu", **options)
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
        torch.testing.assert_close(loaded(**pixels).logits, wrapper(**pixels).logits, atol=0, rtol=0)
