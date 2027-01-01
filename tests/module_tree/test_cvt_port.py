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
from gptqmodel.models.definitions.cvt import CvtQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.convnext.processing import ConvNextImageProcessor
from gptqmodel.models.ports.cvt.checkpoint import checkpoint_key
from gptqmodel.models.ports.cvt.configuration import CvtConfig
from gptqmodel.models.ports.cvt.modeling import CvtForImageClassification, CvtModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "cvt"
_TINY = {
    "image_size": 64, "embed_dim": [16, 32, 64], "num_heads": [1, 2, 4],
    "depth": [1, 2, 3], "mlp_ratio": [2.0, 2.0, 2.0], "num_labels": 5,
}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_cvt_released_layout_and_plan():
    config = CvtConfig.load(_RELEASE)
    with torch.device("meta"):
        model = CvtForImageClassification(config)
    assert len(model.state_dict()) == 459
    assert model.classifier.weight.shape == (1000, 384)
    assert [len(stage.layers) for stage in model.stages] == [1, 2, 10]
    plan = ModulePlan.from_tree(CvtQModel.module_tree)
    for layer in model.stages[2].layers:
        linears = {key for key, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in linears if plan.find(name).quantize} == _TARGETS
    with pytest.raises(ValueError, match="depthwise"):
        CvtConfig(qkv_projection_method=["linear"] * 3)


@torch.inference_mode()
def test_cvt_reference_crop_and_rectangular_grids():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    processor = ConvNextImageProcessor.load(_RELEASE)
    reference_processor = oracle.ConvNextImageProcessor.from_pretrained(_RELEASE)
    image = torch.arange(3 * 190 * 325).reshape(3, 190, 325).byte()
    actual = processor(image, return_tensors="pt").pixel_values
    expected = reference_processor(image, return_tensors="pt").pixel_values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.CvtForImageClassification(oracle.CvtConfig(**opts)).eval()
    native = CvtForImageClassification(CvtConfig(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    features = CvtModel(CvtConfig(**opts)).eval()
    features.load_state_dict({checkpoint_key(k): v for k, v in reference.cvt.state_dict().items()}, strict=True)
    for width in (64, 80):
        pixels = torch.linspace(-1, 1, 3 * 64 * width).reshape(1, 3, 64, width)
        actual = native(pixels, output_hidden_states=True)
        expected = reference(pixels, output_hidden_states=True)
        output = features(pixels, output_hidden_states=True)
        encoder = reference.cvt(pixels, output_hidden_states=True)
        torch.testing.assert_close(output.last_hidden_state, encoder.last_hidden_state, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(output.cls_token_value, encoder.cls_token_value, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(output.hidden_states, encoder.hidden_states, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [CvtForImageClassification, CvtModel])
def test_cvt_packed_reload(tmp_path, method, architecture):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = architecture(CvtConfig(**_TINY)).eval()
    state = model.state_dict()
    if architecture is CvtModel:
        assert not any(name.startswith(("layernorm.", "classifier.")) for name in state)
        state["cvt.encoder.stages.2.cls_token"] = state.pop("stages.2.embedder.class_embedding")
    model.save(src, state_dict=state)
    ConvNextImageProcessor.load(_RELEASE, size=72, crop_size=64).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    assert type(loaded.model) is architecture
    targets = {
        f"stages.2.layers.{i}.{name}" for i in range(3) for name in _TARGETS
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
        actual = loaded(**pixels, output_hidden_states=True)
        expected = wrapper(**pixels, output_hidden_states=True)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, atol=0, rtol=0)
        if architecture is CvtModel:
            torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
            torch.testing.assert_close(actual.cls_token_value, expected.cls_token_value, atol=0, rtol=0)
        else:
            torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
