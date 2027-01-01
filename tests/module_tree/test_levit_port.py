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
from gptqmodel.models.definitions.levit import LevitQModel, levit_definition
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.convnext.processing import ConvNextImageProcessor
from gptqmodel.models.ports.levit.checkpoint import checkpoint_key
from gptqmodel.models.ports.levit.configuration import LevitConfig
from gptqmodel.models.ports.levit.modeling import (
    LevitForImageClassification,
    LevitForImageClassificationWithTeacher,
    LevitModel,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "levit"
_TINY = {
    "image_size": 64,
    "hidden_sizes": [32, 64, 96],
    "num_attention_heads": [1, 2, 4],
    "key_dim": [8] * 3,
    "depths": [2, 3, 3],
    "num_labels": 5,
}
_TARGETS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def test_levit_released_layout_and_plan():
    config = LevitConfig.load(_RELEASE)
    with torch.device("meta"):
        model = LevitForImageClassificationWithTeacher(config)
        features = LevitModel(config)
        single = LevitForImageClassification(config)
    assert set(single.state_dict()) == {k for k in model.state_dict() if not k.startswith("classifier_distill.")}
    assert levit_definition(None) is LevitQModel
    payload = {"model_type": "levit", "architectures": ["LevitForImageClassification"]}
    assert local_model_loader_for_config(payload).model_class.endswith(".LevitForImageClassification")
    with pytest.raises(ValueError, match="Unsupported LeViT"):
        levit_definition(["LevitForImageClassification", "LevitModel"])
    assert set(features.state_dict()) == {k for k in model.state_dict() if not k.startswith("classifier")}
    assert len(model.state_dict()) == 336
    assert model.classifier.linear.weight.shape == (1000, 384)
    assert [len(stage.layers) for stage in model.stages] == [2, 3, 4]
    plan = ModulePlan.from_tree(LevitQModel.module_tree)
    for layer in model.stages[2].layers:
        linears = {key for key, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in linears if plan.find(name).quantize} == _TARGETS
    with pytest.raises(ValueError, match="depths"):
        LevitConfig(depths=[1, 2, 3])


@torch.inference_mode()
def test_levit_reference_crop_and_teacher_heads():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    processor = ConvNextImageProcessor.load(_RELEASE)
    reference_processor = oracle.LevitImageProcessor.from_pretrained(_RELEASE)
    image = torch.arange(3 * 190 * 325).reshape(3, 190, 325).byte()
    actual = processor(image, return_tensors="pt").pixel_values
    expected = reference_processor(image, return_tensors="pt").pixel_values
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.LevitForImageClassificationWithTeacher(oracle.LevitConfig(**opts)).eval()
    native = LevitForImageClassificationWithTeacher(LevitConfig(**opts)).eval()
    result = native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=False)
    assert not result.unexpected_keys
    assert all(k.endswith("attn_bias_idxs") for k in result.missing_keys)
    pixels = torch.randn(2, 3, 64, 64)
    actual = native(pixels)
    expected = reference(pixels)
    for key in ("logits", "cls_logits", "distillation_logits"):
        torch.testing.assert_close(actual[key], expected[key])
    with pytest.raises(ValueError, match="fixed-size"):
        native(pixels[..., :-1])


@torch.inference_mode()
def test_levit_reference_features():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.LevitModel(oracle.LevitConfig(**opts)).eval()
    native = LevitModel(LevitConfig(**opts)).eval()
    result = native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=False)
    assert not result.unexpected_keys
    assert all(k.endswith("attn_bias_idxs") for k in result.missing_keys)
    pixels = torch.randn(2, 3, 64, 64)
    actual = native(pixels, output_hidden_states=True)
    expected = reference(pixels, output_hidden_states=True)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(native(pixels, return_dict=False), (actual.last_hidden_state, actual.pooler_output))


@torch.inference_mode()
def test_levit_reference_single_classifier():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    reference = oracle.LevitForImageClassification(oracle.LevitConfig(**opts)).eval()
    native = LevitForImageClassification(LevitConfig(**opts)).eval()
    result = native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=False)
    assert not result.unexpected_keys
    assert all(k.endswith("attn_bias_idxs") for k in result.missing_keys)
    pixels = torch.randn(2, 3, 64, 64)
    actual = native(pixels, output_hidden_states=True)
    expected = reference(pixels, output_hidden_states=True)
    assert set(actual) == {"logits", "hidden_states"}
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(native(pixels, return_dict=False), (actual.logits,))


@pytest.mark.parametrize(
    "expected_class", [LevitForImageClassificationWithTeacher, LevitModel, LevitForImageClassification]
)
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_levit_packed_reload(tmp_path, method, expected_class):
    features = expected_class is LevitModel
    source_class = LevitForImageClassificationWithTeacher if features else expected_class
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        model = source_class(LevitConfig(**_TINY)).eval()
    model.save(src)
    if features:
        model.config.architectures = ["LevitModel"]
        model.config.save(src)
    ConvNextImageProcessor.load(_RELEASE, size=72, crop_size=64).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    assert isinstance(wrapper.model, expected_class)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    targets = {f"stages.2.layers.{i}.{name}" for i in range(3) for name in _TARGETS}
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == targets
    assert isinstance(loaded.model, expected_class)
    restored = loaded.model.state_dict()
    for key, value in model.state_dict().items():
        if features and key.startswith("classifier"):
            assert key not in restored
            continue
        if key.removesuffix(".weight") not in targets:
            expected = value.bfloat16() if value.is_floating_point() else value
            torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        torch.testing.assert_close(dict(loaded(**pixels)), dict(wrapper(**pixels)), atol=0, rtol=0)


@pytest.mark.parametrize("suffix", ["biases", "bias_idxs"])
def test_attn_bias_checkpoint_aliases(suffix):
    owner = f"stages.0.layers.0.self_attn.attn_{suffix}"
    assert checkpoint_key(f"levit.encoder.stages.0.layers.0.module.attention_{suffix}") == owner
    assert checkpoint_key(f"stages.0.layers.0.self_attn.attention_{suffix}") == owner
    assert checkpoint_key(owner) == owner
