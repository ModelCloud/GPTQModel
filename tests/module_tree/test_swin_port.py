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
from gptqmodel.models.definitions.swin import SwinQModel
from gptqmodel.models.definitions.swinv2 import Swinv2QModel, swinv2_definition
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.swin.configuration import SwinConfig
from gptqmodel.models.ports.swin.modeling import SwinForImageClassification, SwinForMaskedImageModeling, SwinModel
from gptqmodel.models.ports.swin.processing import SwinImageProcessor
from gptqmodel.models.ports.swinv2.configuration import Swinv2Config
from gptqmodel.models.ports.swinv2.modeling import (
    Swinv2Backbone,
    Swinv2ForImageClassification,
    Swinv2ForMaskedImageModeling,
    Swinv2Model,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "swin"
_TINY = {"image_size": 64, "embed_dim": 8, "depths": [1, 2, 1, 2], "num_heads": [1, 2, 4, 8], "window_size": 2, "num_labels": 5}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


@pytest.mark.parametrize("model_cls, prefix", [
    (SwinForMaskedImageModeling, "swin"),
    (Swinv2ForMaskedImageModeling, "swinv2"),
])
@torch.inference_mode()
def test_simmim_patch_replacement_and_masked_loss(tmp_path, model_cls, prefix):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = getattr(oracle, model_cls.config_class.__name__)(**_TINY, attn_implementation="eager")
    reference = getattr(oracle, model_cls.__name__)(config).eval()
    getattr(reference, prefix).embeddings.mask_token.copy_(torch.linspace(-1, 1, 8))
    reference.save_pretrained(tmp_path)
    native = model_cls.load(tmp_path, local_files_only=True).eval()
    pixels = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64)
    mask = torch.arange(512).reshape(2, 256) % 3 == 0
    expected = reference(pixels, bool_masked_pos=mask)
    actual = native(pixels, bool_masked_pos=mask)
    torch.testing.assert_close(actual.reconstruction, expected.reconstruction)
    torch.testing.assert_close(actual.loss, expected.loss)
    assert native(pixels).loss is None
    assert native(pixels, bool_masked_pos=torch.zeros_like(mask)).loss == 0
    with pytest.raises(ValueError, match="boolean"):
        native(pixels, bool_masked_pos=mask[:, :-1])


def test_simmim_release():
    config = SwinConfig.load(_RELEASE / "simmim")
    with torch.device("meta"):
        model = SwinForMaskedImageModeling(config)
    assert model.decoder[0].weight.shape == (3072, 1024, 1, 1)
    assert model.encoder.patch_embedding.mask_token.shape == (1, 1, 128)
    assert len(model.state_dict()) == 450


def test_swin_released_layout_and_plan():
    config = SwinConfig.load(_RELEASE)
    with torch.device("meta"):
        model = SwinForImageClassification(config)
    layout = sorted((name, list(tensor.shape)) for name, tensor in model.state_dict().items())
    assert len(layout) == 233
    assert hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest() == (
        "2349cf5afbcb17e81b51a7f02e40b7150aa8321e79f9c4ffe846eb0fdefc843d"
    )
    plan = ModulePlan.from_tree(SwinQModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert paths - _TARGETS == {"self_attn", "input_layernorm", "pre_mlp_layernorm"}
        assert SwinQModel.awq_fold_declarations(None, layer) == []


def test_swinv2_released_layout_and_plan():
    config = Swinv2Config.load(_RELEASE.with_name("swinv2"))
    with torch.device("meta"):
        model = Swinv2ForImageClassification(config)
    layout = sorted((name, list(tensor.shape)) for name, tensor in model.state_dict().items())
    assert len(layout) == 245
    assert hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest() == (
        "ea35d85f562f975b8bb9df5dd2a804b79dd3b2f99056dccdc8cd3e4d1796750e"
    )
    plan = ModulePlan.from_tree(Swinv2QModel.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert paths - _TARGETS == {
            "self_attn", "self_attn.position_bias.up", "self_attn.position_bias.down",
            "post_self_attn_layernorm", "post_feedforward_layernorm",
        }
        assert Swinv2QModel.awq_fold_declarations(None, layer) == []


@pytest.mark.parametrize("model_cls", [SwinForImageClassification, Swinv2ForImageClassification])
@torch.inference_mode()
def test_swin_published_names_and_shifted_windows(tmp_path, model_cls):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = getattr(oracle, model_cls.config_class.__name__)(**_TINY, attn_implementation="eager")
    reference = getattr(oracle, model_cls.__name__)(config).eval()
    reference.save_pretrained(tmp_path)
    native, report = model_cls.load(tmp_path, local_files_only=True, output_loading_info=True)
    assert all(name.endswith(".relative_position_index") for name in report["missing_keys"])
    assert not report["unexpected_keys"]
    pixels = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64)
    torch.testing.assert_close(native(pixels).logits, reference(pixels).logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_swinv2_clipped_stage_windows_match_reference(tmp_path, dtype):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.Swinv2Config(
        image_size=32, embed_dim=8, depths=[2, 2, 2, 2], num_heads=[1, 2, 2, 4],
        window_size=2, num_labels=5, attn_implementation="eager",
    )
    reference = oracle.Swinv2ForImageClassification(config).eval()
    reference.save_pretrained(tmp_path)
    native, report = Swinv2ForImageClassification.load(tmp_path, local_files_only=True, output_loading_info=True)
    assert all(name.endswith(".relative_position_index") for name in report["missing_keys"])
    assert not report["unexpected_keys"]
    reference = reference.to(dtype).eval()
    native = native.to(dtype).eval()
    pixels = torch.linspace(-1, 1, 2 * 3 * 32 * 32).reshape(2, 3, 32, 32).to(dtype)
    logits = native(pixels).logits
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(logits, reference(pixels).logits, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("pretrained_window_sizes", [[2, 2, 2, 2], [4, 2, 4, 2]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_swinv2_pretrained_window_sizes_match_reference(tmp_path, pretrained_window_sizes, dtype):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.Swinv2Config(
        image_size=64, embed_dim=8, depths=[1, 1, 1, 1], num_heads=[1, 2, 2, 4],
        window_size=4, num_labels=5, pretrained_window_sizes=pretrained_window_sizes,
        attn_implementation="eager",
    )
    reference = oracle.Swinv2ForImageClassification(config).eval()
    reference.save_pretrained(tmp_path)
    native, report = Swinv2ForImageClassification.load(tmp_path, local_files_only=True, output_loading_info=True)
    assert all(name.endswith(".relative_position_index") for name in report["missing_keys"])
    assert not report["unexpected_keys"]
    reference = reference.to(dtype).eval()
    native = native.to(dtype).eval()
    pixels = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64).to(dtype)
    torch.testing.assert_close(native(pixels).logits, reference(pixels).logits, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_swinv2_backbone_stage_outputs(tmp_path):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = oracle.Swinv2Config(**_TINY, out_indices=[0, 2, 4], attn_implementation="eager")
    reference = oracle.Swinv2Backbone(config).eval()
    reference.save_pretrained(tmp_path)
    native, report = Swinv2Backbone.load(tmp_path, local_files_only=True, output_loading_info=True)
    assert not report["missing_keys"] and not report["unexpected_keys"]
    assert tuple(native.config.out_features) == ("stem", "stage2", "stage4")
    pixels = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64)
    inputs = {"pixel_values": pixels, "output_hidden_states": True, "output_attentions": True}
    expected = reference(**inputs)
    actual = native.eval()(**inputs)
    for field in ("feature_maps", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], atol=1e-5, rtol=1e-5)
    assert list(native(pixels)) == ["feature_maps"]
    with pytest.raises(ValueError, match="disagree"):
        Swinv2Config(out_indices=[1], out_features=["stage4"])


def test_swinv2_architecture_selection():
    assert swinv2_definition(None) is Swinv2QModel
    with pytest.raises(ValueError, match="Unsupported SwinV2"):
        swinv2_definition(["Swinv2ForMaskedImageModeling", "Swinv2Model"])


@pytest.mark.parametrize("model_cls", [
    SwinForImageClassification, Swinv2ForImageClassification, SwinForMaskedImageModeling,
    Swinv2ForMaskedImageModeling, SwinModel, Swinv2Model, Swinv2Backbone,
])
@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_swin_packed_reload(tmp_path, method, model_cls):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(33)
        options = {"out_features": ["stage1", "stage4"]} if model_cls is Swinv2Backbone else {}
        model = model_cls(model_cls.config_class(**_TINY, **options)).eval()
    model.save(src)
    SwinImageProcessor.load(_RELEASE, size=64).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == {
        f"encoder.stages.3.layers.{i}.{name}" for i in range(2) for name in _TARGETS
    }
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        if model_cls is Swinv2Backbone:
            actual = loaded(**pixels).feature_maps
            assert [v.shape[1:] for v in actual] == [(8, 16, 16), (64, 2, 2)]
            torch.testing.assert_close(actual, wrapper(**pixels).feature_maps, atol=0, rtol=0)
        elif model_cls in (SwinModel, Swinv2Model):
            assert not hasattr(loaded.model, "classifier")
            actual = loaded(**pixels)
            expected = wrapper(**pixels)
            torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
            torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=0, rtol=0)
        elif model_cls in (SwinForMaskedImageModeling, Swinv2ForMaskedImageModeling):
            pixels["bool_masked_pos"] = torch.arange(256).unsqueeze(0) % 3 == 0
            actual = loaded(**pixels)
            expected = wrapper(**pixels)
            torch.testing.assert_close(actual.reconstruction, expected.reconstruction, atol=0, rtol=0)
            torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
        else:
            torch.testing.assert_close(loaded(**pixels).logits, wrapper(**pixels).logits, atol=0, rtol=0)


@pytest.mark.parametrize("model_cls, prefix", [(SwinModel, "swin"), (Swinv2Model, "swinv2")])
@pytest.mark.parametrize("with_head", [False, True])
@torch.inference_mode()
def test_swin_features(tmp_path, model_cls, prefix, with_head):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = getattr(oracle, model_cls.config_class.__name__)(**_TINY, attn_implementation="eager")
    name = model_cls.__name__
    if with_head:
        name = name.removesuffix("Model") + "ForImageClassification"
    source = getattr(oracle, name)(config).eval()
    source.save_pretrained(tmp_path)
    model, report = model_cls.load(tmp_path, local_files_only=True, output_loading_info=True)
    assert all(key.endswith(".relative_position_index") for key in report["missing_keys"])
    assert not report["unexpected_keys"]
    pixels = torch.linspace(-1, 1, 2 * 3 * 64 * 64).reshape(2, 3, 64, 64)
    expected = (getattr(source, prefix) if with_head else source)(pixels)
    actual = model.eval()(pixels)
    assert actual.last_hidden_state.shape == (2, 4, 64)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=1e-5, rtol=1e-5)
