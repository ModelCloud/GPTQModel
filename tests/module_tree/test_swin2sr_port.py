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
from gptqmodel.models.definitions.swin2sr import Swin2SRQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.swin2sr.checkpoint import checkpoint_key
from gptqmodel.models.ports.swin2sr.configuration import Swin2SRConfig
from gptqmodel.models.ports.swin2sr.modeling import Swin2SRForImageSuperResolution, Swin2SRModel
from gptqmodel.models.ports.swin2sr.processing import Swin2SRImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "swin2sr"
_TINY = {
    "image_size": 16, "depths": [6], "num_heads": [6], "embed_dim": 60, "window_size": 4,
    "upsampler": "pixelshuffledirect", "upscale": 2, "patch_size": 1, "mlp_ratio": 2.0, "drop_path_rate": 0.0,
}
_TARGETS = {f"layers.{i}.mlp.up" for i in range(6)}


def test_swin2sr_inventory_and_plan():
    with torch.device("meta"):
        model = Swin2SRForImageSuperResolution(Swin2SRConfig.load(_RELEASE))
    # caidas/swin2SR-lightweight-x2-64@07e8e61492ce6daf4f34c651622960faf110c17f, translated release layout
    layout = sorted((name, list(value.shape)) for name, value in model.state_dict().items())
    assert len(layout) == 484
    assert hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest() == (
        "e2c9d3600160d939b28cb74dcee1458635c8a560ef0b00726e504638ba11762b"
    )
    plan = ModulePlan.from_tree(Swin2SRQModel.module_tree)
    for stage in model.stages:
        owners = {key.rsplit(".", 1)[0] for key in stage.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _TARGETS
        assert all("!" in plan.find(name).flags for name in owners - _TARGETS)
        assert Swin2SRQModel.awq_fold_declarations(None, stage) == []
    assert plan.find("layers.6.mlp.up") is None
    assert plan.find("layers.1.mlp.upstream") is None


def test_swin2sr_image_padding():
    processor = Swin2SRImageProcessor.load(_RELEASE)
    pixels = torch.arange(3 * 8 * 13).reshape(3, 8, 13).byte()
    rows = torch.cat((pixels, pixels.flip(1)), dim=1)
    expected = torch.cat((rows, rows[:, :, -3:].flip(2)), dim=2)
    actual = processor(pixels, return_tensors="pt").pixel_values
    torch.testing.assert_close(actual[0], expected.float() / 255)
    unpadded = processor(pixels, do_pad=False, do_rescale=False, return_tensors="pt")
    assert torch.equal(unpadded.pixel_values[0], pixels)


@pytest.mark.parametrize("model_cls", [Swin2SRForImageSuperResolution, Swin2SRModel])
@torch.inference_mode()
def test_swin2sr_reference(tmp_path, model_cls):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(112)
        reference = getattr(oracle, model_cls.__name__)(oracle.Swin2SRConfig(**_TINY)).eval()
    reference.save_pretrained(tmp_path)
    native, report = model_cls.load(tmp_path, local_files_only=True, output_loading_info=True)
    assert not any(report.values())
    native.eval()
    assert set(native.state_dict()) == {checkpoint_key(name) for name in reference.state_dict()}
    for name, tensor in reference.state_dict().items():
        torch.testing.assert_close(native.state_dict()[checkpoint_key(name)], tensor, rtol=0, atol=0)
    pixels = torch.linspace(0, 1, 2 * 3 * 12 * 16).view(2, 3, 12, 16)
    expected = reference(pixels, output_attentions=True, output_hidden_states=True)
    actual = native(pixels, output_attentions=True, output_hidden_states=True)
    if model_cls is Swin2SRModel:
        assert not hasattr(native, "decoder")
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=2e-6, rtol=1e-5)
    else:
        torch.testing.assert_close(actual.reconstruction, expected.reconstruction, atol=2e-6, rtol=1e-5)
        assert native(pixels[:, :, :11, :15]).reconstruction.shape == (2, 3, 22, 30)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(actual.attentions, expected.attentions, atol=2e-6, rtol=1e-5)


@torch.inference_mode()
def test_swin2sr_extract_features_from_reconstruction_checkpoint(tmp_path):
    model = Swin2SRForImageSuperResolution(Swin2SRConfig(**_TINY)).eval()
    model.save(tmp_path)
    features = Swin2SRModel.load(tmp_path, local_files_only=True).eval()
    pixels = torch.rand(1, 3, 12, 16)
    mean = pixels.new_tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1)
    restored = model.decoder(features(pixels).last_hidden_state) + mean
    torch.testing.assert_close(restored, model(pixels).reconstruction)


def test_swin2sr_unsupported_geometry():
    with pytest.raises(ValueError, match="pixel shuffle"):
        Swin2SRConfig(upsampler="nearest+conv")
    with pytest.raises(ValueError, match="six layers"):
        Swin2SRConfig(depths=[4], num_heads=[6])
    model = Swin2SRForImageSuperResolution(Swin2SRConfig(**_TINY))
    with pytest.raises(ValueError, match="nonempty"):
        model(torch.empty(1, 3, 0, 9))
    with pytest.raises(ValueError, match="reflection padding"):
        model(torch.zeros(1, 3, 1, 9))


def test_swin2sr_mixed_precision_attn():
    layer = Swin2SRForImageSuperResolution(Swin2SRConfig(**_TINY)).stages[0].layers[0]
    attn = layer.self_attn.bfloat16().eval()
    # A dense load can retain FP32 scales while projections use BF16.
    attn.logit_scale = torch.nn.Parameter(attn.logit_scale.float())
    x = torch.linspace(-1, 1, 16 * 60).reshape(1, 16, 60).bfloat16()
    output, weights = attn(x)
    assert weights.dtype == output.dtype == x.dtype
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls", [Swin2SRForImageSuperResolution, Swin2SRModel])
def test_swin2sr_packed_reload(tmp_path, method, model_cls):
    src = tmp_path / "assets"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(812)
        model = model_cls(Swin2SRConfig(**_TINY)).eval()
    model.save(src)
    Swin2SRImageProcessor(size_divisor=4).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=-1, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    image = torch.arange(3 * 11 * 15).reshape(3, 11, 15).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(2)]
    assert rows[0]["pixel_values"].shape == (1, 3, 12, 16)
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == {
        f"stages.0.{name}" for name in _TARGETS
    }
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        assert type(loaded.model) is model_cls
        if model_cls is Swin2SRModel:
            field, shape = "last_hidden_state", (1, 60, 12, 16)
            assert not hasattr(loaded.model, "decoder")
        else:
            field, shape = "reconstruction", (1, 3, 24, 32)
        actual = loaded(**pixels)[field]
        assert actual.shape == shape and actual.isfinite().all()
        torch.testing.assert_close(actual, wrapper(**pixels)[field], atol=0, rtol=0)
