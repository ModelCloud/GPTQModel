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
from gptqmodel.models.definitions.vitmatte import VitMatteQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vitmatte.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.vitmatte.configuration import VitMatteConfig
from gptqmodel.models.ports.vitmatte.modeling import VitMatteForImageMatting
from gptqmodel.weight_loader import safe_open


_PORT = Path(__file__).parents[1] / "fixtures" / "ports" / "vitmatte"
_TINY = json.loads((_PORT / "config.json").read_text())
_TINY.update(hidden_size=32, convstream_hidden_sizes=[8, 16, 24], fusion_hidden_sizes=[32, 24, 16, 8])
_TINY["backbone_config"].update(hidden_size=32, num_attention_heads=2, window_size=3)

_PROJECTIONS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def test_vitmatte_released_projection_plan():
    config = VitMatteConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "vitmatte")
    with torch.device("meta"):
        model = VitMatteForImageMatting(config)
    assert len(model.state_dict()) == 258
    assert model.embeddings.position_embeddings.shape == (1, 197, 384)
    plan = ModulePlan.from_tree(VitMatteQModel.module_tree)
    for idx, layer in enumerate(model.encoder.layers):
        owners = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS
        assert isinstance(layer.residual, torch.nn.Identity) == (idx % 3 != 2)
    with pytest.raises(ValueError, match="Multiple"):
        normalize_checkpoint_state(
            {
                "backbone.encoder.layer.0.attention.qkv.weight": None,
                "encoder.layers.0.self_attn.fused_qkv.weight": None,
            }
        )


def test_matte_fuses_detail_before_interpolated_features():
    model = VitMatteForImageMatting(VitMatteConfig(**_TINY)).eval()
    pixels = torch.randn(1, 4, 64, 96)
    inputs = []
    model.decoder.fusion_blocks[-1].register_forward_pre_hook(lambda mod, args: inputs.append(args[0]))
    with torch.no_grad():
        result = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(inputs[0][:, :4], pixels)
    assert len(result.hidden_states) == 13
    assert result.alphas.shape == (1, 1, 64, 96)
    assert torch.all((result.alphas >= 0) & (result.alphas <= 1))
    with pytest.raises(ValueError, match="trimap"):
        model(pixels[:, :3])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_vitmatte_nested_checkpoint_and_packed_reload(tmp_path, recipe):
    source = tmp_path / "variants/base"
    dense = VitMatteForImageMatting(VitMatteConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    for name in ("backbone.encoder.layer.0.attention.qkv.weight", "decoder.fusion_blocks.1.conv.conv.weight"):
        state[name] = state.pop(checkpoint_key(name))
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(
        (_PORT / "preprocessor_config.json").read_text(), encoding="utf-8"
    )
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 61, 59), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, trimaps=im[:1], return_tensors="pt")) for im in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"encoder.layers.{idx}.{name}" for idx in range(12) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(images[-1], trimaps=images[-1, :1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 4, 64, 64)
    inputs["pixel_values"] = inputs.pixel_values.bfloat16()
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs).alphas, working(**inputs).alphas, atol=0, rtol=0)


@pytest.mark.parametrize("divisor_key", ["size_divisor", "size_divisibility"])
def test_vitmatte_preprocessed_float_inputs(divisor_key):
    from gptqmodel.models.ports.vitmatte.processing import VitMatteImageProcessor

    processor = VitMatteImageProcessor(do_rescale=False, do_normalize=False, do_pad=False, **{divisor_key: 8})
    image = torch.full((3, 9, 13), 0.5)
    mask = image[:1]
    expected = torch.full((1, 4, 9, 13), 0.5)
    torch.testing.assert_close(processor(image, trimaps=mask).pixel_values, expected)
    padded = processor(image, trimaps=mask, do_pad=True, do_normalize=True).pixel_values
    assert padded.shape == (1, 4, 16, 16)
    assert not padded[:, :3].count_nonzero()
    torch.testing.assert_close(padded[:, 3, :9, :13], mask)
    torch.testing.assert_close(processor(image, trimaps=mask).pixel_values, expected)


def test_vitmatte_normalizes_rgb_only_and_pads_after_rescaling():
    from PIL import Image

    from gptqmodel.models.ports.vitmatte.processing import VitMatteProcessor

    processor = VitMatteProcessor.load(_PORT)
    image = Image.new("RGB", (41, 67), (0, 128, 255))
    mask = Image.new("L", image.size, 128)
    x = processor(image, trimaps=mask).pixel_values
    assert x.shape == (1, 4, 96, 64)
    torch.testing.assert_close(x[0, :, 66, 40], torch.tensor([-1, 1 / 255, 1, 128 / 255]))
    assert not x[:, :, 67:].count_nonzero()
    assert not x[:, :, :, 41:].count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_vitmatte_matches_reference(dtype):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    config = json.loads(json.dumps(_TINY))
    torch.manual_seed(41)
    reference = oracle.VitMatteForImageMatting(oracle.VitMatteConfig(**config)).eval()
    local = VitMatteForImageMatting(VitMatteConfig(**config)).eval()
    weights = {checkpoint_key(name): value for name, value in reference.state_dict().items()}
    local.load_state_dict(weights, strict=True)
    reference = reference.to(dtype)
    local = local.to(dtype)
    pixels = torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(19)).to(dtype)
    torch.testing.assert_close(
        local(pixels).alphas.float(), reference(pixel_values=pixels).alphas.float(), atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("as_numpy", [False, True])
def test_vitmatte_2d_trimaps(as_numpy):
    from gptqmodel.models.ports.vitmatte.processing import VitMatteProcessor

    processor = VitMatteProcessor.load(_PORT)
    image = torch.zeros(3, 9, 13, dtype=torch.uint8)
    mask = torch.arange(9 * 13, dtype=torch.uint8).reshape(9, 13)
    if as_numpy:
        mask = mask.numpy()
    expected = processor(image, trimaps=mask[None]).pixel_values
    torch.testing.assert_close(processor(image, trimaps=mask).pixel_values, expected)
    batch = processor([image, image], trimaps=[mask, mask]).pixel_values
    torch.testing.assert_close(batch, expected.expand(2, -1, -1, -1))
