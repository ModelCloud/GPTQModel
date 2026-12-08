# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import importlib.util

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_nvfp4 import W4ANVFP4Linear, _swizzle_scales, nvfp4_input
from gptqmodel.quantization.activation_floatx import (
    NVFP4ActivationHeadroom,
    nvfp4_block_qdq,
    nvfp4_global_scale,
)
from gptqmodel.quantization.config import QuantizeConfig
from tests.w4a_hardware_marks import GLUON_FP8, NVFP4_HARDWARE


# The fused pack/decode kernels need Triton; every case that calls them carries
# ``GLUON_FP8``, which already requires Triton. The config, headroom and
# replay cases below run on CPU without it.
if importlib.util.find_spec("triton") is not None:
    from gptqmodel.nn_modules.qlinear.w4a_nvfp4_triton import nvfp4_decode, nvfp4_pack_and_swizzle


# Every CUDA case in this file consumes the NVFP4 carrier, which this release
# validates on GB10 / SM 12.1 only. The FP8 lane lives in test_w4afp8_gb10.py
# and runs on Ada+ (SM 8.9).


@pytest.mark.parametrize("legacy,canonical", [
    ("lsq", "least_squares"),
    ("lsq_headroom", "least_squares_headroom"),
    ("lsq_grid", "least_squares_grid"),
])
def test_legacy_recipe_names_load_and_export_expanded_names(tmp_path, legacy, canonical):
    import json

    config = QuantizeConfig(bits=4, group_size=128, sym=True, desc_act=False,
                           activation={"mode": "w4a_nvfp4", "recipe": canonical})
    config.save_pretrained(str(tmp_path))
    path = tmp_path / "quantize_config.json"
    saved = json.loads(path.read_text())
    saved["activation"]["recipe"] = legacy
    path.write_text(json.dumps(saved))
    loaded = QuantizeConfig.from_pretrained(str(tmp_path))
    assert loaded.activation_recipe == canonical
    loaded.save_pretrained(str(tmp_path))
    assert json.loads(path.read_text())["activation"]["recipe"] == canonical

    x = torch.linspace(-4, 4, 256).reshape(2, 128)
    global_scale = torch.tensor(.01)
    torch.testing.assert_close(nvfp4_block_qdq(x, global_scale, legacy),
                               nvfp4_block_qdq(x, global_scale, canonical), rtol=0, atol=0)


@GLUON_FP8
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("legacy,canonical", [
    ("lsq", "least_squares"),
    ("lsq_headroom", "least_squares_headroom"),
    ("lsq_grid", "least_squares_grid"),
])
def test_legacy_recipe_names_preserve_gpu_packed_codes_and_scales(legacy, canonical):
    from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation

    generator = torch.Generator(device="cuda").manual_seed(1893)
    x = torch.randn((33, 256), dtype=torch.bfloat16, device="cuda", generator=generator)
    scale = torch.tensor(.01, device="cuda")
    old = pack_activation(x, "w4a_nvfp4", global_scale=scale, recipe=legacy)
    new = pack_activation(x, "w4a_nvfp4", global_scale=scale, recipe=canonical)
    assert old.recipe == new.recipe == canonical
    assert torch.equal(old.codes.view(torch.uint8), new.codes.view(torch.uint8))
    assert torch.equal(old.scales.view(torch.uint8), new.scales.view(torch.uint8))


@pytest.mark.parametrize("recipe,denominator", [("nvidia", 6), ("least_squares", 4)])
def test_fp16_global_scale_underflow_boundary_retains_positive_fp32_scale(recipe, denominator):
    # The first positive FP16 scale is 2**-24. Its midpoint rounds to zero;
    # exercise the corresponding activation maximum and its FP16 neighbors.
    midpoint = torch.tensor((2**-25) * 448 * denominator, dtype=torch.float16)
    below = torch.nextafter(midpoint, torch.tensor(0., dtype=torch.float16))
    above = torch.nextafter(midpoint, torch.tensor(torch.inf, dtype=torch.float16))
    maxima = torch.tensor([0., 2**-24, 1e-5, below.item(), midpoint.item(), above.item(), 1.],
                          dtype=torch.float16)
    actual = nvfp4_global_scale(maxima, grid_dtype=torch.float16, recipe=recipe)
    expected = torch.tensor([
        1., float(maxima[1]) / (448 * denominator), float(maxima[2]) / (448 * denominator),
        float(below) / (448 * denominator), float(midpoint) / (448 * denominator),
        2**-24, float(torch.tensor(1. / (448 * denominator), dtype=torch.float16)),
    ], dtype=torch.float32)
    assert bool((actual > 0).all()) and bool(torch.isfinite(actual).all())
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-20)


@GLUON_FP8
@NVFP4_HARDWARE
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("maximum", [2**-24, 1e-5, 2**-15, 2**-14])
def test_small_dynamic_nvfp4_operands_match_replay_and_oracle(dtype, maximum):
    from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
    from gptqmodel.nn_modules.qlinear.w4a_llama_replay import round_w4a_replay_operand

    x = (torch.linspace(-1, 1, 128, device="cuda")[None] * maximum).to(dtype)
    encoded = pack_activation(x, "w4a_nvfp4")
    replay = round_w4a_replay_operand(x, "w4a_nvfp4")
    raw_scale = x.float().abs().amax() / 1792.
    grid_scale = raw_scale.to(dtype).float()
    expected_scale = grid_scale if grid_scale > 0 else raw_scale
    expected = _independent_nvfp4_qdq(x, expected_scale)
    torch.cuda.synchronize()
    assert encoded.model_dtype == dtype
    torch.testing.assert_close(encoded.global_scale, expected_scale, rtol=1e-6, atol=1e-20)
    torch.testing.assert_close(encoded.decode(torch.float32), expected, rtol=1e-6, atol=1e-12)
    torch.testing.assert_close(replay, expected, rtol=1e-6, atol=1e-12)


@NVFP4_HARDWARE
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(0, 128), (2, 0, 128)])
def test_empty_nvfp4_replay_matches_runtime_transport(dtype, shape):
    from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
    from gptqmodel.nn_modules.qlinear.w4a_llama_replay import (
        round_w4a_activation,
        round_w4a_replay_operand,
    )

    x = torch.empty(shape, device="cuda", dtype=dtype)
    packed = pack_activation(x, "w4a_nvfp4")
    assert packed.global_scale.dtype == torch.float32
    torch.testing.assert_close(packed.global_scale, torch.ones((), device=x.device))

    rounded = round_w4a_activation(x, "w4a_nvfp4")
    operand = round_w4a_replay_operand(x, "w4a_nvfp4")
    assert rounded.shape == operand.shape == packed.decode().shape == shape
    assert rounded.dtype == dtype
    assert operand.dtype == torch.float32
    torch.testing.assert_close(rounded, packed.decode())
    torch.testing.assert_close(operand, packed.decode(torch.float32))


def _independent_nvfp4_qdq(x: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Numeric codebook oracle for hardware-scale least-squares refinement."""
    blocks = x.float().reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    maxima = blocks.abs().amax(dim=-1)
    # Put even E2M1 codes first so argmin independently implements ties-even.
    codebook = torch.tensor(
        (0., -1., 1., -2., 2., -4., 4., -.5, .5, -1.5, 1.5, -3., 3., -6., 6.),
        device=x.device,
    )
    best_error = torch.full_like(maxima, torch.inf)
    best_reconstructed = torch.zeros_like(blocks)
    best_values = torch.zeros_like(blocks)
    seeds = []

    def evaluate(local):
        scale = local[..., None] * global_scale
        nearest = (blocks[..., None] / scale[..., None] - codebook).abs().argmin(dim=-1)
        values = codebook[nearest]
        reconstructed = values * scale
        error = (reconstructed - blocks).square().sum(dim=-1)
        return values, reconstructed, error

    def refine(values):
        denominator = values.square().sum(dim=-1)
        optimal = (blocks * values).sum(dim=-1) / denominator.clamp_min(1.0)
        inverse = optimal / global_scale
        return torch.where(
            denominator > 0,
            inverse.clamp(min=2.0**-9, max=448.0),
            torch.ones_like(inverse),
        ).to(torch.float8_e4m3fn).float()

    for bound in (4.0, 6.0):
        local = torch.where(
            maxima > 0,
            (maxima / (bound * global_scale)).clamp(min=2.0**-9, max=448.0),
            torch.ones_like(maxima),
        ).to(torch.float8_e4m3fn).float()
        values, reconstructed, error = evaluate(local)
        seeds.append(values)
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_reconstructed = torch.where(use[..., None], reconstructed, best_reconstructed)
        best_values = torch.where(use[..., None], values, best_values)
    for values in seeds:
        local = refine(values)
        values, reconstructed, error = evaluate(local)
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_reconstructed = torch.where(use[..., None], reconstructed, best_reconstructed)
        best_values = torch.where(use[..., None], values, best_values)
    local = refine(best_values)
    _, reconstructed, error = evaluate(local)
    use = error < best_error
    best_reconstructed = torch.where(use[..., None], reconstructed, best_reconstructed)
    return best_reconstructed.reshape_as(x)


def _four_over_six_qdq(x: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    blocks = x.float().reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    maxima = blocks.abs().amax(dim=-1)
    codebook = torch.tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), device=x.device)
    candidates = []
    errors = []
    for bound in (4.0, 6.0):
        local = torch.where(
            maxima > 0,
            (maxima / (bound * global_scale)).clamp(min=2.0**-9, max=448.0),
            torch.ones_like(maxima),
        ).to(torch.float8_e4m3fn).float()
        normalized = blocks / (local * global_scale)[..., None]
        indices = (normalized.abs()[..., None] - codebook).abs().argmin(dim=-1)
        values = codebook[indices].copysign(normalized)
        reconstructed = values * (local * global_scale)[..., None]
        candidates.append(reconstructed)
        errors.append((reconstructed - blocks).square().sum(dim=-1))
    return torch.where((errors[0] <= errors[1])[..., None], candidates[0], candidates[1]).reshape_as(x)


def _module(k=128, n=128, device="cpu"):
    module = W4ANVFP4Linear(
        bits=4, group_size=128, sym=True, desc_act=False,
        in_features=k, out_features=n, bias=False,
    ).to(device)
    codes = torch.arange(k, device=device, dtype=torch.int32).remainder(16)
    shifts = torch.arange(8, device=device, dtype=torch.int32) * 4
    words = (codes.reshape(k // 8, 8) << shifts).sum(dim=1).to(torch.int32)
    module.qweight.copy_(words[:, None].expand(k // 8, n))
    module.qzeros.fill_(0x77777777)
    module.scales.copy_(
        torch.arange(1, k // 128 + 1, device=device, dtype=torch.float16)[:, None].expand(k // 128, n) / 8
    )
    module.activation_global_scale.fill_(0.03125)
    module.post_init()
    return module


# The config round-trip itself is hardware independent, but the test also
# decodes a live W4ANVFP4Linear whose constructor validates the NVFP4 tensor
# core floor (SM 12.1), so it can only run on GB10.
@GLUON_FP8
@NVFP4_HARDWARE
def test_nvfp4_config_and_exact_weight_planes(tmp_path):
    config = QuantizeConfig(
        bits=4, group_size=128, sym=True, desc_act=False,
        activation="w4a_nvfp4", offload_to_disk=False,
    )
    config.save_pretrained(str(tmp_path))
    loaded = QuantizeConfig.from_pretrained(str(tmp_path))
    assert loaded.activation == {"mode": "w4a_nvfp4", "recipe": "least_squares"}
    assert loaded.activation_recipe == "least_squares"
    legacy = QuantizeConfig(
        bits=4, group_size=128, sym=True, desc_act=False,
        activation={"mode": "w4a_nvfp4"}, offload_to_disk=False,
    )
    assert legacy.activation == {"mode": "w4a_nvfp4", "recipe": "least_squares"}
    assert legacy.activation_recipe == "least_squares"
    nvidia = QuantizeConfig(
        bits=4, group_size=128, sym=True, desc_act=False,
        activation={"mode": "w4a_nvfp4", "recipe": "nvidia"},
        offload_to_disk=False,
    )
    assert nvidia.activation_recipe == "nvidia"
    headroom = QuantizeConfig(
        bits=4, group_size=128, sym=True, desc_act=False,
        activation={"mode": "w4a_nvfp4", "recipe": "nvidia_headroom"},
        offload_to_disk=False,
    )
    assert headroom.activation_recipe == "nvidia_headroom"
    least_squares_headroom = QuantizeConfig(
        bits=4, group_size=128, sym=True, desc_act=False,
        activation={"mode": "w4a_nvfp4", "recipe": "least_squares_headroom"},
        offload_to_disk=False,
    )
    assert least_squares_headroom.activation_recipe == "least_squares_headroom"
    module = _module()
    # Decode the actual packed FP4 operands through the format's independent
    # numeric codebook, then reconstruct every centered INT4 value.
    values = torch.tensor((0, .5, 1, 1.5, 2, 3, 4, 6))

    def decode(plane):
        data = plane.view(torch.uint8)
        codes = torch.stack((data & 15, data >> 4), dim=1).reshape(128, 128)
        return values[(codes & 7).long()] * torch.where((codes & 8) == 0, 1, -1)

    centered = decode(module._weight_both[:, :128]) + 4 * decode(module._weight_both[:, 128:])
    expected = torch.arange(128).remainder(16).sub(8).float()[:, None].expand(128, 128)
    torch.testing.assert_close(centered, expected, rtol=0, atol=0)
    assert module.qweight.dtype == torch.int32
    # The mixed-precision attention lane needs an E4M3 operand, but that plane
    # is an expansion of the native INT4 codes and is staged per forward. Only
    # the packed E2M1 planes may persist.
    assert not hasattr(module, "_weight_e4m3")
    assert "_weight_e4m3" not in module._WEIGHT_CACHE_NAMES
    assert module._weight_both.numel() * module._weight_both.element_size() == 128 * 128
    operand = module.fp8_weight_operand()
    assert operand.dtype == torch.float8_e4m3fn and operand.numel() == 128 * 128
    assert not hasattr(module, "_weight_e4m3")
    state = module.state_dict()
    # ``qzeros_format`` is a persistent buffer: every in-memory state-dict
    # transport carries it so a safetensors/plain-dict copy keeps the qzero
    # word layout. Only the checkpoint writer omits it (see
    # BaseQuantLinear._write_state_dict_layout_marker). A module built without
    # a checkpoint format keeps the v1 placeholder.
    assert set(state) == {
        "qweight", "qzeros", "scales", "g_idx",
        "activation_global_scale_bits", "qzeros_format",
    }
    assert state["qzeros_format"].dtype == torch.int64
    assert state["qzeros_format"].item() == 1
    assert nvfp4_global_scale(4 * 448).item() == 1.0
    assert nvfp4_global_scale(6 * 448, recipe="nvidia").item() == 1.0
    assert nvfp4_global_scale(6 * 448, recipe="nvidia_headroom").item() == 1.0
    assert nvfp4_global_scale(6 * 448, recipe="least_squares_headroom").item() == 1.0


def test_nvfp4_headroom_scale_matches_nvidia_percentile_definition():
    collector = NVFP4ActivationHeadroom(rho=1024.0)
    collector.collect(torch.full((256, 64), 0.5))
    assert float(collector.compute_amax()) == pytest.approx(512.0, rel=0.06)


def test_nvfp4_headroom_default_clips_a_single_extreme_block():
    values = torch.ones((4096, 64), dtype=torch.float32)
    values[0, :16] = 3e7
    clipped = NVFP4ActivationHeadroom()
    literal = NVFP4ActivationHeadroom(upper_percentile=100.0)
    clipped.collect(values)
    literal.collect(values)
    assert float(clipped.compute_amax()) < 3e7
    assert float(literal.compute_amax()) >= 3e7


@NVFP4_HARDWARE
def test_nvfp4_replay_matches_packed_runtime_input():
    generator = torch.Generator(device="cuda").manual_seed(510)
    x = torch.randn((3, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    x[1, :16] = 0.25
    global_scale = torch.tensor(0.03125, device="cuda")
    packed, local = nvfp4_input(x, global_scale)
    bytes_ = packed.view(torch.uint8)
    codes = torch.stack((bytes_ & 15, bytes_ >> 4), dim=-1).reshape_as(x)
    values = torch.tensor((0., .5, 1., 1.5, 2., 3., 4., 6.), device="cuda")
    decoded = values[(codes & 7).long()] * torch.where((codes & 8) == 0, 1., -1.)
    from_packed = decoded.reshape(3, 16, 16) * local.float()[..., None] * global_scale
    oracle = nvfp4_block_qdq(x, global_scale)
    torch.cuda.synchronize()
    torch.testing.assert_close(from_packed.reshape_as(x), oracle.float(), rtol=1e-6, atol=1e-6)


@NVFP4_HARDWARE
def test_nvfp4_refined_scale_never_increases_block_sse():
    generator = torch.Generator(device="cuda").manual_seed(2037)
    x = torch.randn((32, 256), generator=generator, device="cuda", dtype=torch.float32)
    x[0].zero_()
    x[1, 0] = 20
    global_scale = nvfp4_global_scale(x.abs().amax()).to("cuda")
    refined = nvfp4_block_qdq(x, global_scale).reshape(-1, 16)
    baseline = _four_over_six_qdq(x, global_scale).reshape(-1, 16)
    source = x.reshape(-1, 16)
    refined_sse = (refined - source).square().sum(dim=-1)
    baseline_sse = (baseline - source).square().sum(dim=-1)
    torch.cuda.synchronize()
    assert torch.all(refined_sse <= baseline_sse + 1e-6)
    assert torch.count_nonzero(refined_sse < baseline_sse).item() > refined_sse.numel() // 4


@NVFP4_HARDWARE
def test_nvfp4_grid_search_never_increases_least_squares_block_sse():
    generator = torch.Generator(device="cuda").manual_seed(2041)
    x = torch.randn((32, 256), generator=generator, device="cuda", dtype=torch.float32)
    x[0].zero_()
    global_scale = nvfp4_global_scale(x.abs().amax()).to("cuda")
    refined = nvfp4_block_qdq(x, global_scale, recipe="least_squares").reshape(-1, 16)
    grid = nvfp4_block_qdq(x, global_scale, recipe="least_squares_grid").reshape(-1, 16)
    source = x.reshape(-1, 16)
    refined_sse = (refined - source).square().sum(dim=-1)
    grid_sse = (grid - source).square().sum(dim=-1)
    assert torch.all(grid_sse <= refined_sse + 1e-6)
    assert torch.count_nonzero(grid_sse < refined_sse).item() > 0


@GLUON_FP8
@NVFP4_HARDWARE
@pytest.mark.parametrize(
    "recipe", ["nvidia", "nvidia_headroom", "four_six", "least_squares", "least_squares_headroom", "least_squares_grid"]
)
@pytest.mark.parametrize("rows,width", [(1, 128), (7, 256), (129, 128)])
def test_fused_nvfp4_pack_matches_torch_codes_and_scale_layout(rows, width, recipe):
    generator = torch.Generator(device="cuda").manual_seed(538 + rows)
    x = torch.randn((rows, width), generator=generator, device="cuda", dtype=torch.bfloat16)
    x[0, :16] = 0
    global_scale = torch.tensor(0.03125, device="cuda")
    packed, swizzled = nvfp4_pack_and_swizzle(x, global_scale, recipe=recipe)
    reference_codes, reference_scales = nvfp4_input(x, global_scale, recipe=recipe)
    expected_scales = torch.stack([
        _swizzle_scales(reference_scales[:, group * 8:(group + 1) * 8])
        for group in range(width // 128)
    ])
    torch.cuda.synchronize()
    assert torch.equal(packed.view(torch.uint8), reference_codes.view(torch.uint8))
    assert torch.equal(swizzled.view(torch.uint8), expected_scales.view(torch.uint8))


@GLUON_FP8
@NVFP4_HARDWARE
@pytest.mark.parametrize(
    "recipe", ["nvidia", "nvidia_headroom", "four_six", "least_squares", "least_squares_headroom", "least_squares_grid"]
)
@pytest.mark.parametrize("layout,dtype", [("padded_rows", torch.bfloat16), ("column_stride", torch.float16)])
def test_fused_nvfp4_pack_matches_torch_for_strided_input(recipe, layout, dtype):
    generator = torch.Generator(device="cuda").manual_seed(2038)
    width = 256
    storage_width = width + 8 if layout == "padded_rows" else width * 2
    storage = torch.randn((7, storage_width), generator=generator, device="cuda", dtype=dtype)
    x = storage[:, :width] if layout == "padded_rows" else storage[:, ::2]
    x[0, :16] = 0
    assert not x.is_contiguous()
    global_scale = torch.tensor(0.03125, device="cuda")

    packed, swizzled = nvfp4_pack_and_swizzle(x, global_scale, recipe=recipe)
    reference_codes, reference_scales = nvfp4_input(x, global_scale, recipe=recipe)
    expected_scales = torch.stack([
        _swizzle_scales(reference_scales[:, group * 8:(group + 1) * 8])
        for group in range(width // 128)
    ])
    torch.cuda.synchronize()
    assert torch.equal(packed.view(torch.uint8), reference_codes.view(torch.uint8))
    assert torch.equal(swizzled.view(torch.uint8), expected_scales.view(torch.uint8))


@GLUON_FP8
@NVFP4_HARDWARE
@pytest.mark.parametrize("layout", ["codes_rows", "codes_columns", "scales_rows", "scales_columns"])
def test_nvfp4_decode_accepts_strided_packed_operands(layout):
    generator = torch.Generator(device="cuda").manual_seed(1281)
    x = torch.randn((7, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    x[0, :16] = 0
    global_scale = torch.tensor(0.03125, device="cuda")
    codes, scales = nvfp4_pack_and_swizzle(x, global_scale)
    source = codes if layout.startswith("codes") else scales
    if layout.endswith("rows"):
        storage = torch.empty((source.shape[0], source.shape[1] + 8), device="cuda", dtype=source.dtype)
        view = storage[:, :source.shape[1]]
    else:
        storage = torch.empty((source.shape[0], source.shape[1] * 2), device="cuda", dtype=source.dtype)
        view = storage[:, ::2]
    view.view(torch.uint8).copy_(source.view(torch.uint8))
    assert not view.is_contiguous()

    actual = nvfp4_decode(
        view if layout.startswith("codes") else codes,
        view if layout.startswith("scales") else scales,
        global_scale, x.shape[1], torch.float32,
    )
    expected = _independent_nvfp4_qdq(x, global_scale)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@GLUON_FP8
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_block_scale_rounding_holds_at_e4m3_midpoint_neighbours():
    """E4M3 block scales must round like the Torch oracle on every architecture.

    The packer derives each block scale from ``max / 6 / global_scale``, so the
    value handed to the E4M3 conversion is a general fp32 number. Lowering
    ``.to(tl.float8e4nv)`` to an fp16-truncating pair on Ada mis-rounds values
    within one fp16 step above a midpoint, and the scale is a stored format byte.
    Candidates are swept against the oracle so the coverage stays real.
    """
    # The divisor's odd factor decides how the bf16 maxima lattice lines up with
    # the E4M3 midpoints; 6 * 0.045 lands enough candidates inside the window.
    global_scale = torch.tensor(0.045, device="cuda")
    divisor = 6.0 * float(global_scale)
    grid = torch.linspace(0.02, 3.0, 8192, dtype=torch.float32).to(torch.bfloat16)
    pre_round = (grid.float() / divisor).clamp(2.0**-9, 448.0)
    direct = pre_round.to(torch.float8_e4m3fn)
    through_fp16 = (pre_round.view(torch.int32) & ~0x1FFF).view(torch.float32).to(torch.float8_e4m3fn)
    discriminating = grid[direct.view(torch.uint8) != through_fp16.view(torch.uint8)]
    assert discriminating.numel() >= 16, (
        "the swept maxima no longer separate the direct E4M3 scale rounding from "
        "the fp16-truncating one, so this test would be vacuous"
    )
    maxima = discriminating[:64]

    x = torch.zeros((maxima.numel(), 128), device="cuda", dtype=torch.bfloat16)
    x[:, 0] = maxima.to(device="cuda")
    packed, swizzled = nvfp4_pack_and_swizzle(x, global_scale, recipe="nvidia")
    reference_codes, reference_scales = nvfp4_input(x, global_scale, recipe="nvidia")
    expected_scales = torch.stack([_swizzle_scales(reference_scales[:, :8])])
    torch.cuda.synchronize()
    assert torch.equal(packed.view(torch.uint8), reference_codes.view(torch.uint8))
    assert torch.equal(swizzled.view(torch.uint8), expected_scales.view(torch.uint8))


@GLUON_FP8
@NVFP4_HARDWARE
def test_nvfp4_forward_can_be_captured_in_cuda_graph():
    module = _module(k=128, n=128, device="cuda")
    x = torch.randn((1, 128), device="cuda", dtype=torch.bfloat16)
    expected = module(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = module(x)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured, expected, rtol=2e-3, atol=2e-3)


@GLUON_FP8
@NVFP4_HARDWARE
@pytest.mark.parametrize("rows", [1, 16, 128])
def test_nvfp4_native_output_against_independent_oracle(rows):
    module = _module(k=256, n=128, device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(509)
    x = torch.randn((rows, 256), generator=generator, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    actual = module(x)

    # Independent FP4 QDQ oracle: derive block scales and choose the nearest
    # finite E2M1 value from the numeric codebook, without using backend codes.
    global_scale = module.activation_global_scale.float()
    xq = _independent_nvfp4_qdq(x, global_scale)
    weights = torch.arange(256, device="cuda", dtype=torch.float32).remainder(16).sub(8)
    oracle = torch.zeros((rows, 128), device="cuda", dtype=torch.float32)
    for group in range(2):
        sl = slice(group * 128, (group + 1) * 128)
        oracle += (xq[:, sl] @ weights[sl, None].expand(128, 128)) * module.scales[group].float()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, oracle.to(actual.dtype), rtol=2e-3, atol=2e-3)


@GLUON_FP8
@NVFP4_HARDWARE
@pytest.mark.parametrize("n", [96, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_nvfp4_random_columns_and_scales(n, dtype):
    generator = torch.Generator(device="cuda").manual_seed(2031)
    k, rows = 256, 7
    module = _module(k=k, n=n, device="cuda")
    logical_codes = torch.randint(0, 16, (k, n), generator=generator, device="cuda", dtype=torch.int32)
    shifts = torch.arange(8, device="cuda", dtype=torch.int32) * 4
    module.qweight.copy_((logical_codes.reshape(k // 8, 8, n) << shifts[None, :, None]).sum(dim=1))
    module.scales.copy_((0.02 + 0.18 * torch.rand((k // 128, n), generator=generator, device="cuda")).half())
    module.post_init()
    x = torch.randn((rows, k), generator=generator, device="cuda", dtype=dtype)
    actual = module(x)

    global_scale = module.activation_global_scale.float()
    xq = _independent_nvfp4_qdq(x, global_scale)
    weight = logical_codes.float() - 8
    oracle = torch.zeros((rows, n), device="cuda", dtype=torch.float32)
    for group in range(k // 128):
        sl = slice(group * 128, (group + 1) * 128)
        oracle += (xq[:, sl] @ weight[sl]) * module.scales[group].float()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, oracle.to(actual.dtype), rtol=2e-3, atol=2e-3)


@GLUON_FP8
@NVFP4_HARDWARE
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_nvfp4_norm_preserves_codes_and_scales_against_oracle(dtype):
    from types import SimpleNamespace

    from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
    from gptqmodel.nn_modules.qlinear.w4a_llama_stream import _norm_forward

    generator = torch.Generator(device="cuda").manual_seed(9771)
    x = torch.randn((3, 256), device="cuda", dtype=dtype, generator=generator)
    x[0].zero_()
    global_scale = torch.tensor(0.03125, device="cuda")
    encoded = pack_activation(x, "w4a_nvfp4", global_scale=global_scale, recipe="least_squares")
    reference = _independent_nvfp4_qdq(x, global_scale)
    norm = SimpleNamespace(
        variance_epsilon=1e-5, _w4a_preserve_norm_codes=True,
        _w4a_norm_mode="w4a_nvfp4", _w4a_norm_recipe="least_squares",
    )
    actual = _norm_forward(norm, encoded)
    expected = reference * torch.rsqrt(reference.square().mean(-1, keepdim=True) + 1e-5)
    assert actual.codes.data_ptr() == encoded.codes.data_ptr()
    assert actual.scales.data_ptr() == encoded.scales.data_ptr()
    assert actual.token_scale.dtype == torch.float32
    assert actual.token_scale.shape == (3,)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.decode(torch.float32), expected.float(), rtol=1e-6, atol=1e-6)

    layer = _module(k=256, n=128, device="cuda")
    layer._w4a_output_encoded = False
    layer.bias = torch.linspace(-0.25, 0.25, 128, device="cuda", dtype=dtype)
    weights = torch.arange(256, device="cuda", dtype=torch.float32).remainder(16).sub(8)
    output_reference = torch.zeros((3, 128), device="cuda", dtype=torch.float32)
    for group in range(2):
        sl = slice(group * 128, (group + 1) * 128)
        output_reference += (expected[:, sl] @ weights[sl, None].expand(128, 128)) * layer.scales[group].float()
    output_reference += layer.bias.float()
    output = layer(actual)
    torch.cuda.synchronize()
    assert output.dtype == dtype
    torch.testing.assert_close(output, output_reference.to(dtype), rtol=2e-3, atol=2e-3)


def test_nvfp4_config_rejects_legacy_version_field(tmp_path):
    with pytest.raises(ValueError, match="unsupported field"):
        QuantizeConfig(bits=4, group_size=128,
                       activation={"version": 4, "mode": "w4a_nvfp4", "recipe": "least_squares"})
    cfg = QuantizeConfig(bits=4, group_size=128, rotation="hadamard",
                         activation={"mode": "w4a_nvfp4", "recipe": "least_squares"})
    cfg.save_pretrained(str(tmp_path))
    assert QuantizeConfig.from_pretrained(str(tmp_path)).activation == {
        "mode": "w4a_nvfp4", "recipe": "least_squares"}
