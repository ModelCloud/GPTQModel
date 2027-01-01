# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound FP4 / NVFP4 activation and wide-fallback scratch.

The portable NVFP4 activation encoder casts the whole batch to FP32 and runs
the block-scale search with several full-size FP32 temporaries. The wide
portable fallbacks decode an output-channel tile, keep every product piece,
concatenate them, and allocate another output for the bias add. All of those
temporaries scale with the prefill batch or the projection width.

These tests pin:

* bit-exact chunked ``nvfp4_input`` output against the single-pass path on
  chunk boundaries, adversarial finite blocks, and strided inputs;
* the NVIDIA recipe's packed codes and scales against an independent formula;
* a CUDA peak-allocation bound that the unbounded paths exceed;
* tiled wide-forward parity against a dense decode for FP4 and NVFP4.
"""

from __future__ import annotations

import weakref

import pytest
import torch

import gptqmodel.nn_modules.qlinear.fp4 as fp4_module
import gptqmodel.nn_modules.qlinear.nvfp4 as nvfp4_module
import gptqmodel.nn_modules.qlinear.w4a_nvfp4 as w4a_nvfp4_module
from gptqmodel.nn_modules.qlinear.fp4 import TorchFP4Linear
from gptqmodel.nn_modules.qlinear.nvfp4 import NVFP4Linear
from gptqmodel.nn_modules.qlinear.w4a_nvfp4 import nvfp4_input
from gptqmodel.quantization.dtype import dequantize_f4_e2m1
from gptqmodel.quantization.nvfp4 import dequantize_nvfp4


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
_MIB = 1024 * 1024


def _peak_cuda_bytes(fn) -> int:
    """Return one call's peak CUDA allocation above the persistent baseline."""

    output = fn()
    del output
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _reference_nvfp4_nvidia(x: torch.Tensor, global_scale: torch.Tensor):
    """Independent NVIDIA-recipe codes and E4M3 scales for an activation."""

    rows, width = x.shape
    blocks = x.float().reshape(rows, width // 16, 16)
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    inverse = (block_amax / (6.0 * global_scale.float())).clamp(min=2.0**-9, max=448.0)
    inverse = torch.where(block_amax > 0, inverse, torch.ones_like(inverse))
    local = inverse.to(torch.float8_e4m3fn).squeeze(-1)
    quotient = blocks / (local.float() * global_scale.float())[..., None]
    magnitude = quotient.abs().clamp(max=6.0)
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for boundary, value, ties_up in (
        (0.25, 1, False), (0.75, 2, True), (1.25, 3, False),
        (1.75, 4, True), (2.5, 5, False), (3.5, 6, True), (5.0, 7, False),
    ):
        condition = magnitude >= boundary if ties_up else magnitude > boundary
        code = torch.where(condition, value, code)
    code = code | ((quotient < 0).to(torch.uint8) << 3)
    codes = code.reshape(rows, width)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed.view(torch.float4_e2m1fn_x2), local


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize(
    "recipe", ["nvidia", "four_six", "least_squares", "least_squares_grid"]
)
def test_nvfp4_input_chunking_matches_single_pass(monkeypatch, device, recipe):
    # 17 rows with a 7-row chunk exercises two full chunks and a remainder.
    monkeypatch.setattr(w4a_nvfp4_module, "_NVFP4_INPUT_DIRECT_ELEMENTS", 0)
    monkeypatch.setattr(w4a_nvfp4_module, "_NVFP4_INPUT_SCRATCH_BYTES", 7 * 128 * 4)

    rows, width = 17, 128
    storage = torch.randn(rows, width * 2, dtype=torch.bfloat16, device=device)
    x = storage[:, ::2]
    assert not x.is_contiguous()
    x[0].zero_()
    x[1, :16] = 0.25
    x[2, :16] = 1e4
    x[3, :16] = 2.0**-20
    global_scale = torch.tensor(0.03125, device=device)

    chunked_codes, chunked_scales = nvfp4_input(x, global_scale, recipe=recipe)

    monkeypatch.setattr(w4a_nvfp4_module, "_NVFP4_INPUT_DIRECT_ELEMENTS", 1 << 60)
    direct_codes, direct_scales = nvfp4_input(x, global_scale, recipe=recipe)

    assert chunked_codes.dtype is direct_codes.dtype is torch.float4_e2m1fn_x2
    assert torch.equal(chunked_codes.view(torch.uint8), direct_codes.view(torch.uint8))
    assert torch.equal(chunked_scales.view(torch.uint8), direct_scales.view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_nvfp4_input_nvidia_recipe_matches_independent_oracle(device):
    torch.manual_seed(29)
    rows, width = 33, 256
    x = torch.randn(rows, width, dtype=torch.bfloat16, device=device)
    x[0].zero_()
    x[1, :16] = 0.25
    x[2, :32] = 2.0**-20
    global_scale = torch.tensor(0.03125, device=device)

    actual_codes, actual_scales = nvfp4_input(x, global_scale, recipe="nvidia")
    expected_codes, expected_scales = _reference_nvfp4_nvidia(x, global_scale)

    assert torch.equal(actual_codes.view(torch.uint8), expected_codes.view(torch.uint8))
    assert torch.equal(actual_scales.view(torch.uint8), expected_scales.view(torch.uint8))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_nvfp4_input_empty_batch_has_empty_outputs(device):
    x = torch.empty((0, 128), dtype=torch.bfloat16, device=device)
    global_scale = torch.tensor(0.03125, device=device)
    codes, scales = nvfp4_input(x, global_scale)
    assert codes.shape == (0, 64) and codes.dtype is torch.float4_e2m1fn_x2
    assert scales.shape == (0, 8) and scales.dtype is torch.float8_e4m3fn


@_CUDA
def test_nvfp4_input_peak_memory_is_bounded():
    torch.manual_seed(31)
    rows, width = 4096, 4096
    x = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
    global_scale = torch.tensor(0.01, device="cuda")

    peak = _peak_cuda_bytes(lambda: nvfp4_input(x, global_scale))

    # The unbounded path keeps several full-batch FP32 temporaries alive:
    # ~693 MiB for this shape. Bounded chunks stay near 185 MiB.
    assert peak < 320 * _MIB, (
        f"nvfp4_input peaked at {peak / _MIB:.1f} MiB for a 4096 x 4096 "
        "BF16 batch; expected the bounded chunk path."
    )


@_CUDA
def test_nvfp4_wide_forward_peak_memory_is_bounded():
    n, k, m = 14336, 4096, 2048
    module = NVFP4Linear(
        bits=4, in_features=k, out_features=n, bias=True,
        register_buffers=True, dtype=torch.bfloat16, bias_dtype=torch.float32,
    ).to("cuda")
    module.weight.copy_(torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8))
    module.weight_scale.copy_(
        torch.randint(0, 127, (n, k // 16), device="cuda", dtype=torch.uint8)
    )
    module.weight_scale_2.fill_(0.01)
    module.bias.zero_()
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

    peak = _peak_cuda_bytes(lambda: module._wide_forward(x, module.bias))

    # The unbounded path retains every product piece plus a concatenated
    # output and another bias-add output: ~424 MiB for this shape.
    assert peak < 320 * _MIB, (
        f"NVFP4 wide forward peaked at {peak / _MIB:.1f} MiB for a "
        f"{m} x {k} to {n} BF16 batch; expected tiled output writes."
    )


@_CUDA
def test_fp4_wide_forward_peak_memory_is_bounded():
    n, k, m = 14336, 4096, 2048
    weight = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(0, 127, (n, k // 16), device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    bias = torch.zeros(n, dtype=torch.float32, device="cuda")
    module = TorchFP4Linear(
        in_features=k, out_features=n, weight=weight, weight_scale=scales,
        weight_block_size=16, orig_dtype=torch.bfloat16, bias=bias,
    )
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")

    peak = _peak_cuda_bytes(lambda: module._wide_forward(x, module.bias))

    # The unbounded path keeps the decoded tile, every product piece, the
    # concatenated output and the bias-add output: ~632 MiB for this shape.
    assert peak < 400 * _MIB, (
        f"FP4 wide forward peaked at {peak / _MIB:.1f} MiB for a "
        f"{m} x {k} to {n} BF16 batch; expected tiled output writes."
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("bias_dtype", [None, torch.float32, torch.float64])
def test_nvfp4_wide_forward_tiles_match_dense_oracle(monkeypatch, device, bias_dtype):
    torch.manual_seed(37)
    n, k, m = 16, 64, 5
    module = NVFP4Linear(
        bits=4, in_features=k, out_features=n, bias=bias_dtype is not None,
        register_buffers=True, dtype=torch.bfloat16, bias_dtype=bias_dtype,
    ).to(device)
    module.weight.copy_(torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device))
    module.weight_scale.copy_(
        torch.randint(0, 127, (n, k // 16), dtype=torch.uint8, device=device)
    )
    module.weight_scale_2.fill_(0.125)
    if bias_dtype is not None:
        module.bias.copy_((torch.randn(n, device=device) * 0.1).to(bias_dtype))
    x = (torch.randn(m, k, device=device) * 0.1).to(torch.bfloat16)

    # A tiny tile budget forces one output channel per tile.
    monkeypatch.setattr(nvfp4_module, "_DECODE_TILE_BYTES", 64)

    actual = module._wide_forward(x, module.bias)

    dense_weight = dequantize_nvfp4(
        module.weight, module.weight_scale, module.weight_scale_2,
        target_dtype=torch.float64,
    )
    compute_dtype = torch.float64 if bias_dtype is torch.float64 else torch.float32
    expected = (x.to(compute_dtype) @ dense_weight.t().to(compute_dtype))
    if module.bias is not None:
        expected = expected + module.bias.to(dtype=compute_dtype)
    expected = expected.to(x.dtype)

    assert actual.dtype is x.dtype and actual.shape == (m, n)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("bias_dtype", [None, torch.float32, torch.float64])
def test_fp4_wide_forward_tiles_match_dense_oracle(monkeypatch, device, bias_dtype):
    torch.manual_seed(41)
    n, k, m = 16, 64, 5
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device)
    scales = torch.randint(0, 127, (n, k // 16), dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    bias = (
        None
        if bias_dtype is None
        else (torch.randn(n, device=device) * 0.1).to(bias_dtype)
    )
    module = TorchFP4Linear(
        in_features=k, out_features=n, weight=weight, weight_scale=scales,
        weight_block_size=16, orig_dtype=torch.bfloat16, bias=bias,
    )
    x = (torch.randn(m, k, device=device) * 0.1).to(torch.bfloat16)

    # A tiny tile budget forces one output channel per tile.
    monkeypatch.setattr(fp4_module, "_WIDE_DECODE_TILE_BYTES", 64)

    actual = module._wide_forward(x, module.bias)

    dense_weight = dequantize_f4_e2m1(
        weight, scale=scales, axis=None, target_dtype=torch.float32
    )
    expected = x.float() @ dense_weight.t()
    if module.bias is not None:
        expected = expected + module.bias.to(torch.float32)
    expected = expected.to(x.dtype)

    assert actual.dtype is x.dtype and actual.shape == (m, n)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("nvfp4", [False, True])
def test_wide_forward_releases_consumed_weight_tile(monkeypatch, nvfp4):
    n, k = 7, 64
    weight = torch.full((n, k // 2), 0x22, dtype=torch.uint8)  # Two E2M1 ones.
    scales = torch.full((n, k // 16), 0x38, dtype=torch.uint8)  # E4M3 one.
    if nvfp4:
        module = NVFP4Linear(
            bits=4, in_features=k, out_features=n, bias=False,
            register_buffers=True, dtype=torch.bfloat16,
        )
        module.weight.copy_(weight)
        module.weight_scale.copy_(scales)
        module.weight_scale_2.fill_(1)
        monkeypatch.setattr(nvfp4_module, "_DECODE_TILE_BYTES", 3 * k * 4)
        name = "_decode_tile"
    else:
        module = TorchFP4Linear(
            in_features=k, out_features=n, weight=weight,
            weight_scale=scales.view(torch.float8_e4m3fn),
            weight_block_size=16, orig_dtype=torch.bfloat16, bias=None,
        )
        monkeypatch.setattr(fp4_module, "_WIDE_DECODE_TILE_BYTES", 3 * k * 4)
        name = "_wide_weight_tile"

    tiles = _track_decoded_tiles(monkeypatch, module, name)
    x = torch.arange(1, 6, dtype=torch.float32)[:, None].expand(-1, k)
    actual = module._wide_forward(x, None)
    assert len(tiles) == 3
    assert torch.equal(actual, x[:, :1].expand(-1, n) * k)


def _track_decoded_tiles(monkeypatch, module, name):
    decode = getattr(module, name)
    tiles = []

    def track(*args):
        assert all(ref() is None for ref in tiles)
        tile = decode(*args)
        tiles.append(weakref.ref(tile))
        return tile

    monkeypatch.setattr(module, name, track)
    return tiles


def test_nvfp4_dequantize_releases_consumed_tiles(monkeypatch):
    module = NVFP4Linear(
        bits=4, in_features=64, out_features=7, bias=False,
        register_buffers=True, dtype=torch.bfloat16,
    )
    module.weight.fill_(0x22)
    module.weight_scale.fill_(0x38)
    module.weight_scale_2.fill_(1)
    monkeypatch.setattr(nvfp4_module, "_DECODE_TILE_BYTES", 3 * 64 * 8)
    tiles = _track_decoded_tiles(monkeypatch, module, "_decode_tile")
    actual = module.dequantize_weight()
    assert len(tiles) == 3
    assert torch.equal(actual, torch.ones(7, 64))


@_CUDA
def test_nvfp4_loaded_scale_check_avoids_full_grid_masks():
    module = NVFP4Linear(
        bits=4, in_features=4096, out_features=4096, bias=False,
        register_buffers=True, dtype=torch.bfloat16,
    ).cuda()
    module.weight_scale.fill_(126)
    peak = _peak_cuda_bytes(module._validate_loaded_state)
    assert peak < _MIB, peak

    module.weight_scale[0, 1] = 127
    module.weight_scale[-1, -1] = 255
    with pytest.raises(ValueError, match=r"2 invalid E4M3 code.*first=127"):
        module._validate_loaded_state()


@_CUDA
def test_nvfp4_range_validation_releases_consumed_tiles():
    module = NVFP4Linear(
        bits=4, in_features=2048, out_features=4097, bias=False,
        register_buffers=True, dtype=torch.bfloat16,
    ).cuda()
    # The worst-case E2M1 magnitude overflows, but the actual codes are ones.
    module.weight_scale.fill_(0x38)
    module.weight_scale_2.fill_(1e38)
    module.weight.fill_(0x22)
    peak = _peak_cuda_bytes(module._validate_loaded_state)
    assert peak < 64 * _MIB, peak

    # The short last tile must still be checked.
    module.weight[-1, -1] = 0x72
    with pytest.raises(ValueError, match="non-finite"):
        module._validate_loaded_state()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("active, expected", [(0.0, True), (-1.0, True), (2**-24, False), (2**-23, True), (11000.0, False)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fp4_scale_range_ignores_zeros_without_mutating_scales(device, active, expected, dtype):
    scales = torch.tensor([[0.0, active], [-0.0, 0.0]], device=device, dtype=dtype).T
    original = scales.clone()
    assert TorchFP4Linear._scale_grid_in_range(None, scales, torch.float16) is expected
    assert torch.equal(scales.T.view(torch.uint8), original.T.view(torch.uint8))


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_fp4_scale_range_avoids_nonzero_indices(dtype):
    scales = torch.ones(1024, 1024, dtype=dtype, device="cuda")
    scales[:, 0] = 0
    peak = _peak_cuda_bytes(lambda: TorchFP4Linear._scale_grid_in_range(None, scales, torch.float16))
    # One private FP32 magnitude grid, its boolean mask and reduction scratch.
    assert peak < 6 * _MIB


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_nvfp4_code_rounding_preserves_ties_and_saturation(device):
    values = torch.tensor([0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 5.5, 6, 9, float("inf")], device=device)
    expected = torch.tensor([0, 0, 2, 2, 4, 4, 6, 6, 7, 7, 7, 7], dtype=torch.uint8, device=device)
    inputs = torch.stack((values, -values)).T
    codes = w4a_nvfp4_module._fp4_codes(inputs)
    assert torch.equal(codes[:, 0], expected)
    assert codes[0, 1].item() == 0
    assert torch.equal(codes[1:, 1], expected[1:] + 8)
    assert torch.equal(inputs, torch.stack((values, -values)).T)


@_CUDA
def test_nvfp4_code_rounding_bounds_scratch():
    values = torch.randn(1024, 4096, device="cuda")
    peak = _peak_cuda_bytes(lambda: w4a_nvfp4_module._fp4_codes(values))
    # One FP32 magnitude, one byte per code, and one comparison mask.
    assert peak < 7 * values.numel()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("active, expected", [(0.0, True), (-1.0, True), (64.03125, False)])
def test_fp4_scale_exact_handles_strided_sparse_grid(device, active, expected):
    scales = torch.zeros((32, 64), dtype=torch.float32, device=device).T
    scales[-1, -1] = active
    original = scales.clone()
    assert TorchFP4Linear._scale_grid_exact(None, scales, torch.float16) is expected
    assert torch.equal(scales, original)


@_CUDA
def test_fp4_scale_exact_bounds_nonzero_coordinates():
    scales = torch.ones(1024, 1024, device="cuda")
    scales[:, 0] = 0
    peak = _peak_cuda_bytes(lambda: TorchFP4Linear._scale_grid_exact(None, scales, torch.float16))
    # One index per active element plus source, mask and gathered FP32 scales.
    assert peak < 19 * _MIB
