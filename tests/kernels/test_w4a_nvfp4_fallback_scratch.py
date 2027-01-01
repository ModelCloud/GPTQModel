# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound W4A NVFP4 portable decode and group-accumulation scratch.

The Torch fallbacks of ``nvfp4_decode`` and ``nvfp4_accumulate_group`` used
full output-sized FP32 planes beside the returned output.  The fallback is the
active path whenever the NVRTC driver is unavailable and whenever a dimension
exceeds the native kernel's launch grid.  Both helpers now process bounded row
chunks while preserving the native per-element FP32 operation order.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.nn_modules.qlinear.w4a_nvfp4_cuda as nvfp4_cuda
from gptqmodel.nn_modules.qlinear.w4a_nvfp4_cuda import (
    nvfp4_accumulate_group,
    nvfp4_decode,
)


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch, "float4_e2m1fn_x2"),
    reason="CUDA and native FP4 dtype required",
)
_MIB = 1024 * 1024


def _peak_cuda_bytes(fn) -> int:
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


def _random_nvfp4_operand(rows: int, width: int):
    padded = (rows + 127) // 128 * 128
    codes = torch.randint(
        0, 256, (rows, width // 2), dtype=torch.uint8, device="cuda"
    ).view(torch.float4_e2m1fn_x2)
    scales = torch.randint(
        0, 127, (width // 128, padded * 8), dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e4m3fn)
    return codes, scales, padded


def _decode_oracle(codes, scales, global_scale, padded):
    """Independent FP64 unswizzle and E2M1 table decode."""
    rows, half_width = codes.shape
    width = half_width * 2
    groups = width // 128
    blocks = padded // 128
    local = (
        scales.view(torch.uint8)
        .reshape(groups, blocks, 2, 32, 4, 4)
        .permute(1, 4, 3, 0, 2, 5)
        .reshape(padded, width // 16)[:rows]
    )
    local = local.contiguous().view(torch.float8_e4m3fn).to(torch.float64)
    raw = codes.view(torch.uint8)
    values = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(
        rows, width // 16, 16
    )
    nibbles = torch.tensor(
        (
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ),
        dtype=torch.float64,
        device=codes.device,
    )
    decoded = nibbles[values.long()]
    return (
        decoded * local[..., None] * global_scale.to(torch.float64)
    ).reshape(rows, width)


@_CUDA
@pytest.mark.parametrize("rows,width", [(7, 256), (129, 256), (1025, 4096)])
@pytest.mark.parametrize(
    "output_dtype", [torch.float32, torch.float16, torch.bfloat16]
)
def test_nvfp4_decode_portable_fallback_matches_native_bits(
    monkeypatch, rows, width, output_dtype
):
    if nvfp4_cuda.driver is None:
        pytest.skip("native NVRTC driver unavailable for the bitwise control")
    codes, scales, _ = _random_nvfp4_operand(rows, width)
    global_scale = torch.tensor(0.03125, device="cuda")
    expected = nvfp4_decode(codes, scales, global_scale, width, output_dtype)
    monkeypatch.setattr(nvfp4_cuda, "driver", None)
    actual = nvfp4_decode(codes, scales, global_scale, width, output_dtype)
    assert actual.dtype is output_dtype
    assert actual.shape == (rows, width)
    assert torch.equal(
        actual.view(torch.uint8), expected.view(torch.uint8)
    )


@_CUDA
@pytest.mark.parametrize("rows,width", [(7, 256), (129, 256)])
@pytest.mark.parametrize(
    "output_dtype", [torch.float32, torch.float16, torch.bfloat16]
)
def test_nvfp4_decode_portable_fallback_matches_fp64_oracle(
    monkeypatch, rows, width, output_dtype
):
    codes, scales, padded = _random_nvfp4_operand(rows, width)
    global_scale = torch.tensor(0.03125, device="cuda")
    monkeypatch.setattr(nvfp4_cuda, "driver", None)
    actual = nvfp4_decode(codes, scales, global_scale, width, output_dtype)
    expected = _decode_oracle(codes, scales, global_scale, padded)
    assert actual.dtype is output_dtype
    torch.testing.assert_close(
        actual.to(torch.float64), expected, rtol=1e-5, atol=1e-6
    )


@_CUDA
@pytest.mark.parametrize("layout", ["codes_rows", "codes_columns", "scales_rows", "scales_columns"])
def test_nvfp4_decode_portable_fallback_accepts_strided_operands(monkeypatch, layout):
    rows, width = 129, 256
    codes, scales, _ = _random_nvfp4_operand(rows, width)
    source = codes if layout.startswith("codes") else scales
    if layout.endswith("rows"):
        storage = torch.empty(
            (source.shape[0], source.shape[1] + 8), device="cuda", dtype=source.dtype
        )
        view = storage[:, : source.shape[1]]
    else:
        storage = torch.empty(
            (source.shape[0], source.shape[1] * 2), device="cuda", dtype=source.dtype
        )
        view = storage[:, ::2]
    view.view(torch.uint8).copy_(source.view(torch.uint8))
    assert not view.is_contiguous()
    global_scale = torch.tensor(0.03125, device="cuda")
    monkeypatch.setattr(nvfp4_cuda, "driver", None)
    expected = nvfp4_decode(codes, scales, global_scale, width, torch.float32)
    actual = nvfp4_decode(
        view if layout.startswith("codes") else codes,
        view if layout.startswith("scales") else scales,
        global_scale,
        width,
        torch.float32,
    )
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@_CUDA
def test_nvfp4_decode_portable_fallback_peak_is_bounded(monkeypatch):
    rows, width = 2048, 4096
    codes, scales, _ = _random_nvfp4_operand(rows, width)
    global_scale = torch.tensor(0.03125, device="cuda")
    monkeypatch.setattr(nvfp4_cuda, "driver", None)
    peak = _peak_cuda_bytes(
        lambda: nvfp4_decode(codes, scales, global_scale, width, torch.float32)
    )
    # The old fallback held several full 2048 x 4096 FP32 planes and peaked
    # at 138 MiB.  The bounded path keeps one 16 MiB row chunk plus the
    # returned 32 MiB FP32 output.
    assert peak < 50 * _MIB, (
        f"nvfp4_decode fallback peaked at {peak / _MIB:.1f} MiB for a "
        "2048 x 4096 FP32 output; expected bounded row chunks."
    )


@_CUDA
def test_nvfp4_decode_portable_fallback_replays_cuda_graph(monkeypatch):
    rows, width = 8, 256
    codes, scales, _ = _random_nvfp4_operand(rows, width)
    global_scale = torch.tensor(0.03125, device="cuda")
    monkeypatch.setattr(nvfp4_cuda, "driver", None)
    expected = nvfp4_decode(codes, scales, global_scale, width, torch.float32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = nvfp4_decode(codes, scales, global_scale, width, torch.float32)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))

    next_codes, next_scales, _ = _random_nvfp4_operand(rows, width)
    codes.view(torch.uint8).copy_(next_codes.view(torch.uint8))
    scales.view(torch.uint8).copy_(next_scales.view(torch.uint8))
    expected = nvfp4_decode(codes, scales, global_scale, width, torch.float32)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.uint8), expected.view(torch.uint8))


def _accumulate_oracle(groups, rows, columns, global_scale, token_scale, bias, out_dtype):
    total = torch.zeros((rows, columns), dtype=torch.float32, device="cuda")
    for both, scales in groups:
        total += (
            both[:, :columns] + 4.0 * both[:, columns:]
        ) * scales.float()
    total *= global_scale
    if token_scale is not None:
        total *= token_scale[:, None]
    if bias is not None:
        total += bias
    return total.to(out_dtype)


@_CUDA
@pytest.mark.parametrize("rows,columns", [(293, 14336), (2048, 4096)])
@pytest.mark.parametrize("bias_dtype", [None, torch.float32, torch.bfloat16])
def test_nvfp4_accumulate_portable_fallback_matches_native_bits(
    monkeypatch, rows, columns, bias_dtype
):
    if nvfp4_cuda.driver is None:
        pytest.skip("native NVRTC driver unavailable for the bitwise control")
    torch.manual_seed(rows + columns)
    both = torch.randn((rows, 2 * columns), device="cuda", dtype=torch.float32)
    group_scales = torch.rand(columns, device="cuda", dtype=torch.float32)
    global_scale = torch.tensor(0.75, device="cuda")
    token_scale = torch.rand(rows, device="cuda", dtype=torch.float32)
    bias = (
        None
        if bias_dtype is None
        else torch.randn(columns, device="cuda", dtype=bias_dtype)
    )
    for first, last in ((True, False), (False, False), (False, True), (True, True)):
        native_acc = torch.randn((rows, columns), device="cuda")
        portable_acc = native_acc.clone()
        native_out = torch.empty(
            (rows, columns), device="cuda", dtype=torch.bfloat16
        )
        portable_out = torch.empty_like(native_out)
        nvfp4_accumulate_group(
            both, group_scales, global_scale, bias, native_acc, native_out,
            first=first, last=last, token_scale=token_scale,
        )
        monkeypatch.setattr(nvfp4_cuda, "driver", None)
        nvfp4_accumulate_group(
            both, group_scales, global_scale, bias, portable_acc, portable_out,
            first=first, last=last, token_scale=token_scale,
        )
        if last:
            assert torch.equal(native_out, portable_out)
        else:
            assert torch.equal(native_acc, portable_acc)


@_CUDA
def test_nvfp4_accumulate_portable_fallback_matches_torch_oracle(monkeypatch):
    rows, columns = 293, 14336
    torch.manual_seed(91)
    global_scale = torch.tensor(0.75, device="cuda")
    token_scale = torch.rand(rows, device="cuda", dtype=torch.float32)
    bias = torch.randn(columns, device="cuda", dtype=torch.float32)
    accumulator = torch.empty((rows, columns), device="cuda", dtype=torch.float32)
    output = torch.empty((rows, columns), device="cuda", dtype=torch.bfloat16)
    groups = []
    for group in range(3):
        both = torch.randn((rows, 2 * columns), device="cuda", dtype=torch.float32)
        group_scales = torch.rand(columns, device="cuda", dtype=torch.float32)
        groups.append((both, group_scales))
        monkeypatch.setattr(nvfp4_cuda, "driver", None)
        nvfp4_accumulate_group(
            both, group_scales, global_scale, bias, accumulator, output,
            first=group == 0, last=group == 2, token_scale=token_scale,
        )
    expected = _accumulate_oracle(
        groups, rows, columns, global_scale, token_scale, bias, torch.bfloat16
    )
    assert torch.equal(output, expected)


@_CUDA
def test_nvfp4_accumulate_portable_fallback_peak_is_bounded(monkeypatch):
    rows, columns = 2048, 14336
    torch.manual_seed(17)
    both = torch.randn((rows, 2 * columns), device="cuda", dtype=torch.float32)
    group_scales = torch.rand(columns, device="cuda", dtype=torch.float32)
    global_scale = torch.tensor(0.75, device="cuda")
    bias = torch.randn(columns, device="cuda", dtype=torch.float32)
    token_scale = torch.rand(rows, device="cuda", dtype=torch.float32)
    accumulator = torch.empty((rows, columns), device="cuda", dtype=torch.float32)
    output = torch.empty((rows, columns), device="cuda", dtype=torch.bfloat16)
    monkeypatch.setattr(nvfp4_cuda, "driver", None)
    peak = _peak_cuda_bytes(
        lambda: nvfp4_accumulate_group(
            both, group_scales, global_scale, bias, accumulator, output,
            first=False, last=True, token_scale=token_scale,
        )
    )
    # The old fallback materialized an extra 2048 x 14336 FP32 total and
    # intermediate product, adding 224 MiB.  The bounded path keeps one
    # 16 MiB FP32 work plane.
    assert peak < 24 * _MIB, (
        f"nvfp4_accumulate_group fallback peaked at {peak / _MIB:.1f} MiB for "
        "2048 x 14336 FP32 planes; expected bounded row chunks."
    )


@_CUDA
def test_nvfp4_activation_decode_all_e4m3_scales():
    from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation

    codes = torch.full((128, 64), 0x22, device="cuda", dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scales = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(1, 4).view(torch.float8_e4m3fn)
    global_scale = torch.tensor(1.0, device="cuda")
    activation = W4AActivation("w4a_nvfp4", codes, scales, (128, 128), torch.float32, global_scale)
    actual = activation.decode()
    expected = _decode_oracle(codes, scales, global_scale, 128).float()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[expected == 0]), torch.signbit(expected[expected == 0]))
