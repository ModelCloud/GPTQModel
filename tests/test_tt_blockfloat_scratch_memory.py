# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transient scratch bounds for the dense block-float fallback.

The portable path decodes the packed weights before ``F.linear``.  Decoding
every output row at once used to hold a full FP32 weight beside the activation
and the FP32 result.  It now decodes and multiplies one bounded output-row
tile at a time.  These tests pin the peak allocation, the tile boundaries,
and bitwise parity with the full decode.
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.nn_modules.qlinear import tt_blockfloat as tt_blockfloat_module
from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
from gptqmodel.utils.backend import BACKEND


def _layer(
    n: int = 64,
    k: int = 64,
    *,
    bits: int = 4,
    block: int = 16,
    block_axis: str = "in",
    dtype: torch.dtype = torch.bfloat16,
    bias: bool = True,
):
    layer = TTBlockfloatLinear(
        bits=bits,
        in_features=k,
        out_features=n,
        bias=bias,
        backend=BACKEND.TT_BLOCKFLOAT,
        dtype=dtype,
        block=block,
        block_axis=block_axis,
    )
    rows, cols = (n, k) if block_axis == "in" else (k, n)
    generator = torch.Generator().manual_seed(401)
    codes = torch.randint(0, 1 << bits, (rows * cols,), dtype=torch.int64, generator=generator)
    packed = tt_blockfloat_module.packed_code_bytes(rows * cols, bits)
    packed_codes = torch.empty(packed, dtype=torch.uint8)
    # Pack two 4-bit codes per byte, or one 8-bit code per byte.
    if bits == 4:
        flat = torch.nn.functional.pad(codes, (0, codes.numel() % 2))
        packed_codes = flat[0::2].to(torch.uint8) | (flat[1::2].to(torch.uint8) << 4)
    else:
        packed_codes = codes.to(torch.uint8)
    exponents = torch.randint(-6, 4, (rows, cols // block), dtype=torch.int8, generator=generator)
    layer.set_packed_state(packed_codes, exponents)
    if bias:
        layer.bias.copy_(torch.linspace(-0.7, 0.4, n))
    return layer.eval()


def _cpu_peak_mib(fn) -> float:
    """Peak live CPU allocation during ``fn``, from the profiler memory trace."""

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        fn()
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "trace.json")
        prof.export_chrome_trace(path)
        with open(path, encoding="utf-8") as handle:
            trace = json.load(handle)
    allocated = [
        event["args"]["Total Allocated"]
        for event in trace["traceEvents"]
        if event.get("name") == "[memory]" and "Total Allocated" in event.get("args", {})
    ]
    assert allocated, "profiler did not record any CPU memory events"
    return (max(allocated) - allocated[0]) / 2**20


def test_dense_fallback_peak_is_bounded_and_matches_full_decode():
    """A 4096 x 4096 bf16 layer must not hold its full FP32 weight transiently."""

    n = k = 4096
    layer = _layer(n=n, k=k, bits=4, dtype=torch.bfloat16)
    x = torch.randn(4, k, dtype=torch.bfloat16)

    with torch.inference_mode():
        peak_mib = _cpu_peak_mib(lambda: layer(x))
        actual = layer(x)
        expected = F.linear(x.float(), layer.dequantize(dtype=torch.float32), layer.bias.float()).to(x.dtype)

    # The full FP32 weight alone is 64 MiB, so the pre-fix path peaked above
    # 80 MiB.  A 32 MiB tile plus the packed intermediates stays below 64 MiB.
    assert peak_mib < 64, f"dense fallback peaked at {peak_mib:.1f} MiB"
    assert actual.dtype is x.dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("block_axis", ["in", "out"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_tiled_dense_fallback_matches_full_linear(monkeypatch, block_axis, bits, dtype):
    """Every output-row tile must be bitwise identical to the full decode."""

    n, k = 64, 64
    layer = _layer(n=n, k=k, bits=bits, block=16, block_axis=block_axis, dtype=dtype)
    # Force four 16-row tiles instead of the 32 MiB default.
    monkeypatch.setattr(
        tt_blockfloat_module,
        "_DENSE_LINEAR_SCRATCH_BUDGET_BYTES",
        16 * k * 4,
        raising=False,
    )
    x = torch.randn(7, k, dtype=dtype)

    with torch.inference_mode():
        actual = layer(x)
        weight = layer.dequantize(dtype=torch.float32)
        expected = F.linear(
            x.float() if dtype is not torch.float32 else x,
            weight,
            None if layer.bias is None else layer.bias.float(),
        )
        if dtype is not torch.float32:
            expected = expected.to(dtype)

    assert actual.dtype is dtype
    assert torch.equal(actual, expected)


def test_out_axis_tiled_decode_slices_whole_blocks(monkeypatch):
    """Out-axis storage slices packed exponent fields on block boundaries."""

    n, k = 64, 48
    layer = _layer(n=n, k=k, bits=4, block=16, block_axis="out")
    monkeypatch.setattr(tt_blockfloat_module, "_DENSE_LINEAR_SCRATCH_BUDGET_BYTES", 16 * k * 4)
    tile_rows = layer._weight_tile_rows(torch.float32)
    assert tile_rows % layer.block == 0

    x = torch.randn(3, k, dtype=torch.bfloat16)
    with torch.inference_mode():
        actual = layer(x)
        expected = F.linear(x.float(), layer.dequantize(dtype=torch.float32), layer.bias.float()).to(x.dtype)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("axis", ["in", "out"])
@pytest.mark.parametrize("bits,block,n", [(2, 2, 6), (2, 2, 8), (4, 3, 9)])
def test_tied_software_blocks_cross_byte_boundaries(monkeypatch, axis, bits, block, n):
    from gptqmodel.utils.tt_blockfloat_quant import _pack_codes

    table = tt_blockfloat_module.TTBlockfloatEmbedding(n, n, bits=bits, block=block, block_axis=axis)
    codes = torch.arange(n * n).remainder((1 << bits) - 1).to(torch.uint8)
    table.codes.copy_(_pack_codes(codes, bits))
    table.exponents.copy_(torch.arange(table.exponents.numel()).view_as(table.exponents) % 4)
    head = tt_blockfloat_module.TTBlockfloatTiedHead(table)
    monkeypatch.setattr(tt_blockfloat_module, "_DENSE_LINEAR_SCRATCH_BUDGET_BYTES", block * n * 4)
    assert torch.equal(head(torch.eye(n)), table.dequantize().T)
