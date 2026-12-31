# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Repack byte order and transient-allocation bounds for AllSpark CUDA.

The checkpoint words are already a little-endian byte stream of 8-bit codes.
Repacking must read those bytes directly instead of widening every code to
int64 (AWQ) or broadcasting the packed int32 words twice (GPTQ), which made a
single-layer repack allocate multiple times the size of the packed weight.
"""

from __future__ import annotations

import gc

import pytest
import torch

import gptqmodel.utils.allspark as allspark_utils
from gptqmodel.nn_modules.qlinear.allspark import AllSparkLinear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.allspark import (
    allspark_repack,
    allspark_repack_awq,
    allspark_supported,
    prewarm_allspark_extension,
)
from gptqmodel.utils.rocm import IS_ROCM


pytestmark = pytest.mark.skipif(
    IS_ROCM or not allspark_supported(),
    reason="AllSpark CUDA (Ampere+) GPU required",
)


def _peak_delta_mb(fn) -> tuple[object, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return result, (peak - baseline) / 2**20


def _n32k16_reference(codes: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """Independent Torch reconstruction of the kernel's N32K16 swizzle."""
    n_32align = (n + 31) // 32 * 32
    n_idx = torch.arange(n_32align, device=codes.device)[:, None]
    k_idx = torch.arange(k, device=codes.device)[None, :]
    n_rep = n_idx.expand(n_32align, k)
    k_rep = k_idx.expand(n_32align, k)
    q = k_rep % 8
    i_row = (n_rep // 4) % 8
    lane_hi = ((n_rep // 4) // 8) % 4
    by = (n_rep // 4) // 32
    dst_col = (n_rep % 4) * k + k_rep - q
    bx = dst_col // 256
    warp = (dst_col // 64) % 4
    a = (dst_col // 8) % 8
    src_row = bx * 64 + warp * 16 + (a // 2) * 2 + ((q % 4) // 2) * 8 + (q % 4) % 2
    src_col = by * 128 + lane_hi * 32 + (a % 2) * 16 + (q // 4) * 8 + i_row
    valid = (src_row < k) & (src_col < n)
    out = torch.zeros((n_32align, k), dtype=torch.uint8, device=codes.device)
    out[valid] = codes[src_row[valid], src_col[valid]]
    return out


def _scale_reorder_reference(
    scales: torch.Tensor, k: int, n: int, group_size: int
) -> torch.Tensor:
    groups = 1 if group_size in (-1, k) else k // group_size
    n_32align = (n + 31) // 32 * 32
    dst = torch.arange(n_32align, device=scales.device)
    by = dst // 128
    r = dst % 128
    warp = r // 32
    a = (r % 32) // 4
    b = (r % 32) % 4
    src = by * 128 + warp * 32 + b * 8 + a
    out = torch.zeros((groups, n_32align), dtype=scales.dtype, device=scales.device)
    valid = src < n
    flat = scales.reshape(groups, n)
    for group in range(groups):
        out[group, valid] = flat[group, src[valid]]
    return out[0] if groups == 1 else out


def test_gptq_repack_reads_each_k_code_byte_in_order():
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    k, n = 80, 272
    dtype = torch.float16
    gen = torch.Generator(device="cuda").manual_seed(11)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    scales = torch.rand(1, n, device="cuda", dtype=dtype, generator=gen)

    # Independent word construction: byte b of word row r holds k = 4*r + b.
    qweight = torch.zeros(k // 4, n, device="cuda", dtype=torch.int32)
    for r in range(k // 4):
        for b in range(4):
            qweight[r] |= codes[4 * r + b] << (8 * b)

    module = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, dtype=dtype,
    ).cuda()
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales)
    module.post_init()

    expected, _, _ = allspark_repack(codes.to(torch.uint8), scales, n, k)
    assert torch.equal(module.qweight_packed, expected)


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_awq_repack_reads_each_n_code_byte_in_order(group_size):
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    k, n = 256, 272
    dtype = torch.float16
    groups = k // group_size
    gen = torch.Generator(device="cuda").manual_seed(group_size + 17)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    zeros = torch.randint(0, 256, (groups, n), device="cuda", dtype=torch.int32, generator=gen)
    scales = torch.rand(groups, n, device="cuda", dtype=dtype, generator=gen)
    qweight, qzeros = pack_awq(codes, zeros, 8)

    packed, packed_scales, packed_zeros = allspark_repack_awq(
        qweight, qzeros, scales, n, k, group_size
    )
    adjusted = zeros.to(torch.float32) - 128.0
    expected, expected_scales, expected_zeros = allspark_repack(
        codes.to(torch.uint8), scales, n, k,
        zeros=adjusted.to(dtype), group_size=group_size,
    )
    assert torch.equal(packed, expected)
    assert torch.equal(packed_scales, expected_scales)
    assert torch.equal(packed_zeros, expected_zeros)


def test_repack_transient_allocations_stay_near_packed_weight():
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    k, n = 1024, 4096
    dtype = torch.float16
    gen = torch.Generator(device="cuda").manual_seed(3)

    # GPTQ module repack: one byte of codes plus the packed byte buffer.
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    qweight = torch.zeros(k // 4, n, device="cuda", dtype=torch.int32)
    for r in range(k // 4):
        for b in range(4):
            qweight[r] |= codes[4 * r + b] << (8 * b)
    scales = torch.rand(1, n, device="cuda", dtype=dtype, generator=gen)
    module = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, dtype=dtype,
    ).cuda()
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales)
    packed_bytes = n * k
    _, peak_mb = _peak_delta_mb(module.post_init)
    # Old shift+mask path peaked at 32 MiB for this 4 MiB packed weight.
    assert peak_mb <= 4 * packed_bytes / 2**20, (
        f"GPTQ repack peak {peak_mb:.1f} MiB exceeds 4x packed weight"
    )
    del module, codes, qweight, scales

    # AWQ repack: zero-copy byte views, plus one scale-dtype zero buffer.
    group_size = 32
    groups = k // group_size
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    zeros = torch.randint(0, 256, (groups, n), device="cuda", dtype=torch.int32, generator=gen)
    scales = (
        torch.rand(groups, n, device="cuda", dtype=torch.float32, generator=gen) * 0.01
    ).to(dtype)
    qweight, qzeros = pack_awq(codes, zeros, 8)
    packed_bytes = n * k
    _, peak_mb = _peak_delta_mb(
        lambda: allspark_repack_awq(qweight, qzeros, scales, n, k, group_size)
    )
    # Old int64 unpack + mask path peaked at 68 MiB for this 4 MiB packed weight.
    assert peak_mb <= 4 * packed_bytes / 2**20, (
        f"AWQ repack peak {peak_mb:.1f} MiB exceeds 4x packed weight"
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("k", "n", "group_size"),
    [
        (80, 272, -1),
        (256, 272, 32),
        (256, 272, 64),
        (256, 272, 128),
        (512, 512, 32),
        (1024, 4096, -1),
    ],
)
def test_gptq_packed_repack_matches_independent_layout(k, n, group_size, dtype):
    """The packed-word reader reproduces the N32K16 swizzle bit for bit."""
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    gen = torch.Generator(device="cuda").manual_seed(k + n + group_size)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    qweight = torch.zeros(k // 4, n, device="cuda", dtype=torch.int32)
    for r in range(k // 4):
        for b in range(4):
            qweight[r] |= codes[4 * r + b] << (8 * b)
    groups = 1 if group_size in (-1, k) else k // group_size
    scales = (
        torch.rand(groups, n, device="cuda", dtype=torch.float32, generator=gen) * 0.01
    ).to(dtype)
    module = AllSparkLinear(
        bits=8, group_size=group_size, desc_act=False, sym=True,
        in_features=k, out_features=n, dtype=dtype,
    ).cuda()
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales.reshape(1, n) if groups == 1 else scales)
    module.post_init()

    expected = _n32k16_reference(codes.to(torch.uint8), k, n)
    expected_scales = _scale_reorder_reference(scales, k, n, group_size)
    assert torch.equal(module.qweight_packed, expected)
    assert torch.equal(module.scales_packed, expected_scales)


def test_gptq_repack_peak_does_not_materialize_code_plane():
    """The packed repack reads int32 words directly, with no (K, N) byte plane.

    ``origin/main`` allocates an unpacked (K, N) uint8 ``codes`` tensor beside
    the packed output, so its peak delta is twice the packed weight (8 MiB at
    1024 x 4096).  Reading the checkpoint words in the kernel removes that
    plane and leaves only the packed output (4 MiB).
    """
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    k, n = 1024, 4096
    dtype = torch.float16
    gen = torch.Generator(device="cuda").manual_seed(3)
    qweight = torch.randint(
        0, 2**31 - 1, (k // 4, n), device="cuda", dtype=torch.int32, generator=gen
    )
    scales = torch.rand(1, n, device="cuda", dtype=dtype, generator=gen)
    module = AllSparkLinear(
        bits=8, group_size=-1, desc_act=False, sym=True,
        in_features=k, out_features=n, dtype=dtype,
    ).cuda()
    module.qweight.data.copy_(qweight)
    module.scales.data.copy_(scales)
    packed_bytes = n * k
    _, peak_mb = _peak_delta_mb(module.post_init)
    # A full (K, N) code plane would add another packed_bytes (4 MiB) on top
    # of the packed output.  Allow allocator alignment but reject that copy.
    assert peak_mb <= 1.5 * packed_bytes / 2**20, (
        f"GPTQ repack peak {peak_mb:.1f} MiB materialized an extra code plane; "
        f"packed weight is {packed_bytes / 2**20:.1f} MiB"
    )


def test_gptq_packed_repack_api_matches_unpacked_path():
    """The public packed helper matches the existing unpacked repack."""
    repack_packed = getattr(allspark_utils, "allspark_repack_gptq_packed", None)
    if repack_packed is None:
        pytest.skip("packed GPTQ repack API not present")
    assert prewarm_allspark_extension(), "AllSpark extension failed to build"
    for k, n, group_size in ((80, 272, -1), (256, 272, 32), (512, 512, 128)):
        gen = torch.Generator(device="cuda").manual_seed(k + n + group_size)
        codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
        qweight = torch.zeros(k // 4, n, device="cuda", dtype=torch.int32)
        for r in range(k // 4):
            for b in range(4):
                qweight[r] |= codes[4 * r + b] << (8 * b)
        groups = 1 if group_size in (-1, k) else k // group_size
        scales = torch.rand(
            groups, n, device="cuda", dtype=torch.float16, generator=gen
        )
        packed, packed_scales, packed_zeros = repack_packed(
            qweight, scales, n, k, group_size=group_size
        )
        expected, expected_scales, expected_zeros = allspark_repack(
            codes.to(torch.uint8), scales, n, k, group_size=group_size
        )
        assert torch.equal(packed, expected)
        assert torch.equal(packed_scales, expected_scales)
        assert packed_zeros is expected_zeros is None

    k, n, group_size = 256, 272, 32
    gen = torch.Generator(device="cuda").manual_seed(17)
    codes = torch.randint(0, 256, (k, n), device="cuda", dtype=torch.int32, generator=gen)
    qweight = torch.zeros(k // 4, n, device="cuda", dtype=torch.int32)
    for r in range(k // 4):
        for b in range(4):
            qweight[r] |= codes[4 * r + b] << (8 * b)
    groups = k // group_size
    scales = torch.rand(
        groups, n, device="cuda", dtype=torch.float16, generator=gen
    )
    zeros = (
        torch.randint(0, 256, (groups, n), device="cuda", dtype=torch.int32, generator=gen)
        - 128
    ).to(torch.float16)
    packed, packed_scales, packed_zeros = repack_packed(
        qweight, scales, n, k, zeros=zeros, group_size=group_size
    )
    expected, expected_scales, expected_zeros = allspark_repack(
        codes.to(torch.uint8), scales, n, k, zeros=zeros, group_size=group_size
    )
    assert torch.equal(packed, expected)
    assert torch.equal(packed_scales, expected_scales)
    assert torch.equal(packed_zeros, expected_zeros)


def test_gptq_packed_repack_contiguous_offset_view():
    """A contiguous int32 slice may start between 16-byte vector boundaries."""
    assert prewarm_allspark_extension()
    k = n = 128
    words = torch.arange(k // 4 * n + 1, dtype=torch.int32, device="cuda")
    qweight = words[1:].view(k // 4, n)
    assert qweight.is_contiguous() and qweight.data_ptr() % 16 == 4
    scales = torch.ones(1, n, dtype=torch.float16, device="cuda")
    codes = qweight.view(torch.uint8).view(k // 4, n, 4).transpose(1, 2).reshape(k, n)
    expected, expected_scales, _ = allspark_repack(codes, scales, n, k)
    packed, packed_scales, _ = allspark_utils.allspark_repack_gptq_packed(qweight, scales, n, k)
    assert torch.equal(packed, expected)
    assert torch.equal(packed_scales, expected_scales)
