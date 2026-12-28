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
