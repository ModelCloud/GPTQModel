# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Residual native CPTC/FITQ forward workspace bounds."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization.cptc import CPTCSpec, decode_weight, gaussian_table
from gptqmodel.utils.cptc import native_ops
from gptqmodel.utils.native_support import native_supported


MIB = 1024 * 1024


@pytest.fixture(scope="module")
def cptc_native():
    if not torch.cuda.is_available():
        pytest.skip("CPTC native kernels need a CUDA SM80+ or ROCm RDNA4 device")
    device = torch.device("cuda", torch.cuda.current_device())
    if not native_supported(device):
        pytest.skip("CPTC has native kernels for CUDA SM80+ and ROCm gfx1200/gfx1201")
    ops = native_ops(device)
    assert ops is not None
    return device, ops


def _operands(device, n, k, spec):
    rng = torch.Generator(device=device).manual_seed(4711)
    blocks = (k + spec.block_size - 1) // spec.block_size
    packed = torch.randint(
        0, 256, (n, blocks, spec.block_bytes), dtype=torch.uint8, generator=rng, device=device
    )
    table = gaussian_table(spec, device).to(torch.bfloat16).view(torch.int16).contiguous()
    coeffs = torch.tensor(spec.coefficients(), dtype=torch.int32, device=device)
    return packed, table, coeffs


def test_cptc_native_mma_bounds_split_partial_scratch(cptc_native):
    device, ops = cptc_native
    spec = CPTCSpec(bits=4, trellis_depth=16)
    n, k, rows = 16384, 1025, 16
    packed, table, coeffs = _operands(device, n, k, spec)
    rng = torch.Generator(device=device).manual_seed(9182)
    x = torch.randn((rows, k), dtype=torch.bfloat16, generator=rng, device=device)

    # Warm the kernel so the measurement isolates the partial workspace.
    warm = ops.mma(x, packed, table, coeffs, None, spec.bits, spec.trellis_depth, spec.shift)
    del warm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = ops.mma(x, packed, table, coeffs, None, spec.bits, spec.trellis_depth, spec.shift)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base

    # Nine K-block splits held a 16 x 16384 x 9 FP32 partial (9 MiB) plus the
    # 1 MiB sum output; the 8 MiB split budget keeps the call below 8 MiB.
    assert peak < 8 * MIB, f"CPTC MMA held {peak / MIB:.2f} MiB of split scratch"
    assert out.shape == (rows, n) and out.dtype == torch.float32

    # Independent Torch decoder + FP64 matmul, never the native MMA partial.
    weight = decode_weight(packed, table, coeffs, None, spec, k)
    expected = (x.double() @ weight.double().T).float()
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-3)

    # Repeated calls are deterministic and do not retain the partial buffer.
    again = ops.mma(x, packed, table, coeffs, None, spec.bits, spec.trellis_depth, spec.shift)
    assert torch.equal(out, again)
    del again


def test_cptc_native_mma_control_matches_fp64_oracle(cptc_native):
    device, ops = cptc_native
    spec = CPTCSpec(bits=4, trellis_depth=12)
    n, k, rows = 1031, 257, 7
    packed, table, coeffs = _operands(device, n, k, spec)
    rng = torch.Generator(device=device).manual_seed(9173)
    x = torch.randn((rows, k), dtype=torch.bfloat16, generator=rng, device=device)
    weight = decode_weight(packed, table, coeffs, None, spec, k)
    expected = (x.double() @ weight.double().T).float()
    out = ops.mma(x, packed, table, coeffs, None, spec.bits, spec.trellis_depth, spec.shift)
    torch.testing.assert_close(out, expected, rtol=2e-3, atol=2e-3)
