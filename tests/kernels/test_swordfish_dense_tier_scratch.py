# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded transient weight scratch for the Swordfish dense tier.

The dense tier dequantizes a packed Swordfish layer into a dense panel before
one or more cuBLAS GEMMs.  The Python planner pins the panel-width policy on
CPU; the native peak/oracle check runs on Blackwell hardware (SM100+).
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils import swordfish as swordfish_utils
from gptqmodel.utils.swordfish import (
    swordfish_dequant_dense,
    swordfish_mm,
    swordfish_runtime_available,
)


requires_swordfish = pytest.mark.skipif(
    not swordfish_runtime_available(),
    reason="Swordfish SM100/SM103/SM110 runtime required",
)


@pytest.mark.parametrize(
    ("in_features", "out_features", "bits", "expected_panel"),
    (
        # K-heavy layers tile with a power-of-two panel within the 16 MiB budget.
        (14336, 4096, 4, 512),
        (8192, 4096, 4, 1024),
        (8192, 4096, 8, 1024),
        (14336, 4096, 8, 512),
        # Wide-N 4-bit layers tile; the 11008-column layer leaves a 768-column
        # final block-aligned panel.
        (4096, 11008, 4, 2048),
        # Exact boundary K == 2N tiles, one 64-column step below does not.
        (8192, 4096, 4, 1024),
        (8064, 4096, 4, 4096),
        # Exact boundary N == 2K does not tile, one 64-column step above does.
        (4096, 8192, 4, 8192),
        (4096, 8256, 4, 2048),
        # Controls: square and near-square layers keep the single GEMM.
        (4096, 4096, 4, 4096),
        (4096, 4096, 8, 4096),
        (8192, 8192, 4, 8192),
        # 8-bit wide-N layers keep the full width (measured prefill regression).
        (4096, 11008, 8, 11008),
        (4096, 8256, 8, 8256),
    ),
)
def test_swordfish_dense_panel_policy_passed_to_native(
    monkeypatch, in_features, out_features, bits, expected_panel
):
    calls = []
    sentinel = object()

    class FakeApi:
        def op(self, namespace, name):
            def record(*args):
                calls.append((namespace, name, args))
                return sentinel

            return record

    monkeypatch.setattr(swordfish_utils, "_extension_api", lambda: FakeApi())
    a = torch.empty(1, dtype=torch.float16)
    b_packed = torch.empty(1, dtype=torch.int32)
    group_scales = torch.empty(1, dtype=torch.float16)

    result = swordfish_mm(
        a=a,
        b_packed=b_packed,
        group_scales=group_scales,
        group_size=128,
        size_k=in_features,
        size_n=out_features,
        num_bits=bits,
        dense_m_override=0,
        deterministic=True,
    )

    assert result is sentinel
    assert len(calls) == 1
    namespace, name, args = calls[0]
    assert (namespace, name) == ("swordfish", "swordfish_mm")
    assert len(args) == 11, (
        "swordfish_mm must forward the dense panel width to the native op"
    )
    assert args[-1] == expected_panel


@requires_swordfish
@pytest.mark.cuda
def test_swordfish_dense_tier_peak_and_oracle():
    if torch.cuda.get_device_properties(0).multi_processor_count < 100:
        pytest.skip("dense tier for 4-bit requires a >=100-SM Blackwell part")

    torch.manual_seed(0)
    in_features, out_features, rows = 2048, 8192, 4096
    bits, group_size = 4, 128
    dtype = torch.float16
    packed = torch.randint(
        -(2**31),
        2**31 - 1,
        (out_features // 64, in_features // 64, 512),
        dtype=torch.int32,
        device="cuda",
    )
    scales = (
        torch.randn((in_features // group_size, out_features), dtype=dtype, device="cuda")
        * 0.1
    )
    x = torch.randn((rows, in_features), dtype=dtype, device="cuda")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = swordfish_mm(
        a=x,
        b_packed=packed,
        group_scales=scales,
        group_size=group_size,
        size_k=in_features,
        size_n=out_features,
        num_bits=bits,
        dense_m_override=0,
        deterministic=False,
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline

    # Output is 64 MiB; the bounded 4096-column weight panel adds 16 MiB.
    # The pre-fix full [K, N] panel adds 32 MiB instead (96 MiB peak).
    assert peak < 88 * 1024 * 1024, (
        f"dense tier peak {peak / 1048576:.2f} MiB exceeds 88 MiB"
    )

    weight = swordfish_dequant_dense(
        packed, scales, None, bits, group_size, in_features, out_features, False
    )
    reference = torch.mm(x, weight, out_dtype=torch.float32).to(dtype)
    sumabs = x.float().abs() @ weight.float().abs()
    tolerance = 0.0078 * reference.float().abs() + 0.0078 + 2e-4 * sumabs
    error = (out.float() - reference.float()).abs()
    assert (error <= tolerance).all(), (
        f"dense tier oracle error {error.max().item():.6g} exceeds bound"
    )
