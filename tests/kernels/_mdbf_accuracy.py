# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared MDBF oracle checks, including BF16 midpoint adjudication."""

from __future__ import annotations

import torch


_FP32_ULP_TIE_BUDGET = 256


def assert_mdbf_close(
    actual: torch.Tensor,
    oracle64: torch.Tensor,
    *,
    rtol: float = 2e-3,
    atol: float = 2e-3,
) -> None:
    """Compare a visible MDBF output with an independent FP64 oracle.

    FP16 and FP32 use the repository's strict ``2e-3`` gate directly.  BF16
    has only seven explicit mantissa bits, so at values above one an adjacent
    BF16 output is one full output ULP away even when an FP32 accumulator
    crosses the exact midpoint by a few FP32 ULPs.  Such a result is accepted
    only when it is adjacent to the correctly rounded value and the FP64
    oracle lies within 256 FP32 ULPs of the exact BF16 midpoint.  Every other
    output must satisfy the original ``2e-3`` gate.
    """

    assert actual.dtype != torch.float64
    assert oracle64.dtype == torch.float64
    assert actual.shape == oracle64.shape
    assert torch.isfinite(actual).all()

    expected = oracle64.to(actual.dtype)
    if actual.dtype != torch.bfloat16:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        return

    actual64 = actual.double()
    expected64 = expected.double()
    tolerance = atol + rtol * expected64.abs()
    bad = (actual64 - expected64).abs() > tolerance
    if not bad.any():
        return

    # Use the two representable BF16 neighbors of the correctly rounded value.
    up = torch.nextafter(
        expected,
        torch.full(expected.shape, float("inf"), dtype=actual.dtype, device=actual.device),
    )
    down = torch.nextafter(
        expected,
        torch.full(expected.shape, float("-inf"), dtype=actual.dtype, device=actual.device),
    )
    adjacent = (actual == up) | (actual == down)

    midpoint = (actual64 + expected64) * 0.5
    oracle32 = oracle64.float()
    fp32_up = torch.nextafter(
        oracle32,
        torch.full(oracle32.shape, float("inf"), dtype=torch.float32, device=oracle32.device),
    )
    fp32_ulp = (fp32_up.double() - oracle32.double()).abs()
    tie_budget = _FP32_ULP_TIE_BUDGET * fp32_ulp
    near_midpoint = (oracle64 - midpoint).abs() <= tie_budget

    allowed = adjacent & near_midpoint
    unexplained = bad & ~allowed
    if unexplained.any():
        coords = tuple(unexplained.nonzero()[0].tolist())
        raise AssertionError(
            "MDBF output exceeds the accuracy gate at "
            f"{coords}: actual={actual64[coords].item()}, "
            f"rounded_oracle={expected64[coords].item()}, "
            f"oracle64={oracle64[coords].item()}, "
            f"tolerance={tolerance[coords].item()}"
        )


def mixed_range_projection(module_type, tokens, paths):
    """Two orthogonal ranks, one overflowing FP16 and one needing a subnormal."""
    module = module_type(
        1, 64, 64, bias=True, target_bits=2.5, envelope_rank=2,
        paths=paths, admm_steps=0, register_buffers=True,
    ).cuda().eval()
    with torch.no_grad():
        for _, tensor in module.named_buffers():
            tensor.zero_()
        # Path 0 has projections 65504 * 32768 and 4 * 2**-24.
        # U ignores the large rank and multiplies the small rank by 32768.
        module.mdbf_v_row[0, 0, 0] = 32768
        module.mdbf_v_row[0, 1, 1] = 2 ** -24
        module.mdbf_v_rank[0, 0, 0] = 1
        module.mdbf_v_rank[0, 1, 1] = 1
        module.mdbf_u_row[0, :, 1] = 32768
        module.mdbf_u_rank[0, 1, 1] = 1
        if paths == 2:
            # The next path fits FP16. Verify accumulation across both paths.
            module.mdbf_v_row[1, 1, 0] = 1
            module.mdbf_v_rank[1, 0, 0] = 1
            module.mdbf_u_row[1, :, 0] = 2 ** -10
            module.mdbf_u_rank[1, 0, 0] = 1
        module.bias.fill_(2 ** -9)

    inputs = torch.zeros((tokens, 64), dtype=torch.float16, device="cuda")
    inputs[0, 0] = 65504
    inputs[:, 1] = 4
    # Evaluate the decoded coefficients analytically in output coordinates.
    value = 2 ** -7 + (paths - 1) * 2 ** -8 + 2 ** -9
    expected = torch.full_like(inputs, value)
    return module, inputs, expected


__all__ = ["assert_mdbf_close", "mixed_range_projection"]
