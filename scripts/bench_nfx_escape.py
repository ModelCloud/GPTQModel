# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure NFXX escape rate vs. exponent-delta width.

NF12 uses a 4-bit exponent delta.  For FP32/FP64 the same choice gives 28/57
bits per value.  A 3-bit delta saves one nominal bit but escapes far more
groups, and each escape costs a full raw value in the side table, so the
effective bytes/value is worse.  This script prints that tradeoff.

Run: ``python scripts/bench_nfx_escape.py``
"""

from __future__ import annotations  # noqa: I001

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptqmodel_nfx.core import NFXSpec, encode_matrix


FORMATS = (
    ("fp32", torch.float32, 32, 8, 23),
    ("fp64", torch.float64, 64, 11, 52),
)


def _weights(kind: str, dtype: torch.dtype) -> torch.Tensor:
    torch.manual_seed(0)
    weight = torch.randn(512, 1024, dtype=dtype)
    if kind == "small":
        weight = weight * 0.02
    elif kind == "outlier":
        weight = weight * 0.02
        weight.view(-1)[::1000] *= 1000.0
    return weight


def main() -> None:
    for name, dtype, total_bits, exp_bits, mantissa_bits in FORMATS:
        print(f"== {name}")
        for kind in ("randn", "small", "outlier"):
            weight = _weights(kind, dtype)
            for delta in (2, 3, 4, 5):
                spec = NFXSpec(f"{name}_d{delta}", dtype, total_bits, exp_bits, mantissa_bits, delta_bits=delta)
                packed, escapes, _ = encode_matrix(weight, spec)
                groups = weight.numel() // 8
                rate = escapes.shape[0] / groups
                bpv = (packed.numel() + escapes.numel() * (total_bits // 8)) / weight.numel()
                print(
                    f"  {kind:8s} delta={delta} value_bits={spec.value_bits:2d} "
                    f"escape_rate={rate:7.3%} bytes/value={bpv:7.4f}"
                )


if __name__ == "__main__":
    main()
