# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NyoomFloat-57 (NF57): lossless FP64 compression.

Each IEEE-754 binary64 value is stored as 1 sign bit, a 4-bit exponent delta
against a matrix-wide base exponent, and the full 52-bit mantissa, for
``1 + 4 + 52 = 57`` bits per value.  Eight values form a byte-aligned group of
``8 * 57 / 8 = 57`` bytes: a 5-byte meta plane (sign + exponent delta) and a
52-byte mantissa plane.

Groups whose exponent span does not fit the 4-bit delta window escape to a
side table that stores their raw 64-bit patterns, so the codec stays bit exact
for every input, including signed zero, subnormals, Inf and NaN payloads.
"""

from __future__ import annotations

import torch

from gptqmodel_nfx.core import (
    NFXSpec,
    decode_matrix,
    encode_matrix,
)
from gptqmodel_nfx.core import storage_bytes as _storage_bytes


NAME = "nf57"
SPEC = NFXSpec("nf57", torch.float64, 64, 11, 52)
VALUE_BITS = SPEC.value_bits
GROUP_BYTES = SPEC.group_bytes


def encode(
    w: torch.Tensor,
    exp_base: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode a 2-D float64 matrix to ``(packed, escapes, exp_base)``."""

    return encode_matrix(w, SPEC, exp_base)


def decode(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    n: int | None = None,
    k: int | None = None,
) -> torch.Tensor:
    """Decode a packed NF57 matrix back to the exact float64 values."""

    return decode_matrix(packed, escapes, exp_base, SPEC, n=n, k=k)


def linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode weights exactly and compute ``x @ w.T + bias`` in float64."""

    w = decode(packed, escapes, exp_base)
    out = x @ w.T
    if bias is not None:
        out = out + bias
    return out


class NF57Linear(torch.nn.Module):
    """Linear layer backed by an NF57-packed weight; no dense weight is kept."""

    def __init__(
        self,
        packed: torch.Tensor,
        escapes: torch.Tensor,
        exp_base: int,
        n: int,
        k: int,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.n = int(n)
        self.k = int(k)
        self.register_buffer("packed", packed)
        self.register_buffer("escapes", escapes)
        self.register_buffer("exp_base", torch.tensor(int(exp_base), dtype=torch.int64))
        if bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(
            x,
            self.packed,
            self.escapes,
            int(self.exp_base),
            bias=self.bias,
        )


def storage_bytes(packed: torch.Tensor, escapes: torch.Tensor) -> int:
    """Total bytes held by a packed NF57 matrix, excluding the one-byte base."""

    return _storage_bytes(packed, escapes, SPEC)
