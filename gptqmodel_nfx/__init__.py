# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NFXX: lossless IEEE-754 compression for FP32 (NF28) and FP64 (NF57).

NF12 compresses BF16 to 12 bits per value.  NFXX applies the same idea to the
wider IEEE-754 formats: group eight values, store a sign, a 4-bit exponent
delta against a matrix-wide base, and the full mantissa, and escape the rare
groups whose exponent span does not fit the window.

NF28 packs FP32 from 32 to 28 bits per weight. NF57 packs FP64 from 64 to
57 bits per weight. These main-stream rates exclude escapes and metadata.

Both formats are bit exact: ``decode(encode(w))`` reproduces every input bit,
including signed zero, subnormals, Inf and NaN payloads. See
``scripts/bench_nfx_escape.py`` for the effect of exponent-delta width and
escape frequency on the payload rate.
"""

from __future__ import annotations

import torch

from gptqmodel_nfx import nf12, nf28, nf57
from gptqmodel_nfx.core import NFXSpec


NF28: NFXSpec = nf28.SPEC
NF57: NFXSpec = nf57.SPEC
FORMATS = {"nf28": nf28, "nf57": nf57}
_BY_DTYPE = {torch.float32: nf28, torch.float64: nf57}
_TRIANGULAR_CODECS = {
    torch.float32: nf28,
    torch.float64: nf57,
    torch.bfloat16: nf12.codec,
}


def format_for(dtype: torch.dtype):
    """Return the codec module for ``dtype`` (float32 -> NF28, float64 -> NF57)."""

    try:
        return _BY_DTYPE[dtype]
    except KeyError as exc:
        raise TypeError(f"NFXX covers float32 and float64, got {dtype}") from exc


def encode(w: torch.Tensor, exp_base: int | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode a 2-D float32/float64 matrix with the matching NFXX format."""

    return format_for(w.dtype).encode(w, exp_base=exp_base)


def decode(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    dtype: torch.dtype,
    n: int | None = None,
    k: int | None = None,
) -> torch.Tensor:
    """Decode an NFXX matrix back to ``dtype`` exactly."""

    return format_for(dtype).decode(packed, escapes, exp_base, n=n, k=k)


def linear(
    x: torch.Tensor,
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode weights and compute ``x @ w.T + bias`` in the activation dtype."""

    return format_for(x.dtype).linear(x, packed, escapes, exp_base, bias=bias)


def triangular_solve(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    rhs: torch.Tensor,
    *,
    upper: bool = False,
    unit_diagonal: bool = False,
) -> torch.Tensor:
    """Fused NFXX decode + triangular solve for a packed square system.

    ``packed``/``escapes`` hold the system ``A`` (NF12 for BF16, NF28 for FP32,
    NF57 for FP64); ``rhs`` is the dense ``[n, m]`` right-hand side in the codec
    dtype. The kernel decodes ``A`` into shared memory and solves ``X = A^-1 B``
    without creating a dense global ``A``. NF12 decodes and solves in FP32 and
    rounds once to BF16; its codec requires ``n == 64`` for a square system.
    """

    if rhs.dtype not in _TRIANGULAR_CODECS:
        raise TypeError(
            "NFXX triangular solve covers bfloat16, float32 and float64, "
            f"got {rhs.dtype}"
        )
    from gptqmodel_nfx import _ext

    op = {
        torch.bfloat16: "triangular12",
        torch.float32: "triangular28",
        torch.float64: "triangular57",
    }[rhs.dtype]
    return getattr(_ext.load(), op)(
        packed,
        escapes,
        exp_base,
        rhs,
        upper,
        unit_diagonal,
    )


def linear_blocked(
    x: torch.Tensor,
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    bias: torch.Tensor | None = None,
    *,
    row_block: int = 256,
) -> torch.Tensor:
    """``linear`` with a bounded dense decode.

    Decodes ``row_block`` output rows at a time so peak dense-weight memory is
    ``row_block * K`` instead of ``N * K``.  Every row is decoded exactly, but
    the smaller GEMM may pick a different BLAS reduction order, so compare
    against :func:`linear` with a tolerance rather than bit equality.
    """

    codec = format_for(x.dtype)
    n = packed.shape[0]
    k = packed.shape[1] * 8 // codec.GROUP_BYTES
    parts = []
    for start in range(0, n, row_block):
        stop = min(start + row_block, n)
        w = codec.decode(packed[start:stop], escapes, exp_base, n=stop - start, k=k)
        parts.append(x @ w.T)
    out = torch.cat(parts, dim=-1)
    if bias is not None:
        out = out + bias
    return out


class NFXLinear(torch.nn.Module):
    """Linear layer backed by an NF28 (FP32) or NF57 (FP64) packed weight."""

    def __init__(
        self,
        packed: torch.Tensor,
        escapes: torch.Tensor,
        exp_base: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.format = format_for(dtype)
        self.dtype = dtype
        self.n = int(n)
        self.k = int(k)
        self.register_buffer("packed", packed)
        self.register_buffer("escapes", escapes)
        self.register_buffer("exp_base", torch.tensor(int(exp_base), dtype=torch.int64))
        self.register_buffer("bias", bias)

    @classmethod
    def from_weight(cls, weight: torch.Tensor, bias: torch.Tensor | None = None) -> "NFXLinear":
        """Encode a dense 2-D weight and build the layer."""

        if weight.dim() != 2:
            raise ValueError(f"NFXLinear expects a 2-D weight, got {tuple(weight.shape)}")
        codec = format_for(weight.dtype)
        packed, escapes, exp_base = codec.encode(weight.detach())
        return cls(packed, escapes, exp_base, weight.shape[0], weight.shape[1], weight.dtype, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.format.linear(
            x,
            self.packed,
            self.escapes,
            int(self.exp_base),
            bias=self.bias,
        )


__all__ = [
    "FORMATS",
    "NF28",
    "NF57",
    "NFXLinear",
    "decode",
    "encode",
    "format_for",
    "linear",
    "linear_blocked",
    "triangular_solve",
]
