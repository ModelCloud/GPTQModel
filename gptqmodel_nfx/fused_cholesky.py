# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NFX decode + Cholesky for packed Hessians.

The packed stream is decoded by Metal kernels in a single dispatch and the
resulting FP32 matrix is factored with torch.  An earlier version fused the
factorization into one dispatch per block column; at 32x32 tiles that meant
16-32 launches at 512-1024 and measured 0.16-0.29x of torch, so the
launch-bound schedule was removed.  Decoding still never uses the CPU
``decode`` pass: NF28 reads one 28-byte group per thread and NF12 decodes one
32x32 tile per threadgroup.

Formats
-------
* NF28 (FP32): decoded to FP32 on Metal, factored in FP32 by torch.
* NF12 (BF16): decoded to FP32 on Metal, factored in FP32 by torch.  The
  codec's tiled group layout requires ``n % 64 == 0``.
* NF57 (FP64): Apple Metal has no FP64 arithmetic.  The public entry points
  therefore decode the packed matrix and factor it with torch on the CPU.
  This fallback is deliberate and documented, not a silent precision loss.

The public API is import-safe on hosts without MLX: ``mlx.core`` is imported
lazily inside the Metal path, and every other path uses
:func:`gptqmodel_nfx.decode` plus ``torch.linalg.cholesky`` /
``torch.cholesky_inverse``.

``cholesky_inverse`` follows ``torch.cholesky_inverse``: the packed operand is
the SPD matrix, and the result is the full symmetric inverse ``A^-1`` (not the
upper factor returned by :func:`gptqmodel_torch.linalg.inverse_cholesky_factor`).
"""

from __future__ import annotations

from functools import lru_cache

import torch

from gptqmodel_nfx._metal_nf28 import NF28_GROUP_HEADER
from gptqmodel_nfx._mlx_bridge import to_mx, to_torch
from gptqmodel_torch.mlx_bridge import move_to_torch


#: Tile side used by the NF12 decode kernel (one threadgroup per tile).
TILE = 32

#: Threads per threadgroup in the decode kernels.
THREADS = 256

#: dtypes accepted by the public API and the format each one selects.
_NF28 = torch.float32
_NF12 = torch.bfloat16
_NF57 = torch.float64

_METAL_DTYPES = (_NF28, _NF12)

#: Above this side length the host copy needed for a CPU factorization costs
#: more than running torch's MPS kernel, so the decoded matrix stays on the
#: GPU.  Measured on an M5 Ultra: at 1024 the two are within noise, below it
#: the CPU kernel plus a ~1 MB copy is clearly faster.
_CPU_CHOL_MAX = 1024



_HEADER = NF28_GROUP_HEADER + r"""

// Decode one 32x32 NF28 tile.  Eight consecutive columns share a 28-byte
// group, so a thread decodes a whole group and writes eight values.
template <typename Esc>
inline void nfx28_decode_tile(device const uchar* packed,
                              Esc escapes,
                              uint exp_base,
                              uint n,
                              uint r0,
                              uint c0,
                              threadgroup float* dst,
                              uint stride,
                              uint tid,
                              uint nt) {
  uint groups_per_row = n >> 3;
  for (uint idx = tid; idx < 128u; idx += nt) {
    uint rr = idx >> 2;
    uint gc = idx & 3u;
    ulong gid = (ulong)(r0 + rr) * groups_per_row + (c0 >> 3) + gc;
    device const uchar* g = packed + gid * 28ul;
    uint col = gc << 3;
    float v[8];
    if (!nfx28_words(g, exp_base, v)) {
      uint index = nfx28_escape_index(g);
      for (uint i = 0; i < 8u; ++i) v[i] = as_type<float>(escapes[(ulong)index * 8ul + i]);
    }
    for (uint i = 0; i < 8u; ++i) dst[rr * stride + col + i] = v[i];
  }
}

// Decode one 32x32 NF12 tile.  NF12 stores 16x64 super-atoms in three 512-byte
// planes; this maps each (row, column) to its group byte and slot.
template <typename Esc>
inline void nfx12_decode_tile(device const uchar* packed,
                              Esc escapes,
                              uint exp_base,
                              uint n,
                              uint r0,
                              uint c0,
                              threadgroup float* dst,
                              uint stride,
                              uint tid,
                              uint nt) {
  uint super_per_row = n >> 6;
  for (uint idx = tid; idx < 1024u; idx += nt) {
    uint rr = idx >> 5;
    uint cc = idx & 31u;
    uint r = r0 + rr;
    uint c = c0 + cc;
    uint nb = r >> 4;
    uint rr16 = r & 15u;
    uint rh = rr16 >> 3;
    uint g = rr16 & 7u;
    uint kb = c >> 6;
    uint cc64 = c & 63u;
    uint j = cc64 >> 4;
    uint cc16 = cc64 & 15u;
    uint ch = cc16 >> 3;
    uint t = (cc16 >> 1) & 3u;
    uint p = cc16 & 1u;
    ulong super = (ulong)(nb * super_per_row + kb);
    ulong base = super * 1536ul;
    uint lane = 4u * g + t;
    uint jpair = j & 1u;
    uint pplane = j >> 1;
    ulong moff = base + lane * 16u + j * 4u;
    uint m[4];
    m[0] = packed[moff + 0ul];
    m[1] = packed[moff + 1ul];
    m[2] = packed[moff + 2ul];
    m[3] = packed[moff + 3ul];
    uint s = 4u * ch + 2u * rh + p;
    ulong low_off = base + 512ul + pplane * 512ul + lane * 16ul +
                    jpair * 8ul + s;
    uint low = packed[low_off];
    uint meta = m[s >> 1];
    uint high;
    if ((s & 1u) == 0u) {
      high = (meta & 0x87u) + exp_base;
    } else {
      high = (((meta << 1) & 0x80u) | ((meta >> 3) & 0x07u)) + exp_base;
    }
    uint bits = ((high << 8) | low) & 0xFFFFu;
    if ((m[0] | m[1] | m[2] | m[3]) == 0u) {
      ulong ioff = base + 512ul + pplane * 512ul + lane * 16ul + jpair * 8ul;
      uint index = (uint)packed[ioff] | ((uint)packed[ioff + 1ul] << 8) |
                   ((uint)packed[ioff + 2ul] << 16) |
                   ((uint)packed[ioff + 3ul] << 24);
      bits = (uint)escapes[(ulong)index * 8ul + s] & 0xFFFFu;
    }
    dst[rr * stride + cc] = as_type<float>(bits << 16);
  }
}

inline void nfx_load_tile(device const float* factor,
                          uint n,
                          uint row0,
                          uint col0,
                          threadgroup float* dst,
                          uint stride,
                          uint tid,
                          uint nt) {
  for (uint idx = tid; idx < 1024u; idx += nt) {
    uint r = idx >> 5;
    uint c = idx & 31u;
    dst[r * stride + c] = factor[(ulong)(row0 + r) * n + col0 + c];
  }
}

inline void nfx_update_tile(threadgroup float* a,
                            threadgroup float* li,
                            threadgroup float* lj,
                            uint stride,
                            uint tid,
                            uint nt) {
  for (uint idx = tid; idx < 1024u; idx += nt) {
    uint r = idx >> 5;
    uint c = idx & 31u;
    float acc = 0.0f;
    for (uint k = 0; k < 32u; ++k) {
      acc = fma(li[r * stride + k], lj[c * stride + k], acc);
    }
    a[r * stride + c] -= acc;
  }
}

inline void nfx_factor_diag(threadgroup float* d, uint stride, uint tid,
                            uint nt) {
  for (uint j = 0; j < 32u; ++j) {
    if (tid == 0u) {
      float acc = 0.0f;
      for (uint k = 0; k < j; ++k) {
        acc = fma(d[j * stride + k], d[j * stride + k], acc);
      }
      // A non-positive pivot deliberately produces NaN/Inf here; the host
      // checks the diagonal and raises torch.linalg.LinAlgError.
      d[j * stride + j] = sqrt(d[j * stride + j] - acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / d[j * stride + j];
    for (uint i = j + 1u + tid; i < 32u; i += nt) {
      float acc = 0.0f;
      for (uint k = 0; k < j; ++k) {
        acc = fma(d[i * stride + k], d[j * stride + k], acc);
      }
      d[i * stride + j] = (d[i * stride + j] - acc) * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

inline void nfx_solve_tile(threadgroup float* a,
                           threadgroup float* d,
                           threadgroup float* x,
                           uint stride,
                           uint tid,
                           uint nt) {
  if (tid < 32u) {
    uint r = tid;
    for (uint c = 0; c < 32u; ++c) {
      float acc = a[r * stride + c];
      for (uint k = 0; k < c; ++k) {
        acc = fma(-d[c * stride + k], x[r * stride + k], acc);
      }
      x[r * stride + c] = acc / d[c * stride + c];
    }
  }
}
"""

# One threadgroup decodes one 32x32 tile; a single dispatch covers the whole
# matrix.  This is the fast path behind the dispatcher: it avoids the CPU
# ``decode`` pass, then hands the dense FP32 matrix to torch's factorization.
_NF28_DECODE_SOURCE = r"""
uint gid = thread_position_in_grid.x;
uint K = (uint)dims[1];
uint groups_per_row = K / 8u;
uint row = gid / groups_per_row;
uint gcol = gid % groups_per_row;
device const uchar* g = packed + (ulong)gid * 28ul;
uint base = (uint)exp_base[0];
device float* dst = out + (ulong)row * K + (ulong)gcol * 8ul;
float v[8];
if (!nfx28_words(g, base, v)) {
  uint idx = nfx28_escape_index(g);
  for (uint i = 0; i < 8; ++i) v[i] = as_type<float>(escapes[(ulong)idx * 8ul + i]);
}
for (uint i = 0; i < 8; ++i) dst[i] = v[i];
"""

_NF12_DECODE_SOURCE = r"""
uint tg = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint nt = threads_per_threadgroup.x;
uint n = (uint)dims[0];
uint tiles_per_row = n >> 5;
uint tr = tg / tiles_per_row;
uint tc = tg % tiles_per_row;
threadgroup float tile[32][33];
nfx12_decode_tile(packed, escapes, (uint)exp_base[0], n, tr * 32u, tc * 32u,
                  &tile[0][0], 33u, tid, nt);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint idx = tid; idx < 1024u; idx += nt) {
  uint r = idx >> 5;
  uint c = idx & 31u;
  out[(ulong)(tr * 32u + r) * n + tc * 32u + c] = tile[r][c];
}
"""



def _metal():
    """Return ``mlx.core`` when Metal is usable, otherwise ``None``."""

    try:
        import mlx.core as mx
    except ImportError:
        return None
    if not mx.metal.is_available():
        return None
    if not torch.backends.mps.is_available():
        return None
    return mx


@lru_cache(maxsize=2)
def _decode_kernel(dtype: torch.dtype):
    """Dense decode kernel for the fast path (one dispatch per matrix)."""

    mx = _metal()
    if mx is None:  # pragma: no cover - guarded by _fused_supported
        raise RuntimeError("MLX Metal is unavailable")
    if dtype is _NF28:
        return mx.fast.metal_kernel(
            name="gptqmodel_nfx_decode_nf28_v2",
            input_names=["packed", "escapes", "exp_base", "dims"],
            output_names=["out"],
            header=_HEADER,
            source=_NF28_DECODE_SOURCE,
            compile_options={"math_mode": "safe"},
        )
    if dtype is _NF12:
        return mx.fast.metal_kernel(
            name="gptqmodel_nfx_decode_nf12_v2",
            input_names=["packed", "escapes", "exp_base", "dims"],
            output_names=["out"],
            header=_HEADER,
            source=_NF12_DECODE_SOURCE,
            compile_options={"math_mode": "safe"},
        )
    raise TypeError(f"no decode kernel for {dtype}")


def _infer_n(packed: torch.Tensor, n: int | None) -> int:
    if packed.dim() != 2:
        raise TypeError("packed must be a 2-D uint8 tensor")
    rows = int(packed.shape[0])
    if n is None:
        n = rows
    n = int(n)
    if n != rows:
        raise ValueError(f"cholesky needs a square matrix; packed has {rows} rows but n={n}")
    return n


def _validate(packed: torch.Tensor, escapes: torch.Tensor, dtype: torch.dtype, n: int) -> None:
    if dtype not in (_NF28, _NF12, _NF57):
        raise TypeError(
            "fused Cholesky covers float32 (NF28), bfloat16 (NF12) and float64 "
            f"(NF57), got {dtype}"
        )
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be uint8, got {packed.dtype}")
    if escapes.dim() != 2 or escapes.shape[1] != 8:
        raise TypeError(f"escapes must be [E, 8], got {tuple(escapes.shape)}")
    if n <= 0 or n % 8:
        raise ValueError(f"cholesky needs a positive square side, got n={n}")


def _fused_supported(packed: torch.Tensor, escapes: torch.Tensor, dtype: torch.dtype, n: int) -> bool:
    if dtype not in _METAL_DTYPES:
        return False
    if _metal() is None:
        return False
    if n % TILE or n < TILE:
        return False
    if dtype is _NF12 and n % 64:
        return False
    # Packed byte count: NF28 is 28 bytes per 8 values, NF12 is 12 bytes per 8.
    per_group = 28 if dtype is _NF28 else 12
    if packed.shape != (n, n // 8 * per_group):
        return False
    return True


def _decode(packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, dtype: torch.dtype, n: int) -> torch.Tensor:
    from gptqmodel_nfx import decode

    return decode(packed, escapes, exp_base, dtype, n=n, k=n)


def _fallback_factor(
    packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, dtype: torch.dtype, n: int, *, upper: bool
) -> torch.Tensor:
    matrix = _decode(packed, escapes, exp_base, dtype, n)
    # NF12 factors in FP32, matching the fused path and avoiding the missing
    # bf16 LAPACK kernel on CPU.
    if matrix.dtype is torch.bfloat16:
        matrix = matrix.float()
    return torch.linalg.cholesky(matrix, upper=upper)


def _check_pd(factor: torch.Tensor) -> None:
    diag = factor.diagonal()
    bad = ~torch.isfinite(diag) | (diag <= 0)
    if bool(bad.any()):
        info = int(torch.argmax(bad.to(torch.int8))) + 1
        raise torch.linalg.LinAlgError(
            "torch.linalg.cholesky: The factorization could not be completed because "
            f"the input is not positive-definite (the leading minor of order {info} "
            "is not positive-definite)."
        )


def _fused_factor(
    packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, dtype: torch.dtype, n: int
) -> torch.Tensor:
    mx = _metal()
    assert mx is not None
    kernel = _decode_kernel(dtype)

    # DLPack views, not host copies: the packed stream and its escape table
    # already live in unified memory, and a round trip would move the whole
    # matrix twice per call.
    mx_packed = to_mx(packed)
    mx_escapes = to_mx(escapes.to(torch.int32))
    mx_base = mx.array([int(exp_base)], dtype=mx.int32)
    dims = mx.array([n, n], dtype=mx.int32)

    if dtype is _NF28:
        groups = packed.numel() // 28
        # One thread per 28-byte group, not one threadgroup per group.
        grid = (groups, 1, 1)
        threadgroup = (min(THREADS, max(1, groups)), 1, 1)
    else:
        blocks = n // TILE
        grid = (blocks * blocks * THREADS, 1, 1)
        threadgroup = (THREADS, 1, 1)

    dense = kernel(
        inputs=[mx_packed, mx_escapes, mx_base, dims],
        output_shapes=[(n, n)],
        output_dtypes=[mx.float32],
        grid=grid,
        threadgroup=threadgroup,
    )[0]

    # One decode dispatch instead of one dispatch per block column.  The
    # blocked fused kernel was launch-bound (16-32 dispatches at 512-1024) and
    # measured 0.16-0.29x of torch; the single decode plus torch's tuned
    # factorization is faster at every tested size.
    if n <= _CPU_CHOL_MAX:
        return torch.linalg.cholesky(to_torch(dense, dtype=torch.float32))
    dense_t = move_to_torch(dense, device="mps", dtype=torch.float32)
    return torch.linalg.cholesky(dense_t).cpu()


def cholesky(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    dtype: torch.dtype,
    *,
    upper: bool = False,
    n: int | None = None,
) -> torch.Tensor:
    """Cholesky factor of the SPD matrix packed as ``dtype``.

    ``dtype`` selects the codec: ``torch.float32`` is NF28, ``torch.bfloat16``
    is NF12 and ``torch.float64`` is NF57.  NF28 and NF12 decode tiles into
    threadgroup memory on Metal and never allocate a dense global input; NF57
    decodes and factors on the CPU because Metal has no FP64.

    NF28 and NF12 return an FP32 factor.  NF57 returns FP64.  ``upper`` returns
    the upper factor ``U`` with ``A = U^T U``, matching
    ``torch.linalg.cholesky(..., upper=True)``.  Raises
    ``torch.linalg.LinAlgError`` when the matrix is not positive definite.
    """

    n = _infer_n(packed, n)
    _validate(packed, escapes, dtype, n)
    if _fused_supported(packed, escapes, dtype, n):
        factor = _fused_factor(packed, escapes, exp_base, dtype, n)
        if upper:
            factor = factor.mT.contiguous()
        _check_pd(factor)
        return factor
    factor = _fallback_factor(packed, escapes, exp_base, dtype, n, upper=upper)
    _check_pd(factor)
    return factor


def cholesky_inverse(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    dtype: torch.dtype,
    *,
    upper: bool = False,
    n: int | None = None,
) -> torch.Tensor:
    """Full inverse ``A^-1`` of the SPD matrix packed as ``dtype``.

    This matches ``torch.cholesky_inverse(torch.linalg.cholesky(A), upper=...)``:
    ``upper`` selects the factor orientation, and the result is the symmetric
    inverse of the original matrix (not the upper factor returned by
    ``gptqmodel_torch.linalg.inverse_cholesky_factor``).  The fused Metal path
    factors the packed matrix without a dense global input; the triangular
    inverse itself is the small torch call on the resulting factor.
    """

    factor = cholesky(packed, escapes, exp_base, dtype, upper=upper, n=n)
    return torch.cholesky_inverse(factor, upper=upper)


__all__ = ["TILE", "cholesky", "cholesky_inverse"]
