# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused NFX decode + Cholesky for packed Hessians.

The packed matrix is never expanded into a dense global tensor.  Each Metal
threadgroup decodes a 32x32 tile of the packed stream directly into
threadgroup memory, applies the already-computed factor panels, and factors or
solves the tile there.  Only the resulting Cholesky panel is written back.

Formats
-------
* NF28 (FP32): decoded and factored in FP32 on Metal.
* NF12 (BF16): decoded to FP32 and factored in FP32 on Metal.  The codec's
  tiled group layout is read element by element; its 64-column super-atom
  layout requires ``n % 64 == 0``.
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


#: Tile side used by the blocked Metal factorization.  Three/four 32x33 FP32
#: threadgroup arrays fit in ~17 KB, under the 32 KB threadgroup budget.
TILE = 32

#: Threads per threadgroup in the factorization kernels.
THREADS = 256

#: dtypes accepted by the public API and the format each one selects.
_NF28 = torch.float32
_NF12 = torch.bfloat16
_NF57 = torch.float64

_METAL_DTYPES = (_NF28, _NF12)


_HEADER = r"""
inline uint nfx_load_bits(device const uchar* p, uint bit_off, uint width) {
  uint v = 0;
  for (uint k = 0; k < width; ++k) {
    uint b = bit_off + k;
    uint bit = (p[b >> 3] >> (b & 7)) & 1u;
    v |= bit << (width - 1 - k);
  }
  return v;
}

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
    uint meta[8];
    uint mant[8];
    bool escaped = true;
    for (uint i = 0; i < 8u; ++i) {
      meta[i] = nfx_load_bits(g, i * 5u, 5u);
      mant[i] = nfx_load_bits(g + 5, i * 23u, 23u);
      if (meta[i] != 0u) escaped = false;
    }
    uint col = gc << 3;
    if (escaped) {
      uint index = (uint)g[5] | ((uint)g[6] << 8) | ((uint)g[7] << 16) |
                   ((uint)g[8] << 24);
      for (uint i = 0; i < 8u; ++i) {
        dst[rr * stride + col + i] = as_type<float>(escapes[(ulong)index * 8ul + i]);
      }
    } else {
      for (uint i = 0; i < 8u; ++i) {
        uint sign = meta[i] >> 4;
        uint off = meta[i] & 15u;
        uint exp = 2u * exp_base + off;
        dst[rr * stride + col + i] =
            as_type<float>((sign << 31) | (exp << 23) | mant[i]);
      }
    }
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


_CHOL_BODY = r"""
  uint tg = threadgroup_position_in_grid.x;
  uint tid = thread_position_in_threadgroup.x;
  uint nt = threads_per_threadgroup.x;
  uint n = (uint)dims[0];
  uint jb = (uint)dims[1];
  uint ib = jb + tg;

  threadgroup float a[32][33];
  threadgroup float d[32][33];
  threadgroup float li[32][33];
  threadgroup float lj[32][33];

  // Every threadgroup redundantly factors the diagonal block.  That avoids a
  // grid-wide barrier: off-diagonal threadgroups can then solve immediately.
  nfx_DECODE(packed, escapes, (uint)exp_base[0], n, jb * 32u, jb * 32u,
             &d[0][0], 33u, tid, nt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint kb = 0; kb < jb; ++kb) {
    nfx_load_tile(factor, n, jb * 32u, kb * 32u, &li[0][0], 33u, tid, nt);
    nfx_load_tile(factor, n, jb * 32u, kb * 32u, &lj[0][0], 33u, tid, nt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nfx_update_tile(&d[0][0], &li[0][0], &lj[0][0], 33u, tid, nt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  nfx_factor_diag(&d[0][0], 33u, tid, nt);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (ib == jb) {
    for (uint r = 0; r < 32u; ++r) {
      for (uint c = tid; c < 32u; c += nt) {
        panel[(ulong)tg * 1024ul + r * 32u + c] =
            (c <= r) ? d[r][c] : 0.0f;
      }
    }
    return;
  }

  nfx_DECODE(packed, escapes, (uint)exp_base[0], n, ib * 32u, jb * 32u,
             &a[0][0], 33u, tid, nt);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint kb = 0; kb < jb; ++kb) {
    nfx_load_tile(factor, n, ib * 32u, kb * 32u, &li[0][0], 33u, tid, nt);
    nfx_load_tile(factor, n, jb * 32u, kb * 32u, &lj[0][0], 33u, tid, nt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nfx_update_tile(&a[0][0], &li[0][0], &lj[0][0], 33u, tid, nt);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  nfx_solve_tile(&a[0][0], &d[0][0], &li[0][0], 33u, tid, nt);
  for (uint r = 0; r < 32u; ++r) {
    for (uint c = tid; c < 32u; c += nt) {
      panel[(ulong)tg * 1024ul + r * 32u + c] = li[r][c];
    }
  }
"""

# The body is shared; only the tile decoder differs between formats.
_CHOL_SOURCE = _CHOL_BODY.replace("nfx_DECODE", "nfx28_decode_tile")
_CHOL12_SOURCE = _CHOL_BODY.replace("nfx_DECODE", "nfx12_decode_tile")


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
def _chol_kernel(dtype: torch.dtype):
    mx = _metal()
    if mx is None:  # pragma: no cover - guarded by _fused_supported
        raise RuntimeError("MLX Metal is unavailable")
    if dtype is _NF28:
        name = "gptqmodel_nfx_chol_nf28_v1"
        source = _CHOL_SOURCE
    elif dtype is _NF12:
        name = "gptqmodel_nfx_chol_nf12_v1"
        source = _CHOL12_SOURCE
    else:  # pragma: no cover - guarded by _fused_supported
        raise TypeError(f"no fused Cholesky kernel for {dtype}")
    return mx.fast.metal_kernel(
        name=name,
        input_names=["packed", "escapes", "exp_base", "dims", "factor"],
        output_names=["panel"],
        header=_HEADER,
        source=source,
        compile_options={"math_mode": "safe"},
    )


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
    kernel = _chol_kernel(dtype)

    packed_np = packed.detach().cpu().contiguous().numpy()
    escapes_np = escapes.detach().cpu().contiguous().to(torch.int32).numpy()
    mx_packed = mx.array(packed_np)
    mx_escapes = mx.array(escapes_np)
    mx_base = mx.array([int(exp_base)], dtype=mx.int32)

    factor = mx.zeros((n, n), dtype=mx.float32)
    blocks = n // TILE
    for jb in range(blocks):
        dims = mx.array([n, jb], dtype=mx.int32)
        panel = kernel(
            inputs=[mx_packed, mx_escapes, mx_base, dims, factor],
            output_shapes=[(n - jb * TILE, TILE)],
            output_dtypes=[mx.float32],
            grid=((blocks - jb) * THREADS, 1, 1),
            threadgroup=(THREADS, 1, 1),
        )[0]
        factor[jb * TILE :, jb * TILE : (jb + 1) * TILE] = panel
        mx.eval(factor)
    return torch.from_dlpack(factor).cpu()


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
