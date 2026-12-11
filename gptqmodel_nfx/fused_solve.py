# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused NFX decode + solve / inverse kernels for Metal.

The packed system is decoded inside a Metal kernel and the factor is built
without calling :func:`gptqmodel_nfx.decode` or allocating a dense torch
``A``.  NF28 (FP32) and NF12 (BF16 -> FP32) are supported.  NF57 is FP64 and
Metal has no FP64 arithmetic, so it falls back to ``decode`` plus torch on the
CPU.

Two schedules are used:

* ``n == 64`` fits in Metal's 32 KB threadgroup limit, so the decoded system,
  its pivoted-LU factor and the factorization all live in threadgroup memory.
* ``n == 96`` and ``n == 128`` do not fit (128 x 128 FP32 is 64 KB).  The
  packed system is decoded directly into a private Metal factor buffer that is
  overwritten by the LU factor in place; no dense ``A`` tensor is exposed and
  the packed bytes are read once.  This is a factor staging buffer, not a
  materialized copy of the input system.

The public entry points are import-safe on hosts without MLX: importing this
module never imports MLX, and every call without a usable Metal device falls
back to ``gptqmodel_nfx.decode`` plus ``torch.linalg``.

For ``solve`` the right-hand side dtype selects the codec: ``float32`` is
NF28, ``bfloat16`` is NF12, and ``float64`` is NF57.  ``inv`` takes the codec
dtype explicitly, matching :func:`gptqmodel_nfx.decode`.
"""

from __future__ import annotations

from functools import lru_cache

import torch


_NF28_GROUP_BYTES = 28
_NF28_MAX_EXP_BASE = 120
_NF12_MAX_EXP_BASE = 120
_NF57_MAX_EXP_BASE = 1016

#: Threadgroup kernel covers the one square size whose FP32 system fits.
_TG_DIM = 64
#: Largest system the fused Metal path accepts before falling back.
_METAL_MAX_DIM = 128
_THREADS = 256

#: Number of times the Python fallback called ``gptqmodel_nfx.decode``.
_DECODE_CALLS = 0


_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

// Read a field from the NF28/NF12 MSB-first, LSB-first-byte bit stream.
inline uint nfx_load_bits(device const uchar* p, uint bit_off, uint width) {
  uint v = 0;
  for (uint k = 0; k < width; ++k) {
    uint b = bit_off + k;
    uint bit = (p[b >> 3] >> (b & 7)) & 1u;
    v |= bit << (width - 1 - k);
  }
  return v;
}

// Decode one NF28 group (eight consecutive row-major values) to FP32.
inline void nfx28_group(device const uchar* g, device const uint* escapes,
                        uint base, thread float out[8]) {
  uint meta[8];
  uint mant[8];
  bool escaped = true;
  for (uint i = 0; i < 8; ++i) {
    meta[i] = nfx_load_bits(g, i * 5u, 5u);
    mant[i] = nfx_load_bits(g + 5, i * 23u, 23u);
    if (meta[i] != 0u) escaped = false;
  }
  if (escaped) {
    uint idx = (uint)g[5] | ((uint)g[6] << 8) | ((uint)g[7] << 16) |
               ((uint)g[8] << 24);
    for (uint i = 0; i < 8; ++i) out[i] = as_type<float>(escapes[(ulong)idx * 8ul + i]);
  } else {
    for (uint i = 0; i < 8; ++i) {
      uint sign = meta[i] >> 4;
      uint off = meta[i] & 15u;
      uint exp = 2u * base + off;
      out[i] = as_type<float>((sign << 31) | (exp << 23) | mant[i]);
    }
  }
}

// Decode one NF12 group to FP32.  ``gid`` is the flat group id in the tiled
// layout produced by ``gptqmodel_nfx.nf12.codec.encode``.
inline void nfx12_group(device const uchar* packed, device const ushort* escapes,
                        uint exp_base, uint gid, uint n, uint rows,
                        thread float out[8]) {
  const uint super_atom = gid / 128u;
  const uint within = gid % 128u;
  const uint atom = within / 32u;
  const uint lane = within % 32u;
  const ulong base = (ulong)super_atom * 1536ul;
  device const uchar* meta = packed + base + (ulong)lane * 16ul + (ulong)atom * 4ul;
  device const uchar* low = packed + base + 512ul +
                            (ulong)(atom >> 1u) * 512ul +
                            (ulong)lane * 16ul + (ulong)(atom & 1u) * 8ul;
  uint bits[8];
  for (uint i = 0; i < 4; ++i) {
    uint high0 = ((uint)meta[i] & 0x87u) + exp_base;
    uint high1 = ((((uint)meta[i] << 1) & 0x80u) |
                  (((uint)meta[i] >> 3) & 0x07u)) + exp_base;
    bits[2 * i] = (high0 << 8) | (uint)low[2 * i];
    bits[2 * i + 1] = (high1 << 8) | (uint)low[2 * i + 1];
  }
  if ((meta[0] | meta[1] | meta[2] | meta[3]) == 0u) {
    uint idx = (uint)low[0] | ((uint)low[1] << 8) | ((uint)low[2] << 16) |
               ((uint)low[3] << 24);
    if (idx < rows) {
      for (uint k = 0; k < 8; ++k) bits[k] = (uint)escapes[(ulong)idx * 8ul + k];
    } else {
      for (uint k = 0; k < 8; ++k) bits[k] = 0u;
    }
  }
  for (uint k = 0; k < 8; ++k) out[k] = as_type<float>(bits[k] << 16);
}
"""


# Decode one group into the destination tile.  ``TRANS`` writes A^T so a
# left=False solve is the same left solve on the transposed system.
_DECODE_TO_TILE = r"""
uint groups = (uint)(N * N / 8);
for (uint g = tid; g < groups; g += T) {
  float v[8];
  if (FORMAT == 0) {
    nfx28_group(packed + (ulong)g * 28ul, esc32, (uint)exp_base[0], v);
  } else {
    nfx12_group(packed, esc16, (uint)exp_base[0], g, (uint)N, rows, v);
  }
  if (FORMAT == 0) {
    uint row = g / (uint)(N / 8);
    uint col = (g % (uint)(N / 8)) * 8u;
    for (uint k = 0; k < 8; ++k) {
      if (TRANS == 0) TILE(row, col + k) = v[k];
      else TILE(col + k, row) = v[k];
    }
  } else {
    uint kb_count = (uint)N / 64u;
    uint nb = g / (128u * kb_count);
    uint rem = g % (128u * kb_count);
    uint kb = rem / 128u;
    uint rem2 = rem % 128u;
    uint j = rem2 / 32u;
    uint gg = (rem2 % 32u) / 4u;
    uint t = rem2 % 4u;
    for (uint k = 0; k < 8; ++k) {
      uint ch = k >> 2;
      uint rh = (k >> 1) & 1u;
      uint p = k & 1u;
      uint row = 16u * nb + 8u * rh + gg;
      uint col = 64u * kb + 16u * j + 8u * ch + 2u * t + p;
      if (TRANS == 0) TILE(row, col) = v[k];
      else TILE(col, row) = v[k];
    }
  }
}
"""


# One threadgroup owns the 64x64 system.  The decoded matrix and its LU factor
# stay in threadgroup memory; the right-hand side stays in the device buffer.
_TG_SOURCE = (
    r"""
uint tid = thread_position_in_threadgroup.x;
device const uchar* packed = packed_in;
device const uint* esc32 = escapes32;
device const ushort* esc16 = escapes16;
device float* X = Xb;
uint rows = (uint)dims[0];
threadgroup float LU[N][NP];
if (tid == 0) Info[0] = 0;
#define TILE(r, c) LU[r][c]
"""
    + _DECODE_TO_TILE
    + r"""
for (uint idx = tid; idx < (uint)(N * K); idx += T) X[idx] = B[idx];
threadgroup_barrier(mem_flags::mem_threadgroup);

for (uint j = 0; j < (uint)N; ++j) {
  if (tid == 0) {
    uint best = j;
    float bestv = fabs(LU[j][j]);
    for (uint r = j + 1u; r < (uint)N; ++r) {
      float value = fabs(LU[r][j]);
      if (value > bestv) { bestv = value; best = r; }
    }
    if (best != j) {
      for (uint c = 0; c < (uint)N; ++c) {
        float tmp = LU[j][c];
        LU[j][c] = LU[best][c];
        LU[best][c] = tmp;
      }
      for (uint c = 0; c < (uint)K; ++c) {
        float tmp = X[j * K + c];
        X[j * K + c] = X[best * K + c];
        X[best * K + c] = tmp;
      }
    }
    float diag = LU[j][j];
    if (diag == 0.0f && Info[0] == 0) Info[0] = int(j) + 1;
    float inv = (diag != 0.0f) ? (1.0f / diag) : 0.0f;
    for (uint r = j + 1u; r < (uint)N; ++r) LU[r][j] *= inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint col = j + 1u + tid; col < (uint)N; col += T) {
    float top = LU[j][col];
    for (uint r = j + 1u; r < (uint)N; ++r) LU[r][col] -= LU[r][j] * top;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint col = tid; col < (uint)K; col += T) {
  for (uint i = 0; i < (uint)N; ++i) {
    float acc = X[i * K + col];
    for (uint j = 0; j < i; ++j) acc -= LU[i][j] * X[j * K + col];
    X[i * K + col] = acc;
  }
  for (int ii = int(N) - 1; ii >= 0; --ii) {
    uint i = uint(ii);
    float acc = X[i * K + col];
    for (uint j = i + 1u; j < (uint)N; ++j) acc -= LU[i][j] * X[j * K + col];
    float diag = LU[i][i];
    X[i * K + col] = (diag != 0.0f) ? (acc / diag) : 0.0f;
  }
}
"""
)


# Larger systems stage the decoded system in a private device buffer and
# overwrite it with the LU factor.  The buffer is an output of the kernel and
# is discarded by the caller; it is never a dense torch tensor.
_GLOBAL_SOURCE = (
    r"""
uint tid = thread_position_in_threadgroup.x;
device const uchar* packed = packed_in;
device const uint* esc32 = escapes32;
device const ushort* esc16 = escapes16;
device float* F = Fb;
device float* X = Xb;
uint rows = (uint)dims[0];
if (tid == 0) Info[0] = 0;
#define TILE(r, c) F[(r) * N + (c)]
"""
    + _DECODE_TO_TILE
    + r"""
for (uint idx = tid; idx < (uint)(N * K); idx += T) X[idx] = B[idx];
threadgroup_barrier(mem_flags::mem_device);

for (uint j = 0; j < (uint)N; ++j) {
  if (tid == 0) {
    uint best = j;
    float bestv = fabs(F[j * N + j]);
    for (uint r = j + 1u; r < (uint)N; ++r) {
      float value = fabs(F[r * N + j]);
      if (value > bestv) { bestv = value; best = r; }
    }
    if (best != j) {
      for (uint c = 0; c < (uint)N; ++c) {
        float tmp = F[j * N + c];
        F[j * N + c] = F[best * N + c];
        F[best * N + c] = tmp;
      }
      for (uint c = 0; c < (uint)K; ++c) {
        float tmp = X[j * K + c];
        X[j * K + c] = X[best * K + c];
        X[best * K + c] = tmp;
      }
    }
    float diag = F[j * N + j];
    if (diag == 0.0f && Info[0] == 0) Info[0] = int(j) + 1;
    float inv = (diag != 0.0f) ? (1.0f / diag) : 0.0f;
    for (uint r = j + 1u; r < (uint)N; ++r) F[r * N + j] *= inv;
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint col = j + 1u + tid; col < (uint)N; col += T) {
    float top = F[j * N + col];
    for (uint r = j + 1u; r < (uint)N; ++r) F[r * N + col] -= F[r * N + j] * top;
  }
  threadgroup_barrier(mem_flags::mem_device);
}

for (uint col = tid; col < (uint)K; col += T) {
  for (uint i = 0; i < (uint)N; ++i) {
    float acc = X[i * K + col];
    for (uint j = 0; j < i; ++j) acc -= F[i * N + j] * X[j * K + col];
    X[i * K + col] = acc;
  }
  for (int ii = int(N) - 1; ii >= 0; --ii) {
    uint i = uint(ii);
    float acc = X[i * K + col];
    for (uint j = i + 1u; j < (uint)N; ++j) acc -= F[i * N + j] * X[j * K + col];
    float diag = F[i * N + i];
    X[i * K + col] = (diag != 0.0f) ? (acc / diag) : 0.0f;
  }
}
"""
)


def _mlx():
    """Import ``mlx.core`` lazily; return ``None`` when it is unavailable."""

    try:
        import mlx.core as mx
    except ImportError:
        return None
    return mx


def _metal_available() -> bool:
    mx = _mlx()
    if mx is None:
        return False
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


def metal_available() -> bool:
    """Whether the fused Metal kernels can run on this host."""

    return _metal_available()


def _format(dtype: torch.dtype) -> str:
    if dtype is torch.float32:
        return "nf28"
    if dtype is torch.bfloat16:
        return "nf12"
    if dtype is torch.float64:
        return "nf57"
    raise TypeError(
        "NFX fused solve covers float32 (NF28), bfloat16 (NF12) and "
        f"float64 (NF57), got {dtype}"
    )


def _check_operands(packed, escapes, exp_base, dtype, n):
    fmt = _format(dtype)
    if not torch.is_tensor(packed) or packed.dtype is not torch.uint8 or packed.dim() != 2:
        raise TypeError("packed must be a 2-D uint8 tensor")
    if not torch.is_tensor(escapes) or escapes.dim() != 2 or escapes.shape[1] != 8:
        raise TypeError("escapes must be a [E, 8] integer tensor")
    n = int(packed.shape[0]) if n is None else int(n)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if packed.shape[0] != n:
        raise ValueError(f"packed has {packed.shape[0]} rows, expected {n}")
    group_bytes = {"nf28": _NF28_GROUP_BYTES, "nf12": 12, "nf57": 57}[fmt]
    expected = n * (n // 8) * group_bytes
    if packed.numel() != expected:
        raise ValueError(f"packed has {packed.numel()} bytes, expected {expected} for a {n}x{n} system")
    if n % 8:
        raise ValueError(f"a square NFX system needs n % 8 == 0, got n={n}")
    if fmt == "nf12" and (n % 16 or n % 64):
        raise ValueError(f"NF12 square systems need n % 64 == 0, got n={n}")
    if not 0 <= int(exp_base) <= {"nf28": _NF28_MAX_EXP_BASE, "nf12": _NF12_MAX_EXP_BASE, "nf57": _NF57_MAX_EXP_BASE}[fmt]:
        raise ValueError(f"exp_base is out of range for {fmt}")
    return fmt, n


def _to_mx(tensor):
    mx = _mlx()
    tensor = tensor.detach().contiguous()
    if tensor.device.type == "mps":
        torch.mps.synchronize()
        return mx.from_dlpack(tensor)
    return mx.array(tensor.cpu().numpy())


def _escape_arrays(escapes, fmt):
    """Return ``(escapes32, escapes16)`` padded so MLX treats them as device buffers."""
    import numpy as np

    mx = _mlx()
    zeros32 = mx.array(np.zeros(8, dtype=np.uint32))
    zeros16 = mx.array(np.zeros(8, dtype=np.uint16))
    if escapes.numel() == 0:
        return zeros32, zeros16
    if fmt == "nf28":
        raw = escapes.detach().cpu().to(torch.int32).contiguous().numpy()
        return mx.array(raw.view(np.uint32)), zeros16
    raw = escapes.detach().cpu().to(torch.int16).contiguous().numpy()
    return zeros32, mx.array(raw.view(np.uint16))


@lru_cache(maxsize=2)
def _kernel(threadgroup: bool):
    mx = _mlx()
    if threadgroup:
        return mx.fast.metal_kernel(
            name="gptqmodel_nfx_fused_solve64",
            input_names=["packed_in", "escapes32", "escapes16", "exp_base", "B", "dims"],
            output_names=["Xb", "Info"],
            header=_HEADER,
            source=_TG_SOURCE,
        )
    return mx.fast.metal_kernel(
        name="gptqmodel_nfx_fused_solve_global",
        input_names=["packed_in", "escapes32", "escapes16", "exp_base", "B", "dims"],
        output_names=["Xb", "Info", "Fb"],
        header=_HEADER,
        source=_GLOBAL_SOURCE,
    )


def _run_metal(packed, escapes, exp_base, rhs, *, fmt, n, transpose):
    mx = _mlx()
    rhs = rhs.detach().contiguous().to(torch.float32)
    k = int(rhs.shape[1])
    packed_mx = _to_mx(packed)
    esc32, esc16 = _escape_arrays(escapes, fmt)
    base = mx.array([int(exp_base)], dtype=mx.int32)
    dims = mx.array([int(escapes.shape[0])], dtype=mx.int32)
    b_mx = _to_mx(rhs)
    template = [
        ("N", n),
        ("K", k),
        ("T", _THREADS),
        ("FORMAT", 0 if fmt == "nf28" else 1),
        ("TRANS", 1 if transpose else 0),
    ]
    if n == _TG_DIM:
        x, info = _kernel(True)(
            inputs=[packed_mx, esc32, esc16, base, b_mx, dims],
            template=[*template, ("NP", n + 1)],
            grid=(_THREADS, 1, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(n, k), (1,)],
            output_dtypes=[mx.float32, mx.int32],
        )
        mx.eval(x, info)
    else:
        x, info, _ = _kernel(False)(
            inputs=[packed_mx, esc32, esc16, base, b_mx, dims],
            template=template,
            grid=(_THREADS, 1, 1),
            threadgroup=(_THREADS, 1, 1),
            output_shapes=[(n, k), (1,), (n, n)],
            output_dtypes=[mx.float32, mx.int32, mx.float32],
        )
        mx.eval(x, info)
    info_value = int(torch.from_dlpack(info).cpu()[0])
    if info_value:
        raise torch.linalg.LinAlgError(
            "NFX fused solve: the input matrix is singular "
            f"(zero pivot at position {info_value})"
        )
    return torch.from_dlpack(x).to(device=rhs.device)


def _decode_fallback(packed, escapes, exp_base, dtype, n):
    global _DECODE_CALLS
    _DECODE_CALLS += 1
    if dtype is torch.bfloat16:
        from gptqmodel_nfx import nf12

        return nf12.codec.decode(packed, escapes, exp_base, n=n, k=n)
    from gptqmodel_nfx import decode

    return decode(packed, escapes, exp_base, dtype, n=n, k=n)


def decode_calls() -> int:
    """Number of dense fallback decodes performed so far (diagnostics/tests)."""

    return _DECODE_CALLS


def _inv_fallback(packed, escapes, exp_base, dtype, n):
    if dtype is torch.float64:
        a = _decode_fallback(packed.cpu(), escapes.cpu(), exp_base, dtype, n)
        return torch.linalg.inv(a).to(device=packed.device)
    a = _decode_fallback(packed, escapes, exp_base, dtype, n)
    if dtype is torch.bfloat16:
        return torch.linalg.inv(a.float()).to(torch.bfloat16)
    return torch.linalg.inv(a)


def _solve_fallback(packed, escapes, exp_base, rhs, *, dtype, n, left):
    if dtype is torch.float64:
        a = _decode_fallback(packed.cpu(), escapes.cpu(), exp_base, dtype, n)
        b = rhs.detach().cpu()
        out = torch.linalg.solve(a if left else a.mT, b if left else b.mT)
        if not left:
            out = out.mT
        return out.to(device=rhs.device, dtype=rhs.dtype)
    a = _decode_fallback(packed, escapes, exp_base, dtype, n)
    b = rhs
    if dtype is torch.bfloat16:
        a = a.float()
        b = b.float()
    out = torch.linalg.solve(a if left else a.mT, b if left else b.mT)
    if not left:
        out = out.mT
    return out.to(dtype=rhs.dtype)


def inv(packed, escapes, exp_base: int, dtype: torch.dtype, *, n: int | None = None) -> torch.Tensor:
    """Return the inverse of a packed NF28/NF12/NF57 square system.

    NF28 and NF12 use the fused Metal decode + pivoted-LU solve with an
    identity right-hand side; the system is never decoded into a dense torch
    tensor.  NF57 is FP64, which Metal cannot execute, so it uses
    ``decode`` + ``torch.linalg.inv`` on the CPU.
    """

    fmt, n = _check_operands(packed, escapes, exp_base, dtype, n)
    if fmt != "nf57" and _metal_available() and _TG_DIM <= n <= _METAL_MAX_DIM:
        rhs = torch.eye(n, dtype=torch.float32, device=packed.device)
        out = _run_metal(packed, escapes, exp_base, rhs, fmt=fmt, n=n, transpose=False)
        return out.to(dtype=dtype)
    return _inv_fallback(packed, escapes, exp_base, dtype, n)


def solve(
    packed,
    escapes,
    exp_base: int,
    rhs: torch.Tensor,
    *,
    left: bool = True,
    n: int | None = None,
) -> torch.Tensor:
    """Solve ``A X = rhs`` (or ``X A = rhs`` with ``left=False``) for packed A.

    The right-hand side dtype selects the codec: ``float32`` is NF28,
    ``bfloat16`` is NF12 and ``float64`` is NF57.  NF57 uses
    ``decode`` + ``torch.linalg.solve`` on the CPU because Metal has no FP64.
    """

    if not torch.is_tensor(rhs):
        raise TypeError("rhs must be a torch tensor")
    dtype = rhs.dtype
    fmt, n = _check_operands(packed, escapes, exp_base, dtype, n)
    if not left:
        if rhs.dim() != 2 or rhs.shape[1] != n:
            raise ValueError(f"left=False needs rhs [m, {n}], got {tuple(rhs.shape)}")
        rhs_for_kernel = rhs.mT.contiguous()
        transpose = True
    else:
        if rhs.dim() != 2 or rhs.shape[0] != n:
            raise ValueError(f"left=True needs rhs [{n}, m], got {tuple(rhs.shape)}")
        rhs_for_kernel = rhs
        transpose = False
    if fmt != "nf57" and _metal_available() and _TG_DIM <= n <= _METAL_MAX_DIM:
        out = _run_metal(
            packed,
            escapes,
            exp_base,
            rhs_for_kernel,
            fmt=fmt,
            n=n,
            transpose=transpose,
        )
        out = out.to(dtype=rhs.dtype)
        return out if left else out.mT.contiguous()
    return _solve_fallback(packed, escapes, exp_base, rhs, dtype=dtype, n=n, left=left)


__all__ = ["decode_calls", "inv", "metal_available", "solve"]
