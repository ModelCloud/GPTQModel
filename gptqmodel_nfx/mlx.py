# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed NF28 (FP32) and NF57 (FP64) inference on MLX / Metal.

NF28 decodes 28-bit groups to ``float32`` in a Metal kernel and runs the GEMM
on the GPU with MLX's fp32 matmul.  Weights are reconstructed bit exactly, so
the only difference from a dense fp32 layer is GEMM reduction order.

NF57 decodes 57-bit groups to their exact 64-bit patterns in a Metal kernel.
Apple Metal has no fp64 arithmetic. The GPU paths approximate the projection
using fp32 limbs. Native CPU fp64 is available via ``emulate=False``.
Related work by Mazumder, Calotoiu and Hoefler (arXiv:2609.37693) uses
modular residues and low-precision GEMMs on Blackwell.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
import torch

from gptqmodel_nfx._metal_nf28 import NF28_GROUP_HEADER
from gptqmodel_nfx._mlx_bridge import to_mx


_NF28_GROUP_BYTES = 28
_NF57_GROUP_BYTES = 57
_THREADS = 256
#: Transient decoded-weight workspace.  A decoded panel is freed before the
#: next one, so this bounds peak memory without changing the result.  The old
#: 4 MiB cap forced 16-64 decode+GEMM launches for a 4096x4096 weight; 128 MiB
#: keeps the whole panel in one launch on this host while still bounding the
#: working set on a small machine.
_PANEL_BYTES = 128 << 20

_HEADER = r"""
// Related work: P. Mazumder, A. Calotoiu and T. Hoefler, "FP64 Is All You Want,
// INT8 Is All You Need, FP4/6/8 Is All You Have" (arXiv:2609.37693).
// This Metal kernel uses FP32 limbs and a compensated sum. The paper's
// Ozaki-II modular-residue kernels and B300 speedups apply to different code.
inline ulong nfx_load_bits64(device const uchar* p, uint bit_off, uint width) {
  ulong v = 0;
  for (uint k = 0; k < width; ++k) {
    uint b = bit_off + k;
    ulong bit = (p[b >> 3] >> (b & 7)) & 1u;
    v |= bit << (width - 1 - k);
  }
  return v;
}

// Add the exact pair (b, be) to a double-double accumulator (ah, al).
inline void nfx_dd_add(thread float& ah, thread float& al, float b, float be) {
  float s = ah + b;
  float bb = s - ah;
  float e = (ah - (s - bb)) + (b - bb);
  float t = al + (e + be);
  float r = s + t;
  float rr = t - (r - s);
  ah = r;
  al = rr;
}

inline void nfx_dd_add_tg(threadgroup float& ah, threadgroup float& al, float b, float be) {
  float s = ah + b;
  float bb = s - ah;
  float e = (ah - (s - bb)) + (b - bb);
  float t = al + (e + be);
  float r = s + t;
  float rr = t - (r - s);
  ah = r;
  al = rr;
}
""" + NF28_GROUP_HEADER

_NF28_SOURCE = r"""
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

_NF57_SOURCE = r"""
uint gid = thread_position_in_grid.x;
uint K = (uint)dims[1];
uint groups_per_row = K / 8u;
uint row = gid / groups_per_row;
uint gcol = gid % groups_per_row;
device const uchar* g = packed + (ulong)gid * 57ul;
ulong base = (ulong)exp_base[0];
ulong meta[8];
ulong mant[8];
bool escaped = true;
for (uint i = 0; i < 8; ++i) {
  meta[i] = nfx_load_bits64(g, i * 5u, 5u);
  mant[i] = nfx_load_bits64(g + 5, i * 52u, 52u);
  if (meta[i] != 0ul) escaped = false;
}
device ulong* dst = out + (ulong)row * K + (ulong)gcol * 8ul;
if (escaped) {
  ulong idx = (ulong)g[5] | ((ulong)g[6] << 8) | ((ulong)g[7] << 16) | ((ulong)g[8] << 24);
  for (uint i = 0; i < 8; ++i) dst[i] = escapes[idx * 8ul + i];
} else {
  for (uint i = 0; i < 8; ++i) {
    ulong sign = meta[i] >> 4;
    ulong off = meta[i] & 15ul;
    ulong exp = 2ul * base + off;
    dst[i] = (sign << 63) | (exp << 52) | mant[i];
  }
}
"""

# Coalesced threadgroup-per-output fp32 GEMV.  MLX's fp32 matmul uses TF32 on
# Apple GPUs (10-bit mantissa), which would silently drop NF28's low mantissa
# bits; this kernel uses plain fp32 FMA so the weight is consumed exactly.
# MLX's GEMM is also tuned for large M and leaves bandwidth at M=1.
_NF28_GEMV_TG_SOURCE = r"""
uint tg0 = threadgroup_position_in_grid.x;
uint tg_stride = threadgroups_per_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint tgs = threads_per_threadgroup.x;
uint N = (uint)dims[1];
uint K = (uint)dims[2];
uint total = (uint)dims[3];

threadgroup float sh[256];
for (uint tg = tg0; tg < total; tg += tg_stride) {
  uint m = tg / N;
  uint n = tg % N;
  float acc = 0.0f;
  for (uint k = tid; k < K; k += tgs) {
    acc = fma(x[m * K + k], w[n * K + k], acc);
  }
  sh[tid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgs >> 1; s > 0; s >>= 1) {
    if (tid < s) sh[tid] += sh[tid + s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) out[tg] = sh[0] + bias[n];
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

# Coalesced threadgroup-per-output GEMV for the exact fp64 emulation.  Threads
# stride over K so weight reads are contiguous, then reduce the double-double
# partials through threadgroup memory.
_NF57_GEMV_TG_SOURCE = r"""
uint tg0 = threadgroup_position_in_grid.x;
uint tg_stride = threadgroups_per_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint tgs = threads_per_threadgroup.x;
uint M = (uint)dims[0];
uint N = (uint)dims[1];
uint K = (uint)dims[2];
uint total = (uint)dims[3];

threadgroup float sh[256];
threadgroup float sl[256];

for (uint tg = tg0; tg < total; tg += tg_stride) {
  uint m = tg / N;
  uint n = tg % N;

  float ah = 0.0f;
  float al = 0.0f;
  for (uint k = tid; k < K; k += tgs) {
    uint xo = m * K + k;
    uint wo = n * K + k;
    float a0 = x0[xo], a1 = x1[xo], a2 = x2[xo];
    float wb0 = w0[wo], wb1 = w1[wo], wb2 = w2[wo];
    float ps[6];
    float es[6];
    ps[0] = a0 * wb0; es[0] = fma(a0, wb0, -ps[0]);
    ps[1] = a1 * wb0; es[1] = fma(a1, wb0, -ps[1]);
    ps[2] = a0 * wb1; es[2] = fma(a0, wb1, -ps[2]);
    ps[3] = a2 * wb0; es[3] = fma(a2, wb0, -ps[3]);
    ps[4] = a1 * wb1; es[4] = fma(a1, wb1, -ps[4]);
    ps[5] = a0 * wb2; es[5] = fma(a0, wb2, -ps[5]);
    for (uint t = 0; t < 6; ++t) {
      nfx_dd_add(ah, al, ps[t], es[t]);
    }
  }

  sh[tid] = ah;
  sl[tid] = al;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgs >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      nfx_dd_add_tg(sh[tid], sl[tid], sh[tid + s], sl[tid + s]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    nfx_dd_add_tg(sh[0], sl[0], bias0[n], 0.0f);
    nfx_dd_add_tg(sh[0], sl[0], bias1[n], 0.0f);
    nfx_dd_add_tg(sh[0], sl[0], bias2[n], 0.0f);
    out_hi[tg] = sh[0];
    out_lo[tg] = sl[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@lru_cache(maxsize=1)
def _nf28_decode_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_nf28_decode",
        input_names=["packed", "escapes", "exp_base", "dims"],
        output_names=["out"],
        header=_HEADER,
        source=_NF28_SOURCE,
    )


@lru_cache(maxsize=1)
def _nf57_decode_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_nf57_decode",
        input_names=["packed", "escapes", "exp_base", "dims"],
        output_names=["out"],
        header=_HEADER,
        source=_NF57_SOURCE,
    )


# Two-limb variant: x = x0 + x1, w = w0 + w1 with 24-bit limbs.  The three
# products x0*w0, x1*w0, x0*w1 capture ~48 bits; the dropped x1*w1 term is
# ~2^-48. Uses three limb products and keeps two FP32 limbs per operand
# element instead of three.
_NF57_GEMV_TG2_SOURCE = r"""
uint tg0 = threadgroup_position_in_grid.x;
uint tg_stride = threadgroups_per_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint tgs = threads_per_threadgroup.x;
uint N = (uint)dims[1];
uint K = (uint)dims[2];
uint total = (uint)dims[3];

threadgroup float sh[256];
threadgroup float sl[256];
for (uint tg = tg0; tg < total; tg += tg_stride) {
  uint m = tg / N;
  uint n = tg % N;
  float ah = 0.0f;
  float al = 0.0f;
  for (uint k = tid; k < K; k += tgs) {
    uint xo = m * K + k;
    uint wo = n * K + k;
    float a0 = x0[xo], a1 = x1[xo];
    float wb0 = w0[wo], wb1 = w1[wo];
    float p0 = a0 * wb0; float e0 = fma(a0, wb0, -p0);
    float p1 = a1 * wb0; float e1 = fma(a1, wb0, -p1);
    float p2 = a0 * wb1; float e2 = fma(a0, wb1, -p2);
    nfx_dd_add(ah, al, p0, e0);
    nfx_dd_add(ah, al, p1, e1);
    nfx_dd_add(ah, al, p2, e2);
  }
  sh[tid] = ah;
  sl[tid] = al;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = tgs >> 1; s > 0; s >>= 1) {
    if (tid < s) nfx_dd_add_tg(sh[tid], sl[tid], sh[tid + s], sl[tid + s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    nfx_dd_add_tg(sh[0], sl[0], bias0[n], 0.0f);
    nfx_dd_add_tg(sh[0], sl[0], bias1[n], 0.0f);
    out_hi[tg] = sh[0];
    out_lo[tg] = sl[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@lru_cache(maxsize=1)
def _nf57_gemv_tg_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_nf57_gemv_fp64_emulated_tg",
        input_names=["x0", "x1", "x2", "w0", "w1", "w2", "bias0", "bias1", "bias2", "dims"],
        output_names=["out_hi", "out_lo"],
        header=_HEADER,
        source=_NF57_GEMV_TG_SOURCE,
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _nf57_gemv_tg2_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_nf57_gemv_fp64_emulated_tg2",
        input_names=["x0", "x1", "w0", "w1", "bias0", "bias1", "dims"],
        output_names=["out_hi", "out_lo"],
        header=_HEADER,
        source=_NF57_GEMV_TG2_SOURCE,
        compile_options={"math_mode": "safe"},
    )


# Tiled exact GEMV: one threadgroup handles MB output rows for a single n, so
# each weight element is read once and reused across MB rows.  MB independent
# double-double accumulators per thread also break the dd_add dependency chain,
# which is what makes the untiled kernel compute-bound at larger M.
# Minimum batch that still has weight reuse to exploit; below this the
# one-output-per-threadgroup kernel wins.
_NF57_TILE_M = 8
# Larger tiles reuse each weight load across more rows, but waste work when M
# is below the tile height.  Measured crossover on M5 Ultra: 16 rows.
_NF57_TILE_BIG = 16


def _nf57_tiled_source(mb: int) -> str:
    """Tiled exact GEMV source for a tile height of ``mb`` output rows."""

    return f"""
uint tg = threadgroup_position_in_grid.x;
uint tid = thread_position_in_threadgroup.x;
uint tgs = threads_per_threadgroup.x;
uint M = (uint)dims[0];
uint N = (uint)dims[1];
uint K = (uint)dims[2];

threadgroup float sh[{mb} * 256];
threadgroup float sl[{mb} * 256];

uint n = tg % N;
uint m0 = (tg / N) * {mb}u;
bool full = (m0 + {mb}u) <= M;

float ah[{mb}];
float al[{mb}];
for (uint j = 0; j < {mb}; ++j) {{
  ah[j] = 0.0f;
  al[j] = 0.0f;
}}

for (uint k = tid; k < K; k += tgs) {{
  uint wo = n * K + k;
  float wb0 = w0[wo];
  float wb1 = w1[wo];
  if (full) {{
    #pragma unroll
    for (uint j = 0; j < {mb}; ++j) {{
      uint xo = (m0 + j) * K + k;
      float a0 = x0[xo];
      float a1 = x1[xo];
      float p0 = a0 * wb0; float e0 = fma(a0, wb0, -p0);
      float p1 = a1 * wb0; float e1 = fma(a1, wb0, -p1);
      float p2 = a0 * wb1; float e2 = fma(a0, wb1, -p2);
      nfx_dd_add(ah[j], al[j], p0, e0);
      al[j] += (p1 + e1) + (p2 + e2);
    }}
  }} else {{
    for (uint j = 0; j < {mb}; ++j) {{
      uint m = m0 + j;
      if (m < M) {{
        uint xo = m * K + k;
        float a0 = x0[xo];
        float a1 = x1[xo];
        float p0 = a0 * wb0; float e0 = fma(a0, wb0, -p0);
        float p1 = a1 * wb0; float e1 = fma(a1, wb0, -p1);
        float p2 = a0 * wb1; float e2 = fma(a0, wb1, -p2);
        nfx_dd_add(ah[j], al[j], p0, e0);
        al[j] += (p1 + e1) + (p2 + e2);
      }}
    }}
  }}
}}

for (uint j = 0; j < {mb}; ++j) {{
  sh[j * 256 + tid] = ah[j];
  sl[j * 256 + tid] = al[j];
}}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint s = tgs >> 1; s > 0; s >>= 1) {{
  if (tid < s) {{
    for (uint j = 0; j < {mb}; ++j) {{
      uint a = j * 256 + tid;
      uint b = j * 256 + tid + s;
      nfx_dd_add_tg(sh[a], sl[a], sh[b], sl[b]);
    }}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);
}}
if (tid == 0) {{
  for (uint j = 0; j < {mb}; ++j) {{
    uint m = m0 + j;
    if (m < M) {{
      float hi = sh[j * 256];
      float lo = sl[j * 256];
      nfx_dd_add(hi, lo, bias0[n], 0.0f);
      nfx_dd_add(hi, lo, bias1[n], 0.0f);
      uint idx = m * N + n;
      out_hi[idx] = hi;
      out_lo[idx] = lo;
    }}
  }}
}}
"""


@lru_cache(maxsize=4)
def _nf57_gemv_tiled_kernel(mb: int):
    return mx.fast.metal_kernel(
        name=f"gptqmodel_nf57_gemv_fp64_emulated_tiled{mb}",
        input_names=["x0", "x1", "w0", "w1", "bias0", "bias1", "dims"],
        output_names=["out_hi", "out_lo"],
        header=_HEADER,
        source=_nf57_tiled_source(mb),
        compile_options={"math_mode": "safe"},
    )


@lru_cache(maxsize=1)
def _nf28_gemv_tg_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_nf28_gemv_fp32_tg",
        input_names=["x", "w", "bias", "dims"],
        output_names=["out"],
        source=_NF28_GEMV_TG_SOURCE,
        compile_options={"math_mode": "safe"},
    )


def _grid(groups: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (groups, 1, 1), (min(_THREADS, max(1, groups)), 1, 1)


@lru_cache(maxsize=1)
def _tf32_enabled() -> bool:
    """Detect whether MLX's fp32 GEMM is using TF32 (10-bit mantissa)."""

    a = mx.random.normal((16, 16)).astype(mx.float32)
    b = mx.random.normal((16, 16)).astype(mx.float32)
    mm = a @ b.T
    ref = (a[:, None, :] * b[None, :, :]).sum(-1)
    mx.eval(mm, ref)
    return float(mx.max(mx.abs(mm - ref)).item()) > 1e-5


#: TF32 keeps a 10-bit mantissa; masking the low 13 bits of an FP32 pattern
#: gives the exact value TF32 would consume, so the remainder is the part the
#: tensor core drops.
_TF32_MASK = -8192


def _tf32_split(value):
    """Split an FP32 array into its TF32 part and the dropped low bits."""

    mask = mx.array(_TF32_MASK, dtype=mx.int32)
    hi = (value.view(mx.int32) & mask).view(mx.float32)
    return hi, value - hi


def _split3(value):
    """Split an FP64 array into three FP32 limbs on the CPU, within FP32 range."""

    with mx.stream(mx.cpu):
        hi = value.astype(mx.float64)
        a0 = hi.astype(mx.float32)
        rest = hi - a0.astype(mx.float64)
        a1 = rest.astype(mx.float32)
        rest = rest - a1.astype(mx.float64)
        a2 = rest.astype(mx.float32)
    return a0, a1, a2


def _split2(value):
    """Split an fp64 MLX array into two fp32 limbs on the CPU stream."""

    with mx.stream(mx.cpu):
        hi = value.astype(mx.float64)
        a0 = hi.astype(mx.float32)
        rest = hi - a0.astype(mx.float64)
        a1 = rest.astype(mx.float32)
    return a0, a1


def _panel_budget(layer, dense_bytes):
    # The panel is a transient decode buffer, not a second copy of the weight:
    # its cost is one launch's worth of workspace, so bound it by the fixed
    # budget rather than by the (small) compression savings.
    return _PANEL_BYTES


def _project_panels(layer, project, stream, batch_rows, weight_bytes, result_bytes, dense_bytes):
    """Limit decoded rows using the working arrays for this arithmetic mode."""
    # Allow for decode/split intermediates per weight and partials per output.
    # Where packing saves space, leave half those bytes for backend workspace.
    # MLX's allocator cache and vendor workspaces are outside this estimate.
    k, n = layer.in_features, layer.out_features
    budget = _panel_budget(layer, dense_bytes)
    rows = max(1, budget // (k * weight_bytes + batch_rows * result_bytes))
    # A small projection keeps the single lazy GEMM used by existing callers.
    if n * k <= 65536 and n * (k * weight_bytes + batch_rows * result_bytes) <= _PANEL_BYTES:
        rows = n
    if layer.out_features <= rows:
        return project(layer)

    packed = layer.packed.reshape(layer.out_features, -1)
    result = None
    for start in range(0, layer.out_features, rows):
        stop = min(start + rows, layer.out_features)
        with mx.stream(stream):
            panel = type(layer)(
                packed[start:stop], layer.escapes, layer.exp_base,
                layer.in_features, stop - start, None if layer.bias is None else layer.bias[start:stop],
            )
        output = project(panel)
        # Only the private result owns its storage. Evaluating each slice
        # update lets MLX reuse that storage and release the expanded panel.
        with mx.stream(stream):
            if result is None:
                result = mx.zeros((*output.shape[:-1], n), dtype=output.dtype)
            result[..., start:stop] = output
            mx.eval(result)
        del output
    return result


class MlxNF28Linear(nn.Module):
    """Lossless FP32 linear backed by an NF28-packed weight."""

    def __init__(
        self,
        packed,
        escapes,
        exp_base: int,
        in_features: int,
        out_features: int,
        bias=None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.packed = packed
        self.escapes = escapes
        self.exp_base = int(exp_base)
        self.bias = bias

    def decode(self):
        """Reconstruct the exact ``[out_features, in_features]`` fp32 weight."""

        groups = self.packed.size // _NF28_GROUP_BYTES
        grid, threadgroup = _grid(groups)
        return _nf28_decode_kernel()(
            inputs=[
                self.packed,
                self.escapes,
                mx.array([self.exp_base], dtype=mx.int32),
                mx.array([self.out_features, self.in_features], dtype=mx.int32),
            ],
            output_shapes=[(self.out_features, self.in_features)],
            output_dtypes=[mx.float32],
            grid=grid,
            threadgroup=threadgroup,
        )[0]

    def __call__(self, x, *, gemv: bool = False):
        """Use exact decoded weight panels with MLX GEMM or the optional GEMV."""
        if x.dtype != mx.float32:
            x = x.astype(mx.float32)
        return _project_panels(
            self, lambda panel: panel._project(x, gemv), mx.gpu, x.size // self.in_features,
            weight_bytes=4, result_bytes=8, dense_bytes=4,
        )

    def _project(self, x, gemv):
        weight = self.decode()
        rows = int(x.shape[0])
        # A single row has no weight reuse for a GEMM panel, so the exact
        # one-output-per-threadgroup GEMV is both faster and more accurate.
        if rows <= 1 or (gemv and rows <= 8):
            bias = self.bias
            if bias is None:
                bias = mx.zeros((self.out_features,), dtype=mx.float32)
            total = rows * self.out_features
            groups = min(total, (2**31 - 1) // _THREADS)
            return _nf28_gemv_tg_kernel()(
                inputs=[
                    x,
                    weight,
                    bias,
                    mx.array([rows, self.out_features, self.in_features, total], dtype=mx.int32),
                ],
                output_shapes=[(rows, self.out_features)],
                output_dtypes=[mx.float32],
                grid=(groups * _THREADS, 1, 1),
                threadgroup=(_THREADS, 1, 1),
            )[0]
        if not _tf32_enabled():
            y = x @ weight.T
            if self.bias is not None:
                y = y + self.bias
            return y
        # MLX's FP32 matmul uses TF32 (10-bit mantissa), which would silently
        # drop NF28's low mantissa bits.  Split both operands into their TF32
        # part and the remainder and keep the three dominant products:
        #   x*w ~= xh*wh + xh*wl + xl*wh,  dropping xl*wl (~2^-26).
        # Each product is exact in TF32 (both factors already fit 10 bits), so
        # the sum is an FP32-accurate GEMM at tensor-core speed instead of the
        # one-output-per-threadgroup exact GEMV fallback, which was ~5x slower.
        wh, wl = _tf32_split(weight)
        xh, xl = _tf32_split(x)
        y = xh @ wh.T + xh @ wl.T + xl @ wh.T
        if self.bias is not None:
            y = y + self.bias
        return y

    @classmethod
    def from_torch(cls, weight, bias=None) -> "MlxNF28Linear":
        from gptqmodel_nfx import nf28
        from gptqmodel_nfx.core import encode_matrix

        packed, escapes, exp_base = encode_matrix(weight.detach().cpu(), nf28.SPEC, chunk_groups=8192)
        return cls(
            to_mx(packed),
            to_mx(escapes.view(torch.uint32)),
            exp_base,
            weight.shape[1],
            weight.shape[0],
            None if bias is None else to_mx(bias),
        )


class MlxNF57Linear(nn.Module):
    """FP64 linear backed by a losslessly stored NF57 weight.

    The Metal decoder reconstructs the exact 64-bit patterns. The default
    projection uses CPU FP64. Explicit GPU modes approximate the dot product
    using FP32 limbs and assemble the FP64 result on the CPU.
    """

    def __init__(
        self,
        packed,
        escapes,
        exp_base: int,
        in_features: int,
        out_features: int,
        bias=None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.packed = packed
        self.escapes = escapes
        self.exp_base = int(exp_base)
        self.bias = bias

    def decode_bits(self):
        """Exact ``[out_features, in_features]`` uint64 bit patterns on GPU."""

        groups = self.packed.size // _NF57_GROUP_BYTES
        grid, threadgroup = _grid(groups)
        return _nf57_decode_kernel()(
            inputs=[
                self.packed,
                self.escapes,
                mx.array([self.exp_base], dtype=mx.int32),
                mx.array([self.out_features, self.in_features], dtype=mx.int32),
            ],
            output_shapes=[(self.out_features, self.in_features)],
            output_dtypes=[mx.uint64],
            grid=grid,
            threadgroup=threadgroup,
        )[0]

    def decode(self):
        """Reconstruct the exact ``[out_features, in_features]`` fp64 weight."""

        with mx.stream(mx.cpu):
            return self.decode_bits().view(mx.float64)

    def _emulated(self, x, *, fast: bool = False, limbs: int = 2):
        if x.dtype != mx.float64:
            raise TypeError(
                "MlxNF57Linear requires float64 activations; build them with "
                "mx.array(..., dtype=mx.float64) so the fp64 bits are not rounded to fp32"
            )
        fast = fast and not _tf32_enabled()
        three_limbs = fast or limbs == 3
        split_bytes = 48 if three_limbs else 32
        budget = _panel_budget(self, dense_bytes=8)
        # Tile activation rows as well when the limb split would dominate
        # the weight savings. Keep full Metal batch tiles together.
        tiles = max(1, budget // (split_bytes * self.in_features * _NF57_TILE_BIG))
        rows = tiles * _NF57_TILE_BIG

        def project(x_block):
            parts = _split3(x_block) if three_limbs else _split2(x_block)
            return _project_panels(
                self, lambda panel: panel._emulate_panel(parts, fast), mx.cpu, x_block.shape[0],
                weight_bytes=split_bytes, result_bytes=64 if fast else 32, dense_bytes=8,
            )

        if x.shape[0] <= rows:
            return project(x)
        with mx.stream(mx.cpu):
            result = mx.zeros((x.shape[0], self.out_features), dtype=mx.float64)
        for start in range(0, x.shape[0], rows):
            stop = min(start + rows, x.shape[0])
            with mx.stream(mx.cpu):
                block = x[start:stop]
            output = project(block)
            with mx.stream(mx.cpu):
                result[start:stop] = output
                mx.eval(result)
            del output
        return result

    def _emulate_panel(self, x_parts, fast):
        if self.bias is None:
            with mx.stream(mx.cpu):
                bias = mx.zeros((self.out_features,), dtype=mx.float64)
        else:
            with mx.stream(mx.cpu):
                bias = self.bias.astype(mx.float64)

        rows = int(x_parts[0].shape[0])
        total = rows * self.out_features
        groups = min(total, (2**31 - 1) // _THREADS)
        if fast:
            x0, x1, x2 = x_parts
            w0, w1, w2 = _split3(self.decode())
            with mx.stream(mx.gpu):
                parts = [
                    x0 @ w0.T,
                    x1 @ w0.T,
                    x0 @ w1.T,
                    x2 @ w0.T,
                    x1 @ w1.T,
                    x0 @ w2.T,
                ]
                mx.eval(*parts)
            with mx.stream(mx.cpu):
                acc = parts[0].astype(mx.float64)
                for part in parts[1:]:
                    acc = acc + part.astype(mx.float64)
                return acc + bias
        if len(x_parts) == 3:
            x0, x1, x2 = x_parts
            w0, w1, w2 = _split3(self.decode())
            b0, b1, b2 = _split3(bias)
            kernel = _nf57_gemv_tg_kernel()
            inputs = [x0, x1, x2, w0, w1, w2, b0, b1, b2]
            dims = [rows, self.out_features, self.in_features, total]
        else:
            x0, x1 = x_parts
            w0, w1 = _split2(self.decode())
            b0, b1 = _split2(bias)
            inputs = [x0, x1, w0, w1, b0, b1]
            if rows < _NF57_TILE_M:
                # Below one tile there is no weight reuse to exploit, so the
                # one-output-per-threadgroup kernel is faster.
                kernel = _nf57_gemv_tg2_kernel()
                dims = [rows, self.out_features, self.in_features, total]
            else:
                mb = _NF57_TILE_BIG if rows >= _NF57_TILE_BIG else _NF57_TILE_M
                kernel = _nf57_gemv_tiled_kernel(mb)
                ntiles = (rows + mb - 1) // mb
                total = ntiles * self.out_features
                if total > (2**31 - 1) // _THREADS:
                    raise ValueError("NF57 tiled GEMV exceeds Metal's grid limit; split the batch")
                groups = total
                dims = [rows, self.out_features, self.in_features]
        out_hi, out_lo = kernel(
            inputs=[*inputs, mx.array(dims, dtype=mx.int32)],
            output_shapes=[(rows, self.out_features), (rows, self.out_features)],
            output_dtypes=[mx.float32, mx.float32],
            grid=(groups * _THREADS, 1, 1),
            threadgroup=(_THREADS, 1, 1),
        )
        with mx.stream(mx.cpu):
            return out_hi.astype(mx.float64) + out_lo.astype(mx.float64)

    def _cpu_fp64(self, x):
        with mx.stream(mx.cpu):
            x = x.astype(mx.float64)

        def project(panel):
            with mx.stream(mx.cpu):
                bias = 0.0 if panel.bias is None else panel.bias.astype(mx.float64)
                return (x @ panel.decode().T) + bias

        return _project_panels(
            self, project, mx.cpu, x.size // self.in_features, weight_bytes=8, result_bytes=16, dense_bytes=8,
        )

    def __call__(
        self,
        x,
        *,
        emulate: bool = True,
        fast: bool = False,
        backend: str = "auto",
        limbs: int = 2,
    ):
        """Use CPU FP64 for auto/cpu or select Metal limb arithmetic with gpu/fast."""
        if not emulate:
            return self._cpu_fp64(x)
        if fast:
            return self._emulated(x, fast=True)
        if backend == "cpu":
            return self._cpu_fp64(x)
        if backend == "gpu":
            return self._emulated(x, limbs=limbs)
        return self._cpu_fp64(x)

    @classmethod
    def from_torch(cls, weight, bias=None) -> "MlxNF57Linear":
        from gptqmodel_nfx import nf57
        from gptqmodel_nfx.core import encode_matrix

        packed, escapes, exp_base = encode_matrix(weight.detach().cpu(), nf57.SPEC, chunk_groups=8192)
        return cls(
            to_mx(packed),
            to_mx(escapes.view(torch.uint64)),
            exp_base,
            weight.shape[1],
            weight.shape[0],
            None if bias is None else to_mx(bias.to(torch.float64)),
        )


__all__ = ["MlxNF28Linear", "MlxNF57Linear"]
