# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# FITQ reference: Morrowmake, CC BY 4.0, https://github.com/Morrowmake/fitq
"""FITQ trellis inference on MLX Metal (Apple M5 Ultra and M6).

The packed 16x16 tile streams are decoded inside the kernels. Token decode
(up to ``GEMV_MAX_TOKENS``) never materializes the weight: each SIMD group
decodes two trellis steps per lane and accumulates the eight values it owns
for every activation row. Larger batches decode the tiles once into a dense
rotated-basis workspace and use MLX's Metal matmul.

``y = R_out^-1((W~ R_in(x)) * unit * s_row) + b``. Both rotations use the
format's block Hadamard transform; the input rotation and the output epilogue
are Metal kernels so a forward is three dispatches at token decode and four
at prefill. The GEMV split target is device-aware: M6 keeps 64 threadgroups,
while M5 Ultra targets two threadgroups per 80-core GPU.
"""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from ...quantization import fitq_codec as codec


_TILE = codec.TILE
GEMV_MAX_TOKENS = 8
# The GEMV launches one threadgroup per (16-row tile block, K split). M6 keeps
# 64 threadgroups; M5 Ultra has 80 GPU cores and targets two threadgroups per
# core, which is the measured decode optimum on that part.
_M6_GEMV_THREADGROUPS = 64
_M5_ULTRA_GEMV_THREADGROUPS = 160


@lru_cache(maxsize=1)
def _is_m5_ultra():
    return mx.metal.is_available() and mx.device_info(mx.gpu).get("device_name") == "Apple M5 Ultra"


def _gemv_split_target():
    return _M5_ULTRA_GEMV_THREADGROUPS if _is_m5_ultra() else _M6_GEMV_THREADGROUPS


def _gemv_splits(tile_rows, tiles_k, warps=4):
    blocks = (tile_rows + warps - 1) // warps
    target = _gemv_split_target()
    splits = 1
    while splits < 8 and blocks * splits < target and tiles_k >= 4 * splits:
        splits *= 2
    return splits


_DECODE_HEADER = """
constant constexpr uint kSyAv[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constant constexpr uint kK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant constexpr uint kK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constant constexpr uint kMaxWords = 48;

// L-bit tail-biting window ending before trellis bit `e` (MSB-first).
inline uint window_tg(threadgroup const uint* w, uint words, uint e, uint L) {
  const uint bits = words * 32u;
  int s = int(e) - int(L);
  if (s < 0) s += int(bits);
  const uint i = uint(s) >> 5u;
  const uint j = (i + 1u == words) ? 0u : i + 1u;
  const ulong pair = (ulong(w[i]) << 32) | ulong(w[j]);
  const uint top = uint((pair << (uint(s) & 31u)) >> 32);
  return L == 32u ? top : (top >> (32u - L));
}

inline uint fine_word_tg(threadgroup const uint* wf, uint t, uint f_bits) {
  if (f_bits == 2u) return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
  if (f_bits == 4u) return (wf[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
  const uint g = t >> 3u, s = t & 7u;
  const uint u0 = wf[3u * g], u1 = wf[3u * g + 1u], u2 = wf[3u * g + 2u];
  switch (s) {
    case 0u: return u0 & 0x07070707u;
    case 1u: return (u0 >> 3u) & 0x07070707u;
    case 2u: return u1 & 0x07070707u;
    case 3u: return (u1 >> 3u) & 0x07070707u;
    case 4u: return u2 & 0x07070707u;
    case 5u: return (u2 >> 3u) & 0x07070707u;
    case 6u: return ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
    default: return ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
  }
}

template <uint FAMILY>
inline uint step_word_tg(threadgroup const uint* w, uint t, uint Wc, uint L, uint kS,
                         uint f_bits, uint sc, uint delta) {
  const uint x = window_tg(w, Wc, (t + 1u) * kS, L);
  if (FAMILY == 0u) {
    const uint r1 = x * kSyAv[t & 3u];
    return (r1 & 0x87878787u) * 0x11u + r1;
  }
  const uint a = x * kK0[t & 3u];
  uint cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
  if (FAMILY == 2u) cv += (x * kK1[t & 3u]) & 0x0F0F0F0Fu;
  return sc * cv + delta * fine_word_tg(w + Wc, t, f_bits);
}

// Exact u8 -> fp32 without I2F: 0x4B000000 | b is 2^23 + b.
inline float byte_f32(uint word, uint v) {
  return as_type<float>(0x4B000000u | ((word >> (8u * v)) & 255u)) - 8388608.0f;
}

// Orthonormal-free Walsh-Hadamard over `chunk` values held 8 per thread.
// Strides 1..4 run in registers, 8..128 through SIMD shuffles, >= 256 in
// threadgroup memory. threadgroup size is max(32, chunk / 8).
inline void fwht8(thread float (&v)[8], threadgroup float* smem, uint chunk,
                  uint tid, uint lane, uint nthreads) {
  for (uint h = 1u; h < 8u; h <<= 1) {
    for (uint i = 0u; i < 8u; ++i) {
      if ((i & h) == 0u) {
        const float a = v[i], b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
    }
  }
  const uint lane_span = min(chunk / 8u, 32u);
  for (uint j = 1u; j < lane_span; j <<= 1) {
    const bool upper = (lane & j) != 0u;
    for (uint i = 0u; i < 8u; ++i) {
      const float o = simd_shuffle_xor(v[i], ushort(j));
      v[i] = upper ? (o - v[i]) : (v[i] + o);
    }
  }
  if (chunk <= 8u * 32u) return;
  for (uint i = 0u; i < 8u; ++i) smem[8u * tid + i] = v[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h = 8u * 32u; h < chunk; h <<= 1) {
    for (uint p = tid; p < chunk / 2u; p += nthreads) {
      const uint lo = (p / h) * 2u * h + (p % h);
      const float a = smem[lo], b = smem[lo + h];
      smem[lo] = a + b;
      smem[lo + h] = a - b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint i = 0u; i < 8u; ++i) v[i] = smem[8u * tid + i];
}
"""


_ROTATE_SOURCE = """
  threadgroup float smem[4096];
  const uint m = threadgroup_position_in_grid.y;
  const uint base = threadgroup_position_in_grid.x * uint(CHUNK);
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const bool live = 8u * tid < uint(CHUNK);
  const ulong xoff = ulong(m) * uint(K) + base + 8u * tid;
  const uint sign_base = base + 8u * tid;
  const uint sbits = live ? (uint(signs[sign_base >> 5u]) >> (sign_base & 31u)) : 0u;
  float v[8];
  for (uint i = 0u; i < 8u; ++i) {
    float a = live ? float(x[xoff + i]) : 0.0f;
    if (ROTATE && ((sbits >> i) & 1u)) a = -a;
    v[i] = a;
  }
  if (ROTATE) fwht8(v, smem, uint(CHUNK), tid, lane, uint(NTHREADS));
  const float scale = ROTATE ? rsqrt(float(CHUNK)) : 1.0f;
  if (live) {
    for (uint i = 0u; i < 8u; ++i) y[xoff + i] = v[i] * scale;
  }
"""


_GEMV_SOURCE = """
  threadgroup uint sw[WARPS][kMaxWords];
  const uint tid = thread_position_in_threadgroup.x;
  const uint warp = tid >> 5u, lane = tid & 31u;
  const uint tile_row = threadgroup_position_in_grid.x * uint(WARPS) + warp;
  const uint split = threadgroup_position_in_grid.y;
  const uint t0 = split * uint(TILES_PER_SPLIT);
  const uint t1 = min(uint(TILES_K), t0 + uint(TILES_PER_SPLIT));
  const bool active = tile_row < uint(N) / 16u && t0 < uint(TILES_K);
  float acc[M] = {};
  const float centre0 = centre[0];
  uint n0 = 0u, n1 = 0u;
  if (active) {
    const ulong woff = (ulong(tile_row) * uint(TILES_K) + t0) * uint(W);
    if (lane < uint(W)) n0 = uint(streams[woff + lane]);
    if (lane + 32u < uint(W)) n1 = uint(streams[woff + lane + 32u]);
  }
  for (uint tj = t0; tj < t1; ++tj) {
    if (active) {
      if (lane < uint(W)) sw[warp][lane] = n0;
      if (lane + 32u < uint(W)) sw[warp][lane + 32u] = n1;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (active && tj + 1u < t1) {
      const ulong woff = (ulong(tile_row) * uint(TILES_K) + tj + 1u) * uint(W);
      if (lane < uint(W)) n0 = uint(streams[woff + lane]);
      if (lane + 32u < uint(W)) n1 = uint(streams[woff + lane + 32u]);
    }
    if (active) {
      const uint ra = step_word_tg<FAMILY>(sw[warp], 2u * lane, uint(Wc), uint(L),
                                           uint(kS), uint(f_bits), uint(sc), uint(delta));
      const uint rb = step_word_tg<FAMILY>(sw[warp], 2u * lane + 1u, uint(Wc), uint(L),
                                           uint(kS), uint(f_bits), uint(sc), uint(delta));
      float q[8];
      for (uint i = 0u; i < 4u; ++i) {
        q[i] = byte_f32(ra, i) - centre0;
        q[4u + i] = byte_f32(rb, i) - centre0;
      }
      const uint part = lane & 1u;
      const ulong col = ulong(tj) * 16u + 8u * part;
      for (uint m = 0u; m < M; ++m) {
        float s = acc[m];
        const ulong xoff = ulong(m) * uint(K) + col;
        for (uint i = 0; i < 8u; ++i) s = fma(q[i], xr[xoff + i], s);
        acc[m] = s;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint m = 0u; m < M; ++m) acc[m] += simd_shuffle_xor(acc[m], 1);
  if (active && (lane & 1u) == 0u) {
    const uint row = tile_row * 16u + (lane >> 1u);
    for (uint m = 0u; m < M; ++m) partial[(ulong(split) * M + m) * uint(N) + row] = acc[m];
  }
"""


_DEQUANT_SOURCE = """
  threadgroup uint sw[4][kMaxWords];
  const uint tid = thread_position_in_threadgroup.x;
  const uint tile0 = threadgroup_position_in_grid.x * 4u;
  for (uint i = tid; i < 4u * uint(W); i += 256u) {
    const uint lt = i / uint(W), wi = i % uint(W);
    const uint tile = tile0 + lt;
    if (tile < uint(TILES)) sw[lt][wi] = uint(streams[ulong(tile) * uint(W) + wi]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint lt = tid / 64u, t = tid % 64u;
  const uint tile = tile0 + lt;
  if (tile >= uint(TILES)) return;
  const uint word = step_word_tg<FAMILY>(sw[lt], t, uint(Wc), uint(L), uint(kS),
                                         uint(f_bits), uint(sc), uint(delta));
  const uint row = (tile / uint(TILES_K)) * 16u + t / 4u;
  const uint col = (tile % uint(TILES_K)) * 16u + 4u * (t & 3u);
  const float centre0 = centre[0];
  const uint out_base = row * uint(K) + col;
  for (uint i = 0; i < 4u; ++i) weight[out_base + i] = P(byte_f32(word, i) - centre0);
"""


_FINISH_SOURCE = """
  threadgroup float smem[4096];
  const uint m = threadgroup_position_in_grid.y;
  const uint base = threadgroup_position_in_grid.x * uint(CHUNK);
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint M = partial_shape[1];
  const uint N = partial_shape[2];
  const uint SPLITS = partial_shape[0];
  const bool live = 8u * tid < uint(CHUNK);
  const float scale0 = unit[0];
  float v[8];
  for (uint i = 0u; i < 8u; i += 1u) {
    float a = 0.0f;
    if (live) {
      const uint n = base + 8u * tid + i;
      for (uint s = 0; s < SPLITS; ++s) a += float(partial[(ulong(s) * M + m) * N + n]);
      a *= scale0 * float(s_row[n]);
    }
    v[i] = a;
  }
  if (ROTATE) fwht8(v, smem, uint(CHUNK), tid, lane, uint(NTHREADS));
  const float scale = ROTATE ? rsqrt(float(CHUNK)) : 1.0f;
  if (!live) return;
  const uint n0 = base + 8u * tid;
  const uint sbits = ROTATE ? (uint(sign_out[n0 >> 5u]) >> (n0 & 31u)) : 0u;
  for (uint i = 0u; i < 8u; i += 1u) {
    float a = v[i] * scale;
    if (ROTATE && ((sbits >> i) & 1u)) a = -a;
    const uint n = n0 + i;
    out[ulong(m) * N + n] = T(a + bias[n]);
  }
"""


@lru_cache(maxsize=1)
def _rotate_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_fitq_rotate_in",
        input_names=["x", "signs"],
        output_names=["y"],
        header=_DECODE_HEADER,
        source=_ROTATE_SOURCE,
    )


@lru_cache(maxsize=1)
def _gemv_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_fitq_gemv",
        input_names=["xr", "streams", "centre"],
        output_names=["partial"],
        header=_DECODE_HEADER,
        source=_GEMV_SOURCE,
    )


@lru_cache(maxsize=1)
def _dequant_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_fitq_dequant",
        input_names=["streams", "centre"],
        output_names=["weight"],
        header=_DECODE_HEADER,
        source=_DEQUANT_SOURCE,
    )


@lru_cache(maxsize=1)
def _finish_kernel():
    return mx.fast.metal_kernel(
        name="gptqmodel_fitq_finish",
        input_names=["partial", "s_row", "sign_out", "bias", "unit"],
        output_names=["out"],
        header=_DECODE_HEADER,
        source=_FINISH_SOURCE,
    )


def _chunk(width: int, block: int) -> int:
    if block > 1:
        return block
    return min(width & -width, 1024)


class MlxFITQLinear(nn.Module):
    """Multiply activations by a packed FITQ weight on Metal."""

    def __init__(
        self,
        *,
        in_features,
        out_features,
        code,
        rot_in,
        rot_out,
        unit,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        if self.in_features % 16 or self.out_features % 16:
            raise ValueError("FITQ MLX inference needs in_features and out_features multiples of 16")
        self.code = codec.get_code(code)
        self.rot_in = int(rot_in)
        self.rot_out = int(rot_out)
        self.unit = float(unit)
        self.chunk_in = _chunk(self.in_features, self.rot_in)
        self.chunk_out = _chunk(self.out_features, self.rot_out)
        tiles = (self.out_features // _TILE) * (self.in_features // _TILE)
        self.streams = mx.zeros((tiles, self.code.W), dtype=mx.int32)
        self.s_row = mx.zeros((self.out_features,), dtype=mx.float16)
        self.sign_in = mx.zeros((self.in_features + 31) // 32, dtype=mx.int32)
        self.sign_out = mx.zeros((self.out_features + 31) // 32, dtype=mx.int32)
        self.bias = mx.zeros((self.out_features,), dtype=mx.float32)
        self.freeze()

    @property
    def _family(self):
        if not self.code.split:
            return 0
        return 1 if self.code.is_q2 else 2

    def _rotate_in(self, x):
        n_threads = max(32, self.chunk_in // 8)
        return _rotate_kernel()(
            inputs=[x, self.sign_in],
            template=[
                ("T", x.dtype), ("K", self.in_features), ("CHUNK", self.chunk_in),
                ("ROTATE", self.rot_in > 1), ("NTHREADS", n_threads),
            ],
            grid=(n_threads * (self.in_features // self.chunk_in), x.shape[0], 1),
            threadgroup=(n_threads, 1, 1),
            output_shapes=[(x.shape[0], self.in_features)],
            output_dtypes=[mx.float32],
        )[0]

    def _gemv(self, xr, rows):
        tile_rows = self.out_features // _TILE
        tiles_k = self.in_features // _TILE
        warps = 4
        blocks = (tile_rows + warps - 1) // warps
        splits = _gemv_splits(tile_rows, tiles_k, warps)
        tiles_per_split = (tiles_k + splits - 1) // splits
        code = self.code
        return _gemv_kernel()(
            inputs=[xr, self.streams, mx.array([code.centre], dtype=mx.float32)],
            template=[
                ("FAMILY", self._family), ("L", code.L), ("kS", code.trellis_kS),
                ("W", code.W), ("Wc", code.coarse_words(256)), ("f_bits", code.f_bits),
                ("sc", code.sc), ("delta", code.delta), ("N", self.out_features),
                ("K", self.in_features), ("TILES_K", tiles_k), ("SPLITS", splits),
                ("TILES_PER_SPLIT", tiles_per_split), ("WARPS", warps), ("M", rows),
            ],
            grid=(warps * 32 * blocks, splits, 1),
            threadgroup=(warps * 32, 1, 1),
            output_shapes=[(splits, rows, self.out_features)],
            output_dtypes=[mx.float32],
        )[0]

    def _dequant(self, dtype):
        code = self.code
        tiles = (self.out_features // _TILE) * (self.in_features // _TILE)
        return _dequant_kernel()(
            inputs=[self.streams, mx.array([code.centre], dtype=mx.float32)],
            template=[
                ("FAMILY", self._family), ("L", code.L), ("kS", code.trellis_kS),
                ("W", code.W), ("Wc", code.coarse_words(256)), ("f_bits", code.f_bits),
                ("sc", code.sc), ("delta", code.delta), ("P", dtype),
                ("N", self.out_features), ("K", self.in_features),
                ("TILES", tiles), ("TILES_K", self.in_features // _TILE),
            ],
            grid=(tiles * 64, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(self.out_features, self.in_features)],
            output_dtypes=[dtype],
        )[0]

    def _finish(self, partial, rows, dtype):
        n_threads = max(32, self.chunk_out // 8)
        return _finish_kernel()(
            inputs=[
                partial, self.s_row, self.sign_out, self.bias,
                mx.array([self.unit], dtype=mx.float32),
            ],
            template=[
                ("T", dtype), ("P", partial.dtype), ("CHUNK", self.chunk_out),
                ("ROTATE", self.rot_out > 1), ("NTHREADS", n_threads),
            ],
            grid=(n_threads * (self.out_features // self.chunk_out), rows, 1),
            threadgroup=(n_threads, 1, 1),
            output_shapes=[(rows, self.out_features)],
            output_dtypes=[dtype],
        )[0]

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected input width {self.in_features}, got {x.shape[-1]}")
        output_shape = (*x.shape[:-1], self.out_features)
        if x.size == 0 or self.out_features == 0:
            return mx.zeros(output_shape, dtype=x.dtype)
        if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError(f"Unsupported FITQ activation dtype: {x.dtype}")
        rows = x.size // self.in_features
        x = x.reshape(rows, self.in_features)
        xr = self._rotate_in(x)
        if rows <= GEMV_MAX_TOKENS:
            out = self._finish(self._gemv(xr, rows), rows, x.dtype)
        else:
            compute = x.dtype
            weight = self._dequant(compute)
            y = mx.matmul(xr.astype(compute), weight.T)
            out = self._finish(y.reshape(1, rows, self.out_features), rows, x.dtype)
        return out.reshape(output_shape)


__all__ = ["GEMV_MAX_TOKENS", "MlxFITQLinear"]
