# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Optional large-batch GEMM over out-axis Tenstorrent BF4_B and BF8_B bytes.

The checkpoint stores W.T as [K, N] with one signed exponent per 16 columns.
The kernels decode a tile at a time and add the bias to the FP32 reduction
before casting to the activation dtype. Split-K decode keeps only partial
outputs in scratch.
"""

from __future__ import annotations

from .tt_blockfloat_out_cuda import linear_out_axis as linear_out_axis


try:
    import triton
    import triton.language as tl

    from .triton_jit import jit as triton_jit
except ImportError:  # pragma: no cover - Triton is optional
    triton = None
    tl = None


if triton is not None:

    @triton_jit
    def _decode_tile(
        Codes,
        Exponents,
        k,
        pid_n,
        K,
        N: tl.constexpr,
        BITS: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
    ):
        n = pid_n * BN + tl.arange(0, BN)
        in_bounds = (k[:, None] < K) & (n[None, :] < N)
        # An output head's flattened weight can exceed 32-bit element offsets.
        row = k.to(tl.int64)[:, None]
        group = pid_n * (BN // 16) + tl.arange(0, BN // 16)
        exponent = tl.load(
            Exponents + row * (N // 16) + group[None, :], (k[:, None] < K) & (group[None, :] < N // 16), other=0
        ).to(tl.int32)
        # Build exact 2**e, including the subnormal bins, without a fast exp2
        # instruction that can flush the two lowest exponent bins to zero.
        scale_bits = tl.where(exponent >= -126, (exponent + 127) << 23, tl.where(exponent == -127, 1 << 22, 1 << 21))
        scale = tl.broadcast_to(scale_bits.to(tl.float32, bitcast=True)[:, :, None], (BK, BN // 16, 16)).reshape(
            (BK, BN)
        )

        if BITS == 4:
            lane = pid_n * (BN // 2) + tl.arange(0, BN // 2)
            word = tl.load(
                Codes + row * (N // 2) + lane[None, :], (k[:, None] < K) & (lane[None, :] < N // 2), other=0
            ).to(tl.int32)
            code = tl.interleave(word & 15, word >> 4)
        else:
            code = tl.load(Codes + row * N + n[None, :], in_bounds, other=0).to(tl.int32)
        levels: tl.constexpr = 1 << (BITS - 2)
        unit = (code - (2 * levels - 1)).to(tl.float32) * (1.0 / levels)
        return tl.where(in_bounds, unit * scale, 0.0)

    @triton_jit
    def _gemm(
        X,
        Codes,
        Exponents,
        Bias,
        Out,
        M,
        K,
        N: tl.constexpr,
        SPLITS: tl.constexpr,
        stride_m,
        stride_k,
        stride_bias,
        BITS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
        NEG_X: tl.constexpr,
    ):
        m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        pid_n = tl.program_id(1)
        n = pid_n * BN + tl.arange(0, BN)
        partition = tl.program_id(2)
        blocks = tl.cdiv(K, BK * SPLITS)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for block in range(blocks):
            k = (partition * blocks + block) * BK + tl.arange(0, BK)
            x = tl.load(
                X + m[:, None] * stride_m + k[None, :].to(tl.int64) * stride_k,
                (m[:, None] < M) & (k[None, :] < K),
                other=0.0,
            ).to(tl.float32)
            if NEG_X:
                x = -x
            w = _decode_tile(Codes, Exponents, k, pid_n, K, N, BITS, BK, BN)
            acc = tl.dot(x, w, acc, input_precision="ieee")
        if HAS_BIAS:
            acc += tl.load(Bias + n * stride_bias, n < N, other=0.0).to(tl.float32)[None, :]
        offsets = (m[:, None] * SPLITS + partition) * N + n[None, :]
        tl.store(Out + offsets, acc, (m[:, None] < M) & (n[None, :] < N))
