# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton runtime for Tetra (arXiv:2609.35465).

One launch performs the checkpoint's activation rotation and the packed
matrix product.  The rotation is applied to the row tile in registers:
the sign diagonal, the Walsh-Hadamard transform inside each power-of-two
chunk, and the small dense orthogonal block that mixes the chunks.  The
rotated activation is consumed by the ``tl.dot`` loop in the same program,
so it is never written to global memory as a separate tensor.

Each 48-bit word is decoded directly from its ten fields: the three pattern
bytes, the three rank-table positions, the parity and the gain bit.  The
24 coordinates are expanded into a 32-wide tile whose last eight lanes are
zero, because Triton requires power-of-two block dimensions.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from gptqmodel.utils.triton_jit import jit as triton_jit


#: Tetra block width.
DIM = 24
#: Rows per rank class in the shared table.
CLASS_ROWS = 2048
#: Number of mixed-table rows before the second class region.
N0 = 1240
#: Padded block width used by the kernel (DIM rounded up to a power of two).
TILE = 32
#: Largest padded row the fused kernel compiles in practical time.  Wider
#: rows (for example a 14336-wide projection) use the portable Torch path.
MAX_KP = 8192
#: The dense chunk mix loads a square tile. Beyond 128 padded chunks its
#: FP32 matrix alone occupies at least 256 KiB per program.
MAX_K_CHUNKS = 128


def _next_power_of_two(value: int) -> int:
    return 1 << (value - 1).bit_length()


def tetra_kernel_shape(in_features: int):
    """Return ``(m, k, k_chunks, kp, log_m)`` for the Triton rotation layout.

    ``m`` is the largest power of two dividing the width, ``k = in / m`` and
    ``k_chunks`` is ``k`` rounded up to a power of two that ``tl.dot`` can
    consume (at least 8).  The real columns stay in the first ``in_features``
    lanes; the padding chunks are zero.
    """

    if in_features <= 0:
        raise ValueError("Tetra needs a positive in_features")
    m = in_features & -in_features
    k = in_features // m
    if k == 1:
        k_chunks = 1
    else:
        k_chunks = max(8, _next_power_of_two(k))
    kp = k_chunks * m
    return m, k, k_chunks, kp, int(math.log2(m))


def tetra_triton_supported(in_features: int) -> bool:
    """Whether the fused kernel covers ``in_features`` at practical compile time."""

    if in_features <= 0:
        return False
    _, _, k_chunks, kp, _ = tetra_kernel_shape(in_features)
    return kp <= MAX_KP and k_chunks <= MAX_K_CHUNKS


@triton_jit
def _hadamard16_group(x, R: tl.constexpr, M: tl.constexpr, GROUP: tl.constexpr, HAD16):
    """Apply the normalized 16-point Hadamard factor to one group of four bits."""

    low: tl.constexpr = 1 << (4 * GROUP)
    high: tl.constexpr = M // (16 * low)
    x = tl.reshape(x, (R, high, 16, low))
    x = tl.permute(x, (0, 1, 3, 2))
    x = tl.reshape(x, (R * high * low, 16))
    had16 = tl.load(HAD16 + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :])
    x = tl.dot(x, had16, input_precision="ieee")
    x = tl.reshape(x, (R, high, low, 16))
    x = tl.permute(x, (0, 1, 3, 2))
    return tl.reshape(x, (R, M))


@triton_jit
def _hadamard2_tail(x, R: tl.constexpr, M: tl.constexpr, BITS: tl.constexpr):
    """Apply the remaining ``BITS`` butterfly stages to the highest bits."""

    low: tl.constexpr = M // (1 << BITS)
    width: tl.constexpr = 1 << BITS
    rows: tl.constexpr = R * low
    # The remaining bits are the most significant ones; move them last.
    x = tl.reshape(x, (R, width, low))
    x = tl.permute(x, (0, 2, 1))
    x = tl.reshape(x, (rows, width))
    for stage in tl.static_range(0, BITS):
        x4 = tl.reshape(x, (rows, width // (2 * (1 << stage)), 2, (1 << stage)))
        partner = tl.flip(x4, 2)
        sign = tl.reshape(1.0 - 2.0 * tl.arange(0, 2), (1, 1, 2, 1)).to(tl.float32)
        x = tl.reshape((sign * x4 + partner) * 0.7071067811865476, (rows, width))
    x = tl.reshape(x, (R, low, width))
    x = tl.permute(x, (0, 2, 1))
    return tl.reshape(x, (R, M))


@triton_jit
def tetra_forward_kernel(
    X,
    CODES,
    ROW_SCALES,
    GAIN_CENTROIDS,
    TAIL,
    SIGNS,
    SMALL,
    PREFIXES,
    SUFFIXES,
    BRANCHES,
    ROWS,
    VALUES,
    SEC,
    COORD,
    HAD16,
    BIAS,
    OUT,
    rows,
    bias_stride,
    IN_FEATURES: tl.constexpr,
    OUT_FEATURES: tl.constexpr,
    NBLOCKS: tl.constexpr,
    TAIL_LEN: tl.constexpr,
    M_CHUNK: tl.constexpr,
    K_REAL: tl.constexpr,
    K_CHUNKS: tl.constexpr,
    LOG_M: tl.constexpr,
    HAD_GROUPS: tl.constexpr,
    TAIL_BITS: tl.constexpr,
    USE_HAD16: tl.constexpr,
    KP: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    CLASS_ROWS: tl.constexpr,
    N0: tl.constexpr,
):
    # Use grid axis 0 for both tile indices so long batches do not hit the
    # 65,535-block limit of the secondary grid axes.
    out_tiles: tl.constexpr = (OUT_FEATURES + BLOCK_N - 1) // BLOCK_N
    pid = tl.program_id(0)
    pid_n = pid % out_tiles
    pid_m = pid // out_tiles
    offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < rows
    mask_n = offs_n < OUT_FEATURES

    # ---- activation rotation, computed in registers ---------------------
    cols = tl.arange(0, KP)
    x = tl.load(
        X + offs_m[:, None] * IN_FEATURES + cols[None, :],
        mask=mask_m[:, None] & (cols[None, :] < IN_FEATURES),
        other=0.0,
    ).to(tl.float32)
    signs = tl.load(SIGNS + cols, mask=cols < IN_FEATURES, other=0.0).to(tl.float32)
    x = x * signs[None, :]

    # Scaled Walsh-Hadamard transform inside every M_CHUNK-wide chunk.
    x = tl.reshape(x, (BLOCK_M * K_CHUNKS, M_CHUNK))
    if USE_HAD16:
        # M_CHUNK = 16^HAD_GROUPS * 2^TAIL_BITS.  Each 16-point factor is one
        # Hadamard dot; only the remaining high bits use butterfly stages.
        for group in tl.static_range(0, HAD_GROUPS):
            x = _hadamard16_group(x, BLOCK_M * K_CHUNKS, M_CHUNK, group, HAD16)
        if TAIL_BITS > 0:
            x = _hadamard2_tail(x, BLOCK_M * K_CHUNKS, M_CHUNK, TAIL_BITS)
    else:
        for stage in tl.static_range(0, LOG_M):
            x4 = tl.reshape(
                x,
                (BLOCK_M * K_CHUNKS, M_CHUNK // (2 * (1 << stage)), 2, (1 << stage)),
            )
            partner = tl.flip(x4, 2)
            sign = tl.reshape(1.0 - 2.0 * tl.arange(0, 2), (1, 1, 2, 1)).to(tl.float32)
            x = tl.reshape(
                (sign * x4 + partner) * 0.7071067811865476,
                (BLOCK_M * K_CHUNKS, M_CHUNK),
            )

    if K_CHUNKS > 1:
        # z[c, o] = sum_j small[c, j] h[j, o].
        y = tl.reshape(x, (BLOCK_M, K_CHUNKS, M_CHUNK))
        y = tl.permute(y, (0, 2, 1))
        y = tl.reshape(y, (BLOCK_M * M_CHUNK, K_CHUNKS))
        kk = tl.arange(0, K_CHUNKS)
        if K_CHUNKS <= 8:
            # A handful of chunks: a static reduction avoids the matmul
            # lowering, which is what makes the wide-row compile expensive.
            z = tl.zeros((BLOCK_M * M_CHUNK, K_CHUNKS), dtype=tl.float32)
            # SMALL stores only the real columns, even when y is padded.
            for chunk in tl.static_range(0, K_REAL):
                yj = tl.sum(tl.where(kk[None, :] == chunk, y, 0.0), axis=1)
                column = tl.load(
                    SMALL + kk * K_REAL + chunk, mask=kk < K_REAL, other=0.0
                )
                z = z + yj[:, None] * column[None, :]
        else:
            small_t = tl.load(
                SMALL + kk[None, :] * K_REAL + kk[:, None],
                mask=(kk[None, :] < K_REAL) & (kk[:, None] < K_REAL),
                other=0.0,
            )
            z = tl.dot(y, small_t, input_precision="ieee")
        z = tl.reshape(z, (BLOCK_M, M_CHUNK, K_CHUNKS))
        z = tl.permute(z, (0, 2, 1))
        x_rot = tl.reshape(z, (BLOCK_M, KP))
    else:
        x_rot = tl.reshape(x, (BLOCK_M, KP))

    # ---- decode + GEMM ---------------------------------------------------
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    lane = tl.arange(0, TILE)
    coord = tl.load(COORD + lane).to(tl.int64)
    sec = tl.load(SEC + lane).to(tl.int64)
    lane_valid = lane < DIM

    for block in range(0, NBLOCKS):
        # Rotated activation slice for this 24-wide block, padded to 32.
        gather_idx = tl.where(lane_valid, block * DIM + lane, 0)
        gather_idx = tl.broadcast_to(gather_idx[None, :], (BLOCK_M, TILE))
        xb = tl.gather(x_rot, gather_idx, axis=1)
        xb = tl.where(lane_valid[None, :], xb, 0.0)

        # 48-bit word from six little-endian bytes.
        code_base = offs_n.to(tl.int64) * (NBLOCKS * 6) + block * 6
        word = tl.zeros((BLOCK_N,), dtype=tl.int64)
        for byte in tl.static_range(0, 6):
            value = tl.load(CODES + code_base + byte, mask=mask_n, other=0).to(tl.int64)
            word = word | (value << (8 * byte))

        p = word & 1
        r = (word >> 1) & 1
        s8 = (word >> 2) & 63
        b1 = (word >> 8) & 1
        i1 = (word >> 9) & 2047
        b2 = (word >> 20) & 15
        i2 = (word >> 24) & 2047
        b3 = (word >> 35) & 1
        i3 = (word >> 36) & 2047
        gain = (word >> 47) & 1

        prefix = tl.load(PREFIXES + s8 * 2 + b1, mask=mask_n, other=0)
        branch = tl.load(BRANCHES + s8 * 16 + b2, mask=mask_n, other=0)
        c2 = branch & 0xFF
        s16 = (branch >> 8) & 63
        c3 = tl.load(SUFFIXES + s16 * 2 + b3, mask=mask_n, other=0)

        row1 = tl.load(ROWS + r * CLASS_ROWS + i1, mask=mask_n, other=0)
        mid = i2 < N0
        row2 = tl.load(ROWS + tl.where(mid, i2, 808 + i2), mask=mask_n, other=1)
        r3 = p ^ r ^ tl.where(mid, 0, 1).to(tl.int64)
        row3 = tl.load(ROWS + r3 * CLASS_ROWS + i3, mask=mask_n, other=-1)

        prefix_b = tl.broadcast_to(prefix[:, None], (BLOCK_N, TILE))
        c2_b = tl.broadcast_to(c2[:, None], (BLOCK_N, TILE))
        c3_b = tl.broadcast_to(c3[:, None], (BLOCK_N, TILE))
        row1_b = tl.broadcast_to(row1[:, None], (BLOCK_N, TILE))
        row2_b = tl.broadcast_to(row2[:, None], (BLOCK_N, TILE))
        row3_b = tl.broadcast_to(row3[:, None], (BLOCK_N, TILE))
        sec_b = sec[None, :]
        pattern = tl.where(sec_b == 0, prefix_b, tl.where(sec_b == 1, c2_b, c3_b))
        row = tl.where(sec_b == 0, row1_b, tl.where(sec_b == 1, row2_b, row3_b))

        bits = (pattern >> coord[None, :]) & 1
        offsets = p[:, None] + 2 * bits
        ranks = (row >> (4 * coord[None, :])) & 0xF
        point = tl.load(
            VALUES + offsets * 8 + ranks,
            mask=mask_n[:, None] & lane_valid[None, :],
            other=0,
        ).to(tl.float32)

        norm_sq = tl.sum(point * point, axis=1)
        norm = tl.sqrt(tl.maximum(norm_sq, 1.0))
        centroid = tl.load(GAIN_CENTROIDS + gain, mask=mask_n, other=1.0).to(tl.float32)
        scale = tl.load(ROW_SCALES + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        scaled_point = point * (centroid / norm)[:, None]
        weight = scaled_point * scale[:, None]
        # A zero lattice point contributes exactly zero for any stored gain.
        weight = tl.where(lane_valid[None, :] & (norm_sq[:, None] > 0), weight, 0.0)
        acc = tl.dot(xb, tl.trans(weight), acc, input_precision="ieee")

    if HAS_TAIL:
        tail_lane = tl.where(lane < TAIL_LEN, NBLOCKS * DIM + lane, 0)
        tail_lane = tl.broadcast_to(tail_lane[None, :], (BLOCK_M, TILE))
        xb = tl.gather(x_rot, tail_lane, axis=1)
        xb = tl.where((lane < TAIL_LEN)[None, :], xb, 0.0)
        weight = tl.load(
            TAIL + offs_n[:, None] * TAIL_LEN + lane[None, :],
            mask=mask_n[:, None] & (lane[None, :] < TAIL_LEN),
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(xb, tl.trans(weight), acc, input_precision="ieee")

    if HAS_BIAS:
        bias = tl.load(BIAS + offs_n * bias_stride, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    tl.store(
        OUT + offs_m[:, None] * OUT_FEATURES + offs_n[None, :],
        acc.to(OUT.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _kernel_index_tensors(tables, device):
    """Return the 32-wide maps, the flat value table and the 16-point Hadamard."""

    order = tables.order
    order_inv = torch.empty_like(order)
    order_inv[order] = torch.arange(order.numel(), device=device, dtype=order.dtype)
    sec = torch.zeros(TILE, dtype=torch.int32, device=device)
    coord = torch.zeros(TILE, dtype=torch.int32, device=device)
    sec[:DIM] = (order_inv // 8).to(torch.int32)
    coord[:DIM] = (order_inv % 8).to(torch.int32)
    values = tables.values.reshape(-1).contiguous()
    index = torch.arange(16, device=device, dtype=torch.int32)
    bits = index[:, None] & index[None, :]
    parity = torch.zeros_like(bits)
    for _ in range(4):
        parity += bits & 1
        bits = bits >> 1
    had16 = torch.where(parity % 2 == 0, 1.0, -1.0).to(torch.float32) * 0.25
    return sec, coord, values, had16


def tetra_triton_forward(
    x: torch.Tensor,
    codes: torch.Tensor,
    row_scales: torch.Tensor,
    gain_centroids: torch.Tensor,
    tail: torch.Tensor,
    rotation_signs: torch.Tensor,
    rotation_small: torch.Tensor,
    bias: torch.Tensor | None,
    tables,
    index_tensors,
    out_features: int,
) -> torch.Tensor:
    """Launch the fused rotation+decode+GEMM kernel for one Tetra layer."""

    rows, in_features = x.shape
    m, k, k_chunks, kp, log_m = tetra_kernel_shape(in_features)
    nblocks = in_features // DIM
    tail_len = in_features % DIM

    out = torch.empty(
        (rows, out_features), dtype=x.dtype, device=x.device
    )
    if out.numel() == 0:
        return out

    # Decode once for several activation rows on NVIDIA prefill. Keep the
    # one-row tile for decode and the largest register-resident rotations.
    block_m = 4 if torch.version.hip is None and rows >= 16 and kp <= 4096 else 1
    block_n = 64
    grid = (triton.cdiv(out_features, block_n) * triton.cdiv(rows, block_m),)
    sec, coord, values, had16 = index_tensors
    # The whole row tile lives in registers for the rotation.  Spread it over
    # more warps as the row grows so the register file does not spill.
    if kp <= 2048:
        num_warps = 4
    elif kp <= 4096:
        num_warps = 8
    else:
        num_warps = 16

    tetra_forward_kernel[grid](
        x,
        codes,
        row_scales,
        gain_centroids,
        tail if tail is not None else row_scales,
        rotation_signs,
        rotation_small,
        tables.prefixes.reshape(-1),
        tables.suffixes.reshape(-1),
        tables.branches.reshape(-1),
        tables.rows,
        values,
        sec,
        coord,
        had16,
        bias if bias is not None else row_scales,
        out,
        rows,
        bias.stride(0) if bias is not None else 0,
        IN_FEATURES=in_features,
        OUT_FEATURES=out_features,
        NBLOCKS=nblocks,
        TAIL_LEN=tail_len,
        M_CHUNK=m,
        K_REAL=k,
        K_CHUNKS=k_chunks,
        LOG_M=log_m,
        HAD_GROUPS=log_m // 4,
        TAIL_BITS=log_m % 4,
        USE_HAD16=log_m > 12,
        KP=kp,
        HAS_TAIL=tail_len > 0,
        HAS_BIAS=bias is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        DIM=DIM,
        TILE=TILE,
        CLASS_ROWS=CLASS_ROWS,
        N0=N0,
        num_warps=num_warps,
        num_stages=1,
    )
    return out
