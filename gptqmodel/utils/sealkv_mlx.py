# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MLX/Metal codec primitives for SealKV 10-bit circular windows."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from ..quantization.mlx_llvq import llvq_rotate_mlx


_REPLAY_THREADS = 256


@lru_cache(maxsize=1)
def _replay_kernel():
    """Decode packed SealKV rows and apply the signed Hadamard in one pass."""

    return mx.fast.metal_kernel(
        name="gptqmodel_sealkv_replay",
        input_names=["codes", "mean", "scale", "step", "book", "signs"],
        output_names=["output"],
        source=r"""
            threadgroup float values[M];
            uint row = threadgroup_position_in_grid.x;
            uint tid = thread_position_in_threadgroup.x;
            ulong code_base = ulong(row) * BYTES;
            ulong mean_base = ulong(row) * (M / 2u);
            float row_scale = scale[row];
            float row_step = step[row];
            for (uint index = tid; index < M; index += THREADS) {
                uint symbol_index = 0u;
                for (uint offset = 0u; offset < WINDOW; ++offset) {
                    uint position = (index + offset) % M;
                    uint bit = position * BITS;
                    uint byte = bit >> 3;
                    uint shift = bit & 7u;
                    uint next = (byte + 1u) % BYTES;
                    uint after = (byte + 2u) % BYTES;
                    uint window = uint(codes[code_base + byte]);
                    window |= uint(codes[code_base + next]) << 8;
                    window |= uint(codes[code_base + after]) << 16;
                    symbol_index |= ((window >> shift) & ((1u << BITS) - 1u))
                        << (offset * BITS);
                }
                uint packed = uint(mean[mean_base + index / 2u]);
                float level = float((packed >> (4u * (index & 1u))) & 15u) - 8.0f;
                values[index] = (book[symbol_index & 1023u] * row_scale
                    + level * row_step) * signs[index];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint width = 1u; width < M; width <<= 1u) {
                for (uint index = tid; index < M / 2u; index += THREADS) {
                    uint base = (index / width) * (width * 2u) + index % width;
                    float left = values[base];
                    float right = values[base + width];
                    values[base] = left + right;
                    values[base + width] = left - right;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float output_scale = metal::rsqrt(float(M));
            for (uint index = tid; index < M; index += THREADS) {
                output[ulong(row) * M + index] = values[index] * output_scale;
            }
        """,
    )


def _replay_fused(codes, mean, scale, step, book, signs, bits, dtype):
    width = signs.shape[-1]
    nbytes = codes.shape[-1]
    rows = codes.size // nbytes
    flat_codes = mx.contiguous(codes.reshape(rows, nbytes))
    flat_mean = mx.contiguous(
        mx.broadcast_to(mean, (*codes.shape[:-1], width // 2)).reshape(rows, width // 2)
    )
    flat_scale = mx.contiguous(
        mx.broadcast_to(scale, (*codes.shape[:-1], 1)).reshape(rows)
    )
    flat_step = mx.contiguous(
        mx.broadcast_to(step, (*codes.shape[:-1], 1)).reshape(rows)
    )
    decoded = _replay_kernel()(
        inputs=[flat_codes, flat_mean, flat_scale, flat_step, book, signs],
        template=[
            ("M", int(width)),
            ("BITS", int(bits)),
            ("WINDOW", int((10 + bits - 1) // bits)),
            ("BYTES", int(nbytes)),
            ("THREADS", _REPLAY_THREADS),
        ],
        grid=(rows * _REPLAY_THREADS, 1, 1),
        threadgroup=(_REPLAY_THREADS, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[mx.float32],
    )[0]
    return decoded.reshape(*codes.shape[:-1], width).astype(dtype)


def _pack_codes(symbols, bits):
    width = symbols.shape[-1]
    nbytes = width * bits // 8
    packed = []
    for byte in range(nbytes):
        value = mx.zeros(symbols.shape[:-1], dtype=mx.int32)
        for bit in range(8):
            position = byte * 8 + bit
            symbol = position // bits
            shift = position % bits
            value = value | (((symbols[..., symbol] >> shift) & 1) << bit)
        packed.append(value.astype(mx.uint8))
    return mx.stack(packed, axis=-1)


def _unpack_symbols(codes, bits, width):
    nbytes = codes.shape[-1]
    values = []
    for position in range(width):
        bit = position * bits
        byte = bit // 8
        shift = bit % 8
        window = mx.take(codes, byte, axis=-1).astype(mx.int32)
        window = window | (mx.take(codes, (byte + 1) % nbytes, axis=-1).astype(mx.int32) << 8)
        window = window | (mx.take(codes, (byte + 2) % nbytes, axis=-1).astype(mx.int32) << 16)
        values.append((window >> shift) & ((1 << bits) - 1))
    return mx.stack(values, axis=-1)


def _window_codes(codes, bits, width):
    symbols = _unpack_symbols(codes, bits, width)
    index = symbols
    for offset in range(1, (10 + bits - 1) // bits):
        index = index | (mx.roll(symbols, -offset, axis=-1) << (offset * bits))
    return index


def encode(rows, bits, book):
    """Encode FP32 rows with the SealKV tail-biting Viterbi pass."""

    if bits not in (2, 3, 4):
        raise ValueError("SealKV MLX encode supports 2, 3 or 4 bits")
    if rows.ndim < 2:
        raise ValueError("SealKV MLX encode requires rank-2 or higher rows")
    width = rows.shape[-1]
    if width < 8 or width > 256 or width.bit_count() != 1:
        raise ValueError("SealKV MLX encode requires a power-of-two width in [8, 256]")
    if book.shape != (1024,):
        raise ValueError("SealKV MLX encode requires a 1024-entry codebook")

    original_shape = rows.shape
    flat = rows.reshape(-1, width).astype(mx.float32)
    rows_count = flat.shape[0]
    states = 1 << (10 - bits)
    branches = 1 << bits
    reversed_rows = flat[..., ::-1]

    errors = mx.zeros((rows_count, states), dtype=mx.float32)
    for index in range(10 // bits + 1):
        value = reversed_rows[:, width - (10 // bits + 1) + index]
        delta = book[None, :] - value[:, None]
        costs = mx.repeat(errors, branches, axis=1) + delta * delta
        errors = costs.reshape(rows_count, branches, states).min(axis=1)
    boundary = errors.argmin(axis=1)
    errors = mx.where(
        mx.arange(states)[None, :] == boundary[:, None],
        0.0,
        float("inf"),
    )

    back = []
    for index in range(width):
        value = reversed_rows[:, index]
        delta = book[None, :] - value[:, None]
        costs = mx.repeat(errors, branches, axis=1) + delta * delta
        transitions = costs.reshape(rows_count, branches, states)
        errors = transitions.min(axis=1)
        back.append(transitions.argmin(axis=1).astype(mx.uint8))

    state = boundary
    symbols = []
    for choice in reversed(back):
        symbols.append(state & (branches - 1))
        transition = mx.take_along_axis(
            choice, state[:, None], axis=1,
        ).reshape(-1).astype(mx.int32) * states + state
        state = transition >> bits
    symbols = mx.stack(symbols, axis=-1)
    return _pack_codes(symbols, bits).reshape(*original_shape[:-1], -1)


def replay(codes, mean, scale, step, book, signs, *, bits, dtype=mx.float32):
    """Decode packed SealKV rows back to the requested MLX dtype."""

    if bits not in (2, 3, 4):
        raise ValueError("SealKV MLX replay supports 2, 3 or 4 bits")
    width = signs.shape[-1]
    if width <= 8192:
        return _replay_fused(codes, mean, scale, step, book, signs, bits, dtype)
    symbols = _window_codes(codes, bits, width)
    levels = []
    for position in range(width):
        packed = mx.take(mean, position // 2, axis=-1).astype(mx.int32)
        levels.append(((packed >> (4 * (position % 2))) & 15) - 8)
    levels = mx.stack(levels, axis=-1)
    rotated = book[symbols & 1023] * scale + levels * step
    flat = rotated.reshape(-1, width)
    decoded = llvq_rotate_mlx(flat, signs, width=width, blocks=1)
    return decoded.reshape(*codes.shape[:-1], width).astype(dtype)


_TORCH_TO_MLX = {
    "float16": mx.float16,
    "bfloat16": mx.bfloat16,
    "float32": mx.float32,
}


def _to_mx(tensor):
    import torch

    if tensor.device.type == "mps":
        torch.mps.synchronize()
    return mx.array(tensor.detach().contiguous())


def encode_torch(rows, bits, book):
    """Torch-facing SealKV encoder backed by MLX/Metal."""

    result = encode(
        _to_mx(rows),
        bits,
        _to_mx(book.detach().float()),
    )
    mx.eval(result)
    from gptqmodel_torch.linalg._bridge import array_to_torch

    return array_to_torch(result, device=rows.device)


def replay_torch(chunk, name, bits, book, signs, dtype):
    """Torch-facing SealKV replay backed by MLX/Metal."""

    codes = chunk[name + "_codes"]
    result = replay(
        _to_mx(codes),
        _to_mx(chunk[name + "_mean"]),
        _to_mx(chunk[name + "_scale"].detach().float()),
        _to_mx(chunk[name + "_step"].detach().float()),
        _to_mx(book.detach().float()),
        _to_mx(signs.detach().float()),
        bits=bits,
        dtype=_TORCH_TO_MLX[str(dtype).removeprefix("torch.")],
    )
    mx.eval(result)
    from gptqmodel_torch.linalg._bridge import array_to_torch

    return array_to_torch(result, device=codes.device)


__all__ = ["encode", "encode_torch", "replay", "replay_torch"]
