# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA kernels for SealKV's tail-biting search and packed row reconstruction."""

import torch


try:
    import triton.language as tl

    from .triton_jit import jit
except ImportError:
    tl = None


def supported(tensor):
    return (
        tl is not None
        and torch.version.cuda is not None
        and tensor.is_cuda
        and tensor.ndim > 0
        and 8 <= tensor.shape[-1] <= 256
        and tensor.shape[-1].bit_count() == 1
        and torch.cuda.get_device_capability(tensor.device)[0] >= 8
    )


if tl is not None:

    @jit
    def _encode_kernel(X, BOOK, BACK, OUT, D: tl.constexpr, B: tl.constexpr):
        row = tl.program_id(0)
        states: tl.constexpr = 1 << (10 - B)
        branches: tl.constexpr = 1 << B
        index = tl.arange(0, 1024)
        state_ids = tl.arange(0, states)
        book = tl.load(BOOK + index)
        errors = tl.full((states,), 0, tl.float32)
        for i in tl.static_range(10 // B + 1):
            x = tl.load(X + row * D + 10 // B - i)
            delta = book - x
            costs = tl.gather(errors, index >> B, 0) + delta * delta
            errors = tl.min(tl.reshape(costs, (branches, states)), 0)
        boundary = tl.argmin(errors, 0)
        errors = tl.where(state_ids == boundary, 0.0, float("inf"))
        for i in range(D):
            coord = D - 1 - i
            delta = book - tl.load(X + row * D + coord)
            costs = tl.gather(errors, index >> B, 0) + delta * delta
            transitions = tl.reshape(costs, (branches, states))
            errors = tl.min(transitions, 0)
            choice = tl.argmin(transitions, 0)
            tl.store(BACK + (row * D + coord) * states + state_ids, choice.to(tl.uint8))
        tl.debug_barrier()
        state = boundary
        for group in range(D // 8):
            word = tl.full((), 0, tl.uint32)
            for lane in tl.static_range(8):
                word |= (state.to(tl.uint32) & (branches - 1)) << (lane * B)
                choice = tl.load(BACK + (row * D + group * 8 + lane) * states + state)
                state = (choice.to(tl.int32) * states + state) >> B
            for byte in tl.static_range(B):
                tl.store(OUT + (row * (D // 8) + group) * B + byte, (word >> (8 * byte)).to(tl.uint8))

    @jit
    def _replay_kernel(
        CODES,
        MEAN,
        SCALE,
        STEP,
        BOOK,
        SIGNS,
        OUT,
        D: tl.constexpr,
        B: tl.constexpr,
        TOKENS: tl.constexpr,
        LOG_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        col = tl.arange(0, D)
        nbytes: tl.constexpr = D * B // 8
        byte = col * B // 8
        shift = col * B % 8
        base = CODES + row.to(tl.int64) * nbytes
        window = tl.load(base + byte).to(tl.int32)
        window |= tl.load(base + ((byte + 1) % nbytes)).to(tl.int32) << 8
        window |= tl.load(base + ((byte + 2) % nbytes)).to(tl.int32) << 16
        code = (window >> shift) & 1023
        head = row // TOKENS
        packed_mean = tl.load(MEAN + head * (D // 2) + col // 2).to(tl.int32)
        level = ((packed_mean >> ((col % 2) * 4)) & 15) - 8
        value = tl.load(BOOK + code) * tl.load(SCALE + row).to(tl.float32)
        value += level * tl.load(STEP + head).to(tl.float32)
        value *= tl.load(SIGNS + col)
        for stage in tl.static_range(LOG_D):
            stride = 1 << stage
            partner = tl.gather(value, col ^ stride, 0)
            value = tl.where((col & stride) == 0, value + partner, partner - value)
        tl.store(OUT + row.to(tl.int64) * D + col, value * (D**-0.5))


def _check_book(book, device):
    if book.device != device or book.dtype != torch.float32 or book.shape != (1024,) or not book.is_contiguous():
        raise ValueError("SealKV CUDA requires a contiguous 1024-entry FP32 codebook on the input device")


def encode(rows, bits, book):
    if bits not in (2, 3, 4) or rows.dtype != torch.float32 or not supported(rows):
        raise ValueError("SealKV CUDA encode requires FP32 rows with supported geometry and 2, 3 or 4 bits")
    _check_book(book, rows.device)
    width = rows.shape[-1]
    flat = rows.contiguous().view(-1, width)
    payload = rows.new_empty((len(flat), width * bits // 8), dtype=torch.uint8)
    if not rows.numel():
        return payload.reshape(*rows.shape[:-1], width * bits // 8)
    # Limit backtrace workspace to 16 MiB at the largest supported geometry.
    batch = min(256, len(flat))
    back = rows.new_empty((batch, width, 1 << (10 - bits)), dtype=torch.uint8)
    with torch.cuda.device(rows.device):
        for start in range(0, len(flat), batch):
            count = min(batch, len(flat) - start)
            _encode_kernel[(count,)](flat[start:], book, back, payload[start:], width, bits, enable_fp_fusion=False)
    return payload.view(*rows.shape[:-1], -1)


def replay(chunk, name, bits, book, signs, dtype):
    codes = chunk[name + "_codes"]
    width = signs.numel()
    if (
        bits not in (2, 3, 4)
        or signs.shape != (width,)
        or signs.dtype != torch.float32
        or not signs.is_contiguous()
        or signs.device != codes.device
        or not supported(signs)
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or codes.ndim != 4
        or codes.shape[-1] != width * bits // 8
        or codes.dtype != torch.uint8
        or not codes.is_contiguous()
    ):
        raise ValueError("Invalid SealKV CUDA packed row layout")
    _check_book(book, codes.device)
    batch, heads, tokens = codes.shape[:-1]
    for field, shape, field_dtype in (
        ("_mean", (batch, heads, 1, width // 2), torch.uint8),
        ("_scale", (batch, heads, tokens, 1), torch.bfloat16),
        ("_step", (batch, heads, 1, 1), torch.bfloat16),
    ):
        tensor = chunk[name + field]
        if (
            tensor.shape != shape
            or tensor.dtype != field_dtype
            or tensor.device != codes.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"Invalid SealKV CUDA {field} layout")
    out = codes.new_empty((*codes.shape[:-1], width), dtype=dtype)
    if not out.numel():
        return out
    with torch.cuda.device(codes.device):
        _replay_kernel[(out.numel() // width,)](
            codes,
            chunk[name + "_mean"],
            chunk[name + "_scale"],
            chunk[name + "_step"],
            book,
            signs,
            out,
            width,
            bits,
            codes.shape[-2],
            width.bit_length() - 1,
            enable_fp_fusion=False,
        )
    return out
