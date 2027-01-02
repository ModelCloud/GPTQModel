# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared tensor primitives for TurboQuant and SealKV (arXiv:2612.02036)."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


_BF16_MIN_POSITIVE = 2.0 ** -133
# CPTC Table 6 coefficients for L=10. Each preset produces one table
# shared by keys and values independently of their packed bit widths.
_CPTC_TAPS = {
    "cptc": (0x39C0, 0x4E00),
    "cptc-rate2": (0x41C0, 0x41C0),
    "cptc-rate3": (0x8A80, 0x9540),
}

@dataclass(frozen=True)
class KVBitsConfig:
    key: int = 4
    value: int = 4

    def __post_init__(self):
        for width in (self.key, self.value):
            if type(width) is not int or width not in (2, 3, 4):
                raise ValueError("KV key and value widths must be integers from 2 through 4")


def _hadamard(x: torch.Tensor, *, consume: bool = False) -> torch.Tensor:
    """Unnormalized Walsh-Hadamard transform over the last dimension.

    Set consume only for private scratch that may serve as a butterfly buffer.
    Differentiable inputs always follow the out-of-place path.
    """

    dim = x.shape[-1]
    if dim <= 0 or dim & (dim - 1):
        raise ValueError(f"TurboQuant Hadamard transform needs a power-of-two width, got {dim}")
    shape = x.shape
    result = x.to(torch.float32)
    if torch.is_grad_enabled() and x.requires_grad:
        # Autograd cannot record an out= kernel; keep the differentiable path.
        stride = 1
        while stride < dim:
            result = result.reshape(*shape[:-1], dim // (2 * stride), 2, stride)
            left = result[..., 0, :]
            right = result[..., 1, :]
            result = torch.cat((left + right, left - right), dim=-1).reshape(shape)
            stride *= 2
        return result
    if not result.is_contiguous():
        result = result.contiguous()
    elif not consume and result.data_ptr() == x.data_ptr():
        # ``to(float32)`` returns the input for an FP32 tensor. Copy it once so
        # the ping-pong buffers below never write through to the caller's input.
        result = result.clone()
    # Reuse two full-size buffers across all butterfly stages instead of
    # allocating the sum, difference and concatenation temporaries at every
    # stage. Both operations keep the same FP32 arithmetic and order.
    scratch = torch.empty_like(result)
    stride = 1
    while stride < dim:
        pair_shape = (*shape[:-1], dim // (2 * stride), 2, stride)
        src = result.view(pair_shape)
        dst = scratch.view(pair_shape)
        torch.add(src[..., 0, :], src[..., 1, :], out=dst[..., 0, :])
        torch.sub(src[..., 0, :], src[..., 1, :], out=dst[..., 1, :])
        result, scratch = scratch, result
        stride *= 2
    return result


def _rotate(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Apply ``H D / sqrt(d)``, the normalized random rotation."""

    # The signed product is private, so it can serve as a butterfly buffer.
    return _hadamard(x * signs, consume=True) / math.sqrt(x.shape[-1])


def _unrotate(x: torch.Tensor, signs: torch.Tensor, *, consume: bool = False) -> torch.Tensor:
    """Apply ``D H / sqrt(d)``, the inverse of :func:`_rotate`."""

    result = _hadamard(x, consume=consume)
    if torch.is_grad_enabled() and result.requires_grad:
        return result * signs / math.sqrt(x.shape[-1])
    return result.mul_(signs).div_(math.sqrt(x.shape[-1]))


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``bits``-wide codes along the last dimension into ``uint8`` words."""
    if codes.shape[-1] == 0:
        return torch.empty((*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device)
    groups = codes.shape[-1]
    pad = (-groups) % 8
    if pad:
        codes = F.pad(codes, (0, pad), value=0)
    num_groups = (groups + pad) // 8
    grouped = codes.reshape(*codes.shape[:-1], num_groups, 8)
    if bits <= 4 and codes.device.type in ("cpu", "cuda") and codes.dtype in (torch.int64, torch.int32, torch.uint8, torch.bool):
        # Eight 4-bit codes fit in one int32 word. A signed high bit is
        # harmless since the uint8 cast takes only the low byte of each shift.
        shifts = torch.arange(0, 8 * bits, bits, dtype=torch.int32, device=codes.device)
        shifted = torch.empty_like(grouped, dtype=torch.int32)
        torch.bitwise_left_shift(grouped, shifts, out=shifted)
        packed = shifted.sum(dim=-1, dtype=torch.int32)
        del shifted
        byte_shifts = torch.arange(0, bits * 8, 8, dtype=torch.int32, device=codes.device)
        return torch.bitwise_right_shift(packed.unsqueeze(-1), byte_shifts).reshape(
            *codes.shape[:-1], num_groups * bits
        ).to(torch.uint8)
    grouped = grouped.to(torch.int64)
    shifts = torch.arange(8, dtype=torch.int64, device=codes.device) * bits
    packed = torch.bitwise_left_shift(grouped, shifts).sum(dim=-1)
    byte_shifts = torch.arange(bits, dtype=torch.int64, device=codes.device) * 8
    return torch.stack(
        [torch.bitwise_right_shift(packed, shift) & 0xFF for shift in byte_shifts],
        dim=-1,
    ).reshape(*codes.shape[:-1], num_groups * bits).to(torch.uint8)


def _unpack_codes(packed: torch.Tensor, bits: int, width: int, *, out_int32: bool = False) -> torch.Tensor:
    """Unpack ``bits``-wide codes and trim the padding to ``width``."""
    # Eight codes fit a signed 32-bit word through four bits. Masking
    # after the arithmetic shift discards any sign extension.
    dtype = torch.int32 if out_int32 and bits <= 4 else torch.int64
    if packed.shape[-1] == 0 or width == 0:
        return torch.empty((*packed.shape[:-1], width), dtype=dtype, device=packed.device)
    num_groups = packed.shape[-1] // bits
    grouped = packed.reshape(*packed.shape[:-1], num_groups, bits).to(dtype)
    byte_shifts = torch.arange(0, bits * 8, 8, dtype=dtype, device=packed.device)
    packed_words = torch.bitwise_left_shift(grouped, byte_shifts).sum(dim=-1, dtype=dtype)
    # Drop widened bytes before allocating the dense index plane.
    del grouped
    shifts = torch.arange(0, 8 * bits, bits, dtype=dtype, device=packed.device)
    # Write the shifted codes directly into their final index buffer and mask
    # in place, instead of materializing a second full-size index tensor.
    codes = torch.empty((*packed.shape[:-1], num_groups, 8), dtype=dtype, device=packed.device)
    torch.bitwise_right_shift(packed_words.unsqueeze(-1), shifts, out=codes)
    codes.bitwise_and_((1 << bits) - 1)
    return codes.reshape(*packed.shape[:-1], num_groups * 8)[..., :width]


def _encode(rows, bits, book):
    """Tail-biting Viterbi with a boundary estimated by an unconstrained pass."""
    if not rows.numel():
        return _pack_codes(rows.long(), bits)
    states = 1 << (10 - bits)
    branches = 1 << bits
    paths = []
    for batch in rows.flatten(0, -2).split(64):
        # Traverse coordinates backwards so the low bits of a lookup are
        # the current symbol and its high bits belong to following symbols.
        coords = batch.unbind(-1)
        errors = batch.new_zeros(len(batch), states)
        # Only the last ceil(10/bits) coordinates are needed to suggest a
        # boundary. The second pass enforces that boundary at both ends.
        # Consecutive branches share one state error. Broadcast over that
        # axis, then regroup the same costs by destination for reduction.
        for x in reversed(coords[: 10 // bits + 1]):
            costs = (book - x[:, None]).square_()
            costs.view(-1, states, branches).add_(errors.unsqueeze(-1))
            errors = costs.reshape(-1, branches, states).amin(1)
            del costs
        boundary = errors.argmin(1, keepdim=True)
        errors.fill_(float("inf")).scatter_(1, boundary, 0)
        back = []
        for x in reversed(coords):
            costs = (book - x[:, None]).square_()
            costs.view(-1, states, branches).add_(errors.unsqueeze(-1))
            errors, choice = costs.reshape(-1, branches, states).min(1)
            del costs
            back.append(choice.byte())
            del choice
        state = boundary
        symbols = []
        for choice in reversed(back):
            symbols.append(state & (branches - 1))
            transition = choice.gather(1, state).long() * states + state
            state = transition >> bits
        # Pack each row chunk straight into bytes so no full INT64 symbol plane
        # survives until the end of the batch.
        paths.append(_pack_codes(torch.cat(symbols, dim=1), bits))
    packed = torch.cat(paths, dim=0)
    return packed.reshape(*rows.shape[:-1], packed.shape[-1])


def _codec_tables(width, seed, codebook):
    generator = torch.Generator(device="cpu").manual_seed(seed % (2**63))
    permutation = torch.randperm(width, generator=generator, device="cpu")
    signs = ((permutation < width // 2).float() * 2 - 1)
    windows = torch.arange(1024, device="cpu")
    if codebook == "1mad":
        hashed = windows * 34038481 + 76625530
        byte_sum = sum((hashed >> shift) & 255 for shift in (0, 8, 16, 24))
        book = (byte_sum - 510) * (2 / 147.800537109375)
    else:
        # CPTC Algorithm 1 and Eq. 2, using Gaussian conditional means.
        a, b = _CPTC_TAPS[codebook]
        indices = (((windows * a) & 0xFFFF) >> 10) + (((windows * b) & 0xFFFF) >> 10)
        counts = torch.bincount(indices, minlength=127).double()
        edges = torch.cat((counts.new_zeros(1), counts.cumsum(0))) / len(windows)
        density = torch.exp(-0.5 * torch.special.ndtri(edges).square()) / (2 * torch.pi) ** 0.5
        table = -2 * density.diff() * len(windows) / counts.clamp_min(1)
        book = table[indices]
    return signs, book.bfloat16().float()


def seal_rows(rows, mean, bits, book, mlx_backend=None, *, encoder=None):
    amax = mean.abs().amax(-1, keepdim=True)
    step = (amax / 7).bfloat16()
    step = torch.where(
        (amax > 0) & (step.float() == 0),
        torch.full((), _BF16_MIN_POSITIVE, dtype=step.dtype, device=step.device),
        step,
    )
    step_float = step.float()
    safe_step = torch.where(step_float == 0, torch.ones_like(step_float), step_float)
    levels = torch.where(
        step_float == 0,
        torch.zeros_like(mean, dtype=torch.long),
        (mean / safe_step).round().clamp(-8, 7).long(),
    )
    residual = rows - levels * step_float
    packed_mean = _pack_codes(levels + 8, 4)
    # Keep the variance in FP32 range without changing ordinary rows.
    # Inference owns the residual plane, so normalize it in place instead of
    # keeping residual, conditioned and normalized planes live together. Keep
    # the out-of-place path when a differentiable input needs its graph.
    private = not (torch.is_grad_enabled() and (rows.requires_grad or mean.requires_grad))
    if private:
        peak = torch.maximum(
            residual.amax(-1, keepdim=True),
            -residual.amin(-1, keepdim=True),
        )
        gain = torch.where(peak > 2.0**48, torch.full((), 2.0**-80, dtype=peak.dtype, device=peak.device), 1.0)
        gain = torch.where(peak < 2.0**-32, 2.0**80, gain)
        residual.mul_(gain)
        rho = residual.std(-1, correction=0, keepdim=True)
        safe_rho = torch.where(rho == 0, torch.ones_like(rho), rho)
        residual.mul_(2).div_(safe_rho)
        normalized = residual
    else:
        peak = residual.abs().amax(-1, keepdim=True)
        gain = torch.where(peak > 2.0**48, torch.full((), 2.0**-80, dtype=peak.dtype, device=peak.device), 1.0)
        gain = torch.where(peak < 2.0**-32, 2.0**80, gain)
        conditioned = residual * gain
        rho = conditioned.std(-1, correction=0, keepdim=True)
        safe_rho = torch.where(rho == 0, torch.ones_like(rho), rho)
        normalized = 2 * conditioned / safe_rho
    scale = (rho * 0.5 / gain).bfloat16()
    if encoder is not None and normalized.numel():
        codes = encoder(normalized, bits, book)
    elif mlx_backend and normalized.numel():
        codes = mlx_backend.encode_torch(normalized, bits, book)
    else:
        codes = _encode(normalized, bits, book)
    return codes, packed_mean, step, scale


def replay_rows(codes, packed_mean, step, scale, bits, book, signs, dtype):
    # Preserve the lower launch overhead of the original path for small reads.
    if codes.numel() * 8 >= 65536 * bits and codes.device.type in ("cpu", "cuda"):
        return _replay_rows_int32(codes, packed_mean, step, scale, bits, book, signs, dtype)
    symbols = _unpack_codes(codes, bits, signs.numel())
    index = symbols.clone()
    for offset in range(1, (10 + bits - 1) // bits):
        # Shift the private roll result without allocating another index plane.
        index |= symbols.roll(-offset, -1).bitwise_left_shift_(offset * bits)
    del symbols
    index.bitwise_and_(1023)
    mean = _unpack_codes(packed_mean, 4, signs.numel()).sub_(8)
    rotated = book[index] * scale + mean * step.float()
    del index, mean
    return _rotate(rotated, signs).to(dtype)


def _replay_rows_int32(codes, packed_mean, step, scale, bits, book, signs, dtype):
    # A ten-bit window uses at most twelve bits before the final mask.
    symbols = _unpack_codes(codes, bits, signs.numel(), out_int32=True)
    # Reuse the first rolled plane as the accumulator.
    index = symbols.roll(-1, -1).bitwise_left_shift_(bits).bitwise_or_(symbols)
    for offset in range(2, (10 + bits - 1) // bits):
        # Shift the private roll result without allocating another index plane.
        index |= symbols.roll(-offset, -1).bitwise_left_shift_(offset * bits)
    del symbols
    index.bitwise_and_(1023)
    # Advanced indexing widens INT32 windows back to INT64.
    gathered = book.index_select(0, index.flatten()).view_as(index)
    del index
    scaled = gathered * scale
    del gathered
    mean = _unpack_codes(packed_mean, 4, signs.numel(), out_int32=True).sub_(8)
    rotated = scaled + mean * step.float()
    del scaled, mean
    return _rotate(rotated, signs).to(dtype)
