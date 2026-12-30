# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
#
# Q4NX codebook and checkpoint format by AlexBrandes (Alex Brandes).
# Reference: https://github.com/AlexBrandes/exllamav3/blob/41ef7819945fe421626da3c40c678053d240d051/doc/q4nx.md

import math

import torch


Q4NX_MULTIPLIER = 0x83DCD12D
_Q4NX_ALPHA = 1 / math.sqrt(42.5)

# The unpack and decode helpers work on one bounded leading-row slice at a time.
# Each slice's temporary state plane is at most _UNPACK_CHUNK_STATES or
# _DECODE_CHUNK_STATES elements, so a whole-layer call never materializes an
# extra (tiles, 64, 4) plane beside the packed weights and decoded output.
_UNPACK_CHUNK_STATES = 1 << 20
_DECODE_CHUNK_STATES = 1 << 20


def _unpack_q4nx_chunk(
    packed_rows: torch.Tensor,
    kv: int,
    index: torch.Tensor,
    shift: torch.Tensor,
) -> torch.Tensor:
    """Unpack ``(rows, 4 * kv)`` packed tiles into ``(rows, 64)`` states."""
    halves = packed_rows.to(torch.int64)
    halves.bitwise_and_(0xFFFF)
    high = halves[..., 1::2]
    high.bitwise_left_shift_(16)
    words = halves[..., 0::2] | high
    del halves, high

    previous = words[..., (index - 1).clamp_min(0)]
    previous.masked_fill_(index == 0, 0)
    previous.bitwise_left_shift_(32)
    previous.bitwise_or_(words[..., index])
    del words
    previous.bitwise_right_shift_(shift)
    previous.bitwise_and_((1 << (32 - kv)) - 1)
    return previous


def unpack_q4nx_states(packed: torch.Tensor) -> torch.Tensor:
    """Read 64 zero-prefixed trellis states from each packed tile."""
    last = packed.shape[-1]
    kv = last // 4
    leading = tuple(packed.shape[:-1])
    out_shape = (*leading, 64)
    if packed.numel() == 0:
        return torch.empty(out_shape, dtype=torch.int64, device=packed.device)

    end = kv * torch.arange(1, 65, device=packed.device)
    index = (end - 1) // 32
    shift = 32 * (index + 1) - end
    flat = packed.reshape(-1, last)
    rows_per_chunk = max(1, _UNPACK_CHUNK_STATES // 64)
    if flat.shape[0] <= rows_per_chunk:
        return _unpack_q4nx_chunk(flat, kv, index, shift).reshape(out_shape)

    out = torch.empty(out_shape, dtype=torch.int64, device=packed.device)
    out_flat = out.view(-1, 64)
    for start in range(0, flat.shape[0], rows_per_chunk):
        stop = min(start + rows_per_chunk, flat.shape[0])
        out_flat[start:stop].copy_(
            _unpack_q4nx_chunk(flat[start:stop], kv, index, shift)
        )
    return out


def _decode_q4nx_chunk(
    states: torch.Tensor,
    out: torch.Tensor,
    shifts: torch.Tensor,
) -> None:
    """Decode ``(rows, last)`` states into ``(rows, last, 4)`` weights."""
    product = states * Q4NX_MULTIPLIER
    octets = product.unsqueeze(-1) >> shifts
    del product
    high = octets >> 4
    high.bitwise_and_(15)
    octets.bitwise_and_(15)
    octets.add_(high)
    del high
    octets.sub_(15)
    # Copy casts int64 to the output's FP32 dtype, then scale in place.
    out.copy_(octets)
    del octets
    out.mul_(_Q4NX_ALPHA)


def decode_q4nx_states(states: torch.Tensor) -> torch.Tensor:
    """Decode each state to four normalized weights in EXL3 fragment order."""
    last = states.shape[-1]
    out = torch.empty(
        (*states.shape[:-1], last * 4),
        dtype=torch.float32,
        device=states.device,
    )
    if states.numel() == 0:
        return out
    flat_states = states.reshape(-1, last)
    flat_out = out.view(-1, last, 4)
    shifts = torch.arange(0, 32, 8, device=states.device)
    rows_per_chunk = max(1, _DECODE_CHUNK_STATES // max(1, last))
    for start in range(0, flat_states.shape[0], rows_per_chunk):
        stop = min(start + rows_per_chunk, flat_states.shape[0])
        _decode_q4nx_chunk(
            flat_states[start:stop], flat_out[start:stop], shifts
        )
    return out
