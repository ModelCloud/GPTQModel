# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room FTQ v1 tile codec from Feiteng Li's published format specification."""

import math
from statistics import NormalDist

import torch

from ..utils.deterministic_order import deterministic_topk


_MIN_RATE = 8
_MAX_RATE = 64
_STATE_MASK = (1 << 16) - 1
_FINE_DELTA_SCALES = (
    (1.90, 1.85, 2.25, 2.65, 3.00, 3.30),
    (1.55, 1.65, 1.95, 2.25, 2.50, 2.75),
    (1.25, 1.40, 1.65, 1.85, 2.05, 2.25),
)
# Each entry is (field width, starting column, column count, significance).
_FINE_PLANES = (
    (),
    ((1, 0, 16, 0),),
    ((2, 0, 16, 0),),
    ((2, 0, 16, 0), (1, 0, 16, 2)),
    ((4, 0, 8, 0), (4, 8, 8, 0)),
    ((4, 0, 8, 0), (4, 8, 8, 0), (1, 0, 16, 4)),
    ((4, 0, 8, 0), (4, 8, 8, 0), (2, 0, 16, 4)),
)


def _rate_layout(rate: int) -> tuple[int, int]:
    if not isinstance(rate, int) or not _MIN_RATE <= rate <= _MAX_RATE:
        raise ValueError("FTQ rate_q3 must be an integer from 8 to 64")
    fine_bits = max(0, rate // 8 - 2)
    return 2 * (rate - 8 * fine_bits), fine_bits


def _canonical_fine_delta(nc: int, fine_bits: int) -> float:
    if not fine_bits:
        return 0.0
    band = 0 if nc <= 32 else 1 if nc <= 40 else 2
    return _FINE_DELTA_SCALES[band][fine_bits - 1] / (1 << fine_bits)


def _resolve_fine_delta(rate: int, delta: float) -> float:
    if delta:
        return delta
    return _canonical_fine_delta(*_rate_layout(rate))


def _builtin_lut(kind: int, device: torch.device) -> torch.Tensor:
    size = 512 if kind & 1 else 1024
    quantile = NormalDist().inv_cdf
    golden_ratio = (math.sqrt(5) - 1) / 2
    pairs = [
        (quantile(0.5 + (i + 0.5) / (2 * size)), quantile(0.5 + ((i * golden_ratio + 0.5 / size) % 1) / 2))
        for i in range(size)
    ]
    if kind < 2:
        normalizer = 127 / max(max(pair) for pair in pairs)
        return torch.tensor(
            [(round(a * normalizer), round(b * normalizer)) for a, b in pairs],
            dtype=torch.int8,
            device=device,
        )
    return torch.tensor(pairs, dtype=torch.float16, device=device)


def _emit(states: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    hashed = states * 0x61C88647 & 0xFFFFFFFF
    index = (hashed >> (31 - (lut.shape[0].bit_length() - 1))) & (lut.shape[0] - 1)
    signs = torch.stack((hashed >> 15, hashed >> 31), dim=-1) & 1
    values = lut[index].float()
    if lut.dtype == torch.int8:
        values = values / 64
    return torch.where(signs.bool(), -values, values)


def _emission_table(lut: torch.Tensor) -> torch.Tensor:
    return _emit(torch.arange(_STATE_MASK + 1, device=lut.device), lut)


def _decode_coarse(
    payload: torch.Tensor,
    rate: int,
    lut: torch.Tensor,
    *,
    emissions: torch.Tensor | None = None,
) -> torch.Tensor:
    coarse_bytes, _ = _rate_layout(rate)
    # Reverse the bytes of each little-endian coarse word to get stream order.
    ring = payload[:, : 2 * coarse_bytes].reshape(-1, coarse_bytes // 2, 4).flip((-1,)).flatten(1)
    ends = (torch.arange(1, 129, device=payload.device) * coarse_bytes) // 8
    starts = ends - 16
    offsets = (starts[:, None] // 8 + torch.arange(3, device=payload.device)) % ring.shape[1]
    window = (ring[:, offsets].long() << torch.tensor([16, 8, 0], device=payload.device)).sum(-1)
    states = (window >> (8 - starts % 8)) & _STATE_MASK
    coarse = emissions[states] if emissions is not None else _emit(states, lut)
    return coarse.reshape(-1, 16, 16)


def _decode_tiles(
    payload: torch.Tensor,
    rate: int,
    delta: float,
    lut: torch.Tensor,
    *,
    emissions: torch.Tensor | None = None,
) -> torch.Tensor:
    coarse_bytes, fine_bits = _rate_layout(rate)
    coarse = _decode_coarse(payload, rate, lut, emissions=emissions)
    if not fine_bits:
        return coarse
    if not delta:
        delta = _canonical_fine_delta(coarse_bytes, fine_bits)

    fine = torch.zeros_like(coarse, dtype=torch.int64)
    offset = 2 * coarse_bytes
    for width, col, count, significance in _FINE_PLANES[fine_bits]:
        row_bytes = width * count // 8
        raw = payload[:, offset : offset + 16 * row_bytes].reshape(-1, 16, row_bytes).long()
        words = (raw << (8 * torch.arange(row_bytes, device=payload.device))).sum(-1)
        codes = (words.unsqueeze(-1) >> (width * torch.arange(count, device=payload.device))) & ((1 << width) - 1)
        fine[:, :, col : col + count] |= codes << significance
        offset += 16 * row_bytes
    # Center the integer codes in FP32 regardless of Torch's default dtype.
    return coarse + delta * (fine.float() - ((1 << fine_bits) - 1) / 2)


def _rounded_fine_codes(error: torch.Tensor, delta: float, levels: int) -> torch.Tensor:
    return (error / delta).add_(levels / 2).round_().clamp_(0, levels)


def _search_closed_path(
    target: torch.Tensor,
    rate: int,
    delta: float,
    lut: torch.Tensor,
    *,
    emissions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Find a ring by choosing a boundary, then running a beam constrained to close."""
    coarse_bytes, fine_bits = _rate_layout(rate)
    levels = (1 << fine_bits) - 1
    subnormal_step = delta < torch.finfo(torch.float32).tiny
    device = target.device
    ends = [step * coarse_bytes // 8 for step in range(129)]
    # A 16-bit state gains at most six bits before masking. Keep even the
    # expanded candidate indices in int32 throughout the search.
    max_width = max(b - a for a, b in zip(ends, ends[1:]))
    alphabet = torch.arange(1 << max_width, dtype=torch.int32, device=device)
    if emissions is None:
        emissions = _emission_table(lut)
    boundary = torch.zeros((target.shape[0], 1), dtype=torch.int32, device=device)

    for close in (False, True):
        states = boundary
        scores = torch.zeros_like(states, dtype=torch.float32)
        parents = []
        for step, (start, end) in enumerate(zip(ends, ends[1:])):
            width = end - start
            # The suffix of the ring must equal the starting state.
            free = min(width, max(0, ends[-1] - 16 - start)) if close else width
            forced = width - free
            symbols = alphabet[: 1 << free].unsqueeze(0)
            if forced:
                suffix = (boundary >> (ends[-1] - end)) & ((1 << forced) - 1)
                symbols = (symbols << forced) | suffix
            candidates = ((states.unsqueeze(-1) << width) | symbols.unsqueeze(1)).bitwise_and_(_STATE_MASK)
            coarse = emissions[candidates]
            pair = target[:, step, None, None, :]
            error = pair - coarse
            # Drop full beam tensors before allocating the next stage's scratch.
            del coarse
            if fine_bits:
                # Rounded codes in [0, 63] are exact in FP32. Only packing
                # needs integer fields, so avoid an int64 beam-sized copy.
                fine = _rounded_fine_codes(error, delta, levels)
                if subnormal_step:
                    # A custom step can underflow and produce 0/0. Preserve
                    # the original integer conversion for that case.
                    fine = fine.long()
                error.sub_(fine.float().sub_(levels / 2).mul_(delta))
                del fine
            # The residual is private to this step. Reuse it for squared
            # distances instead of keeping another full candidate tensor.
            cost = (scores.unsqueeze(-1) + error.square_().sum(-1)).flatten(1)
            del error
            scores, choice = deterministic_topk(cost, min(16, cost.shape[-1]), largest=False, prefer_direct=True)
            states = candidates.flatten(1).gather(1, choice)
            del candidates, cost
            if close:
                # The beam has at most 16 slots and each symbol spans at most
                # six bits. Keep both histories in bytes until traceback.
                parent = torch.empty_like(choice, dtype=torch.uint8)
                symbol = torch.empty_like(states, dtype=torch.uint8)
                torch.floor_divide(choice, symbols.shape[-1], out=parent)
                torch.bitwise_and(states, (1 << width) - 1, out=symbol)
                parents.append((parent, symbol))
        boundary = states[:, :1]

    path = []
    slot = torch.zeros_like(boundary, dtype=torch.int64)
    for parent, symbols in reversed(parents):
        path.append(symbols.gather(1, slot))
        slot = parent.gather(1, slot).long()
    return torch.cat(path[::-1], dim=1).long()


def _encode_tiles(
    tiles: torch.Tensor,
    rate: int,
    delta: float,
    lut: torch.Tensor,
    *,
    gb10: bool = False,
    emissions: torch.Tensor | None = None,
) -> torch.Tensor:
    coarse_bytes, fine_bits = _rate_layout(rate)
    delta = _resolve_fine_delta(rate, delta)
    if gb10:
        from .ftq_gb10 import search

        symbols = search(tiles, rate, delta, lut)
    else:
        if emissions is None:
            emissions = _emission_table(lut)
        symbols = _search_closed_path(tiles.reshape(-1, 128, 2), rate, delta, lut, emissions=emissions)
    ends = [step * coarse_bytes // 8 for step in range(129)]
    shifts = torch.tensor(
        [shift for start, end in zip(ends, ends[1:]) for shift in range(end - start - 1, -1, -1)],
        device=tiles.device,
    )
    repeats = torch.tensor([b - a for a, b in zip(ends, ends[1:])], device=tiles.device)
    bits = symbols.repeat_interleave(repeats, dim=1, output_size=ends[-1]) >> shifts & 1
    bit_shifts = torch.arange(7, -1, -1, device=tiles.device)
    ring = (bits.reshape(-1, coarse_bytes // 2, 4, 8) << bit_shifts).sum(-1).flip((-1,)).flatten(1).to(torch.uint8)
    if not fine_bits:
        return ring

    coarse = _decode_coarse(ring, rate, lut, emissions=emissions)
    fine = _rounded_fine_codes(tiles - coarse, delta, (1 << fine_bits) - 1).long()
    sections = [ring]
    for width, col, count, significance in _FINE_PLANES[fine_bits]:
        fields = (fine[:, :, col : col + count] >> significance) & ((1 << width) - 1)
        words = (fields << (width * torch.arange(count, device=tiles.device))).sum(-1)
        byte_shifts = 8 * torch.arange(width * count // 8, device=tiles.device)
        sections.append((words.unsqueeze(-1) >> byte_shifts).flatten(1).to(torch.uint8))
    return torch.cat(sections, dim=-1)
