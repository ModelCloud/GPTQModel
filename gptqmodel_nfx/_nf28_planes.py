# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lossless, transposed NF28 planes for tiled GPU matrix multiplication."""

import importlib.util
from dataclasses import dataclass

import torch

from . import nf28
from .core import encode_matrix


@dataclass(frozen=True)
class NF28Planes:
    high: torch.Tensor
    mid: torch.Tensor
    tail: torch.Tensor
    outliers: torch.Tensor
    tag: int
    exp_base: int
    wmma_safe: bool

    def decode(self) -> torch.Tensor:
        """Restore all IEEE binary32 bits, including exceptional values and NaN payloads."""
        k, n = self.high.shape
        if self.high.is_cuda and k % 64 == 0 and n % 64 == 0 and k * n < 2**31:
            device = self.high.device
            if torch.version.hip:
                supported = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")
            else:
                supported = torch.cuda.get_device_capability(device) == (8, 9)
            if supported and importlib.util.find_spec("triton"):
                from ._nf28_triton import decode_planes

                return decode_planes(self)
        if self.tag == -2:
            from ._nf28_cuda_tiles import decode_tiles

            return decode_tiles(self)

        bits = torch.empty((n, k), dtype=torch.int32, device=self.high.device)
        for start in range(0, k, 64):
            rows = slice(start, start + 64)
            high = self.high[rows].int()
            tail = self.tail[rows].int()
            low = (self.mid[rows].int() << 4) | torch.stack((tail & 15, tail >> 4), dim=-1).reshape(-1, n)
            exponent = ((high >> 11) & 15) + 2 * self.exp_base
            raw = ((high & 0x8000) << 16) | (exponent << 23) | ((high & 2047) << 12) | low
            if self.tag >= 0:
                tagged = high == self.tag
                raw[tagged] = self.outliers[low[tagged].long()]
            bits[:, rows] = raw.T
        return bits.view(torch.float32)

    def canonical(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Encode a standard NF28 checkpoint with the original matrix exponent base."""
        return encode_matrix(self.decode(), nf28.SPEC, self.exp_base, chunk_groups=8192)


def prepare_nf28_planes(
    packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, n: int, k: int,
) -> NF28Planes | None:
    """Repack canonical NF28 once. Return None when the compact tag scheme cannot encode it."""
    if packed.ndim != 2 or packed.shape != (n, k // 8 * nf28.GROUP_BYTES) or packed.dtype != torch.uint8:
        raise ValueError("invalid NF28 packed shape or dtype")
    if escapes.ndim != 2 or escapes.shape[1] != 8 or escapes.dtype != torch.int32 or escapes.device != packed.device:
        raise ValueError("invalid NF28 escape table")
    if not 0 <= exp_base <= nf28.SPEC.max_exp_base or n <= 0 or k <= 0 or k % 8:
        raise ValueError("invalid NF28 dimensions or exponent base")
    if n % 2:
        return None

    device = packed.device
    # Use signed int16 during preparation so indexed writes work on every torch backend.
    high = torch.empty((k, n), dtype=torch.int16, device=device)
    mid = torch.empty((k, n), dtype=torch.uint8, device=device)
    tail = torch.empty((k, n // 2), dtype=torch.uint8, device=device)
    occupied = torch.zeros(1 << 16, dtype=torch.bool, device=device)
    safe = torch.ones((), dtype=torch.bool, device=device)
    locations = []
    outliers = []
    count = 0

    for start in range(0, n, 64):
        rows = slice(start, start + 64)
        bits = nf28.decode(packed[rows], escapes, exp_base).view(torch.int32).T
        magnitude = bits & 0x7fffffff
        # [2^-26, 15] and zero fit the scaled FP16 split used by the WMMA kernel.
        safe &= ((magnitude == 0) | ((magnitude >= (101 << 23)) & (magnitude <= 0x41700000))).all()
        delta = (magnitude >> 23) - 2 * exp_base
        exceptional = (delta < 0) | (delta > 15)
        kk, nn = exceptional.nonzero(as_tuple=True)
        end = count + kk.numel()
        if end > 4096:
            return None
        upper = ((bits >> 16) & 0x8000) | ((delta & 15) << 11) | ((bits >> 12) & 2047)
        low = bits & 4095
        if end != count:
            locations.append((kk, nn + start))
            outliers.append(bits[kk, nn])
            low[kk, nn] = torch.arange(count, end, dtype=torch.int32, device=device)
            count = end
        # Including occupied codes at exceptional positions only makes the eligibility test conservative.
        occupied[upper.flatten().long()] = True
        high[:, rows] = upper.to(torch.int16)
        mid[:, rows] = (low >> 4).to(torch.uint8)
        tail[:, start // 2:(start + bits.shape[1]) // 2] = ((low[:, ::2] & 15) | ((low[:, 1::2] & 15) << 4)).byte()

    tag = -1
    if count:
        free = (~occupied).nonzero()
        if not free.numel():
            return None
        tag = int(free[0, 0])
        for kk, nn in locations:
            high[kk, nn] = tag if tag < 32768 else tag - 65536
    raw_outliers = torch.cat(outliers) if outliers else torch.empty(0, dtype=torch.int32, device=device)
    planes = NF28Planes(high.view(torch.uint16), mid, tail, raw_outliers, tag, int(exp_base), bool(safe))
    if device.type == "cuda" and torch.version.hip is None and torch.cuda.get_device_capability(device) == (8, 9):
        from ._nf28_cuda_tiles import retile

        return retile(planes)
    return planes
