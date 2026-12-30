# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lossless, transposed NF28 planes for tiled GPU matrix multiplication."""

import importlib.util
from dataclasses import dataclass

import torch

from . import nf28
from .core import encode_matrix, validate_escape_indices


def _restore_outliers(high, low, table, tag):
    """Return tagged positions and their raw binary32 words."""
    if tag < 65536:
        tagged = high == tag
        return tagged, table[low[tagged].long()]
    bank = high - (tag & 65535)
    tagged = (bank >= 0) & (bank <= (tag >> 16))
    indices = (bank[tagged].long() << 12) | low[tagged].long()
    return tagged, table[indices]


@dataclass(frozen=True)
class NF28Planes:
    high: torch.Tensor
    mid: torch.Tensor
    tail: torch.Tensor
    outliers: torch.Tensor
    tag: int
    exp_base: int
    wmma_safe: bool
    weight_scale: int = 4096

    def decode(self) -> torch.Tensor:
        """Restore all IEEE binary32 bits, including exceptional values and NaN payloads."""
        k, n = self.high.shape
        if self.high.is_cuda and k % 64 == 0 and n % 64 == 0 and k * n < 2**31:
            device = self.high.device
            if torch.version.hip:
                supported = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")
            else:
                from . import _nf28_cuda

                capability = torch.cuda.get_device_capability(device)
                if capability >= (8, 0) and _nf28_cuda.can_decode(self):
                    return _nf28_cuda.decode_planes(self)
                supported = capability == (8, 9)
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
                tagged, escaped = _restore_outliers(high, low, self.outliers, self.tag)
                raw[tagged] = escaped
            bits[:, rows] = raw.T
        return bits.view(torch.float32)

    def upload(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Upload host planes using one allocation the size of the original canonical stream."""
        storage = torch.empty(self.high.nbytes + self.mid.nbytes + self.tail.nbytes, dtype=torch.uint8, device=device)
        parts = []
        offset = 0
        try:
            for source in (self.high, self.mid, self.tail):
                parts.append(storage[offset:offset + source.nbytes].view(source.dtype).view_as(source))
                parts[-1].copy_(source)
                offset += source.nbytes
            return (*parts, self.outliers.to(device))
        finally:
            # Release partially uploaded views before a failed transition restores the canonical stream.
            parts.clear()
            del storage

    def canonical(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Encode a standard NF28 checkpoint with the original matrix exponent base."""
        return encode_matrix(self.decode(), nf28.SPEC, self.exp_base, chunk_groups=8192)


def _slab_decoder(packed, escapes):
    """Use the native byte decoder when the canonical buffers satisfy its ABI."""
    if (not packed.is_cuda or not packed.is_contiguous() or packed.data_ptr() % 4 or not escapes.is_contiguous()
            or packed.is_neg() or escapes.is_neg()):
        return nf28.decode
    if torch.version.hip:
        from . import hip as backend
    else:
        from . import _ext as backend
    if backend.available():
        try:
            return backend.load().decode28
        except (RuntimeError, ImportError, OSError):
            # The reference decoder also supports installations without a usable compiler.
            pass
    return nf28.decode


def prepare_nf28_planes(
    packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, n: int, k: int, *, host_output: bool = False,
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
    if packed.is_cuda and n % 64 == 0 and k % 64 == 0 and n * k < 2**31:
        if torch.version.hip:
            tiled = ((k, n) == (8192, 4096) and
                     torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201"))
        else:
            tiled = torch.cuda.get_device_capability(device) == (8, 9)
        if tiled:
            from ._nf28_pack_tiles import prepare_tiles, prepare_tiles_host

            pack = prepare_tiles_host if host_output else prepare_tiles
            planes = pack(packed, escapes, exp_base, n, k)
            if planes is not None:
                return planes
    # Use signed int16 during preparation so indexed writes work on every torch backend.
    destination = torch.device("cpu") if host_output else device
    high = torch.empty((k, n), dtype=torch.int16, device=destination)
    mid = torch.empty((k, n), dtype=torch.uint8, device=destination)
    tail = torch.empty((k, n // 2), dtype=torch.uint8, device=destination)
    occupied = torch.zeros(1 << 16, dtype=torch.bool, device=device)
    safe = torch.ones((), dtype=torch.bool, device=device)
    safe_at_double_scale = torch.ones_like(safe)
    locations = []
    outliers = []
    count = 0

    decode = _slab_decoder(packed, escapes)
    if decode is not nf28.decode:
        # Native decode bounds-checks corrupt indices and substitutes zero. The packer rejects them.
        validate_escape_indices(packed, len(escapes), nf28.SPEC)
    # Keep temporary integer planes bounded as K grows. Paired output rows share each tail byte.
    row_count = min(64, max(2, (65536 // k) & ~1)) if packed.is_cuda else 64
    for start in range(0, n, row_count):
        rows = slice(start, min(n, start + row_count))
        slab = packed[rows]
        bits = decode(slab, escapes, exp_base, rows.stop - start, k).view(torch.int32).T
        magnitude = bits & 0x7fffffff
        # [2^-26, 15] and zero fit the scaled FP16 split used by the WMMA kernel.
        safe &= ((magnitude == 0) | ((magnitude >= (101 << 23)) & (magnitude <= 0x41700000))).all()
        # Doubling the weight scale preserves the same normal FP16 interval for [2^-27, 7.5].
        safe_at_double_scale &= ((magnitude == 0) | ((magnitude >= (100 << 23)) & (magnitude <= 0x40f00000))).all()
        delta = (magnitude >> 23) - 2 * exp_base
        del magnitude
        exceptional = (delta < 0) | (delta > 15)
        kk, nn = exceptional.nonzero(as_tuple=True)
        del exceptional
        end = count + kk.numel()
        if end > 4096 and end * 8 >= n * k:
            return None
        upper = ((bits >> 16) & 0x8000) | ((delta & 15) << 11) | ((bits >> 12) & 2047)
        del delta
        low = bits & 4095
        if end != count:
            locations.append((kk.to(destination), (nn + start).to(destination), count))
            outliers.append(bits[kk, nn].to(destination))
            low[kk, nn] = torch.arange(count, end, dtype=torch.int32, device=device) & 4095
            count = end
        # Including occupied codes at exceptional positions only makes the eligibility test conservative.
        occupied[upper.flatten().long()] = True
        high[:, rows] = upper.to(dtype=torch.int16, device=destination)
        mid[:, rows] = (low >> 4).to(dtype=torch.uint8, device=destination)
        pair = (low[:, ::2] & 15) | ((low[:, 1::2] & 15) << 4)
        tail[:, start // 2:(start + bits.shape[1]) // 2] = pair.to(dtype=torch.uint8, device=destination)
        del pair
        del bits, upper, low

    tag = -1
    if count:
        # Every unused consecutive upper code adds another 4096 table entries.
        # Preserve the original scalar tag when one bank suffices.
        banks = (count + 4095) // 4096
        if banks > occupied.numel():
            return None
        if banks == 1:
            free = (~occupied).nonzero()
        else:
            prefix = torch.nn.functional.pad(occupied.int().cumsum(0), (1, 0))
            free = (prefix[banks:] == prefix[:-banks]).nonzero()
        if not free.numel():
            return None
        first = int(free[0, 0])
        tag = ((banks - 1) << 16) | first
        for kk, nn, start in locations:
            if banks == 1:
                high[kk, nn] = first if first < 32768 else first - 65536
            else:
                indices = torch.arange(start, start + kk.numel(), device=destination)
                high[kk, nn] = (first + (indices >> 12)).short()
    raw_outliers = torch.cat(outliers) if outliers else torch.empty(0, dtype=torch.int32, device=destination)
    standard, doubled = torch.stack((safe, safe_at_double_scale)).tolist()
    return NF28Planes(
        high.view(torch.uint16), mid, tail, raw_outliers, tag, int(exp_base),
        standard or doubled, 4096 if standard else 8192,
    )
