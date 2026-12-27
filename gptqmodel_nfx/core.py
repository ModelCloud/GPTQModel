# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Generic NyoomFloat-N (NFX) codec core for lossless IEEE-754 compression.

NF12 compresses BF16 (1 sign + 8 exponent + 7 mantissa bits) to 12 bits per
value by grouping eight values and storing, per value, the sign, a 4-bit
exponent delta against a matrix-wide base, and the full 7-bit mantissa.
Groups whose exponent span does not fit the delta window escape to a side
table holding the raw 16-bit patterns, so the codec stays bit exact for every
input, including signed zero, subnormals, Inf and NaN.

This module generalizes that layout to any IEEE-754 width.  The per-value
width is ``1 + delta_bits + mantissa_bits``; with the NF12 default
``delta_bits=4`` that gives 28 bits for FP32 and 57 bits for FP64.  Both are
byte aligned per eight-value group (28 and 57 bytes), so a packed matrix is a
plain ``uint8`` tensor and the escape table is a plain integer tensor.

The functions here are dtype agnostic; :mod:`gptqmodel_nfx.nf28` and :mod:`gptqmodel_nfx.nf57`
bind the concrete FP32/FP64 specs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


GROUP = 8
_PACK_WEIGHTS = (1, 2, 4, 8, 16, 32, 64, 128)


@dataclass(frozen=True)
class NFXSpec:
    """Static description of one lossless IEEE-754 compression format."""

    name: str
    dtype: torch.dtype
    total_bits: int
    exp_bits: int
    mantissa_bits: int
    delta_bits: int = 4

    @property
    def value_bits(self) -> int:
        return 1 + self.delta_bits + self.mantissa_bits

    @property
    def group_bits(self) -> int:
        return GROUP * self.value_bits

    @property
    def group_bytes(self) -> int:
        bits = self.group_bits
        if bits % 8:
            raise ValueError(f"{self.name}: group of {GROUP} values is not byte aligned ({bits} bits)")
        return bits // 8

    @property
    def exp_mask(self) -> int:
        return (1 << self.exp_bits) - 1

    @property
    def mantissa_mask(self) -> int:
        return (1 << self.mantissa_bits) - 1

    @property
    def delta_mask(self) -> int:
        return (1 << self.delta_bits) - 1

    @property
    def max_exp_base(self) -> int:
        """Largest base whose ``2*base + delta_mask`` still fits the exponent."""

        return (self.exp_mask - self.delta_mask) // 2

    @property
    def int_dtype(self) -> torch.dtype:
        return torch.int32 if self.total_bits == 32 else torch.int64


def check_shape(spec: NFXSpec, n: int, k: int) -> None:
    if n <= 0 or k <= 0 or k % GROUP:
        raise ValueError(f"{spec.name} needs a positive 2-D matrix with K % {GROUP} == 0, got N={n}, K={k}")


def _pack_fixed(values: torch.Tensor, width: int) -> torch.Tensor:
    """Pack ``[..., count]`` integers of ``width`` bits each into ``uint8``.

    The count and width must make a byte-aligned group; callers guarantee it.
    """

    np = None
    if values.device.type == "cpu":
        try:
            import numpy as np
        except ImportError:
            # The Torch implementation below also supports installations without NumPy.
            pass

    if np is not None:
        # The wire takes each field MSB first, then places successive bits LSB
        # first in each byte. NumPy's byte packing avoids an int64 per bit.
        nbytes = next(size for size in (1, 2, 4, 8) if width <= size * 8)
        words = np.asarray(values.numpy(), dtype=f">u{nbytes}", order="C")
        octets = words.view(np.uint8).reshape(*words.shape, nbytes)
        bits = np.unpackbits(octets, axis=-1)[..., -width:]
        stream = bits.reshape(*words.shape[:-1], words.shape[-1] * width)
        return torch.from_numpy(np.packbits(stream, axis=-1, bitorder="little"))

    shape = values.shape[:-1]
    count = values.shape[-1]
    shifts = torch.arange(width - 1, -1, -1, device=values.device, dtype=torch.int64)
    bits = ((values.unsqueeze(-1) >> shifts) & 1).to(torch.uint8)
    bits = bits.reshape(*shape, count * width)
    weights = torch.tensor(_PACK_WEIGHTS, device=values.device, dtype=torch.int64)
    packed = (bits.reshape(*shape, -1, 8).to(torch.int64) * weights).sum(-1)
    return packed.to(torch.uint8)


def _unpack_fixed(packed: torch.Tensor, width: int, dtype: torch.dtype) -> torch.Tensor:
    """Read eight MSB-first fields from the stream's LSB-first bytes."""
    # Reverse bits within each byte. Assemble at most seven bytes per field,
    # without expanding each individual mantissa bit into a separate tensor element.
    rev = ((packed >> 1) & 0x55) | ((packed & 0x55) << 1)
    rev = ((rev >> 2) & 0x33) | ((rev & 0x33) << 2)
    rev = (rev >> 4) | (rev << 4)
    offsets = torch.arange(GROUP, device=packed.device) * width
    first, skip = offsets // 8, offsets % 8
    # A group has eight fields, hence exactly 'width' bytes. For a field
    # ending at the last byte, the shift below discards any clamped padding.
    nbytes = (width + max(i * width % 8 for i in range(GROUP)) + 7) // 8
    value = rev[..., first].to(dtype)
    for j in range(1, nbytes):
        value.bitwise_left_shift_(8).bitwise_or_(rev[..., (first + j).clamp_max(width - 1)])
    return value.bitwise_right_shift_((8 * nbytes - width - skip).to(dtype)).bitwise_and_((1 << width) - 1)


def _exponent_range(groups: torch.Tensor, spec: NFXSpec) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    exponent = (groups >> spec.mantissa_bits) & spec.exp_mask
    sign = groups >> (spec.total_bits - 1)
    return exponent.amin(-1), exponent.amax(-1), (sign == 0).all(-1)


def escape_counts_all_bases(groups: torch.Tensor, spec: NFXSpec) -> torch.Tensor:
    """Escaped-group count for every exponent base in ``[0, max_exp_base]``."""

    emin, emax, positive = _exponent_range(groups, spec)
    width = spec.max_exp_base + 2
    low = ((emax - spec.delta_mask + 1) // 2).clamp(min=0)
    high = (emin // 2).clamp(max=spec.max_exp_base)
    fits = low <= high
    sentinel = positive & ((emin >> 1) == (emax >> 1)) & ((emin >> 1) <= spec.max_exp_base)

    def hist(index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.bincount(index[mask], minlength=width)

    ok = (hist(low, fits) - hist(high + 1, fits)).cumsum(0)[: spec.max_exp_base + 1]
    ok -= hist(emin >> 1, sentinel)[: spec.max_exp_base + 1]
    return groups.shape[0] - ok


def choose_exp_base(groups: torch.Tensor, spec: NFXSpec) -> int:
    """Base minimizing escapes; ties go to the smallest base."""

    return int(escape_counts_all_bases(groups, spec).argmin())


def _chunks(numel: int, size: int):
    for start in range(0, numel, size):
        yield slice(start, min(start + size, numel))


def validate_escape_indices(packed: torch.Tensor, limit: int, spec: NFXSpec) -> None:
    """Reject corrupt group indices with bounded scratch and one device readback."""
    groups = packed.reshape(-1, spec.group_bytes)
    meta_bytes = GROUP * (1 + spec.delta_bits) // 8
    invalid = torch.zeros((), dtype=torch.bool, device=groups.device)
    for rows in groups.split(1 << 15):
        escaped = (rows[:, :meta_bytes] == 0).all(dim=1)
        index = rows[:, meta_bytes + 3].long()
        for byte in range(meta_bytes + 2, meta_bytes - 1, -1):
            index.bitwise_left_shift_(8).bitwise_or_(rows[:, byte])
        invalid.logical_or_((escaped & (index >= limit)).any())
    if invalid.item():
        raise ValueError("escape index out of range")


def encode_matrix(
    w: torch.Tensor,
    spec: NFXSpec,
    exp_base: int | None = None,
    *,
    chunk_groups: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode a ``[N, K]`` matrix to ``(packed, escapes, exp_base)``.

    ``packed`` is ``uint8 [N, K // 8 * group_bytes]``.  ``escapes`` is
    ``int32/int64 [E, 8]`` holding the raw bit patterns of escaped groups.
    """

    if w.dim() != 2:
        raise ValueError(f"{spec.name} expects a 2-D matrix, got shape {tuple(w.shape)}")
    n, k = w.shape
    check_shape(spec, n, k)
    if chunk_groups < 1:
        raise ValueError("chunk_groups must be positive")
    if w.dtype != spec.dtype:
        raise TypeError(f"{spec.name} encodes {spec.dtype}, got {w.dtype}")
    groups = w.contiguous().view(spec.int_dtype).reshape(-1, GROUP)
    if exp_base is None:
        counts = torch.zeros(spec.max_exp_base + 1, dtype=torch.int64, device=w.device)
        for chunk in _chunks(groups.shape[0], chunk_groups):
            counts += escape_counts_all_bases(groups[chunk].to(torch.int64), spec)
        exp_base = int(counts.argmin())
    if not 0 <= exp_base <= spec.max_exp_base:
        raise ValueError(f"exp_base must be in [0, {spec.max_exp_base}], got {exp_base}")

    meta_bytes = GROUP * (1 + spec.delta_bits) // 8
    packed = torch.empty((groups.shape[0], spec.group_bytes), dtype=torch.uint8, device=w.device)
    escape_rows: list[torch.Tensor] = []
    next_index = 0
    for chunk in _chunks(groups.shape[0], chunk_groups):
        bits = groups[chunk].to(torch.int64)
        sign = (bits >> (spec.total_bits - 1)) & 1
        offset = ((bits >> spec.mantissa_bits) & spec.exp_mask) - 2 * exp_base
        meta = (sign << spec.delta_bits) | offset
        rows = packed[chunk]
        in_window = ((offset >= 0) & (offset <= spec.delta_mask)).all(-1)
        escaped = (~in_window | (meta == 0).all(-1)).nonzero().flatten()
        # Every byte of an escaped row is written by the escape record below.
        if escaped.numel() != rows.shape[0]:
            rows[:, :meta_bytes] = _pack_fixed(meta, 1 + spec.delta_bits)
            rows[:, meta_bytes:] = _pack_fixed(bits & spec.mantissa_mask, spec.mantissa_bits)
        if escaped.numel():
            end = next_index + escaped.numel()
            if end > 2**32:
                raise ValueError("NFXX escape table exceeds the 32-bit group index")
            escape_rows.append(groups[chunk][escaped])
            indices = torch.arange(next_index, end, dtype=torch.int64, device=w.device)
            rows[escaped] = 0
            for byte in range(4):
                rows[escaped, meta_bytes + byte] = (indices >> (8 * byte)).to(torch.uint8)
            next_index = end

    escapes = (
        torch.cat(escape_rows, 0).contiguous()
        if escape_rows
        else torch.empty((0, GROUP), dtype=spec.int_dtype, device=w.device)
    )
    return packed.reshape(n, k // GROUP * spec.group_bytes), escapes, exp_base


def decode_matrix(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    spec: NFXSpec,
    n: int | None = None,
    k: int | None = None,
    *,
    chunk_groups: int = 8192,
) -> torch.Tensor:
    """Decode ``packed``/``escapes`` back to the exact ``[N, K]`` matrix."""

    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise TypeError("packed must be a 2-D uint8 tensor")
    n = packed.shape[0] if n is None else n
    k = packed.shape[1] * GROUP // spec.group_bytes if k is None else k
    check_shape(spec, n, k)
    if packed.numel() != n * (k // GROUP) * spec.group_bytes:
        raise ValueError(f"packed has {packed.numel()} bytes, expected {n * (k // GROUP) * spec.group_bytes}")
    if not 0 <= exp_base <= spec.max_exp_base:
        raise ValueError(f"exp_base must be in [0, {spec.max_exp_base}], got {exp_base}")
    if escapes.dim() != 2 or escapes.shape[1] != GROUP:
        raise TypeError(f"escapes must be [E, {GROUP}], got {tuple(escapes.shape)}")

    if chunk_groups < 1:
        raise ValueError("chunk_groups must be positive")
    meta_bytes = GROUP * (1 + spec.delta_bits) // 8
    rows = packed.reshape(-1, spec.group_bytes)
    table = escapes.to(device=packed.device, dtype=spec.int_dtype)
    result = torch.empty((len(rows), GROUP), dtype=spec.int_dtype, device=packed.device)
    for chunk in _chunks(len(rows), chunk_groups):
        group = rows[chunk]
        header = group[:, :meta_bytes]
        meta = _unpack_fixed(header, 1 + spec.delta_bits, spec.int_dtype)
        bits = _unpack_fixed(group[:, meta_bytes:], spec.mantissa_bits, spec.int_dtype)
        bits.bitwise_or_(((meta & spec.delta_mask) + 2 * exp_base) << spec.mantissa_bits)
        bits.bitwise_or_((meta >> spec.delta_bits) << (spec.total_bits - 1))
        escaped = (header == 0).all(-1)
        if bool(escaped.any()):
            index_bytes = group[escaped][:, meta_bytes:meta_bytes + 4]
            indices = index_bytes[:, 3].long()
            for byte in (2, 1, 0):
                indices.bitwise_left_shift_(8).bitwise_or_(index_bytes[:, byte])
            if int(indices.max()) >= len(table):
                raise ValueError("escape index out of range")
            bits[escaped] = table[indices]
        result[chunk] = bits
    return result.view(spec.dtype).reshape(n, k)


def storage_bytes(packed: torch.Tensor, escapes: torch.Tensor, spec: NFXSpec) -> int:
    """Count the main stream and escapes in bytes, excluding metadata."""

    return packed.numel() + escapes.numel() * (spec.total_bits // 8)
