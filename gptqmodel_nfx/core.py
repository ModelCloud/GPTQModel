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


def _as_bits(spec: NFXSpec, w: torch.Tensor) -> torch.Tensor:
    if w.dtype != spec.dtype:
        raise TypeError(f"{spec.name} encodes {spec.dtype}, got {w.dtype}")
    if spec.total_bits == 32:
        return w.contiguous().view(torch.int32).to(torch.int64)
    return w.contiguous().view(torch.int64)


def _from_bits(spec: NFXSpec, bits: torch.Tensor) -> torch.Tensor:
    if spec.total_bits == 32:
        return bits.to(torch.int32).view(torch.float32)
    return bits.to(torch.int64).view(torch.float64)


def _group_view(bits: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return bits.reshape(n, k // GROUP, GROUP)


def _ungroup_view(groups: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return groups.reshape(n, k)


def _pack_fixed(values: torch.Tensor, width: int) -> torch.Tensor:
    """Pack ``[..., count]`` integers of ``width`` bits each into ``uint8``.

    The count and width must make a byte-aligned group; callers guarantee it.
    """

    shape = values.shape[:-1]
    count = values.shape[-1]
    shifts = torch.arange(width - 1, -1, -1, device=values.device, dtype=torch.int64)
    bits = ((values.unsqueeze(-1) >> shifts) & 1).to(torch.uint8)
    bits = bits.reshape(*shape, count * width)
    weights = torch.tensor(_PACK_WEIGHTS, device=values.device, dtype=torch.int64)
    packed = (bits.reshape(*shape, -1, 8).to(torch.int64) * weights).sum(-1)
    return packed.to(torch.uint8)


def _unpack_fixed(packed: torch.Tensor, width: int) -> torch.Tensor:
    """Inverse of :func:`_pack_fixed`; returns ``[..., 8]`` int64 values."""

    shape = packed.shape[:-1]
    count = GROUP
    bytes_ = packed.to(torch.int64).unsqueeze(-1)
    shifts = torch.arange(8, device=packed.device, dtype=torch.int64)
    bits = ((bytes_ >> shifts) & 1).reshape(*shape, count * width)
    bits = bits.reshape(*shape, count, width)
    weights = torch.arange(width - 1, -1, -1, device=packed.device, dtype=torch.int64)
    return ((bits << weights) & ((1 << width) - 1)).sum(-1)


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


def encode_matrix(
    w: torch.Tensor,
    spec: NFXSpec,
    exp_base: int | None = None,
    *,
    chunk_groups: int = 1 << 18,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode a ``[N, K]`` matrix to ``(packed, escapes, exp_base)``.

    ``packed`` is ``uint8 [N, K // 8 * group_bytes]``.  ``escapes`` is
    ``int32/int64 [E, 8]`` holding the raw bit patterns of escaped groups.
    """

    if w.dim() != 2:
        raise ValueError(f"{spec.name} expects a 2-D matrix, got shape {tuple(w.shape)}")
    n, k = w.shape
    check_shape(spec, n, k)
    bits = _as_bits(spec, w)
    groups = _group_view(bits, n, k).reshape(-1, GROUP)
    if exp_base is None:
        exp_base = choose_exp_base(groups, spec)
    if not 0 <= exp_base <= spec.max_exp_base:
        raise ValueError(f"exp_base must be in [0, {spec.max_exp_base}], got {exp_base}")

    sign = (groups >> (spec.total_bits - 1)) & 1
    exponent = (groups >> spec.mantissa_bits) & spec.exp_mask
    mantissa = groups & spec.mantissa_mask
    offset = exponent - 2 * exp_base
    in_window = ((offset >= 0) & (offset <= spec.delta_mask)).all(-1)
    meta = (sign << spec.delta_bits) | offset
    escaped = ~in_window | (meta == 0).all(-1)

    meta_bytes = GROUP * (1 + spec.delta_bits) // 8
    packed = torch.empty((groups.shape[0], spec.group_bytes), dtype=torch.uint8, device=w.device)
    escape_rows: list[torch.Tensor] = []
    escaped_ids = escaped.nonzero().squeeze(1)
    escape_index = torch.full((groups.shape[0],), -1, dtype=torch.int64, device=w.device)
    if escaped_ids.numel():
        if escaped_ids.numel() > 2**32:
            raise ValueError("NFXX escape table exceeds the 32-bit group index")
        escape_index[escaped_ids] = torch.arange(escaped_ids.numel(), device=w.device)
        escape_rows.append(groups[escaped_ids].to(spec.int_dtype))

    meta = meta.to(torch.int64)
    mantissa = mantissa.to(torch.int64)
    for chunk in _chunks(groups.shape[0], chunk_groups):
        packed[chunk, :meta_bytes] = _pack_fixed(meta[chunk], 1 + spec.delta_bits)
        packed[chunk, meta_bytes:] = _pack_fixed(mantissa[chunk], spec.mantissa_bits)
    if escaped_ids.numel():
        idx = escape_index[escaped_ids].to(torch.int64)
        packed[escaped_ids] = 0
        packed[escaped_ids, meta_bytes + 0] = (idx & 0xFF).to(torch.uint8)
        packed[escaped_ids, meta_bytes + 1] = ((idx >> 8) & 0xFF).to(torch.uint8)
        packed[escaped_ids, meta_bytes + 2] = ((idx >> 16) & 0xFF).to(torch.uint8)
        packed[escaped_ids, meta_bytes + 3] = ((idx >> 24) & 0xFF).to(torch.uint8)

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
    chunk_groups: int = 1 << 18,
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

    meta_bytes = GROUP * (1 + spec.delta_bits) // 8
    rows = packed.reshape(-1, spec.group_bytes)
    meta = torch.empty((rows.shape[0], GROUP), dtype=torch.int64, device=packed.device)
    mantissa = torch.empty((rows.shape[0], GROUP), dtype=torch.int64, device=packed.device)
    for chunk in _chunks(rows.shape[0], chunk_groups):
        meta[chunk] = _unpack_fixed(rows[chunk, :meta_bytes], 1 + spec.delta_bits)
        mantissa[chunk] = _unpack_fixed(rows[chunk, meta_bytes:], spec.mantissa_bits)

    sign = meta >> spec.delta_bits
    offset = meta & spec.delta_mask
    exponent = offset + 2 * exp_base
    bits = (sign << (spec.total_bits - 1)) | (exponent << spec.mantissa_bits) | mantissa

    escaped = (meta == 0).all(-1)
    if bool(escaped.any()):
        idx = (
            rows[:, meta_bytes + 0].to(torch.int64)
            | (rows[:, meta_bytes + 1].to(torch.int64) << 8)
            | (rows[:, meta_bytes + 2].to(torch.int64) << 16)
            | (rows[:, meta_bytes + 3].to(torch.int64) << 24)
        )
        escaped_idx = idx[escaped]
        if int(escaped_idx.max()) >= escapes.shape[0]:
            raise ValueError("escape index out of range")
        bits[escaped] = escapes.to(device=bits.device, dtype=bits.dtype)[escaped_idx]

    return _ungroup_view(_from_bits(spec, bits), n, k).contiguous()


def storage_bytes(packed: torch.Tensor, escapes: torch.Tensor, spec: NFXSpec) -> int:
    """Total bytes held by a packed matrix, excluding the one-byte base."""

    return packed.numel() + escapes.numel() * (spec.total_bits // 8) + 1
