# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 AlpinDale and the nf12 contributors
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from the nf12 reference implementation
# (https://github.com/dphnAI/nf12) by AlpinDale and the nf12 contributors.
"""Pure-Torch NF12 codec and inference reference.

NF12 (NyoomFloat12) is a lossless 12-bit encoding of BF16 weights from
"NyoomFloat12: Accelerating LLM Inference via Lossless 12-bit Weight
Compression" by Liberman, Fang, Zhang, Dao, and Fu (Together AI, 2026).

This module is a Torch port of the reference implementation published at
https://github.com/dphnAI/nf12 by AlpinDale. It implements the tiled layout
used by the vendored CUDA kernels in
``gptqmodel_ext/nf12``. Encoding is bit-exact: ``decode(encode(w))`` equals
``w`` for every BF16 input, including signed zero, subnormals, Inf, and NaN
payloads.

The layout is described by ``gptqmodel_ext/nf12/README.md``. A group is eight
BF16 slots that decode into the four ``A`` fragments of one lane of
``mma.sync.aligned.m16n8k16``.
"""

from __future__ import annotations

import torch


MAX_EXP_BASE = 120
NUM_EXP_BASES = MAX_EXP_BASE + 1
SUPER_ATOM_BYTES = 1536
SUPER_ATOM_BYTES_BF16T = 2048

# [N, K] -> [nb, rh, g, kb, j, ch, t, p] where
#   row = 16*nb + 8*rh + g, col = 64*kb + 16*j + 8*ch + 2*t + p.
# SPEC 4.1: lane l = 4*g + t and slot s = 4*ch + 2*rh + p.
_TO_GROUPS = (0, 3, 4, 2, 6, 5, 1, 7)
_FROM_GROUPS = tuple(_TO_GROUPS.index(dim) for dim in range(8))


def check_shape(n: int, k: int) -> None:
    """Validate the NF12 matrix constraints."""

    if n <= 0 or k <= 0 or n % 16 or k % 64:
        raise ValueError(f"NF12 needs N % 16 == 0 and K % 64 == 0, got N={n}, K={k}")


def to_groups(w: torch.Tensor) -> torch.Tensor:
    """Return ``[N*K/8, 8]`` slot values in flat-group-id order."""

    if w.dim() != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {tuple(w.shape)}")
    n, k = w.shape
    check_shape(n, k)
    view = w.reshape(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(_TO_GROUPS)
    return view.reshape(-1, 8)


def from_groups(groups: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of :func:`to_groups`."""

    check_shape(n, k)
    view = groups.reshape(n // 16, k // 64, 4, 8, 4, 2, 2, 2).permute(_FROM_GROUPS)
    return view.reshape(n, k)


def _as_int16(w: torch.Tensor) -> torch.Tensor:
    if w.dtype != torch.bfloat16:
        raise TypeError(f"expected bfloat16, got {w.dtype}")
    # A contiguous lazy negative view still requires sign resolution before reinterpreting its bits.
    return w.contiguous().resolve_neg().view(torch.int16)


def _exp_range(gbits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per group: (min exponent, max exponent, all signs positive)."""

    exponent = (gbits >> 7).bitwise_and_(0xFF)
    return exponent.amin(1).int(), exponent.amax(1).int(), (gbits >= 0).all(1)


def _escape_counts_from_bits(gbits: torch.Tensor) -> torch.Tensor:
    """Escaped-group count for every exponent base in ``[0, 120]``."""

    emin, emax, positive = _exp_range(gbits)
    low = ((emax - 14) // 2).clamp(min=0)
    high = (emin // 2).clamp(max=MAX_EXP_BASE)
    fits = low <= high
    sentinel = positive & ((emin >> 1) == (emax >> 1)) & ((emin >> 1) <= MAX_EXP_BASE)
    width = NUM_EXP_BASES + 1

    def hist(index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return torch.bincount(index[mask], minlength=width)

    ok = (hist(low, fits) - hist(high + 1, fits)).cumsum(0)[:NUM_EXP_BASES]
    ok -= hist(emin >> 1, sentinel)[:NUM_EXP_BASES]
    return gbits.shape[0] - ok


def _choose_base_from_bits(gbits: torch.Tensor) -> int:
    # argmin returns the first minimum, which is the smallest base.
    return int(_escape_counts_from_bits(gbits).argmin())


def escape_counts_all_bases(w: torch.Tensor) -> torch.Tensor:
    """Escaped-group count for every exponent base in ``[0, 120]``."""

    return _escape_counts_from_bits(to_groups(_as_int16(w)))


def choose_exp_base(w: torch.Tensor) -> int:
    """Return the base minimizing escaped groups, ties to the smallest base."""

    return _choose_base_from_bits(to_groups(_as_int16(w)))


def _pack_group_bytes(
    gbits: torch.Tensor, exp_base: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prepared groups to ``(uint8 [G, 12], int16 [E, 8])``."""

    if not 0 <= exp_base <= MAX_EXP_BASE:
        raise ValueError(f"exp_base must be in [0, {MAX_EXP_BASE}], got {exp_base}")
    # Reuse the private exponent scratch through window and metadata encoding.
    offset = (gbits >> 7).bitwise_and_(0xFF).sub_(2 * exp_base)
    in_window = ((offset >= 0) & (offset <= 15)).all(1)
    offset_hi = offset.bitwise_right_shift_(1).bitwise_and_(7)
    # Gather signs straight into their metadata positions. Mask out the
    # signed shift extension before merging the other three fields.
    meta = (gbits[:, 0::2] >> 8).bitwise_and_(0x80)
    meta.bitwise_or_((gbits[:, 1::2] >> 9).bitwise_and_(0x40))
    meta.bitwise_or_(offset_hi[:, 1::2] << 3)
    meta.bitwise_or_(offset_hi[:, 0::2])
    escaped = ~in_window | (meta == 0).all(1)
    del offset, offset_hi
    # Narrow directly into the byte stream. Integer copy retains the low byte.
    out = torch.empty((gbits.shape[0], 12), dtype=torch.uint8, device=gbits.device)
    out[:, :4].copy_(meta)
    out[:, 4:].copy_(gbits)

    escape_ids = escaped.nonzero().squeeze(1)
    del in_window, meta, escaped
    index = torch.arange(escape_ids.numel(), device=gbits.device, dtype=torch.int64)
    escape_row = torch.zeros(escape_ids.numel(), 12, dtype=out.dtype, device=gbits.device)
    # Emit little-endian IDs a byte at a time, reusing the private counter
    # instead of materializing four INT64 shifts per escape.
    escape_row[:, 4].copy_(index)
    for column in range(5, 8):
        escape_row[:, column].copy_(index.bitwise_right_shift_(8))
    out[escape_ids] = escape_row
    del index, escape_row
    return out, gbits[escape_ids].contiguous()


def group_bytes(w: torch.Tensor, exp_base: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode every group to ``(uint8 [G, 12], int16 [E, 8])``."""

    return _pack_group_bytes(to_groups(_as_int16(w)), exp_base)


def encode(
    w: torch.Tensor, exp_base: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Encode a BF16 ``[N, K]`` matrix to ``(packed, escapes, exp_base)``."""

    if w.dim() != 2:
        raise ValueError(f"NF12 expects a 2-D matrix, got shape {tuple(w.shape)}")
    n, k = w.shape
    check_shape(n, k)
    if w.dtype != torch.bfloat16:
        raise TypeError(f"NF12 encodes bfloat16 weights, got {w.dtype}")
    # _as_int16 normalizes strides. Let its copy die after grouping.
    # Exponent selection and byte packing share one permutation of the weight.
    gbits = to_groups(_as_int16(w))
    if exp_base is None:
        exp_base = _choose_base_from_bits(gbits)
    groups, escapes = _pack_group_bytes(gbits, exp_base)
    del gbits
    super_atom = groups.view(-1, 4, 32, 12)  # [super-atom, atom j, lane, 12]
    # Plane 0: lane l holds M of atoms 0..3 at 16l + 4j.
    plane0 = super_atom[..., :4].permute(0, 2, 1, 3).reshape(-1, 1, 512)
    # Planes 1, 2: lane l holds (L0, L1) of atoms 2p..2p+1 at 16l + 8(j - 2p).
    planes12 = (
        super_atom[..., 4:]
        .reshape(-1, 2, 2, 32, 8)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1, 2, 512)
    )
    packed = torch.cat([plane0, planes12], dim=1).reshape(n, k * 3 // 2)
    return packed, escapes, exp_base


def decode(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    n: int | None = None,
    k: int | None = None,
) -> torch.Tensor:
    """Decode NF12 tiled bytes back to the exact BF16 ``[N, K]`` matrix."""

    from gptqmodel_torch.compile_state import dynamo_is_compiling

    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise TypeError("packed must be a 2-D uint8 tensor")
    n = packed.shape[0] if n is None else n
    k = packed.shape[1] * 2 // 3 if k is None else k
    check_shape(n, k)
    if packed.numel() != n * k * 3 // 2:
        raise ValueError(f"packed has {packed.numel()} bytes, expected {n * k * 3 // 2}")
    if not 0 <= exp_base <= MAX_EXP_BASE:
        raise ValueError(f"exp_base must be in [0, {MAX_EXP_BASE}], got {exp_base}")
    # The byte planes stay uint8: widening the whole packed tensor to int32
    # copies 4x its size for no arithmetic benefit (#8656). Only the recovered
    # exponent byte needs int16 so the BF16 sign bit survives the shift.
    super_atom = packed.reshape(-1, 3, 512)
    meta = super_atom[:, 0].reshape(-1, 32, 4, 4).permute(0, 2, 1, 3).reshape(-1, 4)
    low = (
        super_atom[:, 1:]
        .reshape(-1, 2, 32, 2, 8)
        .permute(0, 1, 3, 2, 4)
        .reshape(-1, 8)
    )

    meta16 = meta.to(torch.int16)
    high = torch.empty_like(low)
    high[:, 0::2] = (meta16 & 0x87) + exp_base
    high[:, 1::2] = (((meta16 << 1) & 0x80) | ((meta16 >> 3) & 0x07)) + exp_base
    # Reuse the widened high bytes as the result. The uint8 low plane
    # promotes to int16 inside the OR without a second widened buffer.
    del meta16
    values = high.to(torch.int16).bitwise_left_shift_(8).bitwise_or_(low)
    del high

    escaped = (meta == 0).all(1)
    if escapes.dim() != 2 or escapes.shape[1] != 8 or escapes.dtype != torch.int16:
        raise TypeError("escapes must be int16 [E, 8]")
    if dynamo_is_compiling():
        # ``bool(escaped.any())`` and ``int(index.max())`` are data-dependent
        # host reads, so a traced graph cannot branch on them. The escaped rows
        # are instead selected with a static-shape gather: every group gets a
        # (clamped) escape row and ``where`` keeps it only where the mask is
        # set. ``post_init()`` already validated the indices against the table,
        # so the clamp never hides a corrupt checkpoint in normal loading.
        if escapes.shape[0] > 0:
            fields = low[:, :4].to(torch.int64)
            index = fields[:, 0] | (fields[:, 1] << 8) | (fields[:, 2] << 16) | (fields[:, 3] << 24)
            safe_index = index.clamp(0, escapes.shape[0] - 1).to(torch.int64)
            replacement = escapes.to(values.device)[safe_index]
            values = torch.where(escaped.unsqueeze(1), replacement, values)
    elif bool(escaped.any()):
        fields = low[escaped, :4].to(torch.int64)
        index = fields[:, 0] | (fields[:, 1] << 8) | (fields[:, 2] << 16) | (fields[:, 3] << 24)
        if int(index.max()) >= escapes.shape[0]:
            raise ValueError("escape index out of range")
        values[escaped] = escapes.to(values.device)[index.to(torch.int64)]
    return from_groups(values, n, k).contiguous().view(torch.bfloat16)


def rowmajor_pack_cpu(packed: torch.Tensor, escapes: torch.Tensor, exp_base: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert CPU canonical NF12 to the CUDA/HIP embedding-only row-major ABI.

    Each 64-column block has 32 meta bytes followed by 64 low bytes. Split
    canonical escapes retain indexes ``2*i + row_half``. Collision records
    follow in canonical tile, lane, atom, and row-half order, as in
    ``gptqmodel_ext/nf12/csrc/common/rowmajor_pack.cuh``.
    """
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.device.type != "cpu":
        raise TypeError("CPU row-major NF12 expects canonical uint8 [N, 3K/2]")
    if escapes.dtype != torch.int16 or escapes.ndim != 2 or escapes.shape[1] != 8 or escapes.device.type != "cpu":
        raise TypeError("CPU row-major NF12 expects canonical int16 [E, 8] escapes")
    if not 0 <= exp_base <= MAX_EXP_BASE:
        raise ValueError(f"exp_base must be in [0, {MAX_EXP_BASE}], got {exp_base}")
    n, width = packed.shape
    k = width * 2 // 3
    check_shape(n, k)
    if width != k * 3 // 2:
        raise ValueError("Canonical NF12 row width does not match K")

    k_blocks = k // 64
    result = torch.empty_like(packed, memory_format=torch.contiguous_format)
    split = escapes.reshape(-1, 2, 2, 2).transpose(1, 2).reshape(-1, 4)
    parts = [split]
    offset = len(split)
    for start in range(0, n, 512):
        slab = packed[start : start + 512]
        blocks = slab.reshape(-1, k_blocks, 3, 512)
        meta = blocks[:, :, 0].reshape(-1, k_blocks, 32, 4, 4)
        low = blocks[:, :, 1:].reshape(-1, k_blocks, 2, 32, 2, 8).permute(0, 1, 3, 2, 4, 5)
        low = low.reshape(-1, k_blocks, 32, 4, 8)
        selected = meta.unflatten(-1, (2, 2)).transpose(-2, -1)
        row_lows = low.unflatten(-1, (2, 2, 2)).transpose(-3, -2).flatten(-2).contiguous()
        row_words = row_lows.view(torch.int32).squeeze(-1)

        escaped = (meta == 0).all(-1)
        collision = (selected == 0).all(-1) & ~escaped.unsqueeze(-1)
        collision_values = row_lows[collision].to(torch.int16) | (exp_base << 8)
        end = offset + len(collision_values)
        if end > 2**32:
            raise ValueError("Row-major NF12 escape index exceeds uint32 capacity")
        old_ids = low[..., :4].contiguous().view(torch.int32).squeeze(-1)[escaped].to(torch.int64) & 0xffffffff
        if len(old_ids) and int(old_ids.max()) >= len(escapes):
            raise ValueError("Canonical NF12 escape index out of range")
        row_words[escaped] = (old_ids[:, None] * 2 + torch.arange(2)).to(torch.int32)
        row_words[collision] = torch.arange(offset, end, dtype=torch.int64).to(torch.int32)
        parts.append(collision_values)
        offset = end

        # [super-row, K block, lane=4*row+group, atom, row-half, metadata/low bytes]
        # -> [logical row, K block, group=4*atom+group, metadata/low bytes]
        order = (0, 5, 2, 1, 4, 3, 6)
        # View the destination in lane order so neither permuted plane nor
        # their concatenation needs a contiguous slab-sized temporary.
        metas = selected.unflatten(2, (8, 4)).permute(order)
        lows = row_lows.unflatten(2, (8, 4)).permute(order)
        dest = result[start : start + len(slab)].view(len(slab), k_blocks, 96)
        dest[..., :32].view_as(metas).copy_(metas)
        dest[..., 32:].view_as(lows).copy_(lows)
        # Release low-byte scratch and masks before preparing the next slab.
        del lows, row_words, row_lows, low, escaped, collision, old_ids
    return result, torch.cat(parts)


def pack_bf16t(w: torch.Tensor) -> torch.Tensor:
    """Return the uncompressed BF16-tiled twin layout as uint8 ``[N, 2K]``."""

    n, k = w.shape
    check_shape(n, k)
    groups = to_groups(_as_int16(w)).contiguous()
    return groups.view(torch.uint8).reshape(n, 2 * k)


def unpack_bf16t(packed: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_bf16t`."""

    if packed.dtype != torch.uint8:
        raise TypeError("packed must be uint8")
    groups = packed.contiguous().view(-1, 16).view(torch.int16)
    return from_groups(groups, n, k).contiguous().view(torch.bfloat16)


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32-accumulated ``x @ weight.T (+ bias)`` rounded once to BF16.

    This is the oracle, not the tiled kernel: accumulation order differs from
    the CUDA kernels, so use a relative tolerance when comparing.
    """

    y = x.float() @ weight.float().T
    if bias is not None:
        y = y + bias.float()
    return y.to(torch.bfloat16)


def encode_weight(
    weight: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    exp_base: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Cast a 2-D weight to BF16 and encode it.

    The BF16 cast is the only lossy step in NF12 quantization; the encode
    itself is bit-exact.
    """

    if weight.dim() != 2:
        raise ValueError(f"NF12 expects a 2-D weight, got shape {tuple(weight.shape)}")
    matrix = weight.detach().to(device="cpu", dtype=dtype).contiguous()
    return encode(matrix, exp_base=exp_base)


__all__ = [
    "MAX_EXP_BASE",
    "SUPER_ATOM_BYTES",
    "SUPER_ATOM_BYTES_BF16T",
    "check_shape",
    "to_groups",
    "from_groups",
    "escape_counts_all_bases",
    "choose_exp_base",
    "group_bytes",
    "encode",
    "decode",
    "rowmajor_pack_cpu",
    "pack_bf16t",
    "unpack_bf16t",
    "linear",
    "encode_weight",
]
