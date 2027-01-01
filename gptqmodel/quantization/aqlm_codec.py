# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed layout and explicit decoder for AQLM additive vector quantization.

The layout mirrors the published Hugging Face AQLM container: ``codebooks`` has
shape ``[M, K, 1, g]``, ``codes`` has shape ``[O, J, M]`` and stores the
unsigned ``B``-bit indices in the smallest signed integer container, and
``scales`` has shape ``[O, 1, 1, 1]``. The optional paired layout stores two
12-bit indices per group in ``uint8`` codes with shape ``[O, J, 3]``. An
inference layer should decode only a bounded output-row tile and release it
before the next tile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch


AQLM_CODE_LAYOUT_SIGNED = "signed"
AQLM_CODE_LAYOUT_PAIRED12 = "paired12-v1"
AQLM_CODE_LAYOUTS: Tuple[str, ...] = (
    AQLM_CODE_LAYOUT_SIGNED,
    AQLM_CODE_LAYOUT_PAIRED12,
)
SUPPORTED_CODEBOOK_BITS: Tuple[int, ...] = (8, 12, 16)
_DECODE_TILE_VALUES = 1 << 20


@dataclass
class AQLMQuantResult:
    """Checkpoint payload produced by :class:`gptqmodel.quantization.aqlm.AQLM`."""

    codebooks: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    quantized_weight: Optional[torch.Tensor] = None
    stats: Dict[str, Any] = field(default_factory=dict)


def _validate_bits(bits: int) -> int:
    if type(bits) is not int or bits not in SUPPORTED_CODEBOOK_BITS:
        raise ValueError(f"AQLM codebook bits must be one of {SUPPORTED_CODEBOOK_BITS}, got {bits!r}.")
    return bits


def validate_code_layout(
    layout_version: str,
    bits: Optional[int] = None,
    num_codebooks: Optional[int] = None,
) -> str:
    """Validate a checkpoint code layout and its recipe constraints.

    ``signed`` is the published Hugging Face container layout.  ``paired12-v1``
    stores two 12-bit indices in three bytes (little-endian 24-bit group value:
    codebook 0 in the low 12 bits, codebook 1 in the high 12 bits) and is
    restricted to the ``2 x 12`` recipe. When supplied, ``bits`` must be a
    supported built-in integer.
    """
    if not isinstance(layout_version, str):
        raise TypeError(f"AQLM code layout must be a string, got {type(layout_version).__name__}.")
    if layout_version not in AQLM_CODE_LAYOUTS:
        raise ValueError(
            f"AQLM code layout must be one of {AQLM_CODE_LAYOUTS}, got {layout_version!r}."
        )
    if bits is not None:
        _validate_bits(bits)
    if layout_version == AQLM_CODE_LAYOUT_PAIRED12:
        if bits is not None and bits != 12:
            raise ValueError(
                f"AQLM paired12-v1 layout requires 12-bit codebooks, got bits={bits}."
            )
        if num_codebooks is not None and num_codebooks != 2:
            raise ValueError(
                "AQLM paired12-v1 layout requires exactly two codebooks, "
                f"got num_codebooks={num_codebooks}."
            )
    return layout_version


def codebook_size_for_bits(bits: int) -> int:
    """Return ``K = 2**bits`` after validating the supported widths."""
    return 1 << _validate_bits(bits)


def codebook_bits_for_size(codebook_size: int) -> int:
    """Return the supported bit width for a power-of-two codebook size."""
    if isinstance(codebook_size, bool) or not isinstance(codebook_size, int) or codebook_size < 2:
        raise ValueError(f"AQLM codebook size must be a power of two >= 2, got {codebook_size!r}.")
    if codebook_size & (codebook_size - 1):
        raise ValueError(f"AQLM codebook size must be a power of two, got {codebook_size}.")
    bits = codebook_size.bit_length() - 1
    if bits not in SUPPORTED_CODEBOOK_BITS:
        raise ValueError(
            f"AQLM codebook size {codebook_size} implies {bits} bits; supported widths are {SUPPORTED_CODEBOOK_BITS}."
        )
    return bits


def code_container_dtype(bits: int, *, layout_version: str = AQLM_CODE_LAYOUT_SIGNED) -> torch.dtype:
    """Return the code tensor dtype for the selected AQLM checkpoint layout."""
    bits = _validate_bits(bits)
    validate_code_layout(layout_version, bits=bits)
    if layout_version == AQLM_CODE_LAYOUT_PAIRED12:
        return torch.uint8
    return torch.int8 if bits <= 8 else torch.int16


def pack_codebook_indices(
    indices: torch.Tensor,
    bits: int,
    *,
    layout_version: str = AQLM_CODE_LAYOUT_SIGNED,
) -> torch.Tensor:
    """Pack unsigned ``bits``-bit indices for the selected AQLM checkpoint layout.

    Indices must already be in ``[0, 2**bits - 1]``.  Values in the upper half
    of the unsigned range are stored as their two's-complement negative value,
    matching the published checkpoint convention.  ``layout_version="paired12-v1"``
    instead packs pairs of 12-bit indices into three little-endian bytes per
    group.
    """
    bits = _validate_bits(bits)
    validate_code_layout(layout_version, bits=bits)
    if not isinstance(indices, torch.Tensor):
        raise TypeError(f"indices must be a torch.Tensor, got {type(indices).__name__}")
    if indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
        raise TypeError(f"indices must be an integer tensor, got {indices.dtype}")
    if layout_version == AQLM_CODE_LAYOUT_PAIRED12:
        if indices.ndim == 0 or indices.shape[-1] != 2:
            raise ValueError(
                "AQLM paired12-v1 indices must have last dimension 2, "
                f"got shape {tuple(indices.shape)}."
            )
        out_shape = indices.shape[:-1] + (3,)
        if indices.numel() == 0:
            return torch.empty(out_shape, dtype=torch.uint8, device=indices.device)
        values = indices.to(dtype=torch.int64)
        size = 1 << bits
        low_value, high_value = int(values.min()), int(values.max())
        if low_value < 0 or high_value >= size:
            raise ValueError(
                f"AQLM indices must be in [0, {size - 1}] for {bits}-bit codebooks; "
                f"got [{low_value}, {high_value}]."
            )
        packed = torch.empty(out_shape, dtype=torch.uint8, device=indices.device)
        combined = values[..., 1].mul(1 << bits).add_(values[..., 0])
        packed[..., 0].copy_(combined)
        combined >>= 8
        packed[..., 1].copy_(combined)
        combined >>= 8
        packed[..., 2].copy_(combined)
        return packed
    if indices.numel() == 0:
        return torch.empty(indices.shape, dtype=code_container_dtype(bits), device=indices.device)

    # Sign-extend in a private int64 copy.  This performs the two's-complement
    # conversion in place instead of materializing a mask, a subtraction plane
    # and a ``where`` result beside the original indices.
    values = indices.to(dtype=torch.int64, copy=True)
    size = 1 << bits
    if int(values.min()) < 0 or int(values.max()) >= size:
        raise ValueError(
            f"AQLM indices must be in [0, {size - 1}] for {bits}-bit codebooks; "
            f"got [{int(values.min())}, {int(values.max())}]."
        )
    half = size >> 1
    values.bitwise_xor_(half).sub_(half)
    return values.to(dtype=code_container_dtype(bits))


def unpack_codebook_indices(
    codes: torch.Tensor,
    bits: int,
    *,
    layout_version: str = AQLM_CODE_LAYOUT_SIGNED,
) -> torch.Tensor:
    """Recover unsigned indices from packed AQLM codes."""
    bits = _validate_bits(bits)
    validate_code_layout(layout_version, bits=bits)
    expected = code_container_dtype(bits, layout_version=layout_version)
    if not isinstance(codes, torch.Tensor):
        raise TypeError(f"codes must be a torch.Tensor, got {type(codes).__name__}")
    if codes.dtype != expected:
        raise TypeError(f"{bits}-bit AQLM codes must use {expected}, got {codes.dtype}.")
    if layout_version == AQLM_CODE_LAYOUT_PAIRED12:
        if codes.ndim == 0 or codes.shape[-1] != 3:
            raise ValueError(
                "AQLM paired12-v1 codes must have last dimension 3, "
                f"got shape {tuple(codes.shape)}."
            )
        if codes.numel() == 0:
            return torch.empty(codes.shape[:-1] + (2,), dtype=torch.int64, device=codes.device)
        unpacked = torch.empty(codes.shape[:-1] + (2,), dtype=torch.int64, device=codes.device)
        scratch = codes[..., 1].to(torch.int64)
        scratch.bitwise_and_(0x0F).bitwise_left_shift_(8)
        unpacked[..., 0].copy_(codes[..., 0]).bitwise_or_(scratch)
        scratch.copy_(codes[..., 1]).bitwise_right_shift_(4)
        unpacked[..., 1].copy_(codes[..., 2]).bitwise_left_shift_(4).bitwise_or_(scratch)
        return unpacked
    if codes.numel() == 0:
        return torch.empty(codes.shape, dtype=torch.int64, device=codes.device)
    mask = (1 << bits) - 1
    unsigned = codes.to(torch.int64)
    unsigned.bitwise_and_(mask)
    return unsigned


def validate_aqlm_shapes(
    codebooks: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    in_features: Optional[int] = None,
    out_features: Optional[int] = None,
    layout_version: str = AQLM_CODE_LAYOUT_SIGNED,
) -> Tuple[int, int, int, int, int, int]:
    """Validate the AQLM tensor layout and return its dimensions.

    Returns ``(num_codebooks, codebook_size, in_group_size, num_groups,
    out_features, bits)``.
    """
    for name, tensor in (("codebooks", codebooks), ("codes", codes), ("scales", scales)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if codebooks.dim() != 4:
        raise ValueError(f"AQLM codebooks must have shape [M, K, 1, g], got {tuple(codebooks.shape)}.")
    if codes.dim() != 3:
        raise ValueError(f"AQLM codes must have shape [O, J, M], got {tuple(codes.shape)}.")
    if scales.dim() != 4:
        raise ValueError(f"AQLM scales must have shape [O, 1, 1, 1], got {tuple(scales.shape)}.")
    if not codebooks.is_floating_point() or not scales.is_floating_point():
        raise TypeError("AQLM codebooks and scales must be floating-point tensors.")

    num_codebooks, codebook_size, middle, in_group_size = codebooks.shape
    out_dim, num_groups = codes.shape[0], codes.shape[1]
    if middle != 1:
        raise ValueError(f"AQLM codebooks must have a unit third axis, got shape {tuple(codebooks.shape)}.")
    if num_codebooks < 1:
        raise ValueError("AQLM requires at least one codebook.")
    if in_group_size < 1 or num_groups < 1:
        raise ValueError(f"invalid AQLM grouping: in_group_size={in_group_size}, num_groups={num_groups}.")
    bits = codebook_bits_for_size(int(codebook_size))
    layout_version = validate_code_layout(
        layout_version, bits=bits, num_codebooks=num_codebooks
    )
    if layout_version == AQLM_CODE_LAYOUT_PAIRED12:
        if tuple(codes.shape) != (out_dim, num_groups, 3):
            raise ValueError(
                "paired12-v1 AQLM codes must have shape "
                f"({out_dim}, {num_groups}, 3), got {tuple(codes.shape)}."
            )
        if codes.dtype != torch.uint8:
            raise TypeError(
                f"paired12-v1 AQLM codes must use torch.uint8, got {codes.dtype}."
            )
    else:
        if codes.shape[2] != num_codebooks:
            raise ValueError(
                f"codebooks has {num_codebooks} codebooks but codes has {codes.shape[2]}."
            )
        expected_dtype = code_container_dtype(bits)
        if codes.dtype != expected_dtype:
            raise TypeError(
                f"{bits}-bit AQLM codes must use {expected_dtype}, got {codes.dtype}."
            )
    if tuple(scales.shape) != (out_dim, 1, 1, 1):
        raise ValueError(f"AQLM scales must have shape ({out_dim}, 1, 1, 1), got {tuple(scales.shape)}.")
    if in_features is not None and num_groups * in_group_size != int(in_features):
        raise ValueError(f"AQLM codes cover {num_groups * in_group_size} input features, expected {in_features}.")
    if out_features is not None and out_dim != int(out_features):
        raise ValueError(f"AQLM codes cover {out_dim} output features, expected {out_features}.")
    return (
        num_codebooks,
        codebook_size,
        in_group_size,
        num_groups,
        out_dim,
        bits,
    )


def aqlm_stored_bits_per_weight(
    codebooks: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    layout_version: str = AQLM_CODE_LAYOUT_SIGNED,
) -> float:
    """Return stored payload bits per original weight, excluding file headers."""
    _, _, in_group_size, num_groups, out_dim, _ = validate_aqlm_shapes(
        codebooks, codes, scales, layout_version=layout_version
    )
    payload_bytes = sum(tensor.numel() * tensor.element_size() for tensor in (codebooks, codes, scales))
    source_weights = out_dim * num_groups * in_group_size
    return 8.0 * float(payload_bytes) / float(source_weights)


def decode_aqlm_weight(
    codebooks: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
    tile_rows: Optional[int] = None,
    layout_version: str = AQLM_CODE_LAYOUT_SIGNED,
) -> torch.Tensor:
    """Decode an explicit dense ``[O, I]`` weight from AQLM payload tensors.

    This helper is for export and for bounded forward tiles.  It never caches
    the result.  ``tile_rows`` and the internal 1M-value cap only bound the
    temporary allocation; the returned tensor is the complete decoded matrix.
    """
    (
        num_codebooks,
        codebook_size,
        in_group_size,
        num_groups,
        out_dim,
        bits,
    ) = validate_aqlm_shapes(
        codebooks, codes, scales, layout_version=layout_version
    )
    target_device = codebooks.device if device is None else torch.device(device)
    target_dtype = codebooks.dtype if out_dtype is None else out_dtype
    if target_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"AQLM decode out_dtype must be floating point, got {target_dtype}.")

    work_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
    # Keep the shared codebook in its stored dtype on accelerators when that
    # dtype already adds exactly into the work dtype.  CPU mixed-dtype adds
    # are slower, so CPU keeps the existing FP32 work copy.  The scale copy is
    # small and stays outside the row loop to avoid one conversion per tile.
    cpu = target_device.type == "cpu"
    if cpu or torch.promote_types(codebooks.dtype, work_dtype) != work_dtype:
        cb = codebooks.to(device=target_device, dtype=work_dtype)
    else:
        cb = codebooks.to(device=target_device)
    sc = scales.to(device=target_device, dtype=work_dtype)

    in_features = num_groups * in_group_size
    if out_dim == 0:
        return torch.empty((0, in_features), dtype=target_dtype, device=target_device)

    if tile_rows is None:
        tile_rows = out_dim
    if isinstance(tile_rows, bool) or not isinstance(tile_rows, int) or tile_rows < 1:
        raise ValueError(f"tile_rows must be a positive integer, got {tile_rows!r}.")
    # Never let an explicit or default tile size hold a whole-layer decoded
    # work plane: keep the temporary index/decoded planes bounded to about
    # 1M values (4 MiB at FP32) even when ``tile_rows`` is omitted or large.
    tile_rows = min(tile_rows, max(1, _DECODE_TILE_VALUES // in_features))

    output = torch.empty((out_dim, in_features), dtype=target_dtype, device=target_device)

    def fill_rows(start: int, stop: int) -> None:
        rows = stop - start
        # Move and unpack only the rows consumed by this tile.  The previous
        # path materialized an int64 index plane for the whole layer before
        # looping over row tiles.
        indices = unpack_codebook_indices(
            codes[start:stop].to(device=target_device),
            bits,
            layout_version=layout_version,
        )
        direct = target_dtype == work_dtype
        if direct:
            # Write FP32/FP64 target tiles straight into the output, avoiding a
            # second tile plane and a copy for the common solver/export dtype.
            decoded = output[start:stop].view(rows, num_groups, in_group_size)
            decoded.zero_()
        else:
            decoded = None
        for codebook_index in range(num_codebooks):
            selected = cb[codebook_index].reshape(codebook_size, in_group_size)[indices[:, :, codebook_index]]
            if direct:
                decoded.add_(selected)
                del selected
            elif decoded is None and selected.dtype == work_dtype:
                # The first gathered codebook already owns a work-dtype plane;
                # reuse it as the accumulator instead of allocating zeros.
                decoded = selected
            elif decoded is None:
                decoded = torch.zeros(
                    (rows, num_groups, in_group_size),
                    dtype=work_dtype,
                    device=target_device,
                )
                decoded.add_(selected)
                del selected
            else:
                decoded.add_(selected)
                del selected
        decoded.mul_(sc[start:stop].reshape(-1, 1, 1))
        if not direct:
            # ``copy_`` casts into the destination without a separate
            # output-sized cast plane.
            output[start:stop].copy_(decoded.reshape(rows, in_features))

    for start in range(0, out_dim, tile_rows):
        stop = min(start + tile_rows, out_dim)
        fill_rows(start, stop)
    return output


__all__ = [
    "AQLMQuantResult",
    "AQLM_CODE_LAYOUT_PAIRED12",
    "AQLM_CODE_LAYOUT_SIGNED",
    "AQLM_CODE_LAYOUTS",
    "SUPPORTED_CODEBOOK_BITS",
    "aqlm_stored_bits_per_weight",
    "codebook_bits_for_size",
    "codebook_size_for_bits",
    "code_container_dtype",
    "decode_aqlm_weight",
    "pack_codebook_indices",
    "unpack_codebook_indices",
    "validate_code_layout",
    "validate_aqlm_shapes",
]
