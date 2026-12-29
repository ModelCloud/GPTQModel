# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed layout and explicit decoder for AQLM additive vector quantization.

The layout mirrors the published Hugging Face AQLM container: ``codebooks`` has
shape ``[M, K, 1, g]``, ``codes`` has shape ``[O, J, M]`` and stores the
unsigned ``B``-bit indices in the smallest signed integer container, and
``scales`` has shape ``[O, 1, 1, 1]``.  Decoding is intentionally explicit: an
inference layer should decode only a bounded output-row tile and release it
before the next tile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch


SUPPORTED_CODEBOOK_BITS: Tuple[int, ...] = (8, 12, 16)


@dataclass
class AQLMQuantResult:
    """Checkpoint payload produced by :class:`gptqmodel.quantization.aqlm.AQLM`."""

    codebooks: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    quantized_weight: Optional[torch.Tensor] = None
    stats: Dict[str, Any] = field(default_factory=dict)


def _validate_bits(bits: int) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_CODEBOOK_BITS:
        raise ValueError(f"AQLM codebook bits must be one of {SUPPORTED_CODEBOOK_BITS}, got {bits!r}.")
    return bits


def codebook_size_for_bits(bits: int) -> int:
    """Return ``K = 2**bits`` after validating the supported widths."""
    return 1 << _validate_bits(int(bits))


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


def code_container_dtype(bits: int) -> torch.dtype:
    """Return the signed container dtype used by the AQLM checkpoint layout."""
    bits = _validate_bits(int(bits))
    return torch.int8 if bits <= 8 else torch.int16


def pack_codebook_indices(indices: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned ``bits``-bit indices into the signed AQLM container.

    Indices must already be in ``[0, 2**bits - 1]``.  Values in the upper half
    of the unsigned range are stored as their two's-complement negative value,
    matching the published checkpoint convention.
    """
    bits = _validate_bits(int(bits))
    if not isinstance(indices, torch.Tensor):
        raise TypeError(f"indices must be a torch.Tensor, got {type(indices).__name__}")
    if indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
        raise TypeError(f"indices must be an integer tensor, got {indices.dtype}")
    if indices.numel() == 0:
        return torch.empty(indices.shape, dtype=code_container_dtype(bits), device=indices.device)

    values = indices.to(torch.int64)
    size = 1 << bits
    if int(values.min()) < 0 or int(values.max()) >= size:
        raise ValueError(
            f"AQLM indices must be in [0, {size - 1}] for {bits}-bit codebooks; "
            f"got [{int(values.min())}, {int(values.max())}]."
        )
    half = size >> 1
    signed = torch.where(values >= half, values - size, values)
    return signed.to(dtype=code_container_dtype(bits))


def unpack_codebook_indices(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Recover unsigned indices from a signed AQLM container."""
    bits = _validate_bits(int(bits))
    expected = code_container_dtype(bits)
    if not isinstance(codes, torch.Tensor):
        raise TypeError(f"codes must be a torch.Tensor, got {type(codes).__name__}")
    if codes.dtype != expected:
        raise TypeError(f"{bits}-bit AQLM codes must use {expected}, got {codes.dtype}.")
    if codes.numel() == 0:
        return torch.empty(codes.shape, dtype=torch.int64, device=codes.device)
    mask = (1 << bits) - 1
    return codes.to(torch.int64) & mask


def validate_aqlm_shapes(
    codebooks: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    in_features: Optional[int] = None,
    out_features: Optional[int] = None,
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
    out_dim, num_groups, code_num_codebooks = codes.shape
    if middle != 1:
        raise ValueError(f"AQLM codebooks must have a unit third axis, got shape {tuple(codebooks.shape)}.")
    if num_codebooks != code_num_codebooks:
        raise ValueError(f"codebooks has {num_codebooks} codebooks but codes has {code_num_codebooks}.")
    if num_codebooks < 1:
        raise ValueError("AQLM requires at least one codebook.")
    if in_group_size < 1 or num_groups < 1:
        raise ValueError(f"invalid AQLM grouping: in_group_size={in_group_size}, num_groups={num_groups}.")
    bits = codebook_bits_for_size(int(codebook_size))
    if codes.dtype != code_container_dtype(bits):
        raise TypeError(f"{bits}-bit AQLM codes must use {code_container_dtype(bits)}, got {codes.dtype}.")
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


def aqlm_stored_bits_per_weight(codebooks: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> float:
    """Return stored payload bits per original weight, excluding file headers."""
    _, _, in_group_size, num_groups, out_dim, _ = validate_aqlm_shapes(codebooks, codes, scales)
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
) -> torch.Tensor:
    """Decode an explicit dense ``[O, I]`` weight from AQLM payload tensors.

    This helper is for export and for bounded forward tiles.  It never caches
    the result.  ``tile_rows`` only bounds the temporary allocation; the
    returned tensor is the complete decoded matrix.
    """
    (
        num_codebooks,
        codebook_size,
        in_group_size,
        num_groups,
        out_dim,
        bits,
    ) = validate_aqlm_shapes(codebooks, codes, scales)
    target_device = codebooks.device if device is None else torch.device(device)
    target_dtype = codebooks.dtype if out_dtype is None else out_dtype
    if target_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"AQLM decode out_dtype must be floating point, got {target_dtype}.")

    work_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
    cb = codebooks.to(device=target_device, dtype=work_dtype)
    sc = scales.to(device=target_device, dtype=work_dtype)
    unsigned = unpack_codebook_indices(codes.to(device=target_device), bits)

    in_features = num_groups * in_group_size
    if out_dim == 0:
        return torch.empty((0, in_features), dtype=target_dtype, device=target_device)

    if tile_rows is None:
        tile_rows = out_dim
    if isinstance(tile_rows, bool) or not isinstance(tile_rows, int) or tile_rows < 1:
        raise ValueError(f"tile_rows must be a positive integer, got {tile_rows!r}.")

    rows = []
    for start in range(0, out_dim, tile_rows):
        stop = min(start + tile_rows, out_dim)
        indices = unsigned[start:stop]  # [r, J, M]
        decoded = torch.zeros(
            (stop - start, num_groups, in_group_size),
            dtype=work_dtype,
            device=target_device,
        )
        for codebook_index in range(num_codebooks):
            selected = cb[codebook_index].reshape(codebook_size, in_group_size)[indices[:, :, codebook_index]]
            decoded.add_(selected)
        decoded.mul_(sc[start:stop].reshape(-1, 1, 1))
        rows.append(decoded.reshape(stop - start, in_features).to(dtype=target_dtype))
    if len(rows) == 1:
        return rows[0]
    return torch.cat(rows, dim=0)


__all__ = [
    "AQLMQuantResult",
    "SUPPORTED_CODEBOOK_BITS",
    "aqlm_stored_bits_per_weight",
    "codebook_bits_for_size",
    "codebook_size_for_bits",
    "code_container_dtype",
    "decode_aqlm_weight",
    "pack_codebook_indices",
    "unpack_codebook_indices",
    "validate_aqlm_shapes",
]
