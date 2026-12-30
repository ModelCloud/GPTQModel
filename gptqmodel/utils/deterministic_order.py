# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Orderings that every device and torch build agrees on.

``torch.topk`` and ``torch.sort``/``argsort`` without ``stable=True`` leave the
order of equal keys unspecified, and CPU and CUDA really do return different
orders. Wherever the order or the selected set decides checkpoint contents
(column permutations, beam survivors), ties must resolve by position. Use
``stable=True`` for sorts and :func:`deterministic_topk` for top-k.
"""

from __future__ import annotations

import torch


_FLOAT_SIGN = -0x80000000
_FLOAT_MAGNITUDE = 0x7FFFFFFF
_CANONICAL_NAN_BITS = 0x7FC00000
_DOUBLE_MAGNITUDE = 0x7FFFFFFFFFFFFFFF
_DOUBLE_INF_BITS = 0x7FF0000000000000
# Bound the widened key tensor and the row width for the opt-in GPU path.
# A full 1,024-tile FTQ rate-16 beam batch reaches both limits.
_DIRECT_TOPK_MAX_ROW_SIZE = 256
_DIRECT_TOPK_MAX_ELEMENTS = 1 << 18


def ordered_float_key(values: torch.Tensor) -> torch.Tensor:
    """Map floats to int64 keys with the same order as the values.

    ``-0.0`` and ``+0.0`` share one key and every NaN maps to the key above
    ``+inf``, which is the order ``torch.sort`` uses. Inputs of 32 bits or fewer
    are widened to float32 exactly; wider inputs are rejected because their
    order does not fit the key.
    """

    if not values.is_floating_point() or values.element_size() > 4:
        raise TypeError(f"ordered_float_key expects a float tensor of at most 32 bits, got {values.dtype}")
    x = values.to(torch.float32) + 0.0  # -0.0 + 0.0 == +0.0
    bits = x.view(torch.int32)
    bits = torch.where(x.isnan(), torch.full_like(bits, _CANONICAL_NAN_BITS), bits)
    # Negative floats sort in reverse bit order; flipping their magnitude bits
    # makes the signed integer order match the float order.
    bits = torch.where(bits < 0, bits ^ _FLOAT_MAGNITUDE, bits)
    return bits.to(torch.int64)


def _unique_keys(values: torch.Tensor, positions: torch.Tensor, size: int, largest: bool) -> torch.Tensor:
    """Pack (value order, position) into one int64 key; lower position wins ties."""

    index_bits = max(int(size - 1).bit_length(), 1)
    tie = (size - 1) - positions if largest else positions
    return (ordered_float_key(values) << index_bits) | tie


def _topk_by_unique_keys(values: torch.Tensor, k: int, largest: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference path on ``[rows, size]``: top-k over unique int64 keys."""

    size = values.shape[-1]
    positions = torch.arange(size, device=values.device, dtype=torch.int64).expand_as(values)
    _, indices = torch.topk(_unique_keys(values, positions, size, largest), k, dim=-1, largest=largest, sorted=True)
    return values.gather(-1, indices), indices


def deterministic_topk(
    values: torch.Tensor,
    k: int,
    *,
    dim: int = -1,
    largest: bool = True,
    prefer_direct: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk(sorted=True)`` with ties resolved by the lower index.

    The result equals the first ``k`` entries of a stable sort on every device.

    The native float ``topk`` picks the candidates (plus one extra to detect a
    tie at the boundary). Ties can only change the
    result in two ways. First, the order inside the selection: re-sorting the
    ``k`` selected entries by (value, index) fixes that cheaply. Second, which
    entries equal to the k-th value were kept: only rows where some of those
    entries were left out are redone with unique int64 keys over the full row.
    That redo is exact but several times slower, so it runs only on those rows.
    With ``prefer_direct=True``, bounded CUDA/ROCm selections use the exact
    unique-key path to avoid the host-sized ``nonzero()``. This is useful in a
    hot loop over small candidate sets. The float probe is cheaper for many
    wide or tie-free selections and remains the default.

    Float64 inputs sort signed integer value keys stably to keep their full
    precision. The stable sort resolves index ties.
    """

    if values.dim() == 0:
        raise ValueError("deterministic_topk expects at least one dimension")
    dim = dim % values.dim()
    size = values.shape[dim]
    if int(size - 1).bit_length() > 31:
        raise ValueError(f"deterministic_topk supports at most 2**31 entries along dim, got {size}")
    if k == 0 or size == 0:
        return torch.topk(values, k, dim=dim, largest=largest, sorted=True)

    if values.dtype == torch.float64:
        bits = values.resolve_neg().view(torch.int64)
        magnitude = bits & _DOUBLE_MAGNITUDE
        # Signed magnitudes order finite values and infinities, and both zeros
        # become 0. Group every NaN above +inf regardless of sign or payload.
        keys = torch.where(bits < 0, -magnitude, magnitude)
        keys.masked_fill_(magnitude > _DOUBLE_INF_BITS, _DOUBLE_MAGNITUDE)
        # Copy the prefix so the returned indices own only k entries per row.
        indices = keys.argsort(dim=dim, descending=largest, stable=True).narrow(dim, 0, k).clone()
        return values.gather(dim, indices), indices

    moved = values.movedim(dim, -1)
    lead = moved.shape[:-1]
    rows = moved.reshape(-1, size)

    if (
        prefer_direct
        and rows.is_cuda
        and size <= _DIRECT_TOPK_MAX_ROW_SIZE
        and rows.numel() <= _DIRECT_TOPK_MAX_ELEMENTS
    ):
        picked, indices = _topk_by_unique_keys(rows, k, largest)
        picked = picked.reshape(*lead, k).movedim(-1, dim)
        indices = indices.reshape(*lead, k).movedim(-1, dim)
        return picked, indices

    # One extra candidate shows whether ties straddle the k-th position: if the
    # (k+1)-th value equals the k-th, some entry equal to the boundary was left
    # out and the backend chose which one.
    probe = min(k + 1, size)
    picked, indices = torch.topk(rows, probe, dim=-1, largest=largest, sorted=True)
    if probe > k:
        redo = picked[:, k] == picked[:, k - 1]
        picked, indices = picked[:, :k], indices[:, :k]
    else:
        redo = torch.zeros(rows.shape[0], dtype=torch.bool, device=rows.device)
    # NaN never compares equal, so a NaN boundary would hide its ties.
    redo |= picked.isnan().any(-1)

    order = torch.sort(_unique_keys(picked, indices, size, largest), dim=-1, descending=largest, stable=True).indices
    indices = indices.gather(-1, order)
    picked = picked.gather(-1, order)

    redo_rows = redo.nonzero().flatten()
    if redo_rows.numel():
        exact_values, exact_indices = _topk_by_unique_keys(rows.index_select(0, redo_rows), k, largest)
        picked = picked.index_copy(0, redo_rows, exact_values)
        indices = indices.index_copy(0, redo_rows, exact_indices)

    picked = picked.reshape(*lead, k).movedim(-1, dim)
    indices = indices.reshape(*lead, k).movedim(-1, dim)
    return picked, indices


__all__ = ["deterministic_topk", "ordered_float_key"]
