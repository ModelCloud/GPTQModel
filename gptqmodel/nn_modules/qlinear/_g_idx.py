# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Canonical derivation and validation for GPTQ group indices."""

from __future__ import annotations

from typing import Optional

import torch


def canonical_g_idx(
    in_features: int,
    group_size: int,
    *,
    device=None,
    dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """Return the plain contiguous group mapping ``arange(in) // group_size``.

    This is the only derivation of a ``desc_act=False`` group index: the
    constructor placeholder for a packed GPTQ layer and the HF bridge's repair
    of a checkpoint that omitted ``g_idx`` both call it. ``group_size=-1`` is
    per-channel quantization, so every row belongs to group 0.
    """

    group = int(group_size) if group_size is not None and int(group_size) > 0 else int(in_features)
    return (torch.arange(int(in_features), device=device, dtype=torch.int64) // group).to(dtype)


def has_group_layout(
    g_idx: Optional[torch.Tensor],
    in_features: int,
    group_size: int,
    *,
    allow_negative_wrap: bool = True,
) -> bool:
    """Return whether ``g_idx`` is a real assignment of rows to quantization groups.

    A checkpoint-valid ``g_idx`` has one entry per input row, and the entries
    are a permutation of ``canonical_g_idx``: every full group owns exactly
    ``group_size`` rows and the trailing partial group owns the remainder.
    Activation order (``desc_act=True``) only reorders the rows, so the same
    counts hold.

    This is the check the HF bridge uses to tell a loaded index from the
    uninitialized storage Transformers leaves behind for a checkpoint that
    omitted ``g_idx``. Garbage (all zeros on CUDA, random ``int32`` on CPU)
    fails the range or the group-count test, while a genuine third-party
    permutation keeps its counts and is preserved.

    ``allow_negative_wrap`` matches the Triton/pack contract: a negative index
    addresses the group axis from the end (``-1`` is the last group).
    """

    if not isinstance(g_idx, torch.Tensor) or g_idx.numel() != int(in_features):
        return False
    if in_features == 0:
        return True

    group = int(group_size) if group_size is not None and int(group_size) > 0 else int(in_features)
    num_groups = (int(in_features) + group - 1) // group
    values = g_idx.to(torch.long)
    if allow_negative_wrap:
        values = torch.where(values < 0, values + num_groups, values)
    if int(values.min()) < 0 or int(values.max()) >= num_groups:
        return False

    expected = canonical_g_idx(in_features, group, device=values.device, dtype=torch.long)
    return torch.equal(
        values.reshape(-1).sort(stable=True).values,
        expected.sort(stable=True).values,
    )


def validate_g_idx_bounds(
    g_idx: Optional[torch.Tensor],
    scales: Optional[torch.Tensor],
    layer_name: str = "GPTQ",
    *,
    allow_negative_wrap: bool = True,
) -> None:
    """Reject indices that would read scales or zero points out of bounds.

    ``allow_negative_wrap`` preserves the Triton kernel's contract: it adds
    ``num_groups`` to a negative index, so ``[-num_groups, -1]`` is in range.
    Kernels that index the table directly (ExLlamaV2) pass ``False`` and accept
    only ``[0, num_groups)``.
    """

    if g_idx is None or scales is None or g_idx.numel() == 0:
        return

    num_groups = scales.shape[0]
    g_min = int(g_idx.min())
    g_max = int(g_idx.max())
    lower = -num_groups if allow_negative_wrap else 0
    if g_min < lower or g_max >= num_groups:
        valid = f"[{-num_groups}, {num_groups - 1}]" if allow_negative_wrap else f"[0, {num_groups - 1}]"
        raise ValueError(
            f"{layer_name}: checkpoint g_idx is out of range for {num_groups} "
            f"scale group(s) (got min={g_min}, max={g_max}, valid "
            f"{valid}); the group index would read "
            "scales/qzeros out of bounds."
        )


__all__ = ["canonical_g_idx", "has_group_layout", "validate_g_idx_bounds"]
