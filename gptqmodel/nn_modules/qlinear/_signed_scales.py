# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Storage checks for the opt-in signed Iterative-GPTQ grid (docs/iterative-gptq.md)."""

import torch


def validate_signed_grid(scales, zeros, g_idx, *, midpoint, name):
    """Validate the logical grid both before packing and after decoding the checkpoint."""
    # Check before narrowing. Even the largest negative code must decode to a finite half.
    magnitude = scales.abs()
    if not bool(((magnitude >= 2.0**-24) & (magnitude <= 65504 / midpoint)).all()):
        raise ValueError(f"{name}: signed scales must be finite, nonzero and decode within FP16 range.")
    if not torch.equal(scales.half().to(scales.dtype), scales):
        raise ValueError(f"{name}: signed steps must already be rounded to FP16.")
    if not bool((zeros == midpoint).all()):
        raise ValueError(f"{name}: signed scales require fixed midpoint zero points.")
    expected = torch.arange(g_idx.numel(), device=g_idx.device) // 128
    if not torch.equal(g_idx, expected):
        raise ValueError(f"{name}: signed scales require contiguous G128 indices.")


@torch.no_grad()
def recover_signed_codes(weight, scales, *, midpoint, name):
    """Recover codes from the existing replay/packing handoff without a second dense float buffer."""
    if weight.ndim != 2 or weight.shape[1] % 128 or scales.shape != (weight.shape[0], weight.shape[1] // 128):
        raise ValueError(f"{name}: signed packing requires complete groups of 128.")
    codes = torch.empty_like(weight, dtype=torch.int32)
    for start in range(0, weight.shape[0], 256):
        rows = slice(start, start + 256)
        source = weight[rows].reshape(-1, scales.shape[1], 128)
        step = scales[rows].float().unsqueeze(-1)
        centered = (source.float() / step).round()
        if not bool(((centered >= -midpoint) & (centered < midpoint)).all()):
            raise ValueError(f"{name}: signed packing source is outside the integer grid.")
        if not torch.equal((centered * step).to(source.dtype), source):
            raise ValueError(f"{name}: signed codes do not reconstruct the packing source.")
        codes[rows] = (centered + midpoint).flatten(1).int()
    return codes
