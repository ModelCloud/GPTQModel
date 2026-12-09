# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Position buckets for the legacy MiniCPM-V SigLIP tower."""

import torch


def strip_position_ids(mask, side, target_sizes=None):
    """Map each valid flattened patch to the original two-dimensional grid."""
    positions = torch.zeros_like(mask.flatten(1), dtype=torch.long)
    boundaries = torch.arange(1 / side, 1.0, 1 / side, dtype=torch.float32, device="cpu")
    for i, valid in enumerate(mask):
        if target_sizes is None:
            rows, cols = int(valid[:, 0].sum()), int(valid[0].sum())
        else:
            rows, cols = map(int, target_sizes[i])
        if rows <= 0 or cols <= 0 or rows * cols != int(valid.sum()):
            raise ValueError("tgt_sizes must match the valid patch count")
        # Preserve the checkpoint's FP32 rounding on the right side of a bucket.
        y, x = (
            torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / size, dtype=torch.float32, device="cpu"),
                            boundaries, right=True)
            for size in (rows, cols)
        )
        positions[i, valid.flatten()] = (y[:, None] * side + x).flatten().to(mask.device)
    return positions
