# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Packed activation preparation shared by native quantized-linear kernels."""

from __future__ import annotations

from typing import Optional

import torch


def pack_activation(
    x: torch.Tensor,
    input_perm: Optional[torch.Tensor],
) -> torch.Tensor:
    """Return a contiguous ``[rows, in_features]`` activation for a native kernel.

    A strided view (for example ``hidden_states[:, -1:, :]`` with batch > 1)
    must be packed because native kernels read the activation data pointer
    densely.  When an activation permutation is active, index the last
    dimension before flattening: advanced indexing materialises the permuted
    rows contiguously in one copy, whereas making the flattened view contiguous
    first would keep a second full activation tensor alive while the permuted
    one is created.
    """

    if input_perm is not None and input_perm.numel() > 0:
        if input_perm.device != x.device:
            input_perm = input_perm.to(device=x.device)
        permuted = x[..., input_perm]
        if not permuted.is_contiguous():
            permuted = permuted.contiguous()
        return permuted.reshape(-1, x.shape[-1])

    return x.reshape(-1, x.shape[-1]).contiguous()
