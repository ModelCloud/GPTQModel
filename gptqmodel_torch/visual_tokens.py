# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Visual prompt token sentinels and media boundary checks."""

from numbers import Integral

import torch

from .runtime.compiler import torch_compilable_check


LLAVA_IMAGE_TOKEN_INDEX = -200

OVIS_IMAGE_TOKEN_ID = -200
OVIS_IMAGE_ATOM_ID = -300
OVIS_IMAGE_INDICATOR_IDS = [-301, -302, -303, -304, -305]

OVIS2_VISUAL_ATOM_ID = -300
OVIS2_INDICATOR_IDS = [-301, -302, -303, -304]

OVIS2_PROMPT_SENTINELS = (OVIS2_VISUAL_ATOM_ID, *OVIS2_INDICATOR_IDS)


def _as_index_vector(values, device, message):
    if isinstance(values, torch.Tensor):
        if values.ndim != 1 or values.dtype == torch.bool or values.is_floating_point() or values.is_complex():
            raise ValueError(message)
        return values.to(device=device, dtype=torch.long)
    items = list(values)
    if any(isinstance(item, bool) or not isinstance(item, (Integral, torch.SymInt)) for item in items):
        raise ValueError(message)
    return torch.tensor(items, device=device, dtype=torch.long)


def validate_media_groups(slots, sizes, message, *, owners=None, total_message=None):
    """Require equal media totals and prompt boundaries that respect item lengths and owners."""
    if (not isinstance(slots, torch.Tensor) or slots.ndim != 2 or slots.size(0) == 0
            or slots.is_floating_point() or slots.is_complex()):
        raise ValueError(total_message or message)
    if slots.dtype != torch.bool:
        torch_compilable_check((slots >= 0).all(), message)
    item_sizes = _as_index_vector(sizes, slots.device, message)
    torch_compilable_check((item_sizes >= 0).all(), message)
    row_counts = slots.sum(-1, dtype=torch.long)
    row_ends = row_counts.cumsum(0)
    item_ends = torch.cat((item_sizes.new_zeros(1), item_sizes.cumsum(0)))
    torch_compilable_check(row_ends[-1] == item_ends[-1], total_message or message)
    torch_compilable_check((row_ends.unsqueeze(-1) == item_ends.unsqueeze(0)).any(-1).all(), message)
    if owners is None:
        return
    owner_ids = _as_index_vector(owners, slots.device, message)
    if owner_ids.numel() != item_sizes.numel():
        raise ValueError(message)
    batch_size = slots.size(0)
    torch_compilable_check(((owner_ids >= 0) & (owner_ids < batch_size)).all(), message)
    torch_compilable_check((owner_ids[1:] >= owner_ids[:-1]).all(), message)
    rows = torch.arange(batch_size, device=slots.device, dtype=torch.long).unsqueeze(1)
    expected = ((owner_ids.unsqueeze(0) == rows) * item_sizes.unsqueeze(0)).sum(-1)
    torch_compilable_check((row_counts == expected).all(), message)


def partition_media_groups(slots, sizes, message, *, owners=None, total_message=None):
    """Validate media boundaries and return the ordered item count owned by each prompt row."""
    device = slots.device if isinstance(slots, torch.Tensor) else None
    item_sizes = _as_index_vector(sizes, device, message)
    owner_ids = None if owners is None else _as_index_vector(owners, device, message)
    validate_media_groups(slots, item_sizes, message, owners=owner_ids, total_message=total_message)
    if owner_ids is not None:
        return torch.bincount(owner_ids, minlength=slots.size(0)).tolist()
    placed = torch.searchsorted(item_sizes.cumsum(0), slots.sum(-1, dtype=torch.long).cumsum(0), right=True)
    return torch.cat((placed[:1], placed[1:] - placed[:-1])).tolist()
