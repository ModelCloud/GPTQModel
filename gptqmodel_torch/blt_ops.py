# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Masks, patch membership, and hashed n-grams for Byte Latent Transformers."""

import torch
from torch import nn
from torch.nn import functional as F


def positions(x):
    return torch.arange(x.shape[1], device=x.device)[None, :]


def causal_mask(x, window=None, valid=None):
    pos = positions(x)
    delta = pos[:, :, None] - pos[:, None, :]
    allowed = delta >= 0
    if window is not None:
        allowed &= delta < window
    if valid is not None:
        allowed = allowed & valid[:, None, :].bool()
    return additive_mask(allowed[:, None], x.dtype)


def additive_mask(allowed, dtype):
    return torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)


def normalize_empty_attention_queries(query, mask):
    """Give fully masked byte or patch rows the eager softmax's uniform weights."""
    if mask is None:
        return query, None
    empty = mask.ne(0).all(-1, keepdim=True)
    return query.masked_fill(empty, 0), mask.masked_fill(empty, 0)


def patch_ids(lengths, size):
    positions = torch.arange(size, device=lengths.device)
    return torch.searchsorted(
        lengths.cumsum(1).contiguous(), positions.expand(lengths.size(0), -1).contiguous(), right=True
    ).clamp_max(lengths.shape[1] - 1)


def patch_membership(ids, count, splits):
    index = torch.arange(count, device=ids.device).repeat_interleave(splits)
    return ids.unsqueeze(-1) == index


# The published hash tables are indexed by a signed 64-bit rolling polynomial,
# using one table per pair of hash function and byte n-gram size.
_PRIMES = (
    1000000007,
    5915587277,
    1500450271,
    3267000013,
    5754853343,
    4093082899,
    9576890767,
    3628273133,
    2860486313,
    5463458053,
    3367900313,
)


def patch_lengths_from_entropies(entropies, length, patch_size=None, threshold=None, max_patch_length=None):
    # The initial byte forms its own patch. Uncertainty after byte t begins
    # a new patch at t+1. Padding in the patch dimension has zero length.
    if length == 0:
        raise ValueError("BLT entropy patching needs at least one byte")
    if patch_size is None:
        return torch.ones_like(entropies, dtype=torch.long)
    if threshold is None:
        raise ValueError("BLT entropy patching requires patching_threshold")
    ends = entropies > threshold
    ends[:, 0] = True
    positions = torch.arange(1, length + 1, device=entropies.device)[None, :]
    if max_patch_length is not None:
        if max_patch_length < 1:
            raise ValueError("max_patch_length must be positive")
        # Split long patches from their most recent entropy boundary.
        previous = F.pad(torch.where(ends, positions, 0)[:, :-1], (1, 0)).cummax(-1).values
        ends |= (positions - previous).remainder(max_patch_length) == 0
        ends[:, -1] = True
    slots = ends.long().cumsum(1)
    count = int(slots[:, -1].max()) + (max_patch_length is None)
    boundaries = slots.new_full((ends.shape[0], count), length)
    rows, columns = ends.nonzero(as_tuple=True)
    boundaries[rows, slots[rows, columns] - 1] = columns + 1
    return boundaries.diff(dim=1, prepend=boundaries.new_zeros((ends.shape[0], 1)))

def byte_embeddings(ids, token_embedding, hash_embedding, group_vocab, sizes, hash_functions):
    x = token_embedding(ids)
    for f in range(hash_functions):
        prime = _PRIMES[f % len(_PRIMES)]
        for idx, n in enumerate(sizes):
            # The newest byte occupies the highest power. int64 overflow is
            # part of the checkpoint index format, before reduction by vocab.
            windows = F.pad(ids, (n - 1, 0)).unfold(1, n, 1)
            h = windows[..., -1]
            for j in range(n - 2, -1, -1):
                h = h * prime + windows[..., j]
            x = x + hash_embedding(h.remainder(group_vocab) + group_vocab * (f * len(sizes) + idx))
    return x

def entropy_patches(patcher, ids, batch_size, patch_size, threshold, max_patch_length):
    """Run independent entropy chunks, then pad to the patch width of the entire batch."""
    rows = []
    with torch.no_grad():
        for batch in ids.split(batch_size):
            _, lengths, _ = patcher(batch, patch_size=patch_size, threshold=threshold, max_patch_length=max_patch_length)
            rows.extend(lengths.unbind())
    return nn.utils.rnn.pad_sequence(rows, batch_first=True)
