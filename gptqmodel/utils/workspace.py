# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Workspace allocation with explicit stream or invocation lifetime."""

import torch


def scratch(shape, *, device, dtype, zero=False):
    allocate = torch.zeros if zero else torch.empty
    return allocate(shape, device=device, dtype=dtype)


def stream_locks(cache, key, template):
    """Reuse only locks reset by the kernel, on the same device and stream."""
    cached = cache.get(key)
    if (cached is None or cached.device != template.device or cached.shape != template.shape
            or cached.dtype != template.dtype):
        cached = torch.zeros_like(template)
        cache[key] = cached
    return cached


def tile_width(width, rows, buffers, itemsize, limit):
    if limit is None:
        return width
    # The streaming kernel consumes tiles aligned to 64 output columns.
    capacity = limit // (rows * buffers * itemsize)
    if capacity < 64:
        raise ValueError("Streaming workspace cannot hold a 64-column tile")
    return min(width, capacity // 64 * 64)
