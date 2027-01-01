# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Append-only model streams whose positions differ from tokenizer positions."""

import torch


def _stack_stream(cache, name):
    rows = []
    for request in cache.requests:
        pieces = [page.layers[name] for page in request.pages if name in page.layers]
        if not pieces:
            return None
        rows.append(torch.cat(pieces, dim=0))
    return torch.stack(rows)


def read_stream(cache, name):
    """Concatenate every request's page pieces into one stacked stream."""
    requests = cache.requests
    if not requests:
        return torch.stack([])
    if len(requests) == 1:
        pieces = [page.layers[name] for page in requests[0].pages if name in page.layers]
        if not pieces:
            return None
        # One request needs no separate stack copy; keep the leading axis.
        return torch.cat(pieces, dim=0).unsqueeze(0)

    # Fill bounded row groups so the staged rows stay within 12 MiB beside the
    # output. A row with a different dtype or shape keeps the original stack's
    # promotion and error behavior.
    result = None
    pending = []
    start = 0
    group_size = None
    for request in requests:
        pieces = [page.layers[name] for page in request.pages if name in page.layers]
        if not pieces:
            return None
        row = torch.cat(pieces, dim=0)
        if row.requires_grad:
            return _stack_stream(cache, name)
        if result is None:
            result = row.new_empty((len(requests),) + row.shape)
            group_size = max(1, min(len(requests) // 2, (12 << 20) // max(1, row.nbytes)))
        elif row.dtype != result.dtype or row.shape != result.shape[1:]:
            return _stack_stream(cache, name)
        pending.append(row)
        if len(pending) == group_size:
            stop = start + len(pending)
            torch.stack(pending, dim=0, out=result[start:stop])
            start = stop
            pending.clear()
    if pending:
        stop = start + len(pending)
        torch.stack(pending, dim=0, out=result[start:stop])
    return result


def append_stream(cache, name, values):
    # Values are batch-major, with the stream axis second. Only the current
    # writable page changes, preserving any previously published prefix.
    if not values.size(1):
        return
    for request, row in zip(cache.requests, values):
        dest = request.pages[-1].layers
        dest[name] = torch.cat((dest[name], row)) if name in dest else row.clone()
