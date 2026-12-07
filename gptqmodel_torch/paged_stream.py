# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Append-only model streams whose positions differ from tokenizer positions."""

import torch


def read_stream(cache, name):
    rows = []
    for request in cache.requests:
        pieces = [page.layers[name] for page in request.pages if name in page.layers]
        if not pieces:
            return None
        rows.append(torch.cat(pieces, dim=0))
    return torch.stack(rows)


def append_stream(cache, name, values):
    # Values are batch-major, with the stream axis second. Only the current
    # writable page changes, preserving any previously published prefix.
    if not values.size(1):
        return
    for request, row in zip(cache.requests, values):
        dest = request.pages[-1].layers
        dest[name] = torch.cat((dest[name], row)) if name in dest else row.clone()
