# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math
from functools import lru_cache
from typing import Optional

import torch


@torch.inference_mode(False)
def _build_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    matrix = torch.ones((1, 1), dtype=dtype, device=device)
    while matrix.shape[0] < n:
        matrix = torch.cat(
            (
                torch.cat((matrix, matrix), dim=1),
                torch.cat((matrix, -matrix), dim=1),
            ),
            dim=0,
        )
    return matrix / math.sqrt(n)


@lru_cache(maxsize=16)
def _cached_hadamard(n: int, device: torch.device, dtype: torch.dtype, stream_id: Optional[int]) -> torch.Tensor:
    return _build_hadamard(n, device, dtype)


def make_hadamard(n: int, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the normalized ``n x n`` Sylvester Hadamard matrix.

    ``H[i, j] = (-1) ** popcount(i & j) / sqrt(n)`` is orthogonal
    (``H @ H.T == I``).  MACaQ applies it block-diagonally over 32-wide
    MXFP4 groups so the rotation never mixes two scale groups.

    Matrices are cached by size, concrete device, dtype and stream. Treat the
    returned tensor as read-only; callers that mutate a matrix must clone it.
    """

    if n <= 0 or n & (n - 1):
        raise ValueError(f"MACaQ: Hadamard size must be a positive power of two, got {n}.")
    probe = torch.empty(0, dtype=torch.float32, device=device)
    device = probe.device
    # Never publish tracing tensors or graph-private storage to eager callers.
    if type(probe) is not torch.Tensor or torch.compiler.is_compiling():
        return _build_hadamard(n, device, dtype)
    stream_id = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return _build_hadamard(n, device, dtype)
            # Keep asynchronous construction and subsequent reads ordered.
            stream_id = torch.cuda.current_stream().cuda_stream
    return _cached_hadamard(n, device, dtype, stream_id)
