# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 GPU layout with coalesced tiles and sparse exponent corrections."""

import torch


def decode_tiles(planes):
    """Restore logical [N,K] IEEE bits from tiled planes and exponent adjustments."""
    k, n = planes.high.shape
    ids_bytes = (k * n // 128) * 2
    data = planes.outliers.view(torch.uint8)
    ids = data[:ids_bytes].view(torch.int16).reshape(k // 64, n // 64, 8, 4)
    adjustments = data[ids_bytes:].view(torch.int8).reshape(-1, 128)
    result = torch.empty((n, k), dtype=torch.int32, device=planes.high.device)
    for block in range(k // 64):
        rows = slice(block * 64, (block + 1) * 64)
        high = planes.high[rows].reshape(-1, 64, 64).int()
        mid = planes.mid[rows].reshape(-1, 64, 64).int()
        tail = planes.tail[rows].reshape(-1, 64, 32).int()
        low = (mid << 4) | torch.stack((tail & 15, tail >> 4), -1).reshape_as(mid)
        corr = adjustments[ids[block].long()].reshape(-1, 8, 4, 8, 16).transpose(2, 3).reshape_as(high)
        exp = 2 * planes.exp_base + ((high >> 11) & 15) + (corr.int() << 4)
        bits = ((high & 32768) << 16) | (exp << 23) | ((high & 2047) << 12) | low
        result[:, rows] = bits.transpose(0, 1).reshape(64, n).T
    return result.view(torch.float32)
