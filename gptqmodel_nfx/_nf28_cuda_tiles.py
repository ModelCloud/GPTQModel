# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 GPU layout with coalesced tiles and sparse exponent corrections."""

from dataclasses import replace

import torch

from ._nf28_planes import _restore_outliers


def _tiles(tensor, width):
    return tensor.reshape(-1, 64, tensor.shape[1] // width, width).transpose(1, 2)


def retile(planes):
    """Move the sole runtime weight into 64×64 tiles, retaining every FP32 bit."""
    k, n = planes.high.shape
    if k % 64 or n % 64:
        return planes
    high = torch.empty_like(planes.high)
    mid = torch.empty_like(planes.mid)
    tail = torch.empty_like(planes.tail)
    ids = torch.empty((k // 64, n // 64, 8, 4), device=high.device, dtype=torch.int16)
    adjustments = [torch.zeros((1, 128), device=high.device, dtype=torch.int8)]
    count = 0
    for block in range(k // 64):
        rows = slice(block * 64, (block + 1) * 64)
        upper = planes.high[rows].int()
        pair = planes.tail[rows].int()
        low = (planes.mid[rows].int() << 4) | torch.stack((pair & 15, pair >> 4), -1).reshape(64, n)
        correction = torch.zeros_like(low, dtype=torch.int8)
        if planes.tag >= 0:
            mask, raw = _restore_outliers(upper, low, planes.outliers, planes.tag)
            delta = ((raw >> 23) & 255) - 2 * planes.exp_base
            upper[mask] = ((raw >> 16) & 32768) | ((delta & 15) << 11) | ((raw >> 12) & 2047)
            low[mask] = raw & 4095
            correction[mask] = (delta >> 4).to(torch.int8)
        high[rows] = _tiles(upper, 64).reshape(64, n).to(torch.uint16)
        mid[rows] = _tiles((low >> 4).byte(), 64).reshape(64, n)
        pair = ((low[:, ::2] & 15) | ((low[:, 1::2] & 15) << 4)).byte()
        tail[rows] = _tiles(pair, 32).reshape(64, n // 2)
        microtiles = _tiles(correction, 64).reshape(-1, 8, 8, 4, 16).transpose(2, 3).reshape(-1, 128)
        flagged = (microtiles != 0).any(1)
        selected = microtiles[flagged]
        if count + len(selected) > 32767:
            return planes
        ids[block] = torch.where(flagged, flagged.int().cumsum(0) + count, 0).reshape_as(ids[block]).short()
        adjustments.append(selected)
        count += len(selected)
    data = torch.cat([ids.flatten().view(torch.uint8), torch.cat(adjustments).flatten().view(torch.uint8)])
    if data.numel() >= n * k // 2:
        return planes
    return replace(planes, high=high, mid=mid, tail=tail, outliers=data.view(torch.int32), tag=-2)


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
