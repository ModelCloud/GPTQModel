# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare global and independent row-tile NFX windows using the production CUDA codec."""

import statistics
import time

import torch

from gptqmodel.quantization.iterative_nfx import PackedRows, pack_rows
from gptqmodel_nfx import format_for


def measure(matrix, rows):
    tiles = matrix.split(rows)
    times = []
    for iteration in range(13):
        stats = {}
        torch.cuda.synchronize()
        start = time.perf_counter()
        payload = []
        for tile in tiles:
            packed = pack_rows(tile, stats)
            # A dense view would retain every row of the original allocation.
            payload.append(tile.clone() if packed is tile and len(tiles) > 1 else packed)
        del packed
        torch.cuda.synchronize()
        if iteration >= 3:
            times.append((time.perf_counter() - start) * 1000)
        if iteration == 0:
            for source, result in zip(tiles, payload, strict=True):
                if not isinstance(result, PackedRows):
                    assert torch.equal(result.view(torch.uint8), source.view(torch.uint8))
                    continue
                decoded = format_for(matrix.dtype).decode(result.packed, result.escapes, result.base // 2)
                assert torch.equal(decoded.view(torch.uint8), source.view(torch.uint8))
        del payload
    print(matrix.dtype, rows, round(statistics.median(times), 3), stats, flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    weight = torch.randn(4096, 4096, device="cuda") * 0.02
    inputs = torch.randn_like(weight)
    gram = (inputs.T @ inputs / len(inputs)).double()
    print("dtype tile_rows median_pack_ms counters")
    for case in ("normal", "outlier"):
        print(case)
        if case == "outlier":
            weight[0, 0] = 4
        for matrix in (weight, weight.double() @ gram):
            for height in (4096, 1024, 256):
                measure(matrix, height)
