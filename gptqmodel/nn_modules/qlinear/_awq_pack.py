# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel_torch.awq import _AWQ_AFFINE_TILE_ELEMENTS, awq_affine_codes, pack_awq

from ._pack_validation import validate_pack_tensor


def pack_affine_awq(weight, scales, zeros, group_size, bits, *, context, weight_dtype=torch.float32):
    """Pack natural output rows in bounded tiles aligned to checkpoint words."""
    n, k = weight.shape
    shape = (n, (k + group_size - 1) // group_size)
    for field, value in (("scales", scales), ("zeros", zeros)):
        validate_pack_tensor(value, context=context, field=field, shape=shape, dtype=None)

    def pack_rows(rows: slice):
        codes = awq_affine_codes(
            weight[rows], scales[rows], zeros[rows], group_size, (1 << bits) - 1,
            weight_dtype=weight_dtype,
        )
        return pack_awq(codes.t(), zeros[rows].t().to(torch.int32), bits)

    # Every 32 output rows end on a word boundary for all supported
    # widths. Only the last tile can require bit-stream padding.
    tile_rows = 32 * max(1, _AWQ_AFFINE_TILE_ELEMENTS // max(32 * k, 1))
    if n <= tile_rows:
        qweight, qzeros = pack_rows(slice(None))
    else:
        words = (n * bits + 31) // 32
        qweight = weight.new_empty((k, words), dtype=torch.int32)
        qzeros = zeros.new_empty((shape[1], words), dtype=torch.int32)
        for start in range(0, n, tile_rows):
            stop = min(n, start + tile_rows)
            packed, packed_zeros = pack_rows(slice(start, stop))
            columns = slice(start * bits // 32, (stop * bits + 31) // 32)
            qweight[:, columns].copy_(packed)
            qzeros[:, columns].copy_(packed_zeros)
            del packed, packed_zeros
    return qweight, qzeros
