# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Device-side recovery for range failures in mixed-width Hadamard transforms."""

import torch
import triton
import triton.language as tl

from ...utils.triton_jit import jit


@jit
def _nonfinite_fp32(value):
    # An all-ones FP32 exponent identifies both infinity and NaN.
    return (value.to(tl.uint32, bitcast=True) & 0x7F800000) == 0x7F800000


@jit
def _repair_mixed_output(
    original, factor, output, elements,
    width: tl.constexpr, inner: tl.constexpr,
    factor_stride0: tl.constexpr, factor_stride1: tl.constexpr,
    scale: tl.constexpr, output_tile: tl.constexpr, input_tile: tl.constexpr,
):
    start = tl.program_id(0) * output_tile
    positions = start + tl.arange(0, output_tile)
    current = tl.load(output + positions, positions < elements, other=0).to(tl.float32)
    invalid = _nonfinite_fp32(current)
    if tl.sum(invalid.to(tl.int32), axis=0):
        lanes = tl.arange(0, input_tile)
        for offset in range(output_tile):
            index = start + offset
            value = tl.load(output + index, index < elements, other=0).to(tl.float32)
            if _nonfinite_fp32(value):
                row = index // width
                factor_row = (index % width) // inner
                walsh_row = index % inner
                total = tl.full((input_tile,), 0, tl.float64)
                for tile in range(tl.cdiv(width, input_tile)):
                    columns = tile * input_tile + lanes
                    parity = (columns % inner) & walsh_row
                    parity = parity ^ (parity >> 16)
                    parity = parity ^ (parity >> 8)
                    parity = parity ^ (parity >> 4)
                    parity = parity ^ (parity >> 2)
                    parity = parity ^ (parity >> 1)
                    sign = (1 - 2 * (parity & 1)).to(tl.float64)
                    coefficients = tl.load(
                        factor + factor_row * factor_stride0 + (columns // inner) * factor_stride1,
                        columns < width,
                        other=0,
                    ).to(tl.float64)
                    source = tl.load(
                        original + row * width + columns, columns < width, other=0,
                    ).to(tl.float64)
                    total += source * sign * coefficients
                value_wide = tl.sum(total, axis=0) * scale
                tl.store(output + index, value_wide, index < elements)


def repair_mixed_output(original, factor, output, scale):
    width = original.shape[-2] * original.shape[-1]
    with torch.cuda.device(output.device):
        _repair_mixed_output[(triton.cdiv(output.numel(), 128),)](
            original, factor, output, output.numel(), width, original.shape[-1],
            *factor.stride(), scale, 128, min(1024, triton.next_power_of_2(width)), num_warps=4,
        )
    return output
