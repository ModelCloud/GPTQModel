# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Strided activation row layouts shared by the native W4A and QQQ quantizers.

Both kernels quantize a row of ``width`` elements and write contiguous output
rows.  A caller's activation may be a padded, column-strided or higher-rank
view, so the launch grid is derived from the tensor's strides instead of
materializing a contiguous copy.
"""

from __future__ import annotations

import itertools

import torch


def row_layout(x: torch.Tensor):
    """Collapse a tensor's axes into rows, an outer grid axis and leftovers.

    Leading axes whose stride continues the row stride join the row count.
    The remaining leading axes collapse into one outer axis when their strides
    are linear in row-major order; any axes left over are returned as a count
    to loop over.
    """
    if x.ndim == 1:
        return 1, 0, x.stride(-1), 0, 1, 0
    rows = x.size(-2)
    row_stride = x.stride(-2)
    axis = x.ndim - 3
    while axis >= 0 and x.stride(axis) == row_stride * rows:
        rows *= x.size(axis)
        axis -= 1
    if axis >= 0:
        outer_stride = x.stride(axis)
        outer_count = x.size(axis)
        axis -= 1
        while axis >= 0 and x.stride(axis) == outer_stride * outer_count:
            outer_count *= x.size(axis)
            axis -= 1
    else:
        outer_stride = 0
        outer_count = 1
    return rows, row_stride, x.stride(-1), outer_stride, outer_count, axis + 1


def iter_row_blocks(x: torch.Tensor, width: int):
    """Yield contiguous launch blocks for quantizing ``width``-wide rows.

    Each item is ``(base_ptr, rows, row_stride, col_stride, outer_stride,
    outer_count, row_offset)``.  ``row_offset`` is the first output row of the
    block; the caller offsets the output pointers by it.  ``outer_count`` is
    already chunked to the ``gridDim.y`` limit.
    """
    total_rows = x.numel() // width
    if x.is_contiguous():
        yield x.data_ptr(), total_rows, width, 1, 0, 1, 0
        return
    rows, row_stride, col_stride, outer_stride, outer_count, leftover_dims = row_layout(x)
    leftovers = x.shape[:leftover_dims]
    leftover_strides = [0] * leftover_dims
    stride = 1
    for axis in range(leftover_dims - 1, -1, -1):
        leftover_strides[axis] = stride
        stride *= leftovers[axis]
    element = x.element_size()
    for combo in itertools.product(*(range(size) for size in leftovers)):
        flat_left = sum(index * stride for index, stride in zip(combo, leftover_strides))
        source = x[combo] if leftover_dims else x
        base_rows = flat_left * outer_count * rows
        for outer_start in range(0, outer_count, 65535):
            chunk = min(65535, outer_count - outer_start)
            yield (
                source.data_ptr() + outer_start * outer_stride * element,
                rows,
                row_stride,
                col_stride,
                outer_stride,
                chunk,
                base_rows + outer_start * rows,
            )


def vector_width(x: torch.Tensor, width: int) -> int:
    """Return the largest vector load width safe for a strided quantizer row."""
    if width % 4 or x.data_ptr() % (4 * x.element_size()):
        return 1
    if x.is_contiguous():
        return 4
    _, row_stride, col_stride, outer_stride, _, leftover_dims = row_layout(x)
    if (
        col_stride == 1
        and row_stride % 4 == 0
        and outer_stride % 4 == 0
        and all(x.stride(axis) % 4 == 0 for axis in range(leftover_dims))
    ):
        return 4
    return 1
