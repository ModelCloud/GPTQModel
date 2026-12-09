# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# EXL3 quantization formats: TurboDerp and ExLlamaV3 contributors.

"""Native MLX blockwise RMS reductions for EXL3 regularization."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _exl3_block_rms_columns_blocks_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_exl3_block_rms_columns_blocks",
        input_names=["input"],
        output_names=["blocks"],
        source="""
            uint column = thread_position_in_grid.x;
            uint block = thread_position_in_grid.y;
            if (column >= COLUMNS || block >= BLOCKS) return;

            // One thread per 32-row block keeps the per-block accumulation
            // order identical to the serial reference while exposing every
            // block to the GPU in parallel.
            uint begin = block * 32u;
            uint stop = metal::min(begin + 32u, uint(ROWS));
            float total = 0.0f;
            for (uint row = begin; row < stop; ++row) {
                float value = input[row * COLUMNS + column];
                total += value * value;
            }
            blocks[block * COLUMNS + column] = total;
        """,
    )


@lru_cache(maxsize=1)
def _exl3_block_rms_columns_reduce_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_exl3_block_rms_columns_reduce",
        input_names=["blocks"],
        output_names=["output"],
        source="""
            uint column = thread_position_in_grid.x;
            if (column >= COLUMNS) return;

            float total = 0.0f;
            for (uint block = 0; block < BLOCKS; ++block) {
                total += blocks[block * COLUMNS + column];
            }
            output[column] = metal::sqrt(total / float(ROWS));
        """,
    )


@lru_cache(maxsize=1)
def _exl3_block_rms_rows_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_exl3_block_rms_rows",
        input_names=["input"],
        output_names=["output"],
        source="""
            // Eight warps cooperate on one row: each warp reduces one 32-column
            // block with the same shuffle tree the serial kernel used, so the
            // result stays bit-identical while the row gets 8x the lanes.
            threadgroup float block_sums[WARPS];

            uint lane = thread_position_in_threadgroup.x;
            uint warp = lane / 32u;
            uint lane_in_warp = lane % 32u;
            uint row = threadgroup_position_in_grid.x;
            float total = 0.0f;

            for (uint block = 0; block < COLUMNS; block += WARPS * 32u) {
                uint column = block + warp * 32u + lane_in_warp;
                float value = column < COLUMNS
                    ? input[row * COLUMNS + column]
                    : 0.0f;

                float block_sum = value * value;
                for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                    block_sum += simd_shuffle_down(block_sum, offset);
                }
                if (lane_in_warp == 0u) block_sums[warp] = block_sum;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (lane == 0u) {
                    for (uint index = 0; index < WARPS; ++index) {
                        total += block_sums[index];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lane == 0u) output[row] = metal::sqrt(total / float(COLUMNS));
        """,
    )


_ROWS_KERNEL_WARPS = 8


def exl3_block_rms_mlx(matrix, *, axis: int):
    """Compute EXL3's float32 RMS scales in blocks of 32 values.

    ``axis=0`` returns one scale per column with shape ``(1, columns)``.
    ``axis=1`` returns one scale per row with shape ``(rows, 1)``. This matches
    the keep-dimension layout used by EXL3 regularization.
    """
    import mlx.core as mx

    matrix = mx.array(matrix)
    if matrix.ndim != 2 or any(dimension == 0 for dimension in matrix.shape):
        raise ValueError("matrix must be a nonempty rank-two array")
    if matrix.dtype != mx.float32:
        raise ValueError("matrix must have float32 dtype")
    if not isinstance(axis, int) or isinstance(axis, bool) or axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")

    rows, columns = matrix.shape
    if axis == 0:
        blocks = (rows + 31) // 32
        block_sums = _exl3_block_rms_columns_blocks_kernel()(
            inputs=[mx.contiguous(matrix)],
            template=[
                ("ROWS", rows),
                ("COLUMNS", columns),
                ("BLOCKS", blocks),
            ],
            grid=(columns, blocks, 1),
            threadgroup=(min(columns, 256), 1, 1),
            output_shapes=[(blocks, columns)],
            output_dtypes=[mx.float32],
        )[0]
        output_shape = (1, columns)
        output = _exl3_block_rms_columns_reduce_kernel()(
            inputs=[block_sums],
            template=[
                ("ROWS", rows),
                ("COLUMNS", columns),
                ("BLOCKS", blocks),
            ],
            grid=(columns, 1, 1),
            threadgroup=(min(columns, 256), 1, 1),
            output_shapes=[output_shape],
            output_dtypes=[mx.float32],
        )[0]
    else:
        output_shape = (rows, 1)
        output = _exl3_block_rms_rows_kernel()(
            inputs=[mx.contiguous(matrix)],
            template=[
                ("COLUMNS", columns),
                ("WARPS", _ROWS_KERNEL_WARPS),
            ],
            grid=(rows * 32 * _ROWS_KERNEL_WARPS, 1, 1),
            threadgroup=(32 * _ROWS_KERNEL_WARPS, 1, 1),
            output_shapes=[output_shape],
            output_dtypes=[mx.float32],
        )[0]
    # The reduction kernels propagate non-finite inputs into the scales, so a
    # single small check replaces the full-matrix scan this used to run. The
    # ``item()`` call is what materializes ``output``; evaluating it first would
    # add a second device round trip.
    if not bool(mx.all(mx.isfinite(output)).item()):
        raise ValueError("matrix must contain only finite values")
    return output


__all__ = ["exl3_block_rms_mlx"]
