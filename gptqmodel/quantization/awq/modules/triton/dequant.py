# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Copied/adapted from the AWQ Triton kernels used in vLLM and GPT-QModel.
#
# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared packed INT4 fallback for full AWQ and tiled Paro outputs."""

import triton.language as tl

from gptqmodel.utils.triton_device import get_same_device_cm
from gptqmodel.utils.triton_jit import jit as triton_jit


@triton_jit
def _awq_shifts(rows: tl.constexpr, cols: tl.constexpr):
    # Reverse the AWQ lane permutation [0, 4, 1, 5, 2, 6, 3, 7].
    order = ((tl.arange(0, 2) * 4)[None, :] + tl.arange(0, 4)[:, None]).reshape(8)
    return tl.reshape(tl.broadcast_to((order * 4)[None, :], (rows * (cols // 8), 8)), (rows, cols))


@triton_jit
def _awq_lanes(words):
    words = tl.interleave(words, words)
    words = tl.interleave(words, words)
    return tl.interleave(words, words)


@triton_jit
def awq_dequantize_kernel(
    qweight_ptr,
    scales_ptr,
    zeros_ptr,
    group_size,
    result_ptr,
    num_words,
    word_start,
    tile_words,
    num_rows,
    BLOCK_SIZE_X: tl.constexpr,
    BLOCK_SIZE_Y: tl.constexpr,
    PARO: tl.constexpr = True,
    NEG_WEIGHT: tl.constexpr = False,
    NEG_SCALES: tl.constexpr = False,
    NEG_ZEROS: tl.constexpr = False,
):
    if not PARO:
        word_start = 0
        tile_words = num_words
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)

    offsets_y = pid_y * BLOCK_SIZE_Y + tl.arange(0, BLOCK_SIZE_Y)
    word_x = word_start + pid_x * BLOCK_SIZE_X + tl.arange(0, BLOCK_SIZE_X)
    offsets = num_words * offsets_y[:, None] + word_x[None, :]

    masks_y = offsets_y < num_rows
    masks_x = word_x < num_words
    masks = masks_y[:, None] & masks_x[None, :]

    result_offsets_y = offsets_y
    result_offsets_x = pid_x * BLOCK_SIZE_X * 8 + tl.arange(0, BLOCK_SIZE_X * 8)
    result_offsets = 8 * tile_words * result_offsets_y[:, None] + result_offsets_x[None, :]

    result_masks_y = result_offsets_y < num_rows
    result_masks_x = result_offsets_x < tile_words * 8
    result_masks = result_masks_y[:, None] & result_masks_x[None, :]

    iweights = tl.load(qweight_ptr + offsets, masks)
    if NEG_WEIGHT:
        iweights = -iweights
    iweights = _awq_lanes(iweights)
    shifts = _awq_shifts(BLOCK_SIZE_Y, BLOCK_SIZE_X * 8)
    iweights = (iweights >> shifts) & 0xF

    zero_offsets_y = pid_y * BLOCK_SIZE_Y // group_size + tl.arange(0, 1)
    zero_offsets = num_words * zero_offsets_y[:, None] + word_x[None, :]

    zero_masks_y = zero_offsets_y < num_rows // group_size
    zero_masks = zero_masks_y[:, None] & masks_x[None, :]

    zeros = tl.load(zeros_ptr + zero_offsets, zero_masks)
    if NEG_ZEROS:
        zeros = -zeros
    zeros = _awq_lanes(zeros)
    zeros = tl.broadcast_to(zeros, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))
    zeros = (zeros >> shifts) & 0xF

    scale_offsets_y = pid_y * BLOCK_SIZE_Y // group_size + tl.arange(0, 1)
    scale_offsets_x = (
        word_start * 8
        + pid_x * BLOCK_SIZE_X * 8
        + tl.arange(0, BLOCK_SIZE_X * 8)
    )
    scale_offsets = num_words * 8 * scale_offsets_y[:, None] + scale_offsets_x[None, :]
    scale_masks_y = scale_offsets_y < num_rows // group_size
    scale_masks_x = scale_offsets_x < num_words * 8
    scale_masks = scale_masks_y[:, None] & scale_masks_x[None, :]

    scales = tl.load(scales_ptr + scale_offsets, scale_masks)
    if NEG_SCALES:
        scales = -scales
    scales = tl.broadcast_to(scales, (BLOCK_SIZE_Y, BLOCK_SIZE_X * 8))

    if PARO:
        # Match the native decoder: an FP16 scale rounds the product in half
        # before a narrower/wider output cast, while FP32 and BF16 scales
        # already carry the output precision needed.  This keeps direct
        # FP16-scale -> BF16/FP32 decode bitwise equal to decoding in the
        # scale dtype and casting afterwards.
        iweights = (iweights - zeros) * scales
        if scales_ptr.dtype.element_ty == tl.float16:
            iweights = iweights.to(tl.float16)
    else:
        COMPUTE_DTYPE: tl.constexpr = (
            tl.float64 if result_ptr.type.element_ty == tl.float64 else tl.float32
        )
        iweights = (iweights - zeros).to(COMPUTE_DTYPE) * scales.to(COMPUTE_DTYPE)
    iweights = iweights.to(result_ptr.type.element_ty)
    tl.store(result_ptr + result_offsets, iweights, result_masks)


@triton_jit
def _full_awq(qweight, scales, zeros, group_size, result, x, y, bx: tl.constexpr, by: tl.constexpr):
    awq_dequantize_kernel(qweight, scales, zeros, group_size, result, x, 0, x, y, bx, by, False)


def _dequantize_fallback(
    qweight, scales, qzeros, group_size, result, word_start, tile_words, block_size_x, block_size_y, *, paro,
):
    y, x = qweight.shape
    grid = ((tile_words + block_size_x - 1) // block_size_x, (y + block_size_y - 1) // block_size_y)
    with get_same_device_cm(qweight):
        if paro:
            awq_dequantize_kernel[grid](
                qweight, scales, qzeros, group_size, result, x, word_start, tile_words, y, block_size_x, block_size_y,
                NEG_WEIGHT=qweight.is_neg(), NEG_SCALES=scales.is_neg(), NEG_ZEROS=qzeros.is_neg(),
            )
        else:
            _full_awq[grid](qweight, scales, qzeros, group_size, result, x, y, block_size_x, block_size_y)
    return result
