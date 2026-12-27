# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Element offsets for fused GPTQ group gathers (docs/triton-dispatch.md)."""

import triton.language as tl

from gptqmodel.utils.triton_jit import jit as triton_jit


@triton_jit
def g_idx_offsets(rows, in_features: tl.constexpr, stride: tl.constexpr):
    # Only valid input rows contribute to a load. Widen before multiplying
    # when the last valid row can exceed a signed 32-bit element offset.
    offset_dtype: tl.constexpr = tl.int64 if (in_features - 1) * stride > 0x7FFF_FFFF else tl.int32
    return rows.to(offset_dtype) * stride
