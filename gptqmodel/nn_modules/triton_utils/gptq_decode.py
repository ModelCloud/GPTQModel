# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared Triton GPTQ decode and compensated-sum helpers for repair paths.

See ``docs/triton-dispatch.md#bf16-cancellation-overflow-repair``.
"""

import triton.language as tl

from gptqmodel.utils.triton_jit import jit as triton_jit

from .gptq_indexing import g_idx_offsets


@triton_jit
def decode_gptq_weight_row(
    qweight_ptr,
    scales_ptr,
    qzeros_ptr,
    g_idx_ptr,
    k,
    cols,
    col_mask,
    in_features: tl.constexpr,
    out_features: tl.constexpr,
    num_groups: tl.constexpr,
    g_idx_stride: tl.constexpr,
    bits: tl.constexpr,
):
    """Decode ``(codes - zeros) * scales`` for one input channel ``k``.

    ``cols`` is the vector of output-feature indices.  This general gather
    form is used by the rare repair branches; the hot fused kernels keep their
    packed-word and uniform-group fast paths.
    """

    pack_factor: tl.constexpr = 32 // bits
    maxq: tl.constexpr = (1 << bits) - 1
    group = tl.load(g_idx_ptr + g_idx_offsets(k, in_features, g_idx_stride))
    group = tl.where(group < 0, group + num_groups, group)
    group_mask = (group >= 0) & (group < num_groups)
    mask = group_mask & col_mask
    weight_words = tl.load(
        qweight_ptr + (k // pack_factor) * out_features + cols,
        mask,
        other=0,
    )
    zero_words = tl.load(
        qzeros_ptr
        + group * (out_features // pack_factor)
        + cols // pack_factor,
        mask,
        other=0,
    )
    scales = tl.load(
        scales_ptr + group * out_features + cols,
        mask,
        other=0,
    ).to(tl.float32)
    codes = (weight_words >> ((k % pack_factor) * bits)) & maxq
    zeros = (zero_words >> ((cols % pack_factor) * bits)) & maxq
    return (codes - zeros).to(tl.float32) * scales


@triton_jit
def neumaier_update(acc, comp, term):
    """Add ``term`` to ``(acc, comp)`` with Neumaier compensated summation.

    A finite FP32 dot can have terms far beyond the final result's magnitude
    (for example ``2**128`` and ``-2**128`` cancelling to leave ``1``).  Plain
    FP64 accumulation can still drop the small residual when it is added to a
    huge partial sum before the cancellation.  Tracking the lost low-order
    part preserves that residual; only the rare repair path pays for it.
    """

    total = acc + term
    comp += tl.where(
        tl.abs(acc) >= tl.abs(term),
        (acc - total) + term,
        (term - total) + acc,
    )
    return total, comp
