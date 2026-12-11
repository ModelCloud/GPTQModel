# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Opt-in native MLX QQQ weight quantization for Apple silicon."""

from functools import lru_cache


@lru_cache(maxsize=1)
def _qqq_group_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_qqq_group_update",
        input_names=["weights", "hinv", "scales", "zeros"],
        output_names=["quantized", "errors"],
        source="""
            // One threadgroup per row, lane j owning column j in a register.
            // The serial version kept all G values in one thread's registers
            // and walked the O(G^2) update alone; here the update is spread
            // across the lanes and only the quantize step is serial.
            threadgroup float shared_error[2];
            uint row = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            float value = weights[row * G + lane];
            float scale = scales[row];
            float zero = zeros[row];
            for (uint k = 0; k < G; ++k) {
                if (lane == k) {
                    float code = metal::clamp(metal::rint(value / scale) + zero,
                                              SIGNED ? -7.0f : 0.0f,
                                              SIGNED ? 7.0f : 15.0f);
                    float q = scale * (code - zero);
                    float error = (value - q) / hinv[k * G + k];
                    quantized[row * G + k] = q;
                    errors[row * G + k] = error;
                    shared_error[k & 1u] = error;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float error = shared_error[k & 1u];
                if (lane > k) {
                    value -= error * hinv[k * G + lane];
                }
            }
        """,
    )


_DYNAMIC_GRID_HEADER = """
    inline float qqq_group_scale(float minimum, float maximum) {
        float span = maximum - minimum;
        bool wide = metal::isfinite(minimum) && metal::isfinite(maximum)
            && metal::isinf(span);
        return wide ? maximum / 15.0f - minimum / 15.0f : span / 15.0f;
    }

    inline float2 qqq_group_code_bounds(float scale, float limit) {
        // The zero point is 8, so the negative endpoint is one step wider.
        if (metal::isfinite(scale) && scale > 0.0f && scale * 8.0f > limit) {
            float steps = metal::floor(limit / scale);
            if (scale * steps > limit) steps -= 1.0f;
            return float2(metal::max(0.0f, 8.0f - steps),
                          metal::min(15.0f, 8.0f + steps));
        }
        return float2(0.0f, 15.0f);
    }
"""


def _dynamic_grid_header(value_limit):
    import mlx.core as mx

    maximum = mx.finfo(mx.float32).max
    limit = maximum if value_limit is None else min(value_limit, maximum)
    return _DYNAMIC_GRID_HEADER + f"\nconstant float qqq_value_limit = {limit:.9e}f;\n"


@lru_cache(maxsize=4)
def _qqq_dynamic_group_kernel(value_limit=None):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_qqq_dynamic_group_update",
        header=_dynamic_grid_header(value_limit),
        input_names=["weights", "hinv"],
        output_names=["quantized", "errors", "scales", "zeros"],
        source="""
            // One threadgroup per row, lane j owning column j in a register.
            threadgroup float shared_error[2];
            threadgroup float shared_scale[1];
            threadgroup float shared_zero[1];
            threadgroup float shared_min[G];
            threadgroup float shared_max[G];
            uint row = threadgroup_position_in_grid.x;
            uint lane = thread_position_in_threadgroup.x;
            float value = weights[row * G + lane];
            shared_min[lane] = value;
            shared_max[lane] = value;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                // The range starts at zero, so a group that never goes
                // negative still gets a zero-centered grid. Min/max are exact,
                // so the scan order does not affect the result.
                float minimum = 0.0f;
                float maximum = 0.0f;
                for (uint i = 0; i < G; ++i) {
                    minimum = metal::min(minimum, shared_min[i]);
                    maximum = metal::max(maximum, shared_max[i]);
                }
                // The stored zero point is fixed at 8, so the range is
                // zero-centered even when the group never goes negative.
                maximum = metal::max(metal::abs(minimum), maximum);
                minimum = -maximum;
                if (minimum == 0.0f && maximum == 0.0f) {
                    minimum = -1.0f;
                    maximum = 1.0f;
                }
                shared_scale[0] = qqq_group_scale(minimum, maximum);
                shared_zero[0] = 8.0f;
                scales[row] = shared_scale[0];
                zeros[row] = shared_zero[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scale = shared_scale[0];
            float zero = shared_zero[0];
            float2 bounds = qqq_group_code_bounds(scale, qqq_value_limit);
            for (uint k = 0; k < G; ++k) {
                if (lane == k) {
                    float code = metal::clamp(
                        metal::rint(value / scale) + zero, bounds.x, bounds.y);
                    float q = scale * (code - zero);
                    float error = (value - q) / hinv[k * G + k];
                    quantized[row * G + k] = q;
                    errors[row * G + k] = error;
                    shared_error[k & 1u] = error;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float error = shared_error[k & 1u];
                if (lane > k) {
                    value -= error * hinv[k * G + lane];
                }
            }
        """,
    )


_WARP_BODY = """
    // Barrier-free variant: four contiguous columns per lane keep a 128-wide
    // group inside one warp, so the per-column error broadcast is a register
    // shuffle instead of a threadgroup round trip.
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint col0 = lane * 4u;
    float4 wv = *(const device float4*)&weights[row * G + col0];
    float w0 = wv.x;
    float w1 = wv.y;
    float w2 = wv.z;
    float w3 = wv.w;
%(setup)s
    for (uint k = 0; k < G; ++k) {
        float error = 0.0f;
        if (lane == (k >> 2)) {
            uint slot = k & 3u;
            float value = slot == 0u ? w0 : (slot == 1u ? w1 : (slot == 2u ? w2 : w3));
            float code = metal::clamp(metal::rint(value / scale) + zero,
                                      %(low)s, %(high)s);
            float q = scale * (code - zero);
            error = (value - q) / hinv[k * G + k];
            quantized[row * G + k] = q;
            errors[row * G + k] = error;
        }
        error = simd_shuffle(error, k >> 2);
        if (col0 + 3u >= k) {
            float4 hv = *(const device float4*)&hinv[k * G + col0];
            if (col0 + 0u >= k) w0 -= error * hv.x;
            if (col0 + 1u >= k) w1 -= error * hv.y;
            if (col0 + 2u >= k) w2 -= error * hv.z;
            if (col0 + 3u >= k) w3 -= error * hv.w;
        }
    }
"""

_WARP_FIXED_SETUP = """
    float scale = scales[row];
    float zero = zeros[row];
"""

_WARP_DYNAMIC_SETUP = """
    float minimum = metal::min(metal::min(w0, w1), metal::min(w2, w3));
    float maximum = metal::max(metal::max(w0, w1), metal::max(w2, w3));
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        minimum = metal::min(minimum, simd_shuffle_xor(minimum, offset));
        maximum = metal::max(maximum, simd_shuffle_xor(maximum, offset));
    }
    // The stored zero point is fixed at 8, so the range is zero-centered even
    // when the group never goes negative.
    minimum = metal::min(minimum, 0.0f);
    maximum = metal::max(maximum, 0.0f);
    maximum = metal::max(metal::abs(minimum), maximum);
    minimum = -maximum;
    if (minimum == 0.0f && maximum == 0.0f) {
        minimum = -1.0f;
        maximum = 1.0f;
    }
    float scale = qqq_group_scale(minimum, maximum);
    float zero = 8.0f;
    float2 bounds = qqq_group_code_bounds(scale, qqq_value_limit);
    if (lane == 0u) {
        scales[row] = scale;
        zeros[row] = zero;
    }
"""


@lru_cache(maxsize=1)
def _qqq_warp_group_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_qqq_group_update_warp",
        input_names=["weights", "hinv", "scales", "zeros"],
        output_names=["quantized", "errors"],
        source=_WARP_BODY % {
            "setup": _WARP_FIXED_SETUP,
            "low": "SIGNED ? -7.0f : 0.0f",
            "high": "SIGNED ? 7.0f : 15.0f",
        },
    )


@lru_cache(maxsize=4)
def _qqq_warp_dynamic_group_kernel(value_limit=None):
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="gptqmodel_qqq_dynamic_group_update_warp",
        header=_dynamic_grid_header(value_limit),
        input_names=["weights", "hinv"],
        output_names=["quantized", "errors", "scales", "zeros"],
        source=_WARP_BODY % {
            "setup": _WARP_DYNAMIC_SETUP,
            "low": "bounds.x",
            "high": "bounds.y",
        },
    )


def _qqq_fixed_params(group):
    import mlx.core as mx

    minimum = mx.minimum(mx.min(group, axis=1), 0)
    maximum = mx.maximum(mx.max(group, axis=1), 0)
    maximum = mx.maximum(mx.abs(minimum), maximum)
    minimum = -maximum
    empty = (minimum == 0) & (maximum == 0)
    minimum = mx.where(empty, -1, minimum)
    maximum = mx.where(empty, 1, maximum)
    return (maximum / 7)[:, None], mx.zeros((group.shape[0], 1))


def _qqq_quantize_weight_mlx(
    weight,
    inverse_hessian,
    *,
    group_size=128,
    return_loss,
    value_limit=None,
):
    """Return QQQ pseudo-quantized weights, scales, zeros, and extra scales.

    ``group_size=-1`` uses signed 4-bit codes and a single fixed row scale.
    ``group_size=128`` uses dynamic unsigned groups with zero point eight.
    Inputs are preordered and use the same upper inverse-Hessian factor as
    QQQ's Torch quantizer; activation ordering and MSE search are caller tasks.
    The result is not packed into a QQQ inference layout.
    """
    import mlx.core as mx

    from .mlx_native import _accurate_matmul_mlx

    if weight.ndim != 2 or not weight.shape[0] or not weight.shape[1]:
        raise ValueError("weight must be a nonempty rank-2 matrix")
    rows, columns = weight.shape
    if group_size not in (-1, 128):
        raise ValueError("QQQ group_size must be -1 or 128")
    if group_size == 128 and columns % 128:
        raise ValueError("QQQ group_size 128 must divide input width")
    if inverse_hessian.shape != (columns, columns):
        raise ValueError("inverse_hessian must match input width")
    if weight.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError("weight must have a supported floating dtype")
    if inverse_hessian.dtype != mx.float32:
        raise ValueError("inverse_hessian must be float32")

    original = weight.astype(mx.float32)
    fixed_scale, fixed_zero = (
        _qqq_fixed_params(original) if group_size == -1 else (None, None)
    )
    remaining = original
    quantized, scales, zeros, losses = [], [], [], []
    kernel = (
        _qqq_group_kernel() if group_size == -1 else _qqq_dynamic_group_kernel(value_limit)
    )
    warp_kernel = (
        _qqq_warp_group_kernel()
        if group_size == -1
        else _qqq_warp_dynamic_group_kernel(value_limit)
    )
    block = 128 if group_size == -1 else group_size
    for start in range(0, columns, block):
        end = min(start + block, columns)
        width = end - start
        group = mx.contiguous(remaining[:, :width])
        factor = mx.contiguous(inverse_hessian[start:end, start:end])
        # The warp variant needs a full 128-wide group so that its 32 lanes
        # cover it exactly; a shorter trailing block keeps the threadgroup
        # kernel.
        warp = width == 128
        if group_size == -1:
            q, error = (warp_kernel if warp else kernel)(
                inputs=[group, factor, fixed_scale, fixed_zero],
                template=[("G", width), ("SIGNED", True)],
                grid=(rows * (32 if warp else width), 1, 1),
                threadgroup=(32 if warp else width, 1, 1),
                output_shapes=[(rows, width), (rows, width)],
                output_dtypes=[mx.float32, mx.float32],
            )
        else:
            q, error, scale, zero = (warp_kernel if warp else kernel)(
                inputs=[group, factor],
                template=[("G", width)],
                grid=(rows * (32 if warp else width), 1, 1),
                threadgroup=(32 if warp else width, 1, 1),
                output_shapes=[(rows, width), (rows, width), (rows, 1), (rows, 1)],
                output_dtypes=[mx.float32] * 4,
            )
        quantized.append(q)
        if return_loss:
            losses.append(mx.sum(error * error) / 2)
        if group_size != -1:
            scales.append(scale)
            zeros.append(zero)
        if end < columns:
            remaining = remaining[:, width:] - _accurate_matmul_mlx(
                error, inverse_hessian[start:end, end:]
            )
            mx.eval(remaining)
    quantized_out = mx.concatenate(quantized, axis=1)
    # The exported INT8 channel scale must describe the quantized weight, not
    # the original one: error propagation can push max|Q| above max|W|, and a
    # scale fitted to W saturates the packed codes instead of reproducing the
    # in-memory Q. This matches the Torch path in `quantization/qqq.py`.
    maximum = mx.max(mx.abs(quantized_out), axis=1)
    scale_extra = mx.where(maximum == 0, 1, maximum)[:, None] / 127
    scales_out = (
        fixed_scale if group_size == -1 else mx.concatenate(scales, axis=1)
    )
    zeros_out = (
        fixed_zero if group_size == -1 else mx.concatenate(zeros, axis=1)
    )
    scale_extra_out = None if group_size == -1 else scale_extra
    loss_out = mx.sum(mx.stack(losses)) if return_loss else None
    result = quantized_out, scales_out, zeros_out, scale_extra_out, loss_out
    mx.eval(*(value for value in result if value is not None))
    return result


def qqq_quantize_weight_mlx(weight, inverse_hessian, *, group_size=128):
    """Return pseudo-quantized weights and QQQ scale metadata."""
    return _qqq_quantize_weight_mlx(
        weight,
        inverse_hessian,
        group_size=group_size,
        return_loss=False,
    )[:4]


def qqq_quantize_weight_mlx_with_loss(
    weight, inverse_hessian, *, group_size=128, value_limit=None
):
    """Return QQQ outputs and loss, optionally bounding grouped replay values."""
    return _qqq_quantize_weight_mlx(
        weight,
        inverse_hessian,
        group_size=group_size,
        return_loss=True,
        value_limit=value_limit,
    )


__all__ = ["qqq_quantize_weight_mlx", "qqq_quantize_weight_mlx_with_loss"]
