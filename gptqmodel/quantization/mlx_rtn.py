# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Opt-in native MLX weight-only RTN quantization."""

from functools import lru_cache

from .quantizer import SCALE_STORAGE_FLOOR


_RTN_SOURCE = """
    uint lane = thread_position_in_threadgroup.x & 31u;
    uint group = threadgroup_position_in_grid.y * WARPS
        + (thread_position_in_threadgroup.x >> 5u);
    if (group >= TOTAL) return;
    uint row = group / GROUPS;
    uint start = (group % GROUPS) * GROUP_SIZE;
    uint end = min(start + uint(GROUP_SIZE), uint(COLS));
    float minimum = 0.0f;
    float maximum = 0.0f;
    for (uint col = start + lane; col < end; col += 32) {
        float value = float(weight[row * COLS + col]);
        minimum = min(minimum, value);
        maximum = max(maximum, value);
    }
    minimum = simd_min(minimum);
    maximum = simd_max(maximum);
    if (SYMMETRIC) {
        // The stored zero point is fixed, so the range is
        // zero-centered even when the group never goes negative.
        maximum = max(-minimum, maximum);
        minimum = -maximum;
    }
    if (minimum == 0.0f && maximum == 0.0f) {
        minimum = -1.0f;
        maximum = 1.0f;
    }
    float span = maximum - minimum;
    bool wide = metal::isfinite(maximum) && metal::isfinite(minimum)
        && metal::isinf(span);
    float scale = wide ? maximum / float(MAXQ) - minimum / float(MAXQ)
                       : span / float(MAXQ);
    // _floor_scale_for_storage: a tiny nonzero group must still have a
    // scale that survives the FP16 checkpoint layout. Apply the floor
    // before the zero point and codes so they describe the same grid.
    if (scale >= 0.0f && scale < SCALE_FLOOR) {
        scale = SCALE_FLOOR;
    }
    float zero = SYMMETRIC ? float((MAXQ + 1) / 2) :
        metal::rint(-minimum / scale);
    if (lane == 0) {
        scales[group] = scale;
        zeros[group] = zero;
    }
    float lo = 0.0f;
    float hi = float(MAXQ);
    // Restrict the integer grid before reconstruction so replay and
    // later packing still describe the same affine codes.
    if (metal::isfinite(scale) && scale > 0.0f
        && scale * max(zero, float(MAXQ) - zero) > VALUE_LIMIT) {
        float steps = metal::floor(VALUE_LIMIT / scale);
        // A rounded division can admit one unrepresentable step.
        if (scale * steps > VALUE_LIMIT) steps -= 1.0f;
        lo = max(lo, zero - steps);
        hi = min(hi, zero + steps);
    }
    for (uint col = start + lane; col < end; col += 32) {
        float value = float(weight[row * COLS + col]);
        float code = metal::clamp(metal::rint(value / scale) + zero,
                                  lo, hi);
        float dequantized = scale * (code - zero);
        quantized[row * COLS + col] = OUTPUT_CAST(dequantized);
    }
"""


def _rtn_source(*, output_cast, value_limit, scale_floor):
    """Render the Metal source with its compile-time constants."""

    return (
        _RTN_SOURCE.replace("OUTPUT_CAST", output_cast)
        .replace("VALUE_LIMIT", f"{value_limit:.9e}f")
        .replace("SCALE_FLOOR", f"{scale_floor:.9e}f")
    )


@lru_cache(maxsize=6)
def _rtn_kernel(
    output_type="float32",
    value_limit=None,
    scale_floor=SCALE_STORAGE_FLOOR,
):
    import mlx.core as mx

    output_cast = {
        "float32": "float",
        "float16": "half",
        "bfloat16": "bfloat16_t",
    }[output_type]
    if value_limit is None:
        value_limit = mx.finfo(mx.float32).max
    return mx.fast.metal_kernel(
        name="gptqmodel_rtn_group_parallel",
        input_names=["weight"],
        output_names=["quantized", "scales", "zeros"],
        source=_rtn_source(
            output_cast=output_cast,
            value_limit=value_limit,
            scale_floor=scale_floor,
        ),
    )


def quantize_rtn_weight_mlx(weight, *, bits=4, group_size=128, sym=True, value_limit=None):
    """Return ``(dequantized_weight, scales, zeros, group_indices)``.

    The tensors follow Torch ``RTN.quantize`` for a two-dimensional linear
    weight with no smoothing. The caller keeps the weight resident in MLX.
    ``group_size=-1`` means one group per output row. Supply ``value_limit``
    when the weight is an FP32 working copy that will narrow for replay.
    """
    import mlx.core as mx

    if weight.ndim != 2 or not weight.shape[0] or not weight.shape[1]:
        raise ValueError("weight must be a nonempty 2D matrix")
    if bits not in (2, 3, 4, 5, 6, 7, 8):
        raise ValueError("bits must be an integer from 2 through 8")
    if group_size != -1 and group_size <= 0:
        raise ValueError("group_size must be positive or -1")

    rows, cols = weight.shape
    effective = cols if group_size == -1 else group_size
    groups = (cols + effective - 1) // effective
    # One 32-lane threadgroup per group launches millions of tiny threadgroups
    # for model-scale weights (2.79M at 17408x5120/group_size=32) and reached
    # only ~68 GB/s. Packing independent groups into the warps of a wider
    # threadgroup is arithmetically identical and measured 2.6x faster
    # (2.62 ms -> 1.01 ms at 17408x5120/group_size=32).
    warps = 8
    direct_input = weight.dtype in (mx.float16, mx.bfloat16, mx.float32)
    kernel_weight = mx.contiguous(weight) if direct_input else weight.astype(mx.float32)
    output_type = {
        mx.float16: "float16",
        mx.bfloat16: "bfloat16",
    }.get(weight.dtype, "float32")
    output_dtype = weight.dtype if direct_input else mx.float32
    output_limit = mx.finfo(output_dtype).max
    value_limit = output_limit if value_limit is None else min(output_limit, value_limit)
    quantized, scales, zeros = _rtn_kernel(output_type, value_limit)(
        inputs=[kernel_weight],
        template=[
            ("ROWS", rows),
            ("COLS", cols),
            ("GROUPS", groups),
            ("GROUP_SIZE", effective),
            ("MAXQ", (1 << bits) - 1),
            ("SYMMETRIC", int(sym)),
            ("WARPS", warps),
            ("TOTAL", rows * groups),
        ],
        grid=(warps * 32, (rows * groups + warps - 1) // warps, 1),
        threadgroup=(warps * 32, 1, 1),
        output_shapes=[(rows, cols), (rows, groups), (rows, groups)],
        output_dtypes=[output_dtype, mx.float32, mx.float32],
    )
    if not direct_input:
        quantized = quantized.astype(weight.dtype)
    indices = mx.arange(cols, dtype=mx.int32) // effective
    mx.eval(quantized, scales, zeros, indices)
    return quantized, scales, zeros, indices


__all__ = ["quantize_rtn_weight_mlx"]
