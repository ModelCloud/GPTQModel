# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Row-parallel GPTQ block update on Metal.

GPTQ's column loop is sequential in the *column* direction, but every row's
update only needs that row's error and the shared inverse-Hessian row, so all
rows are independent. On MPS the eager loop is dispatch-bound: a 4096x4096
layer spends about 13 tiny kernel launches per column, ~355 ms in total.

This kernel gives one threadgroup to each row: lane ``j`` keeps column ``j`` of
the block in a register, a double-buffered shared scalar carries the current
column's error, and the whole block is one dispatch with a single barrier per
column. Arithmetic mirrors the eager loop operation for operation in FP32, so
the returned codes, the updated weight block, the elementwise loss terms and
the scaled errors are bit-identical to ``torch``. Only the *reduction order* of
the loss differs, which is why the sum stays on the caller's side.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


try:  # CPU-only hosts must still import the quantization pipeline.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple installs
    mx = None


#: Template name of the kernel; one specialization per block width.
_KERNEL_NAME = "gptqmodel_gptq_block_update_v2"

#: Env switch to force the eager torch column loop (``1`` disables the kernel).
DISABLE_ENV = "GPTQMODEL_DISABLE_MLX_GPTQ_BLOCK"


@dataclass(frozen=True)
class BlockFit:
    """The grid a block segment should fit for itself on Metal.

    Mirrors the arguments ``Quantizer.find_params`` receives for a weight fit,
    so the kernel reproduces that fit instead of the caller issuing it: the
    segment's group width, and whether the grid is symmetric, groupwise (QQQ),
    and bounded by the module dtype's finite range.
    """

    width: int
    sym: bool
    groupwise: bool
    scale_min: object = 0.0
    value_limit: object = None


_FIT_SOURCE = r"""
    // The group's grid, fitted from the same reduction ``find_params`` runs:
    // ``aminmax`` over the group's columns, then the arithmetic of
    // ``_affine_scale`` / ``_floor_scale_for_storage`` / ``_finite_code_bounds``
    // copied operation for operation from ``mlx_grid_fit``, which is already
    // bit-identical to the torch fit.  Folding it in here removes the fit's own
    // dispatch and, more importantly, the two device synchronizations its
    // torch/MLX hand-off costs per group.
    float g_lo = 0.0f;
    float g_hi = 0.0f;
    int g_nan = 0;
    for (uint k = START + lane; k < STOP; k += B) {
        float v = origin[base + k];
        if (v != v) g_nan = 1;
        g_lo = metal::min(g_lo, v);
        g_hi = metal::max(g_hi, v);
    }
    red_lo[lane] = g_lo;
    red_hi[lane] = g_hi;
    red_nan[lane] = g_nan;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = B / 2u; step > 0u; step >>= 1u) {
        if (lane < step) {
            red_lo[lane] = metal::min(red_lo[lane], red_lo[lane + step]);
            red_hi[lane] = metal::max(red_hi[lane], red_hi[lane + step]);
            red_nan[lane] |= red_nan[lane + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float lo = red_lo[0];
        float hi = red_hi[0];
        // ``aminmax`` propagates NaN and ``metal::min/max`` do not.
        if (red_nan[0]) { lo = NAN; hi = NAN; }
        if (SYM) { hi = metal::max(metal::abs(lo), hi); lo = -hi; }
        bool both_zero = SYM ? (hi == 0.0f) : (lo == 0.0f && hi == 0.0f);
        if (both_zero) { lo = lo - 1.0f; hi = hi + 1.0f; }

        // _affine_scale, including the guard for a span that overflows to inf.
        float s;
        if (GROUPWISE) {
            s = hi / float(MAXQ);
        } else {
            float span = hi - lo;
            bool wide = metal::isfinite(hi) && metal::isfinite(lo)
                && metal::isinf(span);
            s = wide ? (hi / float(MAXQ) - lo / float(MAXQ))
                     : (span / float(MAXQ));
        }
        // _floor_scale_for_storage
        if (s >= 0.0f && s < fit_scale_min[row]) s = fit_scale_min[row];
        float z;
        if (GROUPWISE) z = 0.0f;
        else if (SYM) z = float((MAXQ + 1) / 2);
        else z = metal::rint(-lo / s);

        // _finite_code_bounds
        float clo = 0.0f;
        float chi = float(MAXQ);
        if (HAS_LIMIT) {
            float lim = fit_value_limit[row];
            bool usable = metal::isfinite(s) && (s > 0.0f)
                && metal::isfinite(lim) && (lim >= 0.0f);
            float safe_s = usable ? s : 1.0f;
            float safe_l = usable ? lim : 0.0f;
            float steps = metal::floor(safe_l / safe_s);
            if (safe_s * steps > safe_l) steps = steps - 1.0f;
            steps = usable ? metal::max(steps, 0.0f) : float(MAXQ);
            float tlo = GROUPWISE ? -steps : (z - steps);
            float thi = GROUPWISE ? steps : (z + steps);
            float lmin = GROUPWISE ? -float(MAXQ) : 0.0f;
            // Ternary clamps: ``metal::clamp`` drops NaN, ``torch.clamp`` keeps it.
            clo = tlo < lmin ? lmin : (tlo > float(MAXQ) ? float(MAXQ) : tlo);
            chi = thi < 0.0f ? 0.0f : (thi > float(MAXQ) ? float(MAXQ) : thi);
            clo = clo < chi ? clo : chi;
        }
        fitted[0] = s;
        fitted[1] = z;
        fitted[2] = clo;
        fitted[3] = chi;
        fit_scale[row] = s;
        fit_zero[row] = z;
        fit_code_lo[row] = clo;
        fit_code_hi[row] = chi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_SOURCE_TEMPLATE = r"""
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint base = row * B;
    // Threadgroup memory is block-scoped, so the fit's reduction scratch is
    // declared here and only used when FIT is on.
    threadgroup float red_lo[B];
    threadgroup float red_hi[B];
    threadgroup int red_nan[B];
    threadgroup float fitted[4];
    if (FIT) {
%(fit)s    }
    // Double-buffered so the next column can publish its error while the
    // previous one is still being consumed: one barrier per column instead of
    // two.  Two columns apart, a slot is only rewritten after a barrier every
    // lane has passed since its read, so the reuse is ordered.
    threadgroup float shared_delta[2];
    threadgroup float shared_value[2];
    float scale = FIT ? fitted[0] : scales[row];
    float zero = FIT ? fitted[1] : zeros[row];
    float code_lo = FIT ? fitted[2] : 0.0f;
    float code_hi = FIT ? fitted[3] : float(MAXQ);
    // Lane j owns column j in a register.  The in-block propagation only ever
    // touches column j from lane j, so the updated value is already local to
    // the lane that will quantize it -- no second barrier and no threadgroup
    // round-trip for the weights.
    float w = weight[base + lane];
    for (uint i = START; i < STOP; ++i) {
        if (lane == i) {
            // ``rint`` is round-half-to-even, matching ``torch.round``; the
            // division and the dequantization keep the eager loop's order.
            float code = metal::clamp(metal::rint(w / scale) + zero, code_lo, code_hi);
            float q = scale * (code - zero);
            float d = hinv[i * B + i];
            float raw = w - q;
            float scaled = raw / d;
            quantized[base + i] = q;
            scaled_error[base + i] = scaled;
            if (HAS_CORRECTION) {
                pre_update[base + i] = w;
            }
            // The loss term is the same elementwise expression the eager loop
            // builds with ``raw.square() / diagonal.square()`` and then halves;
            // folding it here saves two passes over the block per group.
            losses[base + i] = ((raw * raw) / (d * d)) * 0.5f;
            shared_delta[i & 1u] = scaled;
            shared_value[i & 1u] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float delta = shared_delta[i & 1u];
        if (HAS_CORRECTION) {
            // GPTAQ subtracts the activation correction from the same step:
            // ``w -= delta * Hinv[i, j] - value * P[i, j]``, with ``value`` the
            // column's pre-update working weight, exactly like the eager loop.
            float value = shared_value[i & 1u];
            if (lane >= i) {
                float step = delta * hinv[i * B + lane];
                float fix = value * correction[i * B + lane];
                w = w - (step - fix);
            }
        } else if (lane >= i) {
            // Two roundings, exactly like ``mul`` then ``sub`` in torch: a
            // contracted FMA would change the last bit of the weight.
            float step = delta * hinv[i * B + lane];
            w = w - step;
        }
    }
    updated[base + lane] = w;
"""

_SOURCE = _SOURCE_TEMPLATE % {"fit": _FIT_SOURCE}

#: Widest block the barrier-free warp kernel covers.  Four columns per lane
#: keeps the whole block inside one warp, which is what turns the per-column
#: error broadcast into a register shuffle.
_WARP_BLOCK_MAX = 128

_WARP_FIT_SOURCE = r"""
    float g_lo = 0.0f;
    float g_hi = 0.0f;
    int g_nan = 0;
    for (uint k = START + lane; k < STOP; k += uint(NT)) {
        float v = origin[base + k];
        if (v != v) g_nan = 1;
        g_lo = metal::min(g_lo, v);
        g_hi = metal::max(g_hi, v);
    }
    red_lo[lane] = g_lo;
    red_hi[lane] = g_hi;
    red_nan[lane] = g_nan;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = uint(NT) / 2u; step > 0u; step >>= 1u) {
        if (lane < step) {
            red_lo[lane] = metal::min(red_lo[lane], red_lo[lane + step]);
            red_hi[lane] = metal::max(red_hi[lane], red_hi[lane + step]);
            red_nan[lane] |= red_nan[lane + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) {
        float lo = red_lo[0];
        float hi = red_hi[0];
        // ``aminmax`` propagates NaN and ``metal::min/max`` do not.
        if (red_nan[0]) { lo = NAN; hi = NAN; }
        if (SYM) { hi = metal::max(metal::abs(lo), hi); lo = -hi; }
        bool both_zero = SYM ? (hi == 0.0f) : (lo == 0.0f && hi == 0.0f);
        if (both_zero) { lo = lo - 1.0f; hi = hi + 1.0f; }

        float s;
        if (GROUPWISE) {
            s = hi / float(MAXQ);
        } else {
            float span = hi - lo;
            bool wide = metal::isfinite(hi) && metal::isfinite(lo)
                && metal::isinf(span);
            s = wide ? (hi / float(MAXQ) - lo / float(MAXQ))
                     : (span / float(MAXQ));
        }
        if (s >= 0.0f && s < fit_scale_min[row]) s = fit_scale_min[row];
        float z;
        if (GROUPWISE) z = 0.0f;
        else if (SYM) z = float((MAXQ + 1) / 2);
        else z = metal::rint(-lo / s);

        float clo = 0.0f;
        float chi = float(MAXQ);
        if (HAS_LIMIT) {
            float lim = fit_value_limit[row];
            bool usable = metal::isfinite(s) && (s > 0.0f)
                && metal::isfinite(lim) && (lim >= 0.0f);
            float safe_s = usable ? s : 1.0f;
            float safe_l = usable ? lim : 0.0f;
            float steps = metal::floor(safe_l / safe_s);
            if (safe_s * steps > safe_l) steps = steps - 1.0f;
            steps = usable ? metal::max(steps, 0.0f) : float(MAXQ);
            float tlo = GROUPWISE ? -steps : (z - steps);
            float thi = GROUPWISE ? steps : (z + steps);
            float lmin = GROUPWISE ? -float(MAXQ) : 0.0f;
            clo = tlo < lmin ? lmin : (tlo > float(MAXQ) ? float(MAXQ) : tlo);
            chi = thi < 0.0f ? 0.0f : (thi > float(MAXQ) ? float(MAXQ) : thi);
            clo = clo < chi ? clo : chi;
        }
        fitted[0] = s;
        fitted[1] = z;
        fitted[2] = clo;
        fitted[3] = chi;
        fit_scale[row] = s;
        fit_zero[row] = z;
        fit_code_lo[row] = clo;
        fit_code_hi[row] = chi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

#: Barrier-free block update for blocks up to 128 wide.
#:
#: The row-parallel kernel below broadcasts each column's error through
#: threadgroup memory, so every column costs a barrier.  Four contiguous
#: columns per lane keeps a 128-wide block inside a single warp: the broadcast
#: becomes ``simd_shuffle``, the weight and inverse-Hessian rows load as
#: 16-byte vectors, and the loop issues no barriers at all.  The arithmetic is
#: unchanged, including the materialized ``delta * hinv`` product that keeps
#: the compiler from contracting the subtraction into an FMA.
_WARP_SOURCE_TEMPLATE = r"""
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint base = row * B;
    uint col0 = lane * 4u;
    // Threadgroup memory is block-scoped, so the fit's reduction scratch is
    // declared here and only used when FIT is on.
    threadgroup float red_lo[32];
    threadgroup float red_hi[32];
    threadgroup int red_nan[32];
    threadgroup float fitted[4];
    if (FIT) {
%(fit)s    }
    float scale = FIT ? fitted[0] : scales[row];
    float zero = FIT ? fitted[1] : zeros[row];
    float code_lo = FIT ? fitted[2] : 0.0f;
    float code_hi = FIT ? fitted[3] : float(MAXQ);
    float4 wv = *(const device float4*)&weight[base + col0];
    float w0 = wv.x;
    float w1 = wv.y;
    float w2 = wv.z;
    float w3 = wv.w;
    for (uint i = START; i < STOP; ++i) {
        float delta = 0.0f;
        float value = 0.0f;
        if (lane == (i >> 2)) {
            uint slot = i & 3u;
            float w = slot == 0u ? w0 : (slot == 1u ? w1 : (slot == 2u ? w2 : w3));
            // ``rint`` is round-half-to-even, matching ``torch.round``; the
            // division and the dequantization keep the eager loop's order.
            float code = metal::clamp(metal::rint(w / scale) + zero, code_lo, code_hi);
            float q = scale * (code - zero);
            float d = hinv[i * B + i];
            float raw = w - q;
            float scaled = raw / d;
            quantized[base + i] = q;
            scaled_error[base + i] = scaled;
            if (HAS_CORRECTION) {
                pre_update[base + i] = w;
            }
            losses[base + i] = ((raw * raw) / (d * d)) * 0.5f;
            delta = scaled;
            value = w;
        }
        delta = simd_shuffle(delta, i >> 2);
        float owner_value = simd_shuffle(value, i >> 2);
        if (col0 + 3u >= i) {
            float4 hv = *(const device float4*)&hinv[i * B + col0];
            // Two roundings, exactly like ``mul`` then ``sub`` in torch: a
            // contracted FMA would change the last bit of the weight.
            float s0 = delta * hv.x;
            float s1 = delta * hv.y;
            float s2 = delta * hv.z;
            float s3 = delta * hv.w;
            if (HAS_CORRECTION) {
                // Scalar loads: MLX binds a one-element input (the disabled
                // placeholder) in the constant address space, which a
                // ``float4`` cast cannot cross.
                float f0 = owner_value * correction[i * B + col0 + 0u];
                float f1 = owner_value * correction[i * B + col0 + 1u];
                float f2 = owner_value * correction[i * B + col0 + 2u];
                float f3 = owner_value * correction[i * B + col0 + 3u];
                if (col0 + 0u >= i) w0 = w0 - (s0 - f0);
                if (col0 + 1u >= i) w1 = w1 - (s1 - f1);
                if (col0 + 2u >= i) w2 = w2 - (s2 - f2);
                if (col0 + 3u >= i) w3 = w3 - (s3 - f3);
            } else {
                if (col0 + 0u >= i) w0 = w0 - s0;
                if (col0 + 1u >= i) w1 = w1 - s1;
                if (col0 + 2u >= i) w2 = w2 - s2;
                if (col0 + 3u >= i) w3 = w3 - s3;
            }
        }
    }
    *(device float4*)&updated[base + col0] = float4(w0, w1, w2, w3);
"""

_WARP_SOURCE = _WARP_SOURCE_TEMPLATE % {"fit": _WARP_FIT_SOURCE}


def block_update_available() -> bool:
    """Whether this host can run the Metal block update."""

    if mx is None:
        return False
    import torch

    if not torch.backends.mps.is_available():
        return False
    from ..utils.env import env_flag

    return not env_flag(DISABLE_ENV, "0")


_INPUT_NAMES = [
    "weight",
    "hinv",
    "scales",
    "zeros",
    "correction",
    "origin",
    "fit_scale_min",
    "fit_value_limit",
]

_OUTPUT_NAMES = [
    "quantized",
    "updated",
    "losses",
    "scaled_error",
    "pre_update",
    "fit_scale",
    "fit_zero",
    "fit_code_lo",
    "fit_code_hi",
]


@lru_cache(maxsize=8)
def _kernel(block: int):
    if mx is None:  # pragma: no cover - non-Apple installs
        raise RuntimeError("mlx.core is not installed")
    return mx.fast.metal_kernel(
        name=_KERNEL_NAME,
        input_names=_INPUT_NAMES,
        output_names=_OUTPUT_NAMES,
        source=_SOURCE,
    )


@lru_cache(maxsize=8)
def _warp_kernel(block: int):
    """Barrier-free variant for blocks up to :data:`_WARP_BLOCK_MAX` wide."""

    if mx is None:  # pragma: no cover - non-Apple installs
        raise RuntimeError("mlx.core is not installed")
    return mx.fast.metal_kernel(
        name=f"{_KERNEL_NAME}_warp",
        input_names=_INPUT_NAMES,
        output_names=_OUTPUT_NAMES,
        source=_WARP_SOURCE,
    )


def _use_warp_kernel(block: int) -> bool:
    """Whether the block is narrow enough for the single-warp kernel."""

    return block <= _WARP_BLOCK_MAX and block % 4 == 0


def _to_mx(tensors):
    """Zero-copy hand-off of torch tensors to MLX, with their backing tensors.

    ``from_dlpack`` reads the raw buffer, so the MPS queue is flushed once here
    for the whole set of inputs. The second return value must stay in scope for
    as long as MLX holds the views, because ``contiguous()`` may have
    materialized a fresh buffer.
    """

    prepared = [tensor.detach().contiguous() for tensor in tensors]
    # ``contiguous()`` may have enqueued a copy kernel on the device, so the
    # flush has to come *after* it: ``from_dlpack`` reads the raw buffer, and
    # synchronizing first would let MLX consume a half-written tensor.
    import torch

    if prepared[0].device.type == "mps":
        torch.mps.synchronize()
    return [mx.from_dlpack(tensor) for tensor in prepared], prepared


def _to_torch(arrays, like):
    """Move evaluated MLX arrays back to ``like``'s device and dtype."""

    import torch

    # One flush for the whole hand-off: every array shares the same command
    # queue, so a per-array synchronize only adds round-trips.
    mx.eval(*arrays)
    mx.synchronize()
    # ``from_dlpack`` aliases MLX-owned storage; the capsule keeps that storage
    # alive for as long as the returned tensors hold the view, which
    # ``test_returned_tensors_survive_later_launches`` pins down.
    return [
        torch.from_dlpack(array).to(device=like.device, dtype=like.dtype)
        for array in arrays
    ]


def gptq_block_update_mlx(
    weight,
    hinv,
    scales,
    zeros,
    *,
    start: int,
    stop: int,
    maxq: int,
    correction=None,
    fit=None,
    origin=None,
):
    """Run one block segment of the GPTQ column loop on Metal.

    ``weight`` is the ``[rows, block]`` FP32 block, ``hinv`` its
    ``[block, block]`` inverse-Hessian diagonal block, and ``scales``/``zeros``
    are the per-row grid parameters in force for columns ``[start, stop)``.
    Returns ``(quantized, updated, losses, scaled_error, pre_update)`` on the
    caller's device, all ``[rows, block]``. ``losses`` already carries the eager
    loop's ``raw**2 / diagonal**2 / 2`` term, so the caller only has to sum it.

    ``correction`` is GPTAQ's ``[block, block]`` activation-correction block.
    When it is given the update subtracts ``delta * Hinv[i, j] -
    value * correction[i, j]`` exactly like the eager GPTAQ loop, and
    ``pre_update`` holds each column's working weight before its own update
    (the eager loop's ``W1_pre``), which the inter-block propagation needs.
    Without it the plain GPTQ update runs and ``pre_update`` is left
    uninitialized.

    Only the ``[start, stop)`` columns of the column-wise outputs are
    meaningful; the rest of those buffers is left as allocated. ``updated``
    covers the whole block, because the in-block error propagation reaches
    every column at or after ``start``, exactly like the eager loop.

    ``fit`` asks the kernel to fit the segment's grid itself, which is the only
    part of the column loop that is not already here. It is a
    :class:`BlockFit` naming the segment's group width and grid options;
    ``origin`` is then the block's *original* weights (the fit reads ``W``,
    which the block pass does not modify, while ``weight`` carries the
    in-block updates). The fitted grid comes back as
    ``(fit_scale, fit_zero, fit_code_lo, fit_code_hi)``, each ``[rows, 1]``.
    """
    if mx is None:
        raise RuntimeError("mlx.core is not installed")
    if weight.dim() != 2 or hinv.dim() != 2:
        raise ValueError("weight and hinv must be rank-2")
    block = weight.shape[1]
    if hinv.shape != (block, block):
        raise ValueError("hinv must match the block width")
    if not 0 <= start <= stop <= block:
        raise ValueError("start/stop must bound a segment of the block")
    import torch

    rows = weight.shape[0]
    for name, tensor in (("scales", scales), ("zeros", zeros)):
        if tensor.numel() not in (1, rows):
            raise ValueError(f"{name} must hold one value per row")

    def per_row(tensor):
        if not torch.is_tensor(tensor):
            # ``find_params`` accepts a bare scalar for both bounds; a fresh
            # row vector per group would cost a host-to-device copy of the same
            # value, so fill it on the device instead.
            return weight.new_full((rows,), float(tensor))
        if tensor.numel() == rows:
            return tensor.reshape(rows)
        return tensor.reshape(1).expand(rows)

    if fit is not None:
        if origin is None or origin.shape != weight.shape:
            raise ValueError("fit needs origin to hold the block's original weights")
        if fit.width != stop - start:
            raise ValueError(
                f"fit width {fit.width} must span the segment [{start}, {stop})"
            )

    has_correction = correction is not None
    if has_correction:
        if correction.shape != (block, block):
            raise ValueError("correction must match the block shape")
    else:
        # The kernel never reads this when the template flag is off.
        correction = weight.new_zeros(1)

    scalar = weight.new_zeros(1)
    inputs = [
        weight,
        hinv,
        per_row(scales).float(),
        per_row(zeros).float(),
        correction,
        # ``origin`` is ``weight`` itself for a block's first segment, where the
        # two are the same buffer.
        weight if origin is None else origin,
        scalar if fit is None else per_row(fit.scale_min).float(),
        scalar if fit is None or fit.value_limit is None
        else per_row(fit.value_limit).float(),
    ]
    warp = _use_warp_kernel(block)
    kernel = _warp_kernel(block) if warp else _kernel(block)
    inputs, _backing = _to_mx(inputs)
    template = [
        ("B", block),
        ("START", int(start)),
        ("STOP", int(stop)),
        ("MAXQ", int(maxq)),
        ("HAS_CORRECTION", int(has_correction)),
        ("FIT", int(fit is not None)),
        ("SYM", int(bool(fit.sym)) if fit is not None else 0),
        ("GROUPWISE", int(bool(fit.groupwise)) if fit is not None else 0),
        ("HAS_LIMIT", int(bool(fit is not None and fit.value_limit is not None))),
    ]
    if warp:
        lanes = block // 4
        template.append(("NT", lanes))
        grid = (lanes * rows, 1, 1)
        threadgroup = (lanes, 1, 1)
    else:
        grid = (block * rows, 1, 1)
        threadgroup = (block, 1, 1)
    outputs = kernel(
        inputs=inputs,
        template=template,
        grid=grid,
        threadgroup=threadgroup,
        output_shapes=[(rows, block)] * 5 + [(rows, 1)] * 4,
        output_dtypes=[mx.float32] * 9,
    )
    # Every output must be evaluated before the input buffers are released:
    # the hand-off is zero-copy.
    tensors = _to_torch(outputs, weight)
    columns = tensors[:5]
    if fit is None:
        return tuple(columns)
    return (*columns, *tensors[5:])


__all__ = [
    "DISABLE_ENV",
    "BlockFit",
    "block_update_available",
    "gptq_block_update_mlx",
]
