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

from functools import lru_cache


try:  # CPU-only hosts must still import the quantization pipeline.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple installs
    mx = None


#: Template name of the kernel; one specialization per block width.
_KERNEL_NAME = "gptqmodel_gptq_block_update_v2"

#: Env switch to force the eager torch column loop (``1`` disables the kernel).
DISABLE_ENV = "GPTQMODEL_DISABLE_MLX_GPTQ_BLOCK"

_SOURCE = r"""
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint base = row * B;
    // Double-buffered so the next column can publish its error while the
    // previous one is still being consumed: one barrier per column instead of
    // two.  Two columns apart, a slot is only rewritten after a barrier every
    // lane has passed since its read, so the reuse is ordered.
    threadgroup float shared_delta[2];
    threadgroup float shared_value[2];
    float scale = scales[row];
    float zero = zeros[row];
    // Lane j owns column j in a register.  The in-block propagation only ever
    // touches column j from lane j, so the updated value is already local to
    // the lane that will quantize it -- no second barrier and no threadgroup
    // round-trip for the weights.
    float w = weight[base + lane];
    for (uint i = START; i < STOP; ++i) {
        if (lane == i) {
            // ``rint`` is round-half-to-even, matching ``torch.round``; the
            // division and the dequantization keep the eager loop's order.
            float code = metal::clamp(metal::rint(w / scale) + zero, 0.0f, float(MAXQ));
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


def block_update_available() -> bool:
    """Whether this host can run the Metal block update."""

    if mx is None:
        return False
    import torch

    if not torch.backends.mps.is_available():
        return False
    from ..utils.env import env_flag

    return not env_flag(DISABLE_ENV, "0")


@lru_cache(maxsize=8)
def _kernel(block: int):
    if mx is None:  # pragma: no cover - non-Apple installs
        raise RuntimeError("mlx.core is not installed")
    return mx.fast.metal_kernel(
        name=_KERNEL_NAME,
        input_names=["weight", "hinv", "scales", "zeros", "correction"],
        output_names=[
            "quantized",
            "updated",
            "losses",
            "scaled_error",
            "pre_update",
        ],
        source=_SOURCE,
    )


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
    rows = weight.shape[0]
    for name, tensor in (("scales", scales), ("zeros", zeros)):
        if tensor.numel() not in (1, rows):
            raise ValueError(f"{name} must hold one value per row")

    def per_row(tensor):
        if tensor.numel() == rows:
            return tensor.reshape(rows)
        return tensor.reshape(1).expand(rows)

    has_correction = correction is not None
    if has_correction:
        if correction.shape != (block, block):
            raise ValueError("correction must match the block shape")
    else:
        # The kernel never reads this when the template flag is off.
        correction = weight.new_zeros(1)

    inputs = [
        weight,
        hinv,
        per_row(scales).float(),
        per_row(zeros).float(),
        correction,
    ]
    kernel = _kernel(block)
    inputs, _backing = _to_mx(inputs)
    outputs = kernel(
        inputs=inputs,
        template=[
            ("B", block),
            ("START", int(start)),
            ("STOP", int(stop)),
            ("MAXQ", int(maxq)),
            ("HAS_CORRECTION", int(has_correction)),
        ],
        grid=(block * rows, 1, 1),
        threadgroup=(block, 1, 1),
        output_shapes=[(rows, block)] * 5,
        output_dtypes=[mx.float32] * 5,
    )
    # Every output must be evaluated before the input buffers are released:
    # the hand-off is zero-copy.
    return tuple(_to_torch(outputs, weight))


__all__ = ["DISABLE_ENV", "block_update_available", "gptq_block_update_mlx"]
