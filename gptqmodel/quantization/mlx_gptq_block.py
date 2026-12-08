# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Row-parallel GPTQ block update on Metal.

GPTQ's column loop is sequential in the *column* direction, but every row's
update only needs that row's error and the shared inverse-Hessian row, so all
rows are independent. On MPS the eager loop is dispatch-bound: a 4096x4096
layer spends about 13 tiny kernel launches per column, ~355 ms in total.

This kernel gives one threadgroup to each row. The row's block of weights lives
in threadgroup memory, the loop over columns runs inside the kernel, and the
whole block is one dispatch. Arithmetic mirrors the eager loop operation for
operation in FP32, so the returned codes, the updated weight block and the
per-column errors are bit-identical to ``torch``; only the reduction order of
the loss differs, which is why the loss stays on the caller's side.
"""

from __future__ import annotations

from functools import lru_cache


try:  # CPU-only hosts must still import the quantization pipeline.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple installs
    mx = None


#: Template name of the kernel; one specialization per block width.
_KERNEL_NAME = "gptqmodel_gptq_block_update"

#: Env switch to force the eager torch column loop (``1`` disables the kernel).
DISABLE_ENV = "GPTQMODEL_DISABLE_MLX_GPTQ_BLOCK"

_SOURCE = r"""
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_position_in_threadgroup.x;
    uint base = row * B;
    threadgroup float weights[B];
    threadgroup float shared_delta;
    float scale = scales[row];
    float zero = zeros[row];
    weights[lane] = weight[base + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = START; i < STOP; ++i) {
        if (lane == i) {
            float x = weights[i];
            // ``rint`` is round-half-to-even, matching ``torch.round``; the
            // division and the dequantization keep the eager loop's order.
            float code = metal::clamp(metal::rint(x / scale) + zero, 0.0f, float(MAXQ));
            float q = scale * (code - zero);
            float d = hinv[i * B + i];
            float raw = x - q;
            float scaled = raw / d;
            quantized[base + i] = q;
            raw_error[base + i] = raw;
            scaled_error[base + i] = scaled;
            shared_delta = scaled;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float delta = shared_delta;
        if (lane >= i) {
            // Two roundings, exactly like ``mul`` then ``sub`` in torch: a
            // contracted FMA would change the last bit of the weight.
            float step = delta * hinv[i * B + lane];
            weights[lane] = weights[lane] - step;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    updated[base + lane] = weights[lane];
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
        input_names=["weight", "hinv", "scales", "zeros"],
        output_names=["quantized", "updated", "raw_error", "scaled_error"],
        source=_SOURCE,
    )


def _to_mx(tensor):
    import torch

    tensor = tensor.detach().contiguous()
    if tensor.device.type == "mps":
        torch.mps.synchronize()
    return mx.from_dlpack(tensor)


def _to_torch(array, like):
    import torch

    mx.eval(array)
    mx.synchronize()
    return torch.from_dlpack(array).to(device=like.device, dtype=like.dtype)


def gptq_block_update_mlx(
    weight,
    hinv,
    scales,
    zeros,
    *,
    start: int,
    stop: int,
    maxq: int,
):
    """Run one block segment of the GPTQ column loop on Metal.

    ``weight`` is the ``[rows, block]`` FP32 block, ``hinv`` its
    ``[block, block]`` inverse-Hessian diagonal block, and ``scales``/``zeros``
    are the per-row grid parameters in force for columns ``[start, stop)``.
    Returns ``(quantized, updated, raw_error, scaled_error)`` on the caller's
    device, all ``[rows, block]``.

    Only the ``[start, stop)`` columns of the three column-wise outputs are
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

    kernel = _kernel(block)
    quantized, updated, raw, scaled = kernel(
        inputs=[
            _to_mx(weight),
            _to_mx(hinv),
            _to_mx(per_row(scales).float()),
            _to_mx(per_row(zeros).float()),
        ],
        template=[
            ("B", block),
            ("START", int(start)),
            ("STOP", int(stop)),
            ("MAXQ", int(maxq)),
        ],
        grid=(block * rows, 1, 1),
        threadgroup=(block, 1, 1),
        output_shapes=[(rows, block), (rows, block), (rows, block), (rows, block)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32],
    )
    # Every output must be evaluated before the input buffers are released:
    # the hand-off is zero-copy.
    mx.eval(quantized, updated, raw, scaled)
    return (
        _to_torch(quantized, weight),
        _to_torch(updated, weight),
        _to_torch(raw, weight),
        _to_torch(scaled, weight),
    )


__all__ = ["DISABLE_ENV", "block_update_available", "gptq_block_update_mlx"]
