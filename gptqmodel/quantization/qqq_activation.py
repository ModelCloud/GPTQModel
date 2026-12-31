# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The QQQ INT8 activation grid, shared by inference and calibration.

Every QQQ activation row is quantized on a symmetric INT8 grid: one scale per
row, ``amax(row) / 127``, nearest codes clamped to ``[-128, 127]``. The portable
kernel widens the row to FP32 before taking the maximum and dividing, and keeps
the scale in FP32, so the deployed grid does not depend on the activation's
storage dtype. The CUDA and Metal kernels evaluate the same expression from
the stored operands; their tests pin them to this function's codes and scales.

A positive row maximum whose FP32 quotient by ``127`` rounds to zero is a
scale-representation limit, not an all-zero row: the row is still finitely
encodable because the scale may be a subnormal. Such a quotient is floored at
the least positive FP32 subnormal instead of taking the all-zero convention,
which is reserved for a maximum of exactly zero.

A calibration statistic describes the deployed operand only if it uses that
same arithmetic. Keeping one implementation here means the kernel and the
calibration moments cannot drift: ``QQQLinear.dynamic_quant`` and the QQQ GSQ
calibration both call :func:`qqq_activation_quantize`.
"""

import torch

from .activation_floatx import FP32_MIN_SUBNORMAL


#: The symmetric INT8 grid bound. QQQ divides by ``127`` (not ``128``), so
#: ``-128`` is reachable through rounding, not through the scale definition.
QQQ_ACTIVATION_MAX = 127

#: Activation dtypes the QQQ inference kernels accept. Other floating widths
#: evaluate the same expression, but are outside the supported contract.
QQQ_ACTIVATION_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

#: FP32 elements processed per row chunk by the portable quantizer.  The
#: deployed grid is independent per row, so chunking the row axis changes no
#: value while bounding the transient FP32 plane to 16 MiB (4 bytes/element)
#: instead of a full prefill activation.
_ACTIVATION_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _activation_chunk_rows(width: int) -> int:
    return max(1, _ACTIVATION_CHUNK_ELEMENTS // max(1, width))


def _activation_chunk_axis(shape: tuple[int, ...]) -> tuple[int, int] | None:
    """Pick the leading axis and chunk length that minimize row chunks.

    The last axis is the quantized row width and is never split.  Each candidate
    chunk keeps the work plane within ``_ACTIVATION_CHUNK_ELEMENTS``; when no
    single-axis chunk fits (a leading axis alone exceeds the budget), return
    ``None`` so the caller can fall back to a contiguous input copy.
    """

    total = 1
    for size in shape:
        total *= size
    best = None
    for axis in range(len(shape) - 1):
        size = shape[axis]
        if not size:
            continue
        per = total // size
        if per > _ACTIVATION_CHUNK_ELEMENTS:
            continue
        chunk = min(size, max(1, _ACTIVATION_CHUNK_ELEMENTS // per))
        chunks = (size + chunk - 1) // chunk
        if best is None or chunks < best[0]:
            best = (chunks, axis, chunk)
    return None if best is None else (best[1], best[2])


def _row_amax(x: torch.Tensor) -> torch.Tensor:
    """Return ``max(|x|)`` per row without materializing an abs plane.

    The infinity norm is the fastest reduction on CUDA, while CPU executes two
    native reductions faster than ``linalg.vector_norm``.  Both expressions are
    bit-identical to ``x.abs().amax(dim=-1, keepdim=True)``, including rows with
    NaN, infinity, signed zero and subnormals.
    """
    if x.device.type == "cuda":
        return torch.linalg.vector_norm(
            x, ord=float("inf"), dim=-1, keepdim=True
        )
    upper = x.amax(dim=-1, keepdim=True)
    lower = x.amin(dim=-1, keepdim=True)
    result = torch.maximum(upper, -lower)
    # A batched CPU reduction can return a canonical NaN; restore the
    # sign-cleared payload selected by abs().amax().
    return torch.where(result != result, upper.abs(), result)


def qqq_activation_scale(row_max: torch.Tensor) -> torch.Tensor:
    """Return the deployed FP32 row scale for ``row_max`` values.

    ``row_max`` is ``amax(|row|)`` in FP32. The all-zero convention is selected
    from that maximum, not from the quotient: a subnormal maximum divides to
    zero above while the row is still finitely encodable, so such a quotient is
    floored at the least positive FP32 subnormal. This is the single definition
    the portable quantizer uses; the CUDA kernel mirrors both rules, and the
    Metal kernel selects its zero row from the maximum but has no qualified
    subnormal floor (see ``docs/qqq-activation-grid.md``).
    """
    scale = row_max.div(float(QQQ_ACTIVATION_MAX))
    zero_row = row_max == 0
    scale = torch.where(zero_row, torch.ones_like(scale), scale)
    return torch.where(
        ~zero_row & (scale == 0),
        torch.full_like(scale, FP32_MIN_SUBNORMAL),
        scale,
    )


def qqq_activation_quantize(x: torch.Tensor):
    """Quantize the last axis of ``x`` on the deployed QQQ INT8 grid.

    Returns ``(codes, scale)``: INT8 contiguous codes and an FP32 scale of shape
    ``(*x.shape[:-1], 1)``. Only a row whose maximum is exactly zero receives
    the runtime's unit scale, so it decodes to exactly zero and never divides by
    zero. A finite nonzero row whose ``amax / 127`` quotient rounds to zero keeps
    a representable positive scale of ``2**-149``, so its codes are not erased.
    """
    if not x.is_floating_point():
        raise ValueError("QQQ activation quantization requires a floating tensor")
    if x.shape[-1] == 0:
        raise ValueError("QQQ activation quantization requires a nonempty last axis")
    # The deployed grid is row-local.  Activations that fit in one chunk keep
    # the direct path; larger activations are processed in bounded row chunks.
    # Each path uses one FP32 work plane: the row-maximum reduction reads the
    # source directly, and the scale, division, rounding and clamp reuse that
    # plane instead of materializing full-size FP32 temporaries.  The reduction
    # equals ``abs().amax()`` for finite, infinite and NaN rows while avoiding
    # an absolute-value plane.  A whole-activation FP32 plane would pin several
    # full-size temporaries on CPU and on the non-contiguous CUDA fallback.
    width = x.shape[-1]
    rows = x.numel() // width
    if rows * width <= _ACTIVATION_CHUNK_ELEMENTS:
        # One contiguous FP32 work plane holds the widened values.  An FP32
        # input is copied into a fresh plane so the caller's tensor is never
        # mutated.
        if x.dtype == torch.float32:
            work = torch.empty(x.shape, dtype=torch.float32, device=x.device)
            work.copy_(x)
        else:
            work = x.to(
                dtype=torch.float32, memory_format=torch.contiguous_format
            )
        row_max = _row_amax(work)
        scale = qqq_activation_scale(row_max)
        work.div_(scale).round_().clamp_(-128, 127)
        return work.to(torch.int8).contiguous(), scale
    codes = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    scale = torch.empty(
        (*x.shape[:-1], 1), dtype=torch.float32, device=x.device
    )
    if rows == 0:
        return codes, scale

    if x.ndim > 2 and not x.is_contiguous():
        # Slice a leading axis directly from the strided storage into one
        # bounded FP32 work plane.  ``copy_`` handles arbitrary source strides,
        # so the input is never materialized as a full contiguous copy.
        axis_chunk = _activation_chunk_axis(x.shape)
        if axis_chunk is not None:
            axis, chunk = axis_chunk
            work_shape = list(x.shape)
            work_shape[axis] = chunk
            work = torch.empty(work_shape, dtype=torch.float32, device=x.device)
            for start in range(0, x.shape[axis], chunk):
                end = min(start + chunk, x.shape[axis])
                source_index = [slice(None)] * x.ndim
                source_index[axis] = slice(start, end)
                source = x[tuple(source_index)]
                if end - start == chunk:
                    wide = work
                else:
                    work_index = [slice(None)] * x.ndim
                    work_index[axis] = slice(0, end - start)
                    wide = work[tuple(work_index)]
                wide.copy_(source)
                row_scale = qqq_activation_scale(_row_amax(wide))
                wide.div_(row_scale).round_().clamp_(-128, 127)
                codes[tuple(source_index)].copy_(wide)
                scale_index = [slice(None)] * (x.ndim - 1) + [slice(None)]
                scale_index[axis] = slice(start, end)
                scale[tuple(scale_index)].copy_(row_scale)
            return codes, scale
        # Every leading axis is larger than the chunk budget (unusual); one
        # input-dtype copy still bounds the FP32 work plane.
        x = x.contiguous()
    x_rows = x.reshape(rows, width)
    codes_rows = codes.reshape(rows, width)
    scale_rows = scale.reshape(rows, 1)
    chunk = _activation_chunk_rows(width)
    # One reusable FP32 work plane bounds the transient widening to 16 MiB and
    # avoids allocating a second chunk while the previous one is still live.
    work = torch.empty(
        (min(chunk, rows), width), dtype=torch.float32, device=x.device
    )
    for start in range(0, rows, chunk):
        end = min(start + chunk, rows)
        wide = work[: end - start]
        wide.copy_(x_rows[start:end])
        row_max = _row_amax(wide)
        row_scale = qqq_activation_scale(row_max)
        wide.div_(row_scale).round_().clamp_(-128, 127)
        codes_rows[start:end].copy_(wide)
        scale_rows[start:end].copy_(row_scale)
    return codes, scale
