# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native cast/repair epilogue and compile-visible custom op for dense outputs.

The Triton fallback lives in :mod:`._numeric_triton_fallback` and is imported
only when the native extension is unavailable, so CUDA deployments without
Triton still get the native repair path. See
``docs/triton-dispatch.md#bf16-cancellation-overflow-repair``.
"""

import torch


_NATIVE_OP = None
_NATIVE_CHECKED = False
_NATIVE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_NATIVE_ACT_DTYPES = (torch.float16, torch.bfloat16)
_FALLBACK_WARNED = False


def _native_repair_op():
    global _NATIVE_OP, _NATIVE_CHECKED
    if not _NATIVE_CHECKED:
        from gptqmodel.utils.numeric_repair import load_native_op

        _NATIVE_OP = load_native_op()
        _NATIVE_CHECKED = True
    return _NATIVE_OP


def _can_use_native(x, weight, bias):
    return (
        x.dtype in _NATIVE_ACT_DTYPES
        and weight.dtype in _NATIVE_DTYPES
        and (bias is None or bias.dtype in _NATIVE_DTYPES)
    )


def _triton_fallback(src, x, weight, bias, out_dtype):
    global _FALLBACK_WARNED
    try:
        from ._numeric_triton_fallback import cast_repair_triton
    except ImportError:
        if not _FALLBACK_WARNED:
            import logging

            logging.getLogger(__name__).warning(
                "numeric repair fallback unavailable (Triton is not installed); "
                "using the plain output cast"
            )
            _FALLBACK_WARNED = True
        return src.to(out_dtype)
    return cast_repair_triton(src, x, weight, bias, out_dtype)


@torch.library.custom_op(
    "gptqmodel::cast_repair_linear_output",
    mutates_args=(),
    device_types="cuda",
)
def _cast_repair_linear_output_op(
    src: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Opaque custom op so Dynamo and Inductor can trace the repair.

    The JIT extension is built lazily on the first real execution; tracing
    sees only this schema and its FakeTensor implementation.
    """

    native = _native_repair_op()
    if native is not None and _can_use_native(x, weight, bias):
        return native(src, x, weight, bias)
    return _triton_fallback(src, x, weight, bias, x.dtype)


@_cast_repair_linear_output_op.register_fake
def _(src, x, weight, bias):
    return torch.empty_like(src, dtype=x.dtype)


def cast_repair_linear_output(src, x, weight, bias, out_dtype):
    """Cast ``src`` to ``out_dtype``, repairing nonfinite entries in FP64."""

    if out_dtype != x.dtype:
        return _triton_fallback(src, x, weight, bias, out_dtype)
    if torch.compiler.is_compiling():
        # Do not build the JIT extension while Dynamo is tracing. If it is
        # already loaded its Meta kernel lets Inductor call it directly;
        # otherwise trace the opaque custom op and load on first execution.
        if _NATIVE_CHECKED and _NATIVE_OP is not None and _can_use_native(x, weight, bias):
            return _NATIVE_OP(src, x, weight, bias)
        return _cast_repair_linear_output_op(src, x, weight, bias)
    native = _native_repair_op()
    if native is not None and _can_use_native(x, weight, bias):
        return native(src, x, weight, bias)
    return _triton_fallback(src, x, weight, bias, out_dtype)
