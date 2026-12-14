# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch compile/trace helpers used by the modeling forward paths.

Ports branch on whether a forward is being traced: a data-dependent branch is
fine in eager mode and illegal under ``torch.compile``/``torch.export``, and a
check must reach the compiler as a hint instead of a Python ``if``. These are
the version-stable parts of the framework's ``transformers.utils.import_utils``
tracing surface, owned here so modeling code does not import the framework.

``torch_compilable_check`` keeps the compile-safe semantics but deliberately
does not reproduce the framework's ``TRANSFORMERS_DISABLE_TORCH_CHECK``
environment switch: a checks-off switch silently changes results, so it is not
a package option.
"""

from __future__ import annotations

from typing import Any, Callable

import torch


def is_torchdynamo_compiling() -> bool:
    """Whether we are inside ``torch.compile`` or ``torch.export``."""
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


def is_jit_tracing() -> bool:
    """Whether we are inside ``torch.jit.trace``/``script``."""
    try:
        return torch.jit.is_tracing()
    except Exception:
        return False


def is_cuda_stream_capturing() -> bool:
    """Whether the current CUDA stream is being captured."""
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def is_xpu_stream_capturing() -> bool:
    """Whether the current XPU stream is being captured."""
    try:
        return torch.xpu.is_current_stream_capturing()
    except Exception:
        return False


def is_torch_fx_proxy(x) -> bool:
    """Whether ``x`` is a ``torch.fx`` proxy."""
    try:
        import torch.fx

        return isinstance(x, torch.fx.Proxy)
    except Exception:
        return False


def is_fake_tensor(x) -> bool:
    """Whether ``x`` is a ``FakeTensor`` (meta/fake tracing)."""
    try:
        return isinstance(x, torch._subclasses.FakeTensor)
    except Exception:
        return False


def is_jax_jitting(x) -> bool:
    """Whether ``x`` is a ``torchax`` tensor inside ``jax.jit``."""
    if not hasattr(x, "jax"):
        return False
    try:
        import jax

        return isinstance(x.jax(), jax.core.Tracer)
    except Exception:
        return False


def is_tracing(tensor=None) -> bool:
    """Whether a graph is being traced (compile, export, jit, fx, fake, jax, capture)."""
    tracing = (
        is_torchdynamo_compiling() or is_jit_tracing() or is_cuda_stream_capturing() or is_xpu_stream_capturing()
    )
    if tensor is not None:
        tracing |= is_torch_fx_proxy(tensor)
        tracing |= is_fake_tensor(tensor)
        tracing |= is_jax_jitting(tensor)
    return tracing


def torch_int(x):
    """Cast to an int64 tensor while tracing, otherwise to a Python ``int``."""
    return x.to(torch.int64) if torch.jit.is_tracing() and isinstance(x, torch.Tensor) else int(x)


def torch_compilable_check(cond: Any, msg: str | Callable[[], str], error_type: type[Exception] = ValueError) -> None:
    """Check ``cond`` in a way ``torch.compile``/``torch.export`` can trace."""
    # While tracing, msg may be an f-string with tensor values that dynamo cannot
    # trace, so use the message-free variant (it only serves as a compiler hint).
    if is_tracing():
        if isinstance(cond, torch.Tensor):
            torch._check_tensor_all(cond)
        else:
            torch._check(cond)
        return

    if not callable(msg):

        def msg_callable() -> str:
            return msg

    else:
        msg_callable = msg

    if callable(cond):
        cond = cond()

    # These are compiler hints: the condition is expected to hold during compilation.
    if isinstance(cond, torch.Tensor):
        torch._check_tensor_all_with(error_type, cond, msg_callable)
    else:
        torch._check_with(error_type, cond, msg_callable)


__all__ = [
    "is_cuda_stream_capturing",
    "is_fake_tensor",
    "is_jax_jitting",
    "is_jit_tracing",
    "is_torch_fx_proxy",
    "is_torchdynamo_compiling",
    "is_tracing",
    "is_xpu_stream_capturing",
    "torch_compilable_check",
    "torch_int",
]
