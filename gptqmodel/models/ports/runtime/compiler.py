# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch-compile helpers used by the modeling forward paths.

``torch_compilable_check`` replaces ``if not cond: raise ...`` with a check the
compiler understands as a truthfulness hint, so a data-dependent branch does
not fail under ``torch.compile`` or ``torch.export``. The package version keeps
the framework behavior of routing tensor conditions to ``torch._check_tensor_all``
while tracing, without the framework's ``TRANSFORMERS_DISABLE_TORCH_CHECK``
environment switch (a checks-are-off switch is behavior, not a diagnostic).
"""

from __future__ import annotations

from typing import Any, Callable

import torch


def is_torchdynamo_compiling() -> bool:
    """Whether we are inside a ``torch.compile`` graph or a ``torch.export``."""
    try:
        return torch.compiler.is_compiling()
    except Exception:
        return False


def _is_tracing() -> bool:
    """Whether we are tracing with ``torch.compile``/``export`` or ``torch.jit``."""
    if is_torchdynamo_compiling():
        return True
    try:
        return torch.jit.is_tracing()
    except Exception:
        return False


def torch_int(x):
    """Cast to an int64 tensor while tracing, otherwise to a Python ``int``."""
    return x.to(torch.int64) if torch.jit.is_tracing() and isinstance(x, torch.Tensor) else int(x)


def torch_compilable_check(cond: Any, msg: str | Callable[[], str], error_type: type[Exception] = ValueError) -> None:
    """Check ``cond`` in a way ``torch.compile``/``torch.export`` can trace."""
    # When tracing, msg may be an f-string with tensor values that dynamo cannot
    # trace, so use the message-free variant (it only serves as a compiler hint).
    if _is_tracing():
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


__all__ = ["is_torchdynamo_compiling", "torch_compilable_check", "torch_int"]
