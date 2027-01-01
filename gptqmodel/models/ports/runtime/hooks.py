# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module-hook helpers for ports that read a child's weights directly."""

from __future__ import annotations

import functools
from collections.abc import Callable


def force_module_hooks(child_module_names: str | list[str]) -> Callable:
    """Fire a child module's installed hook around the decorated ``forward``.

    A module hook normally runs when the module's own ``forward`` is called. A
    parent that reads a child's weight directly (for example a fused kernel
    using ``conv.weight``) bypasses that wrapper, so this decorator runs the
    child hook around the parent call.
    """

    if isinstance(child_module_names, str):
        child_module_names = [child_module_names]

    def decorator(forward_func: Callable) -> Callable:
        @functools.wraps(forward_func)
        def wrapped(self, *args, **kwargs):
            hooked_modules = []
            for child_module_name in child_module_names:
                hooked_module = getattr(self, child_module_name)
                hook = getattr(hooked_module, "_placement_hook", None)
                hooked_modules.append((hooked_module, hook))
                if hook is not None:
                    hook.pre_forward(hooked_module)

            output = forward_func(self, *args, **kwargs)

            for hooked_module, hook in reversed(hooked_modules):
                if hook is not None:
                    hook.post_forward(hooked_module, ())

            return output

        return wrapped

    return decorator


__all__ = ["force_module_hooks"]
