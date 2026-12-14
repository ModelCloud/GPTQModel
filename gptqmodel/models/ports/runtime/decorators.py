# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decorators the ports use on their forward methods.

``can_return_tuple`` honours ``config.return_dict`` / ``return_dict=`` and
``deprecate_kwarg`` renames a removed keyword argument. Both used to come from
``transformers.utils``; keeping them here leaves the modeling path independent
of the framework's version gates.
"""

import warnings
from functools import wraps

import torch


def can_return_tuple(func):
    """Call the wrapped method and honour ``return_dict``.

    When ``return_dict`` resolves false the model output is flattened with
    ``to_tuple()``, which drops ``None`` fields.
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        return_dict = self.config.return_dict if hasattr(self, "config") else True
        return_dict = kwargs.pop("return_dict", return_dict)
        if return_dict is None:
            return_dict = True
        output = func(self, *args, **kwargs)
        if return_dict or isinstance(output, tuple):
            return output
        return output.to_tuple()

    return wrapper


def deprecate_kwarg(old_name, version=None, new_name=None, *, raise_if_both_names=False, additional_message=None):
    """Rename a removed keyword argument and warn the caller once per call."""

    def wrapper(func):
        @wraps(func)
        def wrapped_func(*args, **kwargs):
            name = getattr(args[0], "__class__", type(None)).__name__ if args else ""
            func_name = f"{name}.{func.__name__}" if args else func.__name__
            message = None
            if new_name is not None and old_name in kwargs and new_name in kwargs:
                if raise_if_both_names:
                    raise ValueError(f"Both `{old_name}` and `{new_name}` are set for `{func_name}`")
                message = (
                    f"Both `{old_name}` and `{new_name}` are set for `{func_name}`. "
                    f"Using `{new_name}` and ignoring deprecated `{old_name}`."
                )
                kwargs.pop(old_name)
            elif old_name in kwargs:
                if new_name is not None and new_name not in kwargs:
                    kwargs[new_name] = kwargs.pop(old_name)
                    message = f"`{old_name}` is deprecated for `{func_name}`. Use `{new_name}` instead."
                elif new_name is None:
                    message = f"`{old_name}` is deprecated for `{func_name}`."
            if message is not None:
                if additional_message is not None:
                    message = f"{message} {additional_message}"
                if not torch.compiler.is_compiling():
                    warnings.warn(message, FutureWarning, stacklevel=2)
            return func(*args, **kwargs)

        return wrapped_func

    return wrapper
