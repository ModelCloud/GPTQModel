# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decorators the ports use on their forward methods.

``can_return_tuple`` honours ``config.return_dict`` / ``return_dict=``, and
``merge_with_config_defaults`` fills omitted forward arguments from the config.
They used to come from ``transformers.utils``; keeping them here leaves the
modeling path independent of the framework's version gates.
"""

import logging
from functools import wraps

import torch


logger = logging.getLogger(__name__)
_warned: set[str] = set()


def auto_docstring(obj=None, *, custom_intro=None, custom_args=None, checkpoint=None):
    """Return the decorated class or function unchanged.

    The framework decorator generates documentation at import time and validates
    signature docstrings. Ports keep their hand-written docstrings instead.
    """

    def decorate(target):
        return target

    return decorate if obj is None else decorate(obj)


def add_start_docstrings(*docstr):
    """Prepend ``docstr`` to the decorated object's docstring."""

    def docstring_decorator(fn):
        fn.__doc__ = "".join(docstr) + (fn.__doc__ or "")
        return fn

    return docstring_decorator


def add_end_docstrings(*docstr):
    """Append ``docstr`` to the decorated object's docstring."""

    def docstring_decorator(fn):
        fn.__doc__ = (fn.__doc__ or "") + "".join(docstr)
        return fn

    return docstring_decorator


def _warn_once(message):
    if message not in _warned:
        _warned.add(message)
        logger.warning(message)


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


def merge_with_config_defaults(func):
    """Fill omitted forward arguments from ``self.config``.

    Explicit positional or keyword arguments win. ``use_cache`` is downgraded
    under gradient checkpointing, an unknown vision feature strategy is
    rejected, and ``is_causal`` is exposed on the config for the mask helpers
    for the duration of the call.
    """

    names = ("use_cache", "vision_feature_layer", "vision_feature_select_strategy", "vision_aspect_ratio")

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        for name in names:
            index = None
            if name in func.__code__.co_varnames:
                index = func.__code__.co_varnames.index(name) - 1  # -1 for self
            if index is not None and len(args) > index and args[index] is not None:
                value = args[index]
            elif kwargs.get(name) is not None:
                value = kwargs[name]
            else:
                value = getattr(self.config, name, None)
            if value is None:
                continue
            if name == "use_cache":
                # Same condition as `GradientCheckpointingLayer`: nothing is
                # checkpointed without gradients.
                if getattr(self, "gradient_checkpointing", False) and self.training and torch.is_grad_enabled() and value:
                    _warn_once(
                        "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
                    )
                    value = False
            elif name == "vision_feature_select_strategy" and value not in ("default", "full"):
                raise ValueError(
                    f"`Unexpected select feature strategy: {value}. Please select from ['default', 'full']."
                )
            if index is not None and len(args) > index:
                args = list(args)
                args[index] = value
                args = tuple(args)
            else:
                kwargs[name] = value
        is_causal = kwargs.get("is_causal", getattr(self.config, "is_causal", None))
        if is_causal is not None:
            had_is_causal = hasattr(self.config, "is_causal")
            original = getattr(self.config, "is_causal", None)
            self.config.is_causal = is_causal
            kwargs["is_causal"] = is_causal
        try:
            return func(self, *args, **kwargs)
        finally:
            if is_causal is not None:
                if had_is_causal:
                    self.config.is_causal = original
                else:
                    del self.config.is_causal

    return wrapper


def forward_wrapper_callback(func):
    """Return the closure cell that points at the wrapped forward, if recognized.

    Recognizes the package and framework tuple wrappers, framework keyword
    wrappers and kernelized forwards without importing Transformers. Fusion uses this to
    strip wrappers before reading the original forward source.
    """
    code = getattr(func, "__code__", None)
    if code is None:
        return None
    freevars = code.co_freevars
    if (
        code.co_name == "wrapped_func"
        and "func" in freevars
        and "old_name" in freevars
        and "new_name" in freevars
    ):
        return "func"
    if (
        code.co_name == "wrapper"
        and "func" in freevars
        and "return_dict" in code.co_varnames
        and "output" in code.co_varnames
    ):
        return "func"
    if code.co_name == "new_forward" and "orig_forward" in freevars:
        return "orig_forward"
    return None
