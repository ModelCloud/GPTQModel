# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decorators the ports use on their forward methods.

``can_return_tuple`` honours ``config.return_dict`` / ``return_dict=``,
``deprecate_kwarg`` renames a removed keyword argument, and
``merge_with_config_defaults`` fills omitted forward arguments from the config.
They used to come from ``transformers.utils``; keeping them here leaves the
modeling path independent of the framework's version gates.
"""

import inspect
import logging
import warnings
from functools import wraps
from typing import Any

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


def deprecate_kwarg(
    old_name,
    version=None,
    new_name=None,
    *,
    raise_if_both_names=False,
    additional_message=None,
    expose_in_signature=False,
):
    """Rename a removed keyword argument and warn the caller once per call.

    ``expose_in_signature`` adds the deprecated name to the wrapped signature as a
    keyword-only argument, so introspection still shows the accepted alias.
    """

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

        if expose_in_signature:
            signature = inspect.signature(func)
            if old_name not in signature.parameters:
                parameters = list(signature.parameters.values())
                deprecated = inspect.Parameter(old_name, inspect.Parameter.KEYWORD_ONLY, default=None)
                if parameters and parameters[-1].kind is inspect.Parameter.VAR_KEYWORD:
                    parameters.insert(-1, deprecated)
                else:
                    parameters.append(deprecated)
                wrapped_func.__signature__ = signature.replace(parameters=parameters)

        return wrapped_func

    return wrapper


def deprecate_attr(
    module_name: str,
    remove: dict[str, tuple[Any, str]] | None = None,
    rename: dict[str, tuple[Any, str]] | None = None,
):
    """Build a module-level ``__getattr__`` for deprecated module attributes.

    ``remove`` maps a deprecated name to the object it still resolves to and the
    version it disappears in; ``rename`` additionally suggests the replacement.
    Module attributes that actually exist are unaffected.
    """
    remove = remove or {}
    rename = rename or {}
    if duplicates := remove.keys() & rename.keys():
        raise ValueError(f"Attributes {sorted(duplicates)} are passed in both `remove` and `rename`.")

    def __getattr__(name: str) -> Any:
        if name in remove:
            replacement, version = remove[name]
            message = f"`{name}` is deprecated and will be removed in version {version}."
        elif name in rename:
            replacement, version = rename[name]
            message = f"`{name}` is deprecated and will be removed in version {version}."
            if hasattr(replacement, "__name__"):
                message += f" Use `{replacement.__name__}` instead."
        else:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        # DeprecationWarning is ignored by default, so we use FutureWarning instead
        warnings.warn(message, FutureWarning, stacklevel=2)
        return replacement

    return __getattr__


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


def supported_forward_wrappers():
    """Fingerprint the forward decorators that fusion must strip.

    Package-owned ports decorate ``forward`` with :func:`can_return_tuple` and
    :func:`deprecate_kwarg`; stock Transformers modules still carry the
    framework's decorators. Both sets are fingerprinted here so the fusion
    planner stays free of direct framework imports.
    """
    from transformers.integrations import use_kernelized_func as _framework_use_kernelized_func
    from transformers.utils.deprecation import deprecate_kwarg as _framework_deprecate_kwarg
    from transformers.utils.generic import can_return_tuple as _framework_can_return_tuple

    class Parent:
        def forward(self):
            pass

    kernelized = _framework_use_kernelized_func([])(Parent).forward
    deprecated = deprecate_kwarg("_deprecated", "0")(lambda: None)
    framework_deprecated = _framework_deprecate_kwarg("_deprecated", "0")(lambda: None)
    tuple_output = can_return_tuple(lambda self: None)
    framework_tuple_output = _framework_can_return_tuple(lambda self: None)
    return (
        (kernelized.__code__, "orig_forward"),
        (deprecated.__code__, "func"),
        (framework_deprecated.__code__, "func"),
        (tuple_output.__code__, "func"),
        (framework_tuple_output.__code__, "func"),
    )
