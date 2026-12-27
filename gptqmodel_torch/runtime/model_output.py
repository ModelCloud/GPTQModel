# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The ``ModelOutput`` base class used by every port output dataclass.

It keeps the framework's dict/tuple behaviour (``to_tuple`` skips ``None``
fields, integer indexing walks the non-``None`` values) without importing the
framework. Subclasses are registered as PyTorch pytree nodes so compiled
graphs and ``DistributedDataParallel`` can flatten them.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from dataclasses import fields, is_dataclass
from typing import Any, Iterable

import torch

from .compiler import is_tracing
from .logging import get_logger


logger = get_logger(__name__)
_registered_model_output_types: set[type] = set()


def _rename_kwargs_for_bc(kwargs: dict) -> dict:
    """Rename ``past_key_values``/``cache_params`` to ``cache`` in place."""
    log_warning = False
    if "past_key_values" in kwargs:
        if "cache" not in kwargs:
            kwargs["cache"] = kwargs.pop("past_key_values")
            log_warning = True
        else:
            raise ValueError("You cannot specify both `cache` and `past_key_values`. use `cache` only.")
    elif "cache_params" in kwargs:
        if "cache" not in kwargs:
            kwargs["cache"] = kwargs.pop("cache_params")
            log_warning = True
        else:
            raise ValueError("You cannot specify both `cache` and `cache_params`. use `cache` only.")

    if log_warning and not is_tracing():
        logger.warning_once("`past_key_values`/`cache_params` are deprecated. Use `cache` instead.")
    return kwargs


def _model_output_flatten(output: ModelOutput) -> tuple[list[Any], list[str]]:
    return list(output.values()), list(output.keys())


def _model_output_unflatten(
    values: Iterable[Any],
    context: list[str],
    output_type: type[ModelOutput] | None = None,
) -> ModelOutput:
    return output_type(**dict(zip(context, values)))


def _register_model_output_pytree_node(output_type: type[ModelOutput]) -> None:
    # AMD CI runs PyTorch 2.8.0+rocm which does not support tracing `set.__contains__`
    # through TorchDynamo. Skip registration during compilation since the pytree node
    # is already registered from the preceding eager run.
    if torch.compiler.is_compiling():
        return
    if output_type in _registered_model_output_types:
        return

    import torch.utils._pytree as torch_pytree

    torch_pytree.register_pytree_node(
        output_type,
        _model_output_flatten,
        functools.partial(_model_output_unflatten, output_type=output_type),
        serialized_type_name=f"{output_type.__module__}.{output_type.__name__}",
        flatten_with_keys_fn=torch_pytree._dict_flatten_with_keys,
    )
    _registered_model_output_types.add(output_type)


class _BCCacheNameMeta(type):
    """Allow the old ``past_key_values``/``cache_params`` constructor names."""

    def __setattr__(cls, name, value):
        if name == "__init__" and all(
            deprecated not in getattr(cls, "__dataclass_fields__", {})
            for deprecated in ("past_key_values", "cache_params")
        ):
            init = value

            @functools.wraps(init)
            def __init__(self, *args, **kwargs):
                _rename_kwargs_for_bc(kwargs)
                init(self, *args, **kwargs)

            value = __init__
        super().__setattr__(name, value)


class ModelOutput(OrderedDict, metaclass=_BCCacheNameMeta):
    """Base class for the ports' dataclass model outputs.

    Behaves like an ``OrderedDict`` of non-``None`` fields while exposing the
    fields as attributes. Use :meth:`to_tuple` to unpack it as a tuple.
    """

    def __init_subclass__(cls) -> None:
        _register_model_output_pytree_node(cls)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _register_model_output_pytree_node(type(self))

        if type(self) is not ModelOutput and not is_dataclass(self):
            raise TypeError(
                f"{self.__module__}.{self.__class__.__name__} is not a dataclass."
                " This is a subclass of ModelOutput and so must use the @dataclass decorator."
            )

    def __post_init__(self):
        """Populate the mapping from the dataclass fields."""
        _register_model_output_pytree_node(type(self))
        class_fields = fields(self)

        if not len(class_fields):
            raise ValueError(f"{self.__class__.__name__} has no fields.")
        if not all(field.default is None for field in class_fields[1:]):
            raise ValueError(f"{self.__class__.__name__} should not have more than one required field.")

        first_field = getattr(self, class_fields[0].name)
        other_fields_are_none = all(self.__dict__.get(field.name) is None for field in class_fields[1:])

        if other_fields_are_none and not torch.is_tensor(first_field):
            if isinstance(first_field, dict):
                iterator = first_field.items()
                first_field_iterator = True
            else:
                try:
                    iterator = iter(first_field)
                    first_field_iterator = True
                except TypeError:
                    first_field_iterator = False

            if first_field_iterator:
                # Reset the first field, then unpack a key/value iterator into fields.
                setattr(self, class_fields[0].name, None)
                super().__delitem__(class_fields[0].name)
                for idx, element in enumerate(iterator):
                    if not isinstance(element, (list, tuple)) or len(element) != 2 or not isinstance(element[0], str):
                        if idx == 0:
                            self[class_fields[0].name] = first_field
                        else:
                            raise ValueError(
                                f"Cannot set key/value for {element}. It needs to be a tuple (key, value)."
                            )
                        break
                    setattr(self, element[0], element[1])
                    if element[1] is not None:
                        self[element[0]] = element[1]
            elif first_field is not None:
                self[class_fields[0].name] = first_field
        else:
            for field in class_fields:
                value = self.__dict__.get(field.name)
                if value is not None:
                    self[field.name] = value

    def __delitem__(self, *args, **kwargs):
        raise Exception(f"You cannot use ``__delitem__`` on a {self.__class__.__name__} instance.")

    def setdefault(self, *args, **kwargs):
        raise Exception(f"You cannot use ``setdefault`` on a {self.__class__.__name__} instance.")

    def pop(self, *args, **kwargs):
        raise Exception(f"You cannot use ``pop`` on a {self.__class__.__name__} instance.")

    def update(self, *args, **kwargs):
        raise Exception(f"You cannot use ``update`` on a {self.__class__.__name__} instance.")

    def __getitem__(self, key):
        if isinstance(key, str):
            return super().__getitem__(self._replace_old_cache_name(key))
        return self.to_tuple()[key]

    def __setattr__(self, name, value):
        name = self._replace_old_cache_name(name)
        field_names = {field.name for field in fields(self)}
        if name in field_names and value is not None:
            super().__setitem__(name, value)
        super().__setattr__(name, value)

    @property
    def past_key_values(self):
        if not is_tracing():
            logger.warning_once("`past_key_values`/`cache_params` are deprecated. Use `cache` instead.")
        return self.cache

    @property
    def cache_params(self):
        if not is_tracing():
            logger.warning_once("`past_key_values`/`cache_params` are deprecated. Use `cache` instead.")
        return self.cache

    def __setitem__(self, key, value):
        key = self._replace_old_cache_name(key)
        super().__setitem__(key, value)
        super().__setattr__(key, value)

    def __reduce__(self):
        if not is_dataclass(self):
            return super().__reduce__()
        callable_, _args, *remaining = super().__reduce__()
        args = tuple(getattr(self, field.name) for field in fields(self))
        return callable_, args, *remaining

    def to_tuple(self) -> tuple:
        """Return a tuple of the non-``None`` fields in declaration order."""
        return tuple(self[key] for key in self.keys())

    def __contains__(self, key):
        return super().__contains__(self._replace_old_cache_name(key))

    def get(self, key, default=None):
        return super().get(self._replace_old_cache_name(key), default)

    def _replace_old_cache_name(self, key: str) -> str:
        if key in ("past_key_values", "cache_params") and key not in getattr(self, "__dataclass_fields__", {}):
            if not is_tracing():
                logger.warning_once("`past_key_values`/`cache_params` are deprecated. Use `cache` instead.")
            return "cache"
        return key


__all__ = ["ModelOutput"]
