# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Distributed-loading bridge to the framework model loader.

Standard checkpoint loading, saving and embedding resizing are package-owned in
``runtime.checkpoint_io``. Transformers' tensor/expert/pipeline parallel loading
(``tp_plan``, ``tp_size``, ``distributed_config``, ``device_mesh``) still uses
framework distributed infrastructure and is the one remaining reason a port
class is mixed with the framework model base. That path is entered only when
one of those options is supplied.
"""

from __future__ import annotations

from transformers.modeling_utils import PreTrainedModel as _FrameworkModel


def _bridge(cls: type) -> type:
    if issubclass(cls, _FrameworkModel):
        return cls
    return type(cls.__name__, (cls, _FrameworkModel), {"__module__": cls.__module__})


def _proxy(model):
    bridge = _bridge(type(model))
    proxy = bridge.__new__(bridge)
    object.__setattr__(proxy, "__dict__", model.__dict__)
    return proxy


def _restore(result, cls):
    """Return ``result`` wearing the package class again."""
    if isinstance(result, tuple):
        model, *rest = result
        if model.__class__ is not cls:
            model.__class__ = cls
        return (model, *rest)
    if result.__class__ is not cls:
        result.__class__ = cls
    return result


def from_pretrained(cls, *args, **kwargs):
    bridge = _bridge(cls)
    return _restore(_FrameworkModel.from_pretrained.__func__(bridge, *args, **kwargs), cls)
