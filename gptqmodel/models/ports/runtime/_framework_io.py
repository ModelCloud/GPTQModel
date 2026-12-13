# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-boundary bridge to the framework model loader and saver.

Ports inherit the package-owned base in ``model_base.py``. Weight load/save is
still framework work, so it stays here, behind the boundary: the bridge class
mixes the framework loader machinery under the package class, runs the load,
then restores the package class on the returned instance. Nothing in the
modeling forward path touches this module.
"""

from __future__ import annotations

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as _framework_attention
from transformers.modeling_utils import PreTrainedModel as _FrameworkModel


def get_framework_attention_interface(name, default):
    """Resolve a backend registered or validated by the framework model base."""
    return _framework_attention.get_interface(name, default)


def _bridge(cls: type) -> type:
    if issubclass(cls, _FrameworkModel):
        return cls
    return type(cls.__name__, (cls, _FrameworkModel), {"__module__": cls.__module__})


def _proxy(model):
    bridge = _bridge(type(model))
    proxy = bridge.__new__(bridge)
    object.__setattr__(proxy, "__dict__", model.__dict__)
    return proxy


def from_pretrained(cls, *args, **kwargs):
    bridge = _bridge(cls)
    result = _FrameworkModel.from_pretrained.__func__(bridge, *args, **kwargs)
    if isinstance(result, tuple):
        model, *rest = result
        if model.__class__ is not cls:
            model.__class__ = cls
        return (model, *rest)
    if result.__class__ is not cls:
        result.__class__ = cls
    return result


def from_config(cls, config, **kwargs):
    bridge = _bridge(cls)
    result = _FrameworkModel._from_config.__func__(bridge, config, **kwargs)
    if isinstance(result, tuple):
        model, *rest = result
        if model.__class__ is not cls:
            model.__class__ = cls
        return (model, *rest)
    if result.__class__ is not cls:
        result.__class__ = cls
    return result


def save_pretrained(model, *args, **kwargs):
    return _FrameworkModel.save_pretrained(_proxy(model), *args, **kwargs)


def resize_token_embeddings(model, *args, **kwargs):
    return _FrameworkModel.resize_token_embeddings(_proxy(model), *args, **kwargs)


def compiled_call(model, compile_config):
    return _FrameworkModel.get_compiled_call(_proxy(model), compile_config)


def activation_checkpointing_enable(model, *args, **kwargs):
    return _FrameworkModel.activation_checkpointing_enable(_proxy(model), *args, **kwargs)


def activation_checkpointing_disable(model):
    return _FrameworkModel.activation_checkpointing_disable(_proxy(model))


def gradient_checkpointing_enable(model, *args, **kwargs):
    return _FrameworkModel.gradient_checkpointing_enable(_proxy(model), *args, **kwargs)


def gradient_checkpointing_disable(model):
    return _FrameworkModel.gradient_checkpointing_disable(_proxy(model))


def enable_input_require_grads(model):
    return _FrameworkModel.enable_input_require_grads(_proxy(model))


def disable_input_require_grads(model):
    return _FrameworkModel.disable_input_require_grads(_proxy(model))


def load_pretrained_model(model, state_dict, checkpoint_files, load_config, expected_keys=None):
    return _FrameworkModel._load_pretrained_model(
        model, state_dict, checkpoint_files, load_config, expected_keys
    )
