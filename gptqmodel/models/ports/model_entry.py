# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize generic package configs at the native model constructor boundary."""

from functools import wraps

from .configuration import ModelingConfig
from .runtime import ConfigBase, ModelBase


def _config_implementation(config, attribute):
    # Config serialization omits live backend choices, including those on nested configs.
    implementation = getattr(config, attribute, None)
    children = {
        name: _config_implementation(child, attribute)
        for name in getattr(config, "sub_configs", ()) or ()
        if (child := getattr(config, name, None)) is not None
    }
    if children:
        return {"": implementation, **children}
    return implementation


class TypedModelBase(ModelBase):
    # Canonical input embedding module name (see MODELING_VOCABULARY.md).
    _input_embed_layer = "token_embedding"

    @classmethod
    def _normalize_constructor_config(cls, config):
        if isinstance(config, ModelingConfig):
            return config
        family = cls.config_class
        if family is None or not issubclass(family, ModelingConfig):
            return config
        if not isinstance(config, ConfigBase):
            raise TypeError(
                f"{cls.__name__} requires a GPT-QModel ConfigBase instance. "
                f"Convert external metadata with {family.__name__}.from_dict() before construction."
            )
        to_dict = getattr(config, "to_dict", None)
        if not callable(to_dict):
            return config

        implementations = {}
        for name in ("attn_implementation", "experts_implementation"):
            implementation = _config_implementation(config, "resolved_attn" if name == "attn_implementation" else "resolved_experts")
            if implementation is not None:
                implementations[name] = implementation
        return family.from_dict(to_dict(), **implementations)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None:
            return

        @wraps(init)
        def init_with_native_config(self, *args, **options):
            config = args[0] if args else options.get("config")
            normalized = self._normalize_constructor_config(config)
            if normalized is not config:
                if args:
                    args = (normalized, *args[1:])
                else:
                    options["config"] = normalized
            init(self, *args, **options)

        cls.__init__ = init_with_native_config
