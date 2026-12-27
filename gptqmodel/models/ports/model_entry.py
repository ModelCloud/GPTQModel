# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize generic package configs at the native model constructor boundary."""

from functools import wraps

from .configuration import ModelingConfig
from .runtime import ConfigBase, ModelBase


class TypedModelBase(ModelBase):
    # Canonical input embedding module name (see MODELING_VOCABULARY.md).
    _input_embed_layer = "token_embedding"

    @classmethod
    def _normalize_constructor_config(cls, config):
        if isinstance(config, ConfigBase) and not isinstance(config, ModelingConfig):
            family = cls.config_class
            if family is not None and issubclass(family, ModelingConfig):
                return family.from_dict(
                    config.to_dict(),
                    attn_implementation=config._attn_implementation,
                    experts_implementation=config._experts_implementation,
                )
        return config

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
