# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Canonical geometry shared by typed model ports and their checkpoint adapters."""

from functools import wraps
from inspect import getattr_static, signature
from typing import ClassVar

from transformers.configuration_utils import PreTrainedConfig


_MODEL_FIELDS = {
    "num_hidden_layers": "layers_hidden",
    "vocab_size": "vocab",
}


class ModelingConfig(PreTrainedConfig):
    """Keep one runtime value per dimension and serialize the family's checkpoint schema."""

    _checkpoint_fields: ClassVar[dict[str, str]] = {}
    _constructor_fields: ClassVar[dict[str, str]] = {}
    _checkpoint_aliases: ClassVar[dict[str, str]] = {}

    def __init_subclass__(cls, **kwargs):
        aliases = cls.__dict__.get("attribute_map", cls._checkpoint_aliases)
        cls._checkpoint_aliases = aliases
        cls._checkpoint_fields = {name: aliases.get(key, key) for key, name in _MODEL_FIELDS.items()}
        runtime = {}
        for name, key in cls._checkpoint_fields.items():
            if isinstance(getattr_static(cls, key, None), property):
                # Some families derive a dimension from another field (e.g. paired LongCat blocks).
                runtime[name] = key
            else:
                runtime[key] = name
        cls.attribute_map = {key: runtime.get(target, target) for key, target in aliases.items()} | runtime
        super().__init_subclass__(**kwargs)

        init = cls.__init__
        parameters = signature(init).parameters
        cls._constructor_fields = cls._checkpoint_fields.copy()
        for legacy, name in _MODEL_FIELDS.items():
            if legacy in parameters and cls._constructor_fields[name] not in parameters:
                cls._constructor_fields[name] = legacy

        @wraps(init)
        def init_with_model_fields(self, *args, **options):
            cls._normalize_subconfigs(options)
            cls._normalize_names(options, cls._constructor_fields)
            init(self, *args, **options)

        cls.__init__ = init_with_model_fields

    @classmethod
    def _normalize_names(cls, options, target_fields):
        for legacy, name in _MODEL_FIELDS.items():
            if name in options:
                value = options.pop(name)
                for alias in {legacy, cls._checkpoint_fields[name]}:
                    if alias in options and options.pop(alias) != value:
                        raise ValueError(f"Conflicting {name} and {alias} configuration values")
                options[target_fields[name]] = value

    @classmethod
    def _normalize_subconfigs(cls, options):
        for field, spec in (cls.sub_configs_defaults or {}).items():
            part = options.get(field)
            if isinstance(part, PreTrainedConfig) and not isinstance(part, ModelingConfig):
                options[field] = part.to_dict()
            elif isinstance(part, dict) and part.keys() & _MODEL_FIELDS.values():
                child = spec.config_class
                if not issubclass(child, PreTrainedConfig):
                    child = spec.get_config_class(part.get("model_type", spec.model_type))
                if issubclass(child, ModelingConfig):
                    # Merge family defaults and loader overrides in the checkpoint's vocabulary.
                    options[field] = part.copy()
                    child._normalize_names(options[field], child._checkpoint_fields)

    def __setattr__(self, key, value):
        if key in self._checkpoint_fields:
            # Re-enter the family field setter so @strict validates modern writes as well.
            setattr(self, self._constructor_fields[key], value)
        else:
            super().__setattr__(key, value)

    def __delattr__(self, key):
        # Framework encoder/decoder views remove a checkpoint field before renaming it.
        target = self.attribute_map.get(key, key)
        super().__delattr__(target if target in _MODEL_FIELDS.values() else key)

    @classmethod
    def from_framework_config(cls, config):
        return cls.from_dict(
            config.to_dict(),
            attn_implementation=config._attn_implementation,
            experts_implementation=config._experts_implementation,
        )

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Geometry overrides participate in family validation and schedule construction.
        config_dict = config_dict.copy()
        cls._normalize_subconfigs(kwargs)
        for legacy, name in _MODEL_FIELDS.items():
            if name in kwargs:
                key = cls._checkpoint_fields[name]
                config_dict.pop(legacy, None)
                config_dict.pop(name, None)
                config_dict.pop(key, None)
                override = {field: kwargs.pop(field) for field in {key, legacy, name} if field in kwargs}
                cls._normalize_names(override, cls._constructor_fields)
                config_dict.update(override)
        return super().from_dict(config_dict, **kwargs)

    @PreTrainedConfig.per_layer_config.setter
    def per_layer_config(self, overrides):
        if overrides is not None:
            key_map = {key: value for key, value in self.attribute_map.items() if value in _MODEL_FIELDS.values()}
            overrides = {
                layer: {key_map.get(key, key): value for key, value in values.items()}
                for layer, values in overrides.items()
            }
        PreTrainedConfig.per_layer_config.fset(self, overrides)

    def _update_heterogeneous_to_dict_output(self, data):
        super()._update_heterogeneous_to_dict_output(data)
        if "per_layer_config" in data:
            data["per_layer_config"] = {
                layer: {self._checkpoint_fields.get(key, key): value for key, value in values.items()}
                for layer, values in data["per_layer_config"].items()
            }

    def to_dict(self):
        data = super().to_dict()
        for name, key in self._checkpoint_fields.items():
            if name in data:
                data[key] = data.pop(name)
        return data
