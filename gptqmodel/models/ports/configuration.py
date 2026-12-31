# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Canonical geometry shared by typed model ports and their checkpoint adapters."""

import logging
import sys
from copy import deepcopy
from functools import wraps
from inspect import getattr_static, signature
from typing import ClassVar

from .runtime import ConfigBase


log = logging.getLogger(__name__)


def _is_external_pretrained_config(value) -> bool:
    """Return True for instantiated ``transformers.PreTrainedConfig`` objects without triggering lazy imports."""
    if value is None or isinstance(value, (ConfigBase, dict)):
        return False
    config_utils = sys.modules.get("transformers.configuration_utils")
    pretrained = getattr(config_utils, "PreTrainedConfig", None) if config_utils is not None else None
    return isinstance(pretrained, type) and isinstance(value, pretrained)


_CONFIG_READER_KWARGS = frozenset({
    "_configuration_file",
    "cache_dir",
    "force_download",
    "local_files_only",
    "proxies",
    "resume_download",
    "revision",
    "subfolder",
    "token",
    "trust_remote_code",
})

_CONFIG_CONSTRUCTOR_FIELDS = frozenset({
    "attn_implementation",
    "dtype",
    "experts_implementation",
    "name_or_path",
    "num_labels",
    "output_attentions",
    "torch_dtype",
})


def read_config_dict(src, **kwargs):
    """Read config data without invoking the framework's file resolver when possible."""
    from gptqmodel_torch.checkpoint_metadata import read_model_config_metadata

    from .runtime import config_format_version

    config_dict = read_model_config_metadata(
        src,
        config_format_version=config_format_version(),
        **kwargs,
    )
    if config_dict is None:
        return ConfigBase.get_config_dict(src, **kwargs)
    return config_dict, {key: value for key, value in kwargs.items() if key not in _CONFIG_READER_KWARGS}


_MODEL_FIELDS = {
    "num_hidden_layers": "layers_hidden",
    "num_attention_heads": "attn_heads",
    "num_attention_heads_per_layer": "attn_heads_per_layer",
    "num_key_value_heads": "kv_heads",
    "vocab_size": "vocab",
}

_COUNT_NAMES = {
    "num_key_value_heads_per_layer": "kv_heads_per_layer",
    "num_global_key_value_heads": "global_kv_heads",
    "swa_num_key_value_heads": "swa_kv_heads",
    "num_experts_per_tok": "experts_per_token",
    "num_kv_heads": "kv_heads",
}


def checkpoint_fields(options, **names):
    """Translate canonical keys in a nested checkpoint mapping before family validation."""
    values = options.copy()
    for name, key in names.items():
        if name in values:
            value = values.pop(name)
            if key in values and values[key] != value:
                raise ValueError(f"Conflicting {name} and {key} configuration values")
            values[key] = value
    return values


class ModelingConfig(ConfigBase):
    """Keep one runtime value per dimension and serialize the family's checkpoint schema."""

    _count_names: ClassVar[dict[str, str]] = _COUNT_NAMES
    _setter_fields: ClassVar[dict[str, str]] = {}
    _subconfig_type_aliases: ClassVar[dict[str, dict[str, str]]] = {}
    _field_groups: ClassVar[dict[str, set[str]]] = {}
    _checkpoint_fields: ClassVar[dict[str, str]] = {}
    _constructor_fields: ClassVar[dict[str, str]] = {}
    _checkpoint_aliases: ClassVar[dict[str, str]] = {}

    def __init_subclass__(cls, **kwargs):
        aliases = cls.__dict__.get("attribute_map", cls._checkpoint_aliases)
        cls._checkpoint_aliases = aliases
        # Build each family's schema from its declared checkpoint fields. In particular,
        # encoder and decoder configs can map the same public alias to different fields.
        declared = set(aliases) | set(aliases.values())
        for base in cls.__mro__:
            declared.update(base.__dict__.get("__annotations__", ()))
            declared.update(base.__dict__)
            if "__init__" in base.__dict__:
                declared.update(signature(base.__init__).parameters)
        model_fields = dict(_MODEL_FIELDS)
        for key in sorted(declared):
            if key.startswith("num_"):
                model_fields.setdefault(key, cls._count_names.get(key, key[4:]))
        # A wire field can be shared by several framework aliases. Store one value
        # and direct all supported public spellings to the same attribute.
        preferred = {wire: model_fields[legacy] for legacy, wire in aliases.items() if legacy in model_fields}
        for legacy in ("num_hidden_layers", "num_attention_heads"):
            if legacy in aliases:
                preferred[aliases[legacy]] = model_fields[legacy]
        cls._checkpoint_fields = {}
        runtime = {}
        for legacy, name in model_fields.items():
            wire = aliases.get(legacy, legacy)
            canonical = preferred.get(wire, name)
            if isinstance(getattr_static(cls, wire, None), property):
                target = wire
            else:
                target = canonical
                runtime[wire] = target
            runtime[legacy] = target
            runtime[name] = target
            cls._checkpoint_fields[name] = wire
        cls.attribute_map = {key: runtime.get(target, target) for key, target in aliases.items()} | runtime
        super().__init_subclass__(**kwargs)
        for name, wire in cls._checkpoint_fields.items():
            target = cls.attribute_map[name]
            if target != wire and target not in cls.__dict__ and wire in cls.__dict__:
                # Handwritten config initializers can rely on a class-level field default.
                setattr(cls, target, cls.__dict__[wire])

        init = cls.__init__
        parameters = signature(init).parameters
        cls._field_groups = {}
        for legacy, name in model_fields.items():
            wire = cls._checkpoint_fields[name]
            cls._field_groups.setdefault(wire, set()).update((legacy, name, wire))
        for legacy, wire in aliases.items():
            if wire in cls._field_groups:
                cls._field_groups[wire].add(legacy)
        cls._setter_fields = {}
        cls._constructor_fields = {}
        for name, wire in cls._checkpoint_fields.items():
            group = cls._field_groups[wire]
            key = wire if wire in parameters else next((p for p in parameters if p in group), wire)
            cls._constructor_fields[name] = key
            cls._setter_fields.update(dict.fromkeys(group, key))

        @wraps(init)
        def init_with_model_fields(self, *args, **options):
            cls._normalize_subconfigs(options)
            cls._normalize_names(options, cls._constructor_fields)
            init(self, *args, **options)

        cls.__init__ = init_with_model_fields

    @classmethod
    def _normalize_names(cls, options, target_fields):
        for old, canonical in (("attention_heads", "attn_heads"), ("attention_heads_per_layer", "attn_heads_per_layer")):
            if old in options:
                value = options.pop(old)
                if options.setdefault(canonical, value) != value:
                    raise ValueError(f"Conflicting {canonical} and {old} configuration values")
        for name in cls._checkpoint_fields.keys() & options.keys():
            if name not in options:
                continue
            wire = cls._checkpoint_fields[name]
            value = options.pop(name)
            for other in cls._field_groups[wire] & options.keys():
                if options.pop(other) != value:
                    raise ValueError(f"Conflicting {name} and {other} configuration values")
            options[target_fields[name]] = value

    @classmethod
    def _normalize_subconfigs(cls, options):
        for field, spec in (cls.sub_configs_defaults or {}).items():
            part = options.get(field)
            if (isinstance(part, ConfigBase) and not isinstance(part, ModelingConfig)) or _is_external_pretrained_config(part):
                part = options[field] = part.to_dict()
            if isinstance(part, dict):
                model_type = part.get("model_type")
                aliases = cls._subconfig_type_aliases.get(field, {})
                if model_type in aliases:
                    part = options[field] = {**part, "model_type": aliases[model_type]}
                child = spec.config_class
                if not issubclass(child, ConfigBase):
                    child = spec.get_config_class(part.get("model_type", spec.model_type))
                if issubclass(child, ModelingConfig) and part.keys() & child._checkpoint_fields.keys():
                    # Merge family defaults and loader overrides in the checkpoint's vocabulary.
                    options[field] = part.copy()
                    child._normalize_names(options[field], child._checkpoint_fields)

    def __setattr__(self, key, value):
        target = self._setter_fields.get(key, key)
        if target != key:
            # Re-enter the family field setter so @strict validates all alias writes.
            setattr(self, target, value)
        else:
            super().__setattr__(key, value)

    def __delattr__(self, key):
        # Framework encoder/decoder views remove a checkpoint field before renaming it.
        target = self.attribute_map.get(key, key)
        super().__delattr__(target if target in self._checkpoint_fields else key)

    @classmethod
    def _read_config_dict(cls, src, **kwargs):
        return read_config_dict(src, **kwargs)

    @classmethod
    def load(cls, src, *, auth: str | None = None, **kwargs):
        """Construct from GPT-QModel's validated checkpoint metadata reader."""
        from .native.auto import _hub_options

        config_dict, remaining = cls._read_config_dict(src, **_hub_options(auth, kwargs))
        if cls.base_config_key and cls.base_config_key in config_dict:
            config_dict = config_dict[cls.base_config_key]
        if "model_type" in config_dict and config_dict["model_type"] != cls.model_type:
            for value in config_dict.values():
                if isinstance(value, dict) and value.get("model_type") == cls.model_type:
                    config_dict = value
                    break
            if config_dict["model_type"] != cls.model_type:
                log.warning(
                    "Loading model type %r as %s; verify that the checkpoint is compatible.",
                    config_dict["model_type"],
                    cls.__name__,
                )
        return cls.from_dict(config_dict, **remaining)

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return_unused_kwargs = kwargs.pop("return_unused_kwargs", False)
        # Geometry overrides participate in family validation and schedule construction.
        config_dict = deepcopy(config_dict)
        cls._normalize_subconfigs(kwargs)
        for key in (cls.sub_configs_defaults or {}).keys() & kwargs.keys():
            if not isinstance(kwargs[key], dict):
                continue
            saved = config_dict.get(key)
            if isinstance(saved, ConfigBase) or _is_external_pretrained_config(saved):
                saved = saved.to_dict()
            if saved is None or isinstance(saved, dict):
                original_child = {key: saved or {}}
                cls._normalize_subconfigs(original_child)
                # Merge raw metadata so constructors only derive defaults after overrides.
                config_dict[key] = {**original_child[key], **kwargs.pop(key)}
        for name, wire in cls._checkpoint_fields.items():
            group = cls._field_groups[wire]
            fields = group & kwargs.keys()
            if not fields:
                continue
            override = {field: kwargs.pop(field) for field in fields}
            for key in group:
                config_dict.pop(key, None)
            if name not in override:
                constructor_name = cls._constructor_fields[name]
                preferred = constructor_name if constructor_name in override else min(override)
                override[name] = override[preferred]
            cls._normalize_names(override, cls._constructor_fields)
            config_dict.update(override)

        if "_commit_hash" in config_dict:
            kwargs.setdefault("_commit_hash", config_dict["_commit_hash"])
        for key in _CONFIG_CONSTRUCTOR_FIELDS & kwargs.keys():
            value = kwargs.pop(key)
            if key not in {"dtype", "torch_dtype"} or value != "auto":
                config_dict[key] = value

        config = cls(**config_dict)
        for key, value in tuple(kwargs.items()):
            if not hasattr(config, key):
                continue
            current = getattr(config, key)
            if isinstance(current, ConfigBase) and isinstance(value, dict):
                nested = current.to_dict()
                nested.update(value)
                value = current.__class__(**nested)
            setattr(config, key, value)
            kwargs.pop(key)

        if return_unused_kwargs:
            return config, kwargs
        return config

    @ConfigBase.per_layer_config.setter
    def per_layer_config(self, overrides):
        if overrides is not None:
            key_map = {key: value for key, value in self.attribute_map.items() if value in self._checkpoint_fields}
            overrides = {
                layer: {key_map.get(key, key): value for key, value in values.items()}
                for layer, values in overrides.items()
            }
        ConfigBase.per_layer_config.fset(self, overrides)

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
            if name != key and name in data:
                data[key] = data.pop(name)
        return data
