# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Expose model-owned feature groups while retaining each family's checkpoint schema."""

from copy import copy, deepcopy
from functools import wraps
from typing import ClassVar

from .configuration import ModelingConfig


def _expand_groups(options, groups):
    """Expand only the supplied members so family-specific defaults still apply."""
    for name, group in groups.items():
        if name not in options:
            continue
        nested = options.pop(name)
        if isinstance(nested, group):
            values = nested.constructor_options()
        elif isinstance(nested, dict):
            by_member = {member: wire for wire, member in group.wire_fields.items()}
            unknown = nested.keys() - by_member.keys()
            if unknown:
                raise TypeError(f"Unknown {name} members: {sorted(unknown)}")
            values = {by_member[member]: value for member, value in nested.items()}
        else:
            raise TypeError(f"{name} must be a dict or {group.__name__}")
        for wire, value in values.items():
            if wire in options and options[wire] != value:
                raise ValueError(f"Conflicting {wire} and {name}.{group.wire_fields[wire]}")
            options[wire] = value
    return options


class _GroupAttribute:
    def __init__(self, name, group):
        self.name, self.group = name, group

    def __get__(self, obj, owner):
        if obj is None:
            return self
        state = vars(obj)
        if self.name not in state:
            raise AttributeError(self.name)
        if (spec := state.get("_heterogeneity_spec")) is not None:
            for key in self.group.wire_fields.keys() & spec.per_layer_attributes:
                # Preserve the framework's error for an ambiguous global field.
                getattr(obj, key)
        group = state[self.name]
        group.validate()
        return group

    def __set__(self, obj, value):
        # Validate individual wire types before evaluating constraints across the complete group.
        updated = copy(obj)
        state = vars(updated)
        state.update(state.pop(self.name).to_checkpoint())
        values = _expand_groups({self.name: value}, {self.name: self.group})
        for wire, member in values.items():
            setattr(updated, wire, member)
        group = self.group.from_config(state, self.name)
        original = vars(obj)
        original[self.name] = group
        if "_omitted_group_fields" in original:
            original["_omitted_group_fields"] = {
                key: default for key, default in original["_omitted_group_fields"].items() if key not in values
            }


class _WireField:
    """Bridge published field access to the single runtime dataclass."""

    def __init__(self, name, wire, default):
        self.name, self.wire, self.default = name, wire, default

    def __get__(self, obj, owner):
        if obj is not None:
            state = vars(obj)
            if self.name in state:
                return state[self.name].checkpoint_value(self.wire)
            if self.wire in state:
                return state[self.wire]
        if self.default is _MISSING:
            raise AttributeError(self.wire)
        return self.default

    def __set__(self, obj, value):
        state = vars(obj)
        if self.name not in state:
            # Family constructors normalize and validate their normal dataclass fields first.
            state[self.wire] = value
            return
        state[self.name] = state[self.name].with_checkpoint_field(self.wire, value)
        if self.wire in state.get("_omitted_group_fields", ()):
            omitted = state["_omitted_group_fields"].copy()
            del omitted[self.wire]
            state["_omitted_group_fields"] = omitted


_MISSING = object()


class GroupedConfigMixin:
    """Declare nested runtime config groups by feature name and dataclass."""

    config_groups: ClassVar[dict]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name, group in cls.config_groups.items():
            setattr(cls, name, _GroupAttribute(name, group))
            for wire in group.wire_fields:
                default = getattr(cls, wire, _MISSING)
                target = cls.attribute_map.get(wire, wire)
                setattr(cls, target, _WireField(name, wire, default))

        init = cls.__init__

        @wraps(init)
        def init_with_groups(self, *args, **options):
            init(self, *args, **_expand_groups(options, cls.config_groups))
            state = vars(self)
            for name, group in cls.config_groups.items():
                if name in state:
                    continue
                value = group.from_config(state, name)
                missing = group.wire_fields.keys() - state.keys()
                if missing:
                    defaults = value.to_checkpoint()
                    state["_omitted_group_fields"] = state.get("_omitted_group_fields", {}) | {
                        wire: deepcopy(defaults[wire]) for wire in missing
                    }
                for wire in group.wire_fields:
                    state.pop(wire, None)
                state[name] = value

        cls.__init__ = init_with_groups

    @ModelingConfig.per_layer_config.setter
    def per_layer_config(self, overrides):
        if overrides is not None:
            overrides = {
                layer: _expand_groups(fields.copy(), self.config_groups)
                for layer, fields in overrides.items()
            }
        ModelingConfig.per_layer_config.fset(self, overrides)

    @classmethod
    def checkpoint_options(cls, options):
        """Expand supplied group members for checkpoint preset and loader overrides."""
        return _expand_groups(options.copy(), cls.config_groups)

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # A grouped loader override must run before schedules are derived and validated.
        overrides = cls.checkpoint_options(kwargs)
        fields = {wire for group in cls.config_groups.values() for wire in group.wire_fields}
        options = cls.checkpoint_options(config_dict)
        options.update({wire: overrides.pop(wire) for wire in fields & overrides.keys()})
        return super().from_dict(options, **overrides)

    def to_dict(self):
        data = super().to_dict()
        omitted = data.pop("_omitted_group_fields", {})
        for name in self.config_groups:
            if name in data:
                data.update({
                    wire: list(value) if isinstance(value, tuple) else value
                    for wire, value in data.pop(name).to_checkpoint().items()
                    if wire not in omitted or value != omitted[wire]
                })
        return data
