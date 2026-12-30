# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate a feature's flat checkpoint fields at the model config boundary."""

from collections.abc import Mapping
from dataclasses import replace
from typing import ClassVar


def _normalize_members(group, nested):
    members = dict(nested)
    if "attn_heads" in group.wire_fields.values() and "attention_heads" in members:
        heads = members.pop("attention_heads")
        if members.setdefault("attn_heads", heads) != heads:
            raise ValueError("Conflicting attention_heads and attn_heads")
    return members


def expand_groups(options, groups):
    """Expand only the supplied members so family-specific defaults still apply."""
    for name, group in groups.items():
        if name not in options:
            continue
        nested = options.pop(name)
        if isinstance(nested, group):
            values = nested.constructor_options()
        elif isinstance(nested, dict):
            nested = _normalize_members(group, nested)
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


class FlatConfigGroup:
    """A dataclass whose checkpoint fields have independent, published names."""

    wire_fields: ClassVar[dict[str, str]]

    @classmethod
    def from_config(cls, config, group_name):
        """Read either spelling, allowing duplicate declarations only when they agree."""
        nested = config.get(group_name, {})
        if isinstance(nested, cls):
            for wire, member in cls.wire_fields.items():
                if wire in config and config[wire] != nested.checkpoint_value(wire):
                    raise ValueError(f"Conflicting {wire} and {group_name}.{member}")
            nested.validate_group()
            return nested
        if not isinstance(nested, Mapping):
            raise TypeError(f"{group_name} must be a mapping or {cls.__name__}")
        members = _normalize_members(cls, nested)
        for wire, member in cls.wire_fields.items():
            if wire in config:
                if member in members and members[member] != config[wire]:
                    raise ValueError(f"Conflicting {wire} and {group_name}.{member}")
                members[member] = config[wire]
        group = cls.from_members(config, members)
        group.validate_group()
        return group

    @classmethod
    def from_members(cls, config, members):
        """Resolve group defaults after checkpoint and nested names have been reconciled."""
        return cls(**members)

    def validate_group(self):
        """Reject constraint violations once a complete group has been resolved."""
        return None

    def checkpoint_value(self, wire):
        return getattr(self, self.wire_fields[wire])

    def with_checkpoint_field(self, wire, value):
        return replace(self, **{self.wire_fields[wire]: value})

    def to_checkpoint(self):
        return {wire: self.checkpoint_value(wire) for wire in self.wire_fields}

    def constructor_options(self):
        return self.to_checkpoint()

    @classmethod
    def translate(cls, config, group_name, *, checkpoint, source=None):
        """Translate a group in a private config copy, preserving omitted checkpoint defaults."""
        if checkpoint:
            if group_name not in config:
                return
            values = cls.from_config(config, group_name).to_checkpoint()
            del config[group_name]
            if source is not None:
                original = cls.from_config(source, group_name).to_checkpoint()
                nested = source.get(group_name, {})
                if isinstance(nested, Mapping):
                    values = {
                        wire: value for wire, value in values.items()
                        if wire in source or cls.wire_fields[wire] in nested or value != original[wire]
                    }
            config.update(values)
        else:
            group = cls.from_config(config, group_name)
            for wire in cls.wire_fields:
                config.pop(wire, None)
            config[group_name] = group
