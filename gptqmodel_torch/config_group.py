# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate a feature's flat checkpoint fields at the model config boundary."""

from collections.abc import Mapping
from typing import ClassVar


class FlatConfigGroup:
    """A dataclass whose checkpoint fields have independent, published names."""

    wire_fields: ClassVar[dict[str, str]]

    @classmethod
    def from_config(cls, config, group_name):
        """Read either spelling, allowing duplicate declarations only when they agree."""
        nested = config.get(group_name, {})
        if isinstance(nested, cls):
            for wire, member in cls.wire_fields.items():
                if wire in config and config[wire] != getattr(nested, member):
                    raise ValueError(f"Conflicting {wire} and {group_name}.{member}")
            return nested
        if not isinstance(nested, Mapping):
            raise TypeError(f"{group_name} must be a mapping or {cls.__name__}")
        members = dict(nested)
        for wire, member in cls.wire_fields.items():
            if wire in config:
                if member in members and members[member] != config[wire]:
                    raise ValueError(f"Conflicting {wire} and {group_name}.{member}")
                members[member] = config[wire]
        return cls(**members)

    def to_checkpoint(self):
        return {wire: getattr(self, member) for wire, member in self.wire_fields.items()}
