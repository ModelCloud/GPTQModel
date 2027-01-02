# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Live placement facts published at load and redistribution boundaries."""

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True, kw_only=True)
class PlacementTraits:
    execution_devices: frozenset[str] = frozenset()
    offloaded: bool = False
    tensor_parallel_size: int = 1
    quantizer_compilable: bool = True

    def __post_init__(self):
        if self.tensor_parallel_size < 1:
            raise ValueError("Expected a positive tensor parallel size")

    @property
    def single_device(self):
        return len(self.execution_devices) <= 1 and not self.offloaded

    @property
    def allows_compile(self):
        return not self.offloaded and self.quantizer_compilable


RESIDENT = PlacementTraits()


def update_placement(model, **changes):
    model.placement_traits = replace(getattr(model, "placement_traits", RESIDENT), **changes)


def publish_targets(model, entries):
    update_placement(model,
                     execution_devices=frozenset(str(t.execution) for t in entries.values()),
                     offloaded=any(t.offloaded for t in entries.values()))
    return {name: str(target.storage) for name, target in entries.items()}
