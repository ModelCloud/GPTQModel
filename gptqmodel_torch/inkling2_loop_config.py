# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Physical decoder interval repeated on each Inkling 2 pass."""

from dataclasses import dataclass

from .config_group import FlatConfigGroup


@dataclass(frozen=True)
class InklingLoopConfig(FlatConfigGroup):
    start: int = 6
    end: int = 18
    passes: int = 3

    wire_fields = {
        "loop_layer_index_start": "start",
        "loop_layer_index_end": "end",
        "loop_num_passes": "passes",
    }

    def validate(self, depth=None, block=None):
        """Validate the interval; geometry is checked once the decoder context is known."""
        if type(self.passes) is not int or self.passes < 1:
            raise ValueError("loop_num_passes must be at least 1")
        if depth is None or block is None:
            return
        if (self.start, self.end, self.passes) == (0, 0, 1):
            return
        if type(self.start) is not int or type(self.end) is not int or not 0 < self.start <= self.end <= depth:
            raise ValueError("Inkling 2 loop bounds must lie within the physical decoder")
        if self.start % block or self.end % block:
            raise ValueError("Inkling 2 loop core must align with complete residual blocks")

    def contains(self, index):
        return self.start <= index < self.end

    @property
    def length(self):
        return self.end - self.start


@dataclass(frozen=True)
class SinglePassConfig(InklingLoopConfig):
    start: int = 0
    end: int = 0
    passes: int = 1
