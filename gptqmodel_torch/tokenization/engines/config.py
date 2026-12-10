# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    """Execution options for a Tokenicer engine."""

    jit: bool = True

    def __post_init__(self):
        if not isinstance(self.jit, bool):
            raise TypeError("jit must be a bool")
