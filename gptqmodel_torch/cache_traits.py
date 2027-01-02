# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Generation cache ownership and request policy."""

from dataclasses import dataclass
from enum import Enum, auto


class CacheOwner(Enum):
    RUNTIME = auto()
    MODEL = auto()


@dataclass(frozen=True, slots=True, kw_only=True)
class CacheTraits:
    owner: CacheOwner
    dynamic: bool = True
    static: bool = False
    offload: bool = False
    quantized: bool = False

    def __post_init__(self):
        if not isinstance(self.owner, CacheOwner):
            raise TypeError("Expected CacheOwner")
        if self.owner is CacheOwner.RUNTIME and not self.dynamic:
            raise ValueError("Runtime cache allocation defaults to dynamic storage")
        if self.owner is CacheOwner.MODEL and (self.static or self.offload or self.quantized):
            raise ValueError("Model-owned caches cannot use runtime cache policies")

    def validate(self, implementation, *, static=False):
        if implementation is None:
            return
        if implementation == "dynamic" and self.dynamic:
            return
        if self.owner is CacheOwner.MODEL:
            raise ValueError(f"Model-owned cache cannot use cache_implementation={implementation!r}")
        if static and not self.static:
            raise ValueError("Static cache is unsupported")
        if "offload" in implementation and not self.offload:
            raise ValueError("Cache offloading is unsupported")
        if implementation == "quantized" and not self.quantized:
            raise ValueError("Quantized cache is unsupported")


RUNTIME_CACHE = CacheTraits(owner=CacheOwner.RUNTIME, static=True, offload=True, quantized=True)
MODEL_CACHE = CacheTraits(owner=CacheOwner.MODEL, dynamic=False)
MODEL_DYNAMIC_CACHE = CacheTraits(owner=CacheOwner.MODEL)
