# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""QuantLinear declarations independent of kernel imports and hardware detection."""
from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

from .capabilities import Capabilities


if TYPE_CHECKING:
    import torch

    from .models._const import DEVICE, PLATFORM
    from .nn_modules.qlinear._compile_support import COMPILE_LEVEL
    from .quantization.config import FORMAT, METHOD
    from .utils.backend import BACKEND


class KERNEL_TRAIT(str, Enum):
    PORTABLE_FALLBACK = "portable_fallback"
    REQUIRES_FORMAT_V2 = "requires_format_v2"
    GROUPED = "grouped"
    PACKED_GROUPED = "packed_grouped"
    WEIGHT_ONLY = "weight_only"


class KERNEL_FEATURE(str, Enum):
    SHARDS = "shards"
    SHARDED_LOAD = "sharded_load"
    TRAINING = "training"
    TRAINING_USE_TORCH_KERNEL = "training_use_torch_kernel"
    COMPILE = "compile"
    GRAPH_CAPTURE = "graph_capture"
    AUTO_PADDING = "auto_padding"
    CPU_OFFLOAD = "cpu_offload"
    BACKEND_SELECTION = "backend_selection"
    RAW_PACKING = "raw_packing"
    SIGNED_SCALES = "signed_scales"
    PARTIAL_GROUPS = "partial_groups"


@dataclass(frozen=True)
class KernelConstraints:
    """Ordered domains and per-format AUTO priorities. Zero means explicit only."""
    backends: tuple[BACKEND, ...]
    methods: tuple[METHOD, ...]
    formats: Mapping[FORMAT, int]
    bits: tuple[int | float, ...]
    devices: tuple[DEVICE, ...]
    platforms: tuple[PLATFORM, ...]
    dtypes: tuple[torch.dtype, ...]
    pack_dtypes: tuple[torch.dtype, ...]
    in_features_divisible_by: tuple[int, ...]
    out_features_divisible_by: tuple[int, ...]
    adapters: tuple[type, ...]
    compile_level: COMPILE_LEVEL
    compile_level_by_device: Mapping[str, COMPILE_LEVEL] | None = None
    compile_eager_reason: str = ""
    group_sizes: tuple[int, ...] = ()
    desc_act: tuple[bool, ...] = ()
    sym: tuple[bool, ...] = ()
    gguf_qtypes: tuple[str, ...] = ()

    def __post_init__(self):
        # Copy declarations so a plugin cannot mutate the selector through
        # a list or dictionary retained by its caller.
        for name in ("bits", "devices", "platforms", "dtypes", "pack_dtypes",
                     "in_features_divisible_by", "out_features_divisible_by"):
            if not getattr(self, name):
                raise ValueError(f"KernelConstraints.{name} must contain at least one value")
        for divisor in (*self.in_features_divisible_by, *self.out_features_divisible_by):
            if type(divisor) is not int or divisor <= 0:
                raise ValueError("Kernel shape divisors must be positive integers")
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if name in ("formats", "compile_level_by_device"):
                if value is not None:
                    object.__setattr__(self, name, MappingProxyType(dict(value)))
            elif name not in ("compile_level", "compile_eager_reason"):
                object.__setattr__(self, name, tuple(value))


@dataclass(frozen=True)
class KernelCapabilities(Capabilities[KERNEL_TRAIT, KERNEL_FEATURE]):
    constraints: KernelConstraints


@dataclass(frozen=True)
class CompatibilityIssue:
    component: str
    reason: str


@dataclass(frozen=True)
class Compatibility:
    kernel: type | None
    issues: tuple[CompatibilityIssue, ...]

    @property
    def compatible(self) -> bool:
        return not self.issues

    @property
    def selected_kernel(self) -> type | None:
        return self.kernel

    @property
    def recommendations(self) -> tuple[str, ...]:
        guidance = {
            "device": "Select a visible device ordinal or use CPU.",
            "model": "Check list_models() and the architecture attention routes.",
            "attn": "Check attn_capabilities() or select AutoAttn().",
            "kv": "Check KVCacheConfig and the model cache layout.",
            "quantization": "Check method_capabilities() and supply each setting once.",
            "kernel": "Filter list_kernels() by device, format, bits and dtype.",
        }
        return tuple(guidance[issue.component] for issue in self.issues)

    def explain(self) -> str:
        return "\n".join(f"{issue.component}: {issue.reason}" for issue in self.issues) or "compatible"


@dataclass(frozen=True)
class DeviceConstraints:
    """Device domain for standalone checkpoint readers outside the QuantLinear registry."""
    devices: tuple[DEVICE, ...]
