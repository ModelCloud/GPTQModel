# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime eligibility shared by source, packed and inspection paths."""

from dataclasses import dataclass
from enum import Enum
from importlib.util import find_spec
from types import MappingProxyType

import torch

from ..capabilities import ATTN, Capabilities
from ..utils.importer import _device_capability, _selector_devices, selector_device_family
from ._const import DEVICE


class ATTN_TRAIT(str, Enum):
    FLASH = "flash"
    AUTOMATIC = "automatic"


class ATTN_FEATURE(str, Enum):
    CUDA = "cuda"
    ROCM = "rocm"


@dataclass(frozen=True)
class AttnConstraints:
    min_major: int | None = None
    max_major: int | None = None
    max_head_dim: int | None = None
    dtypes: tuple[torch.dtype, ...] = ()


@dataclass(frozen=True)
class AttnCapabilities(Capabilities[ATTN_TRAIT, ATTN_FEATURE]):
    constraints: AttnConstraints


def _flash(minimum, maximum=None, *, rocm=False):
    features = {ATTN_FEATURE.CUDA}
    if rocm:
        features.add(ATTN_FEATURE.ROCM)
    return AttnCapabilities(
        frozenset({ATTN_TRAIT.FLASH}), frozenset(features),
        AttnConstraints(minimum, maximum, 256, (torch.float16, torch.bfloat16)),
    )


def _portable(*traits):
    return AttnCapabilities(frozenset(traits), frozenset(ATTN_FEATURE), AttnConstraints())


ATTN_REGISTRY = MappingProxyType({
    ATTN.AUTO: _portable(ATTN_TRAIT.AUTOMATIC),
    ATTN.EAGER: _portable(),
    ATTN.SDPA: _portable(),
    ATTN.FLEX: _portable(),
    ATTN.FLASH2: _flash(8, rocm=True),
    ATTN.FLASH3: _flash(9, 9),
    ATTN.FLASH4: _flash(9),
})


def attn_capabilities(backend):
    return ATTN_REGISTRY[ATTN(getattr(backend, "backend", backend))]


@dataclass(frozen=True)
class AttnTarget:
    family: DEVICE
    capability: tuple[int, int] | None
    dtype: torch.dtype | None
    head_dim: int | None

    def incompatibility(self, backend: ATTN) -> str | None:
        """Return a deterministic rejection before optional kernel resolution."""
        caps = attn_capabilities(backend)
        c = caps.constraints
        if ATTN_TRAIT.FLASH not in caps.traits:
            return None
        if self.family not in (DEVICE.CUDA, DEVICE.ROCM):
            return "requires CUDA or ROCm placement"
        if self.family == DEVICE.ROCM and ATTN_FEATURE.ROCM not in caps.supports:
            return "requires NVIDIA CUDA"
        if self.capability is not None and self.family == DEVICE.CUDA:
            major, minor = self.capability
            if major < c.min_major or (c.max_major is not None and major > c.max_major):
                return f"unsupported GPU capability {major}.{minor}"
        if self.dtype is not None and self.dtype not in c.dtypes:
            return f"requires float16 or bfloat16 compute, got {self.dtype}"
        if self.head_dim is not None and not 0 < self.head_dim <= c.max_head_dim:
            return f"unsupported head dimension {self.head_dim}"
        return None


def attn_issue(backend: ATTN, config, device, dtype, *, local_only: bool) -> str | None:
    """Leave exact tensor layout, mask and cache checks to the kernel."""
    if backend is ATTN.FLEX:
        from .ports.runtime.import_utils import is_torch_flex_attn_available

        return None if is_torch_flex_attn_available() else "FlexAttention unavailable in PyTorch"
    if ATTN_TRAIT.FLASH not in attn_capabilities(backend).traits:
        return None

    text = getattr(config, "text_config", None) or config
    head_dim = getattr(text, "head_dim", None)
    if head_dim is None:
        width = getattr(text, "hidden_size", None)
        heads = getattr(text, "attn_heads", None) or getattr(text, "num_attention_heads", None)
        if isinstance(width, int) and isinstance(heads, int) and heads > 0:
            head_dim = width // heads
    targets = _selector_devices(device) or ()
    for target in targets:
        family = selector_device_family(target)
        capability = _device_capability(target) if family == DEVICE.CUDA else None
        reason = AttnTarget(family, capability, dtype, head_dim).incompatibility(backend)
        if reason:
            return f"{target}: {reason}"

    from .ports.runtime.flash_attention import _import_kernel_module

    try:
        _import_kernel_module(backend.value)
    except ImportError as exc:
        # The package bridge can resolve missing modules via its Hub provider.
        if local_only or find_spec("kernels") is None:
            return f"local kernel unavailable: {exc}"
    except (AttributeError, OSError, RuntimeError) as exc:
        return f"local kernel unavailable: {exc}"
    return None
