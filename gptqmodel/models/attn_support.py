# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime eligibility shared by source, packed and inspection paths."""

from dataclasses import dataclass
from importlib.util import find_spec

import torch

from ..capabilities import ATTN
from ..utils.importer import _device_capability, _selector_devices, selector_device_family
from ._const import DEVICE


@dataclass(frozen=True)
class AttnTarget:
    family: DEVICE
    capability: tuple[int, int] | None
    dtype: torch.dtype | None
    head_dim: int | None

    def incompatibility(self, backend: ATTN) -> str | None:
        """Return a deterministic rejection before optional kernel resolution."""
        if backend not in (ATTN.FLASH2, ATTN.FLASH3, ATTN.FLASH4):
            return None
        if self.family not in (DEVICE.CUDA, DEVICE.ROCM):
            return "requires CUDA or ROCm placement"
        if self.family == DEVICE.ROCM and backend is not ATTN.FLASH2:
            return "requires NVIDIA CUDA"
        if self.capability is not None and self.family == DEVICE.CUDA:
            major, minor = self.capability
            if major < 8 or (backend is ATTN.FLASH3 and major != 9) or (backend is ATTN.FLASH4 and major < 9):
                return f"unsupported GPU capability {major}.{minor}"
        if self.dtype is not None and self.dtype not in (torch.float16, torch.bfloat16):
            return f"requires float16 or bfloat16 compute, got {self.dtype}"
        if self.head_dim is not None and not 0 < self.head_dim <= 256:
            return f"unsupported head dimension {self.head_dim}"
        return None


def attn_issue(backend: ATTN, config, device, dtype, *, local_only: bool) -> str | None:
    """Leave exact tensor layout, mask and cache checks to the kernel."""
    if backend is ATTN.FLEX:
        from .ports.runtime.import_utils import is_torch_flex_attn_available

        return None if is_torch_flex_attn_available() else "FlexAttention unavailable in PyTorch"
    if backend in (ATTN.EAGER, ATTN.SDPA, ATTN.AUTO):
        return None

    text = getattr(config, "text_config", None) or config
    head_dim = getattr(text, "head_dim", None)
    if head_dim is None:
        width = getattr(text, "hidden_size", None)
        heads = getattr(text, "attn_heads", None)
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
