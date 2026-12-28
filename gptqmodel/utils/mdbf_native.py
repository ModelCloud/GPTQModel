# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Architecture dispatch for native MDBF v1 CUDA and HIP kernels.

The packed ``mdbf_v1`` sign and envelope buffers remain authoritative.  Each
architecture-specific loader builds one native extension and allocates decoded
factors only for the duration of a forward call.
"""

from __future__ import annotations

import torch


_NATIVE_ARCHES = frozenset({"sm89", "sm120", "gfx1201"})


def _concrete_device(device: torch.device | str | int | None) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return target


def architecture(device: torch.device | str | int | None = None) -> str | None:
    """Return the validated native target for ``device``, or ``None``."""

    if not torch.cuda.is_available():
        return None
    try:
        target = _concrete_device(device)
    except (RuntimeError, ValueError):
        return None
    if target.type != "cuda":
        return None
    if torch.version.hip is not None:
        props = torch.cuda.get_device_properties(target)
        gcn_arch = (getattr(props, "gcnArchName", "") or "").split(":", 1)[0]
        return "gfx1201" if gcn_arch == "gfx1201" else None
    capability = torch.cuda.get_device_capability(target)
    if capability == (8, 9):
        return "sm89"
    if capability == (12, 0):
        return "sm120"
    return None


def _loader(arch: str):
    if arch == "sm89":
        from . import mdbf_native_sm89 as loader
    elif arch == "sm120":
        from . import mdbf_native_sm120 as loader
    elif arch == "gfx1201":
        from . import mdbf_native_hip as loader
    else:
        raise NotImplementedError(f"MDBF native kernel is unavailable for `{arch}`")
    return loader


def supported(device: torch.device | str | int | None = None) -> bool:
    """Whether a native MDBF kernel covers the concrete device."""

    arch = architecture(device)
    return arch in _NATIVE_ARCHES


def available(device: torch.device | str | int | None = None) -> bool:
    """Whether the native extension is loaded or can be built for ``device``."""

    arch = architecture(device)
    if arch is None:
        return False
    target = _concrete_device(device)
    loader = _loader(arch)
    if arch == "sm89":
        return loader.available(target)
    if arch == "sm120":
        return loader.available(target)
    return loader.available(target)


def any_available() -> bool:
    """Whether at least one visible GPU can run its native MDBF kernel."""

    if not torch.cuda.is_available():
        return False
    for index in range(torch.cuda.device_count()):
        if available(torch.device("cuda", index)):
            return True
    return False


def prewarm(device: torch.device | str | int | None = None) -> bool:
    """Compile and load the native extension for ``device``."""

    arch = architecture(device)
    if arch is None:
        return False
    target = _concrete_device(device)
    with torch.cuda.device(target):
        return _loader(arch).prewarm()


def fp16_factors_safe(
    u_row: torch.Tensor,
    u_rank: torch.Tensor,
    v_row: torch.Tensor,
    v_rank: torch.Tensor,
) -> bool:
    """Whether every decoded factor is guaranteed to fit in finite FP16."""

    limit = torch.finfo(torch.float16).max
    pairs = ((u_row, u_rank), (v_row, v_rank))
    for row_envelopes, rank_envelopes in pairs:
        row_max = row_envelopes.abs().amax(dim=1).float()
        rank_max = rank_envelopes.abs().amax(dim=1).float()
        bound = (row_max * rank_max).sum(dim=-1)
        if not bool(torch.isfinite(bound).all()) or not bool((bound <= limit).all()):
            return False
    return True


def linear(
    x: torch.Tensor,
    u_signs: torch.Tensor,
    u_row: torch.Tensor,
    u_rank: torch.Tensor,
    v_signs: torch.Tensor,
    v_row: torch.Tensor,
    v_rank: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    fp16_fast: bool = False,
) -> torch.Tensor:
    """Run one MDBF projection through the native kernel for ``x``'s device."""

    arch = architecture(x.device)
    if arch is None:
        raise NotImplementedError(f"No native MDBF kernel for device {x.device}.")
    loader = _loader(arch)
    if arch == "sm89":
        return loader.forward(
            x,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
            fp16_fast=fp16_fast,
        )
    if arch == "sm120":
        return loader.linear(
            x,
            u_signs,
            u_row,
            u_rank,
            v_signs,
            v_row,
            v_rank,
            bias,
            use_fp16_factors=fp16_fast,
        )
    return loader.linear(
        x,
        u_signs,
        u_row,
        u_rank,
        v_signs,
        v_row,
        v_rank,
        bias,
        use_fp16=fp16_fast,
    )


__all__ = [
    "any_available",
    "architecture",
    "available",
    "fp16_factors_safe",
    "linear",
    "prewarm",
    "supported",
]
