# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro rotation helpers adapted from the Paro paper and public
# project:
# https://arxiv.org/html/2511.10645v2
# https://github.com/z-lab/paroquant

"""Utility helpers for Paro rotations and extension loading."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Tuple

import torch

from ..utils.torch import dynamo_is_compiling
from .cache import gptqmodel_cache_dir
from .cpp import (
    TorchOpsJitExtension,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)
from .kernel import get_kernel_config


_SUPPORTED_ROTATION_KERNEL_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
}

# The Python rotation fallbacks operate on independent activation rows. Bound
# their FP32/FP64 work plane and the per-rotation copy to one tile at a time
# while writing directly into the required activation-dtype output.
_PARO_ROTATION_TILE_BYTES = 8 * 1024 * 1024
# Row chunk budget for the elementwise products that feed the fused rotation's
# scale and input gradients. The chunked fill keeps full FP32 cast planes out
# of memory while the reduction itself still runs on the assembled plane, so
# the gradient summation order is unchanged.
_PARO_ROTATION_GRAD_CHUNK_BYTES = 8 * 1024 * 1024
# State budget for the non-fused differentiable rotation fallback.  The
# backward keeps every Givens stage's input plane for one row tile so it can
# derive the angle gradient without recomputing earlier stages; the tile rows
# are chosen so the retained stage planes fit inside this budget.
_PARO_ROTATION_BACKWARD_TILE_BYTES = 16 * 1024 * 1024

# Reverse lookup used to rebuild persisted launch-cache keys from their names.
_ROTATION_AUTOTUNE_DTYPE_BY_NAME = {str(dtype): dtype for dtype in _SUPPORTED_ROTATION_KERNEL_DTYPES}

# Process-local cache for resolved fused launch configs. The steady-state
# rotation path uses this to avoid sending autotune sentinels back into the
# native op on every invocation once a shape has already been measured.
#
# The key contains ``batch_rows`` (prefill tokens x batch), so a server that
# serves variable-length prompts produces a new key per distinct token count.
# Keep the map an LRU: an evicted shape simply autotunes again, while an
# unbounded map would retain every prompt length for the life of the process.
_ROTATION_LAUNCH_CONFIG_CACHE_MAX = 256
_ROTATION_LAUNCH_CONFIG_CACHE: "OrderedDict[tuple[object, ...], tuple[int, int]]" = OrderedDict()
# The cache lock protects the Python-side resolved launch map for free-threaded
# runtimes, while the serialize lock prevents duplicate native autotune passes
# from multiple threads racing the same cold shape.
_ROTATION_LAUNCH_CONFIG_CACHE_LOCK = threading.Lock()
_ROTATION_AUTOTUNE_SERIALIZE_LOCK = threading.Lock()
# The requested launch policy is derived from process-static environment
# overrides, so resolving it once per lifecycle keeps the steady-state rotation
# path free of repeated ``os.getenv`` calls. ``clear_*`` and the prewarm entry
# point reset it so a benchmark can still switch policies between runs.
_ROTATION_LAUNCH_POLICY_CACHE: Optional[tuple[int, int]] = None
# Latched once the fused rotation extension has loaded successfully in this
# process. A failed attempt is never latched so a later rebuild can retry.
_ROTATION_EXTENSION_READY = False

# Autotuning a cold rotation shape costs ~130ms of native benchmarking, and a
# full lifecycle measures ~18 shapes, so the resolved launch configs are also
# persisted per device/torch/HIP fingerprint. Bump the format whenever the
# native candidate set or its scoring changes so stale picks are discarded.
_ROTATION_AUTOTUNE_CACHE_FORMAT = 1
_ROTATION_AUTOTUNE_DISK_LOCK = threading.Lock()
# device index -> loaded flag, so the on-disk cache is read at most once.
_ROTATION_AUTOTUNE_DISK_LOADED: set[int] = set()
# Mirrors what the current process has written so the file can be rewritten
# wholesale without re-reading it.
_ROTATION_AUTOTUNE_DISK_ENTRIES: "OrderedDict[tuple[object, ...], tuple[int, int]]" = OrderedDict()


def _rotation_cache_lookup(cache_key: tuple[object, ...]) -> Optional[tuple[int, int]]:
    """Return a cached launch config and mark it most recently used.

    The caller holds ``_ROTATION_LAUNCH_CONFIG_CACHE_LOCK``.
    """

    cached = _ROTATION_LAUNCH_CONFIG_CACHE.get(cache_key)
    if cached is not None:
        _ROTATION_LAUNCH_CONFIG_CACHE.move_to_end(cache_key)
    return cached


def _rotation_cache_store(cache_key: tuple[object, ...], resolved: tuple[int, int]) -> None:
    """Insert one launch config and evict the least recently used entry.

    The caller holds ``_ROTATION_LAUNCH_CONFIG_CACHE_LOCK``.
    """

    _ROTATION_LAUNCH_CONFIG_CACHE[cache_key] = resolved
    _ROTATION_LAUNCH_CONFIG_CACHE.move_to_end(cache_key)
    while len(_ROTATION_LAUNCH_CONFIG_CACHE) > _ROTATION_LAUNCH_CONFIG_CACHE_MAX:
        _ROTATION_LAUNCH_CONFIG_CACHE.popitem(last=False)


def _rotation_disk_store(cache_key: tuple[object, ...], resolved: tuple[int, int]) -> None:
    """Record one persisted launch config under the same LRU bound.

    The caller holds ``_ROTATION_AUTOTUNE_DISK_LOCK``.
    """

    _ROTATION_AUTOTUNE_DISK_ENTRIES[cache_key] = resolved
    _ROTATION_AUTOTUNE_DISK_ENTRIES.move_to_end(cache_key)
    while len(_ROTATION_AUTOTUNE_DISK_ENTRIES) > _ROTATION_LAUNCH_CONFIG_CACHE_MAX:
        _ROTATION_AUTOTUNE_DISK_ENTRIES.popitem(last=False)


def _normalize_group_size(group_size: int, in_features: int) -> int:
    """Validate and normalize a Paro group size."""
    normalized = in_features if group_size == -1 else int(group_size)
    if normalized <= 0:
        raise ValueError(f"Paro: invalid group_size `{group_size}` for in_features={in_features}.")
    if in_features % normalized != 0:
        raise ValueError(f"Paro: in_features ({in_features}) must be divisible by group_size ({normalized}).")
    if normalized % 2 != 0:
        raise ValueError(f"Paro: group_size ({normalized}) must be even.")
    return normalized


def build_identity_rotation_buffers(
    *,
    in_features: int,
    group_size: int,
    krot: int,
    device: Optional[torch.device | str] = None,
    dtype: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the identity rotation buffers used as the default runtime state."""
    normalized_group_size = _normalize_group_size(group_size, in_features)
    if krot <= 0:
        raise ValueError(f"Paro: `krot` must be positive, got {krot}.")

    pairs_row = []
    local_pairs = torch.arange(normalized_group_size, dtype=torch.int16)
    num_groups = in_features // normalized_group_size
    for _ in range(num_groups):
        pairs_row.append(local_pairs)
    pairs_single = torch.cat(pairs_row, dim=0)
    pairs = pairs_single.unsqueeze(0).repeat(krot, 1)

    theta = torch.zeros((krot, in_features // 2), dtype=dtype)
    channel_scales = torch.ones((1, in_features), dtype=dtype)

    if device is not None:
        pairs = pairs.to(device=device)
        theta = theta.to(device=device)
        channel_scales = channel_scales.to(device=device)

    return pairs.contiguous(), theta.contiguous(), channel_scales.contiguous()


def validate_rotation_buffers(
    pairs: torch.Tensor,
    theta: Optional[torch.Tensor],
    channel_scales: Optional[torch.Tensor],
    *,
    group_size: int,
    in_features: int,
    krot: int,
    layer_name: str = "Paro",
) -> None:
    """Reject checkpoint rotation pairs that index outside their group.

    The fused CUDA rotation uses the int16 pair values to read and write a
    ``group_size``-row shared-memory tile. Valid pairs are ``[0, group_size)``;
    a crafted checkpoint otherwise writes out of bounds.
    """

    if pairs is None or pairs.device.type == "meta":
        return
    if pairs.dtype != torch.int16 or pairs.dim() != 2 or tuple(pairs.shape) != (krot, in_features):
        raise ValueError(
            f"{layer_name}: rotation pairs must be int16 [{krot}, {in_features}], got "
            f"{pairs.dtype} {tuple(pairs.shape)}"
        )
    low = int(pairs.min())
    high = int(pairs.max())
    if low < 0 or high >= group_size:
        raise ValueError(
            f"{layer_name}: rotation pair {high if high >= group_size else low} is outside "
            f"[0, {group_size}); the kernel would index shared memory out of bounds"
        )
    if theta is not None and theta.device.type != "meta":
        if theta.dim() != 2 or tuple(theta.shape) != (krot, in_features // 2):
            raise ValueError(
                f"{layer_name}: rotation theta must be [{krot}, {in_features // 2}], got {tuple(theta.shape)}"
            )
    if channel_scales is not None and channel_scales.numel() not in (0, in_features):
        raise ValueError(f"{layer_name}: rotation scales must have {in_features} values, got {channel_scales.numel()}")


def is_identity_rotation(theta: torch.Tensor, channel_scales: Optional[torch.Tensor]) -> bool:
    """Check whether a Paro rotation reduces to a no-op."""
    if theta is None:
        return True if channel_scales is None else bool(torch.all(channel_scales == 1))

    if not theta.is_cuda:
        if torch.count_nonzero(theta).item() != 0:
            return False
        if channel_scales is None:
            return True
        return bool(torch.all(channel_scales == 1))

    # Keep both predicates on the device and read the combined scalar once.
    theta_is_identity = torch.count_nonzero(theta) == 0
    if channel_scales is None:
        return bool(theta_is_identity)
    scales_are_identity = torch.all(channel_scales == 1)
    return bool(theta_is_identity & scales_are_identity)


def _paro_rotation_work_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype


def _paro_rotation_tile_rows(hidden: int, work_dtype: torch.dtype) -> int:
    item_bytes = torch.empty(0, dtype=work_dtype).element_size()
    return max(1, _PARO_ROTATION_TILE_BYTES // max(1, hidden * item_bytes))


def _paro_rotation_vectorized_tile(
    x_tile: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scale_tensor: Optional[torch.Tensor],
    work_dtype: torch.dtype,
    *,
    group_size: int,
    num_groups: int,
    half_group: int,
) -> torch.Tensor:
    differentiable = torch.is_grad_enabled() and (
        x_tile.requires_grad or theta.requires_grad or (scale_tensor is not None and scale_tensor.requires_grad)
    )
    if differentiable and scale_tensor is not None:
        out = x_tile.to(dtype=work_dtype) * scale_tensor
    elif differentiable:
        out = x_tile.to(dtype=work_dtype).clone()
    elif scale_tensor is not None:
        # ``scale_tensor`` is already in ``work_dtype``, so one promoting mul
        # produces the work plane without first materializing a cast copy.
        out = torch.mul(x_tile, scale_tensor)
    elif x_tile.dtype != work_dtype:
        out = x_tile.to(dtype=work_dtype)
    else:
        out = x_tile.clone()

    rows = x_tile.shape[0]
    out = out.reshape(rows, num_groups, group_size)
    for rotation_index in range(pairs.shape[0]):
        pair_row = pairs[rotation_index].to(device=x_tile.device, dtype=torch.int64).reshape(num_groups, half_group, 2)
        local_i = pair_row[..., 0]
        local_j = pair_row[..., 1]
        valid = (local_i >= 0) & (local_j >= 0) & (local_i < group_size) & (local_j < group_size)
        if x_tile.device.type == "cpu" and not dynamo_is_compiling() and not bool(valid.any()):
            # A fully padded rotation row is a no-op below: every slot keeps its
            # value, so skipping it is only an eager speedup. Reading the mask on
            # the host is a data-dependent branch dynamo cannot trace, and the
            # padding layouts are fixed by the checkpoint, so the traced graph
            # runs the row and stays graph-safe (#5115).
            continue

        # Gather padding slots from a harmless index, then restore their
        # original values below. This keeps one vectorized update for layouts
        # that use (-1, -1) padding.
        safe_i = torch.where(valid, local_i, torch.zeros_like(local_i))
        safe_j = torch.where(valid, local_j, torch.zeros_like(local_j))
        gather_i = safe_i.view(1, num_groups, half_group).expand(rows, -1, -1)
        gather_j = safe_j.view(1, num_groups, half_group).expand(rows, -1, -1)
        xi = out.gather(2, gather_i)
        xj = out.gather(2, gather_j)
        angles = theta[rotation_index].to(device=x_tile.device, dtype=torch.float32).reshape(num_groups, half_group)
        cos_t = angles.cos().to(dtype=work_dtype).view(1, num_groups, half_group)
        sin_t = angles.sin().to(dtype=work_dtype).view(1, num_groups, half_group)
        valid_mask = valid.view(1, num_groups, half_group)

        if differentiable:
            next_out = out.clone()
            next_out.scatter_(
                2,
                gather_i,
                torch.where(valid_mask, xi * cos_t + xj * sin_t, xi),
            )
            next_out.scatter_(
                2,
                gather_j,
                torch.where(valid_mask, -xi * sin_t + xj * cos_t, xj),
            )
            out = next_out
            continue

        # Keep one reusable result plane and one product plane beside the two
        # gathered operands.  Scattering back into ``out`` is safe because both
        # gathered operands are copies and every stage reads only them; this
        # drops the full-tile clone and the per-expression full-tile temporaries
        # without changing the elementwise operation order.
        rotated = torch.empty_like(xi)
        product = torch.empty_like(xi)
        torch.mul(xi, cos_t, out=rotated)
        torch.mul(xj, sin_t, out=product)
        rotated.add_(product)
        torch.where(valid_mask, rotated, xi, out=rotated)
        out.scatter_(2, gather_i, rotated)

        torch.mul(xj, cos_t, out=rotated)
        torch.mul(xi, sin_t, out=product)
        rotated.sub_(product)
        torch.where(valid_mask, rotated, xj, out=rotated)
        out.scatter_(2, gather_j, rotated)
        del xi, xj, rotated, product
    return out.reshape(rows, num_groups * group_size)


def apply_paro_rotation_reference(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Pure PyTorch reference implementation of the Paro input rotation."""
    orig_shape = x.shape
    if x.dim() < 2:
        raise ValueError(f"Paro rotation expects rank >= 2, got shape {tuple(orig_shape)}.")

    x2d = x.reshape(-1, orig_shape[-1])
    hidden = x2d.shape[-1]
    group_size = _normalize_group_size(group_size, hidden)

    # A 16-bit rotation cannot absorb a rounding after every Givens stage: the
    # krot stages each round the activation and cos/sin, which is about three
    # times the error of rounding the fp32 result once. FP16 has the narrower
    # exponent range of the two, so a partial sum such as 84853 overflows to
    # inf even when the final value is representable (#5634). Accumulate in
    # fp32 for both 16-bit dtypes and round once at the end.
    input_dtype = x2d.dtype
    accumulate_fp32 = input_dtype in (torch.bfloat16, torch.float16)
    work_dtype = torch.float32 if accumulate_fp32 else input_dtype

    if scales is not None:
        scale_tensor = scales.reshape(1, -1).to(device=x2d.device, dtype=work_dtype)
        out = x2d.to(dtype=work_dtype) * scale_tensor
    else:
        out = x2d.to(dtype=work_dtype).clone()

    num_groups = hidden // group_size
    half_group = group_size // 2
    pairs = pairs.to(device=x2d.device, dtype=torch.int64)
    theta = theta.to(device=x2d.device, dtype=torch.float32)

    for rot_idx in range(pairs.shape[0]):
        next_out = out.clone()
        pair_row = pairs[rot_idx].reshape(num_groups, half_group, 2)
        theta_row = theta[rot_idx].reshape(num_groups, half_group)
        for group_idx in range(num_groups):
            group_offset = group_idx * group_size
            idx_i = group_offset + pair_row[group_idx, :, 0]
            idx_j = group_offset + pair_row[group_idx, :, 1]
            cos_t = torch.cos(theta_row[group_idx]).to(dtype=work_dtype)
            sin_t = torch.sin(theta_row[group_idx]).to(dtype=work_dtype)
            xi = out[:, idx_i]
            xj = out[:, idx_j]
            next_out[:, idx_i] = xi * cos_t + xj * sin_t
            next_out[:, idx_j] = -xi * sin_t + xj * cos_t
        out = next_out

    return out.to(dtype=input_dtype).reshape(orig_shape)


def apply_paro_rotation_vectorized(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Apply the Paro rotation without Python loops over groups.

    This is the CPU inference implementation of
    :func:`apply_paro_rotation_reference`.  It keeps the reference
    arithmetic and per-rotation rounding contract, but moves the group loop
    into batched gather/scatter operations.  The result is therefore suitable
    for an exact A/B test against the reference path rather than being a
    lower-precision approximation such as the composed rotation matrix.
    """

    orig_shape = x.shape
    if x.dim() < 2:
        raise ValueError(f"Paro rotation expects rank >= 2, got shape {tuple(orig_shape)}.")

    x2d = x.reshape(-1, orig_shape[-1])
    hidden = x2d.shape[-1]
    group_size = _normalize_group_size(group_size, hidden)
    num_groups = hidden // group_size
    half_group = group_size // 2

    # Same single-rounding contract as the reference path: both 16-bit dtypes
    # accumulate in fp32 and are narrowed once below (#5634).
    input_dtype = x2d.dtype
    work_dtype = _paro_rotation_work_dtype(input_dtype)
    if scales is not None:
        scale_tensor = scales.reshape(1, -1).to(device=x2d.device, dtype=work_dtype)
    else:
        scale_tensor = None

    rows = x2d.shape[0]
    result = torch.empty(x2d.shape, dtype=input_dtype, device=x2d.device)
    tile_rows = _paro_rotation_tile_rows(hidden, work_dtype)
    if rows > tile_rows:
        # Multiple tiles reuse every rotation row, so convert the whole pair
        # and angle tables once.  A single tile converts one rotation row at a
        # time inside the helper, which avoids holding full int64/FP32 copies
        # beside the work plane on small decode batches.
        pairs = pairs.to(device=x2d.device, dtype=torch.int64)
        theta = theta.to(device=x2d.device, dtype=torch.float32)
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile = _paro_rotation_vectorized_tile(
            x2d[start:stop],
            pairs,
            theta,
            scale_tensor,
            work_dtype,
            group_size=group_size,
            num_groups=num_groups,
            half_group=half_group,
        )
        result[start:stop] = tile.to(dtype=input_dtype)
        del tile

    return result.reshape(orig_shape)


def _rotation_sources() -> list[str]:
    """Return the native extension sources for the fused CUDA rotation op.

    Build this as a plain custom-op library instead of a Python extension.
    The Python-module path pulls in pybind11 initialization that segfaults on
    this host during ``PyInit_*`` even though the CUDA op itself is fine.
    """
    root = Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "paro"
    return [
        str(root / "rotation.cu"),
    ]


def _rotation_kernel_ready(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor],
    group_size: int,
) -> bool:
    """Check whether the fused CUDA rotation kernel can service this call."""
    return (
        x.is_cuda
        and x.dtype in _SUPPORTED_ROTATION_KERNEL_DTYPES
        and pairs.is_cuda
        and theta.is_cuda
        and (scales is None or scales.is_cuda)
        and int(group_size) in {128}
        and int(theta.shape[0]) in {1, 8}
    )


def _rotation_visible_cuda_capabilities() -> set[tuple[int, int]]:
    """Return the visible CUDA SM versions for this process."""

    if not torch.cuda.is_available():
        return set()
    return {
        tuple(map(int, torch.cuda.get_device_capability(device_index)))
        for device_index in range(torch.cuda.device_count())
    }


def _rotation_extra_cuda_cflags() -> list[str]:
    flags = default_jit_cuda_cflags()
    # On measured SM80/A100 builds, relaxed constexpr consistently improves the
    # fused rotation kernel. The same flag regresses SM89/4090 here, so only
    # enable it when the visible target set is pure SM80.
    if _rotation_visible_cuda_capabilities() == {(8, 0)}:
        flags.append("--expt-relaxed-constexpr")
    return flags


# Shared singleton so Paro uses the same torch.ops JIT lifecycle helpers as
# AWQ and other custom-op extensions.
_PARO_ROTATION_EXTENSION = TorchOpsJitExtension(
    name="gptqmodel_paro_rotation",
    namespace="gptqmodel_paro",
    required_ops=("rotate", "launch_config", "grad_theta", "clear_autotune_cache", "autotune_cache_size"),
    sources=_rotation_sources,
    build_root_env="GPTQMODEL_PARO_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("paro"),
    display_name="Paro rotation",
    extra_cuda_cflags=_rotation_extra_cuda_cflags,
    extra_cflags=lambda: default_jit_cflags(opt_level="O2"),
    force_rebuild_env="GPTQMODEL_PARO_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
    stage_hip_sources=True,
)


def _extension_api():
    from gptqmodel import extension as extension_api

    return extension_api


def clear_paro_rotation_extension_cache() -> None:
    """Delete cached Paro rotation JIT artifacts before the next load attempt."""

    global _ROTATION_EXTENSION_READY

    _ROTATION_EXTENSION_READY = False
    clear_paro_rotation_autotune_cache()
    _PARO_ROTATION_EXTENSION.clear_cache()


def clear_paro_rotation_autotune_cache() -> None:
    """Drop the native launch-plan cache used by fused rotation autotune."""

    global _ROTATION_LAUNCH_POLICY_CACHE

    _ROTATION_LAUNCH_POLICY_CACHE = None
    with _ROTATION_LAUNCH_CONFIG_CACHE_LOCK:
        _ROTATION_LAUNCH_CONFIG_CACHE.clear()
    with _ROTATION_AUTOTUNE_DISK_LOCK:
        known_devices = sorted(_ROTATION_AUTOTUNE_DISK_LOADED)
        _ROTATION_AUTOTUNE_DISK_LOADED.clear()
        _ROTATION_AUTOTUNE_DISK_ENTRIES.clear()
        for device_index in known_devices:
            with contextlib.suppress(OSError):
                _rotation_autotune_cache_path(device_index).unlink()
    clear_cache = _rotation_native_op_if_loaded("clear_autotune_cache")
    if clear_cache is not None:
        clear_cache()


def _load_rotation_extension() -> bool:
    """JIT-build and load the optional fused CUDA rotation extension once."""

    global _ROTATION_EXTENSION_READY

    if _ROTATION_EXTENSION_READY:
        return True
    loaded = _extension_api().is_available("paro")
    if loaded:
        _ROTATION_EXTENSION_READY = True
    return loaded


def _rotation_autotune_enabled() -> bool:
    """Report whether fused rotation launch autotune is enabled for this process."""
    return get_kernel_config().paro_rotate_autotune


def _rotation_native_op_if_loaded(op_name: str):
    """Return a loaded torch.ops handle without triggering JIT compilation."""
    namespace = _PARO_ROTATION_EXTENSION._namespace_cache
    if namespace is None or not hasattr(namespace, op_name):
        return None
    cached = _PARO_ROTATION_EXTENSION._op_cache.get(op_name)
    if cached is not None:
        return cached
    op = getattr(namespace, op_name)
    _PARO_ROTATION_EXTENSION._op_cache[op_name] = op
    return op


def _rotation_requested_launch() -> tuple[int, int]:
    """Resolve the requested fused launch policy from config overrides or autotune."""
    global _ROTATION_LAUNCH_POLICY_CACHE

    kernel = get_kernel_config()
    config_key = (
        kernel.paro_rotate_autotune,
        kernel.paro_rotate_cta_m,
        kernel.paro_rotate_row_pad,
    )
    cached = _ROTATION_LAUNCH_POLICY_CACHE
    if cached is not None and cached[0] == config_key:
        return cached[1]

    cta_m_override = kernel.paro_rotate_cta_m
    row_pad_override = kernel.paro_rotate_row_pad
    if cta_m_override is not None or row_pad_override is not None:
        resolved = (
            -1 if cta_m_override is None else int(cta_m_override),
            -1 if row_pad_override is None else int(row_pad_override),
        )
    elif _rotation_autotune_enabled():
        resolved = (-2, -2)
    else:
        resolved = (-1, -1)
    _ROTATION_LAUNCH_POLICY_CACHE = (config_key, resolved)
    return resolved


def _paro_rotation_op(op_name: str):
    """Return a fused-rotation op handle without re-entering the shared loader.

    ``TorchOpsJitExtension.op`` already memoizes handles, so an already loaded
    namespace only needs that cheap lookup. Going through the shared loader is
    reserved for the first call, which keeps the load contract (and the ability
    for tests to swap the handle source) intact while dropping the per-call
    ``load()`` re-validation from the steady-state rotation path.
    """
    if _PARO_ROTATION_EXTENSION._namespace_cache is not None:
        return _PARO_ROTATION_EXTENSION.op(op_name)
    return _extension_api().op("paro", op_name)


def _rotation_autotune_cache_size() -> int:
    """Return the native fused-rotation autotune cache size for tests and benchmarks."""
    cache_size = _rotation_native_op_if_loaded("autotune_cache_size")
    if cache_size is not None:
        return int(cache_size())
    if not _load_rotation_extension():
        return 0
    return int(_paro_rotation_op("autotune_cache_size")())


def _run_rotation_op(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor],
    group_size: int,
    *,
    cta_m: int,
    row_pad: int,
    reverse: bool = False,
) -> torch.Tensor:
    """Execute the fused rotation op with one requested launch policy.

    ``reverse`` walks the rotation rows backward with negated thetas inside the
    same kernel, which is the inverse transform the autograd backward needs when
    only the input carries a gradient.
    """
    return _paro_rotation_op("rotate")(
        x,
        pairs,
        theta,
        scales,
        int(group_size),
        int(cta_m),
        int(row_pad),
        int(reverse),
    )


def _fused_grad_theta_op():
    """Return the fused rotation-gradient op, or None when it cannot be used.

    The autograd backward runs this once per rotation per layer, so the torch
    formulation costs ~21 tiny kernel launches each. The native op folds the
    four gathers, the elementwise math and the two batch reductions into a
    single launch. Only float32 CUDA activations are supported; every other
    case keeps the reference torch path.
    """
    try:
        return _paro_rotation_op("grad_theta")
    except Exception:
        return None


def _fused_grad_theta_ready(rotated: torch.Tensor, grad: torch.Tensor) -> bool:
    """Report whether the fused rotation-gradient op can service this pair."""
    return (
        rotated.dtype == torch.float32
        and grad.dtype == torch.float32
        and rotated.is_cuda
        and grad.is_cuda
        and rotated.is_contiguous()
        and grad.is_contiguous()
        and rotated.shape == grad.shape
    )


def _fused_rotate_pair_op():
    """Return the fused two-tensor rotation op, or None when it cannot be used.

    The autograd backward rotates the saved activation and the incoming gradient
    with the same pair/theta set, which costs two launches per rotation. Both
    operands share a shape and differ only in storage, so the native op folds
    them into a single launch. Unsupported dtypes/devices keep the two-call path.
    """
    try:
        return _paro_rotation_op("rotate_pair")
    except Exception:
        return None


def _fused_rotate_pair_ready(x: torch.Tensor, grad: torch.Tensor) -> bool:
    """Report whether the fused two-tensor rotation can service this pair."""
    return (
        x.dtype == torch.float32
        and grad.dtype == torch.float32
        and x.is_cuda
        and grad.is_cuda
        and x.is_contiguous()
        and grad.is_contiguous()
        and x.shape == grad.shape
    )


def _apply_fused_rotation_pair(
    x: torch.Tensor,
    grad: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    group_size: int,
    *,
    op=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate two equal-shaped tensors with one fused launch and a shared launch plan."""
    requested_cta_m, requested_row_pad = _rotation_requested_launch()
    cta_m, row_pad = _resolve_rotation_launch(
        x,
        scales=None,
        group_size=int(group_size),
        krot=int(theta.shape[0]),
        requested_cta_m=requested_cta_m,
        requested_row_pad=requested_row_pad,
    )
    if op is None:
        op = _fused_rotate_pair_op()
    if op is None:
        raise RuntimeError("Paro rotate_pair op is unavailable.")
    return tuple(op(x, grad, pairs, theta, int(group_size), int(cta_m), int(row_pad)))


def _fused_rotate_pair_grad_op():
    """Return the fused backward-sweep op, or None when it cannot be used.

    The autograd backward rotates the saved activation and the incoming gradient
    in reverse order and measures the rotation gradient after every step, which
    costs one two-tensor rotation plus one rotation-gradient launch per rotation
    plus the host-side sin/cos and index staging. The native op keeps the running
    rotated state in shared memory and returns the final pair together with the
    whole rotation gradient, so the steady-state backward becomes two launches.
    Unsupported dtypes/devices keep the reference torch path.
    """
    try:
        return _paro_rotation_op("rotate_pair_grad")
    except Exception:
        return None


def _fused_rotate_pair_grad_ready(x: torch.Tensor, grad: torch.Tensor) -> bool:
    """Report whether the fused backward-sweep op can service this pair."""
    return (
        x.dtype == torch.float32
        and grad.dtype == torch.float32
        and x.is_cuda
        and grad.is_cuda
        and x.is_contiguous()
        and grad.is_contiguous()
        and x.shape == grad.shape
    )


def _apply_fused_rotation_pair_grad(
    x: torch.Tensor,
    grad: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    group_size: int,
    *,
    op=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the whole backward rotation sweep plus its gradient in two launches.

    The inverse-rotated activation output is not consumed by the autograd
    backward, so the native op skips that full-plane allocation and returns an
    empty placeholder in its position.
    """
    requested_cta_m, requested_row_pad = _rotation_requested_launch()
    cta_m, row_pad = _resolve_rotation_launch(
        x,
        scales=None,
        group_size=int(group_size),
        krot=int(theta.shape[0]),
        requested_cta_m=requested_cta_m,
        requested_row_pad=requested_row_pad,
    )
    if op is None:
        op = _fused_rotate_pair_grad_op()
    if op is None:
        raise RuntimeError("Paro rotate_pair_grad op is unavailable.")
    return tuple(op(x, grad, pairs, theta, int(group_size), int(cta_m), int(row_pad), False))


def _rotation_grad_chunk_rows(hidden: int) -> int:
    """Rows per FP32 elementwise chunk for the rotation gradient helpers."""
    return max(1, _PARO_ROTATION_GRAD_CHUNK_BYTES // max(1, hidden * 4))


def _rotation_scale_product(
    x_view: torch.Tensor,
    grad: torch.Tensor,
    *,
    chunk_rows: int,
) -> torch.Tensor:
    """Return the FP32 ``x * grad`` plane used for the channel-scale gradient.

    The plane is the exact FP32 product the reference reduces, so its
    ``sum(0)`` keeps the reference reduction order bitwise.  Only the elementwise
    fill is chunked, which avoids materializing full FP32 cast copies of both
    operands when either is narrower than FP32.
    """
    if x_view.dtype == torch.float32 and grad.dtype == torch.float32:
        return x_view * grad
    product = torch.empty(x_view.shape, dtype=torch.float32, device=x_view.device)
    rows = x_view.shape[0]
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        torch.mul(
            x_view[start:stop].to(torch.float32),
            grad[start:stop].to(torch.float32),
            out=product[start:stop],
        )
    return product


def _rotation_scale_grad(
    grad: torch.Tensor,
    scale_flat: torch.Tensor,
    *,
    orig_shape: torch.Size,
    orig_dtype: torch.dtype,
    batch_rows: int,
    hidden: int,
    chunk_rows: int,
) -> torch.Tensor:
    """Return ``(grad * scale).to(orig_dtype)`` in ``orig_shape``.

    When the operand dtypes already match the output dtype the fresh
    input-side gradient is multiplied in place, so no second full plane is
    allocated.  Mixed dtypes fill the required output plane in bounded rows and
    keep the per-element promotion and cast identical.
    """
    if grad.dtype == scale_flat.dtype and grad.dtype == orig_dtype:
        grad.mul_(scale_flat)
        return grad.reshape(orig_shape)
    out = torch.empty(orig_shape, dtype=orig_dtype, device=grad.device)
    flat_out = out.reshape(batch_rows, hidden)
    for start in range(0, batch_rows, chunk_rows):
        stop = min(start + chunk_rows, batch_rows)
        flat_out[start:stop].copy_((grad[start:stop] * scale_flat).to(orig_dtype))
    return out


def _rotation_cast_grad(
    grad: torch.Tensor,
    *,
    orig_shape: torch.Size,
    orig_dtype: torch.dtype,
    batch_rows: int,
    hidden: int,
    chunk_rows: int,
) -> torch.Tensor:
    """Return the input-side gradient in ``orig_dtype`` and ``orig_shape``."""
    if grad.dtype == orig_dtype:
        return grad.reshape(orig_shape)
    out = torch.empty(orig_shape, dtype=orig_dtype, device=grad.device)
    flat_out = out.reshape(batch_rows, hidden)
    for start in range(0, batch_rows, chunk_rows):
        stop = min(start + chunk_rows, batch_rows)
        flat_out[start:stop].copy_(grad[start:stop].to(orig_dtype))
    return out


def _rotation_autotune_cache_enabled() -> bool:
    return get_kernel_config().paro_autotune_cache


def _rotation_autotune_cache_dir() -> Path:
    """Return the user cache root, matching the other GPTQModel caches."""

    return gptqmodel_cache_dir()


def _rotation_autotune_cache_identity(device_index: int) -> str:
    """
    Fingerprint the tuning environment.

    Launch choices are measured on real hardware, so a cache written for one
    device/driver/torch combination must never be reused for another.
    """
    parts = [f"format={_ROTATION_AUTOTUNE_CACHE_FORMAT}", f"torch={torch.__version__}"]
    parts.append(f"hip={getattr(torch.version, 'hip', None) or 'none'}")
    device_name = "unknown"
    if torch.cuda.is_available():
        try:
            device_name = torch.cuda.get_device_name(device_index if device_index >= 0 else 0)
        except Exception:
            device_name = "unknown"
    parts.append(f"device={device_name}")
    return "|".join(parts)


def _rotation_autotune_cache_path(device_index: int) -> Path:
    identity = _rotation_autotune_cache_identity(device_index)
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]
    return _rotation_autotune_cache_dir() / "paro" / "rotation_launch" / f"{digest}.json"


def _ensure_rotation_autotune_cache_loaded(device_index: int) -> None:
    """Seed the in-process launch cache from disk once per device.

    The device flag is checked before the lock so a warmed process pays no
    ``threading.Lock`` entry on the steady-state rotation path. That matters
    for ``torch.compile``: dynamo cannot trace a lock context manager, so the
    previous unconditional ``with`` graph-broke every non-identity Paro layer
    even after an eager warmup had already loaded the cache (#5225).
    """
    if not _rotation_autotune_cache_enabled():
        return
    if device_index in _ROTATION_AUTOTUNE_DISK_LOADED:
        return
    with _ROTATION_AUTOTUNE_DISK_LOCK:
        if device_index in _ROTATION_AUTOTUNE_DISK_LOADED:
            return
        _ROTATION_AUTOTUNE_DISK_LOADED.add(device_index)
        try:
            raw = json.loads(_rotation_autotune_cache_path(device_index).read_text())
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict) or raw.get("format") != _ROTATION_AUTOTUNE_CACHE_FORMAT:
            return
        entries = raw.get("entries")
        if not isinstance(entries, list):
            return
        with _ROTATION_LAUNCH_CONFIG_CACHE_LOCK:
            for entry in entries:
                parsed = _rotation_autotune_entry_to_cache(entry)
                if parsed is None:
                    continue
                cache_key, resolved = parsed
                if cache_key not in _ROTATION_LAUNCH_CONFIG_CACHE:
                    _rotation_cache_store(cache_key, resolved)
                _rotation_disk_store(cache_key, resolved)


def _rotation_autotune_entry_to_cache(
    entry: object,
) -> Optional[tuple[tuple[object, ...], tuple[int, int]]]:
    """Rebuild one ``(cache_key, resolved)`` pair from its serialized form."""
    if not isinstance(entry, list) or len(entry) != 11:
        return None
    device_index, dtype_name, rows, hidden, group_size, krot, has_scale, req_cta_m, req_row_pad, cta_m, row_pad = entry
    dtype = _ROTATION_AUTOTUNE_DTYPE_BY_NAME.get(str(dtype_name))
    if dtype is None:
        return None
    cache_key = (
        int(device_index),
        dtype,
        int(rows),
        int(hidden),
        int(group_size),
        int(krot),
        bool(has_scale),
        int(req_cta_m),
        int(req_row_pad),
    )
    return cache_key, (int(cta_m), int(row_pad))


def _persist_rotation_autotune_entry(
    cache_key: tuple[object, ...], resolved: tuple[int, int], device_index: int
) -> None:
    """Record one resolved launch config on disk for the next process."""
    if not _rotation_autotune_cache_enabled():
        return
    with _ROTATION_AUTOTUNE_DISK_LOCK:
        _rotation_disk_store(cache_key, resolved)
        path = _rotation_autotune_cache_path(device_index)
        payload = {
            "format": _ROTATION_AUTOTUNE_CACHE_FORMAT,
            "identity": _rotation_autotune_cache_identity(device_index),
            "entries": [
                _rotation_autotune_entry_from_cache(key, value)
                for key, value in _ROTATION_AUTOTUNE_DISK_ENTRIES.items()
                if int(key[0]) == int(device_index)
            ],
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
            tmp_path.write_text(json.dumps(payload))
            os.replace(tmp_path, path)
        except OSError:
            return


def _rotation_autotune_entry_from_cache(cache_key: tuple[object, ...], resolved: tuple[int, int]) -> list[object]:
    """Serialize one ``(cache_key, resolved)`` pair; dtypes become names."""
    device, dtype, rows, hidden, group_size, krot, has_scale, req_cta_m, req_row_pad = cache_key
    return [
        int(device),
        str(dtype),
        int(rows),
        int(hidden),
        int(group_size),
        int(krot),
        int(bool(has_scale)),
        int(req_cta_m),
        int(req_row_pad),
        int(resolved[0]),
        int(resolved[1]),
    ]


def _rotation_launch_cache_key(
    x: torch.Tensor,
    *,
    krot: int,
    has_scale: bool,
    group_size: int,
    requested_cta_m: int,
    requested_row_pad: int,
) -> tuple[object, ...]:
    """Build the process-local cache key for one resolved launch shape."""
    hidden = int(x.shape[-1])
    batch_rows = int(x.numel() // hidden)
    return (
        int(x.device.index if x.device.index is not None else -1),
        x.dtype,
        batch_rows,
        hidden,
        int(group_size),
        int(krot),
        bool(has_scale),
        int(requested_cta_m),
        int(requested_row_pad),
    )


def _resolve_rotation_launch(
    x: torch.Tensor,
    *,
    scales: Optional[torch.Tensor],
    group_size: int,
    krot: int,
    requested_cta_m: int,
    requested_row_pad: int,
) -> tuple[int, int]:
    """Resolve one fused launch config and memoize autotuned shape choices."""
    if requested_cta_m != -2 and requested_row_pad != -2:
        return int(requested_cta_m), int(requested_row_pad)
    if x.numel() == 0:
        # Nothing is dispatched for a zero-row activation, so do not benchmark
        # or cache a launch plan for it (#10237).
        return -1, -1

    cache_key = _rotation_launch_cache_key(
        x,
        krot=krot,
        has_scale=scales is not None,
        group_size=group_size,
        requested_cta_m=requested_cta_m,
        requested_row_pad=requested_row_pad,
    )
    device_index = int(cache_key[0])
    if dynamo_is_compiling():
        # Tracing must stay free of Python locks, on-disk reads and CUDA-only
        # ops. A warm eager forward has already resolved this shape into the
        # process-local map; otherwise fall back to the native legacy default,
        # which the fused op resolves from device properties inside the graph.
        cached = _ROTATION_LAUNCH_CONFIG_CACHE.get(cache_key)
        if cached is not None:
            return cached
        return -1, -1
    # Seed from the previous process before measuring anything: a full cold
    # lifecycle autotunes ~18 shapes at ~130ms each.
    _ensure_rotation_autotune_cache_loaded(device_index)
    with _ROTATION_LAUNCH_CONFIG_CACHE_LOCK:
        cached = _rotation_cache_lookup(cache_key)
    if cached is not None:
        return cached

    with _ROTATION_AUTOTUNE_SERIALIZE_LOCK:
        with _ROTATION_LAUNCH_CONFIG_CACHE_LOCK:
            cached = _rotation_cache_lookup(cache_key)
        if cached is not None:
            return cached

        cta_m, row_pad = _extension_api().op("paro", "launch_config")(
            x,
            int(krot),
            scales is not None,
            int(group_size),
            int(requested_cta_m),
            int(requested_row_pad),
        )
        resolved = (int(cta_m), int(row_pad))
        with _ROTATION_LAUNCH_CONFIG_CACHE_LOCK:
            cached = _ROTATION_LAUNCH_CONFIG_CACHE.get(cache_key)
            if cached is None:
                _rotation_cache_store(cache_key, resolved)
                cached = resolved
        _persist_rotation_autotune_entry(cache_key, cached, device_index)
        return cached


def _rotation_launch_config(
    x: torch.Tensor,
    pairs: Optional[torch.Tensor] = None,
    theta: Optional[torch.Tensor] = None,
    scales: Optional[torch.Tensor] = None,
    group_size: int = 128,
    *,
    extension_loaded: bool = False,
    kernel_ready: bool = False,
) -> tuple[int, int]:
    """Query the native fused-kernel launch shape for one CUDA tensor."""
    del pairs, kernel_ready
    if x.device.type != "cuda":
        raise ValueError("Paro launch config requires a CUDA tensor.")
    if not extension_loaded and not _load_rotation_extension():
        raise RuntimeError("Paro launch config requires the fused rotation extension.")
    requested_cta_m, requested_row_pad = _rotation_requested_launch()
    krot = 8 if theta is None else int(theta.shape[0])
    if requested_cta_m == -2 or requested_row_pad == -2:
        cta_m, row_pad = _resolve_rotation_launch(
            x,
            scales=scales,
            group_size=int(group_size),
            krot=krot,
            requested_cta_m=requested_cta_m,
            requested_row_pad=requested_row_pad,
        )
    else:
        cta_m, row_pad = _extension_api().op("paro", "launch_config")(
            x,
            int(krot),
            scales is not None,
            int(group_size),
            int(requested_cta_m),
            int(requested_row_pad),
        )
    return int(cta_m), int(row_pad)


def _apply_fused_rotation(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor],
    group_size: int,
    *,
    reverse: bool = False,
) -> torch.Tensor:
    """Run the fused rotation op with explicit overrides or native autotune sentinels."""
    requested_cta_m, requested_row_pad = _rotation_requested_launch()
    cta_m, row_pad = _resolve_rotation_launch(
        x,
        scales=scales,
        group_size=int(group_size),
        krot=int(theta.shape[0]),
        requested_cta_m=requested_cta_m,
        requested_row_pad=requested_row_pad,
    )
    return _run_rotation_op(
        x,
        pairs,
        theta,
        scales,
        group_size,
        cta_m=cta_m,
        row_pad=row_pad,
        reverse=reverse,
    )


def prewarm_paro_rotation_extension(
    *,
    fused_rotation: bool,
    group_size: int,
    krot: int,
    device: Optional[torch.device | str] = None,
) -> bool:
    """Eagerly build the fused rotation extension before timed quantization starts."""
    global _ROTATION_LAUNCH_POLICY_CACHE

    # A prewarm marks the start of a new lifecycle, so re-read the launch
    # policy overrides instead of reusing the previous run's resolution.
    _ROTATION_LAUNCH_POLICY_CACHE = None
    if not fused_rotation:
        return False
    if int(group_size) not in {128}:
        return False
    if int(krot) not in {1, 8}:
        return False

    if device is not None and torch.device(device).type != "cuda":
        return False
    if device is None and not torch.cuda.is_available():
        return False

    return _load_rotation_extension()


def _rotation_extension_ready_for_call() -> bool:
    """Whether the fused rotation may run without loading it inside a trace.

    ``_load_rotation_extension`` consults the shared JIT loader, which takes a
    build lock and (on a cold cache) compiles the extension. Dynamo cannot
    trace either, so while compiling a not-yet-loaded extension falls back to
    the reference rotation instead of graph-breaking. A normal eager warmup or
    ``optimize()`` loads it first, and the traced forward then uses the fused
    op.
    """
    if dynamo_is_compiling() and not _ROTATION_EXTENSION_READY:
        return False
    return _load_rotation_extension()


def apply_paro_rotation(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Apply the fused rotation when available, else the bounded vectorized path."""
    if x.numel() == 0:
        # A zero-row activation has no work to do and would otherwise reach a
        # kernel launch with a zero-block grid (#10237).
        return torch.empty_like(x)
    if _rotation_kernel_ready(x, pairs, theta, scales, group_size) and _rotation_extension_ready_for_call():
        return _apply_fused_rotation(x, pairs, theta, scales, int(group_size))
    return apply_paro_rotation_vectorized(x, pairs, theta, scales=scales, group_size=group_size)


class _ParoRotateTensorFunc(torch.autograd.Function):
    """Autograd wrapper around the fused Paro CUDA rotation kernel."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        pairs: torch.Tensor,
        theta: torch.Tensor,
        scales: Optional[torch.Tensor] = None,
        group_size: int = 128,
    ) -> torch.Tensor:
        scale_tensor = None if scales is None else scales.contiguous()
        ctx.orig_shape = x.shape
        ctx.orig_dtype = x.dtype
        ctx.has_scale = scale_tensor is not None
        ctx.group_size = int(group_size)
        ctx.needs_x_grad = bool(x.requires_grad)
        ctx.needs_theta_grad = bool(theta.requires_grad)
        ctx.needs_scale_grad = bool(scale_tensor is not None and scale_tensor.requires_grad)

        y = _apply_fused_rotation(x, pairs, theta, scale_tensor, int(group_size))
        # Save only the operands this backward actually consumes.  The
        # inverse-rotated activation ``y`` is needed solely for the theta
        # gradient, and ``x`` only for the channel-scale gradient, so a frozen
        # parameter stage no longer pins those full planes through backward.
        saved = [pairs, theta]
        if ctx.needs_theta_grad:
            saved.append(y)
        if ctx.needs_scale_grad:
            saved.append(x)
        if ctx.has_scale:
            saved.append(scale_tensor)
        ctx.save_for_backward(*saved)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        pairs, theta = saved[0], saved[1]
        cursor = 2
        y = None
        if ctx.needs_theta_grad:
            y = saved[cursor]
            cursor += 1
        x = None
        if ctx.needs_scale_grad:
            x = saved[cursor]
            cursor += 1
        scale_tensor = saved[cursor] if ctx.has_scale else None
        group_size = ctx.group_size

        _, hidden = pairs.shape
        num_groups = hidden // group_size
        half_group = group_size // 2
        batch_rows = grad_out.numel() // hidden
        grad = grad_out.reshape(batch_rows, hidden)
        grad_theta = None

        if ctx.needs_theta_grad:
            rotated = y.reshape(batch_rows, hidden)
            # The fused native op keeps the running rotated pair in shared memory
            # and accumulates every rotation's gradient in one pass, so the whole
            # reverse sweep plus the rotation gradient costs two launches instead
            # of a per-rotation rotation/gradient pair plus the host-side staging
            # of the negated thetas, the sin/cos tables and the gather indices.
            fused_pair_grad = _fused_rotate_pair_grad_op() if _fused_rotate_pair_grad_ready(rotated, grad) else None
            if fused_pair_grad is not None:
                _, grad, grad_theta = _apply_fused_rotation_pair_grad(
                    rotated,
                    grad,
                    pairs,
                    theta,
                    group_size,
                    op=fused_pair_grad,
                )
                grad_theta = grad_theta.reshape(theta.shape).to(theta.dtype)
            else:
                grad_theta = torch.zeros_like(theta)
                offsets = torch.arange(num_groups, device=pairs.device, dtype=torch.long).unsqueeze(1) * group_size

                # The rotation set is fixed for the whole backward pass, so derive every
                # per-rotation constant once instead of rebuilding it inside the loop:
                # the negated thetas and the gather index pairs. This removes krot neg
                # launches and krot strided-slice+add passes.
                krot = pairs.shape[0]
                neg_theta_all = theta.neg()
                pair_view_all = pairs.reshape(krot, num_groups, group_size)
                idx_i_all = (pair_view_all[:, :, 0::2] + offsets).reshape(krot, -1)
                idx_j_all = (pair_view_all[:, :, 1::2] + offsets).reshape(krot, -1)

                # The fused native op replaces the four gathers plus the elementwise
                # and reduce ops of one rotation with a single launch. Fall back to
                # the reference formulation for unsupported dtypes/devices.
                fused_grad_theta = _fused_grad_theta_op() if _fused_grad_theta_ready(rotated, grad) else None
                fused_parts = [None] * krot if fused_grad_theta is not None else None
                # The two backward rotations share a pair/theta set and shape, so the
                # native two-tensor op can service both operands in one launch.
                fused_rotate_pair = _fused_rotate_pair_op() if _fused_rotate_pair_ready(rotated, grad) else None

                for rot_idx in range(krot - 1, -1, -1):
                    pair_row = pairs.narrow(0, rot_idx, 1)
                    neg_theta = neg_theta_all.narrow(0, rot_idx, 1)
                    if fused_rotate_pair is not None:
                        rotated, grad = _apply_fused_rotation_pair(
                            rotated,
                            grad,
                            pair_row,
                            neg_theta,
                            group_size,
                            op=fused_rotate_pair,
                        )
                    else:
                        rotated = _apply_fused_rotation(rotated, pair_row, neg_theta, None, group_size)
                        grad = _apply_fused_rotation(grad, pair_row, neg_theta, None, group_size)

                    idx_i = idx_i_all[rot_idx]
                    idx_j = idx_j_all[rot_idx]

                    if fused_grad_theta is not None:
                        fused_parts[rot_idx] = fused_grad_theta(rotated, grad, idx_i, idx_j)
                        continue

                    xi = rotated[:, idx_i].reshape(batch_rows, num_groups, half_group)
                    xj = rotated[:, idx_j].reshape(batch_rows, num_groups, half_group)
                    grad_i = grad[:, idx_i].reshape(batch_rows, num_groups, half_group)
                    grad_j = grad[:, idx_j].reshape(batch_rows, num_groups, half_group)

                    # ``rotated`` is this rotation's input and ``grad`` the gradient
                    # with respect to that input (both already swept back), so
                    # dL/dtheta = sum(grad_i * x_j - grad_j * x_i): dR/dtheta = R J
                    # and R^T g_out is exactly ``grad``. No sin/cos factor remains.
                    grad_theta[rot_idx] = (grad_i * xj - grad_j * xi).sum(0).reshape(-1).to(theta.dtype)

                if fused_parts is not None:
                    grad_theta = torch.stack(fused_parts, dim=0).reshape(theta.shape).to(theta.dtype)
        else:
            # Only the input carries a gradient, so the backward is the plain
            # inverse transform. The inverse sweep is the forward sweep with the
            # rotation rows walked backward and their thetas negated, which the
            # native kernel performs in place: one launch instead of a host-side
            # negate plus one launch per rotation.
            grad = _apply_fused_rotation(
                grad,
                pairs,
                theta,
                None,
                group_size,
                reverse=True,
            )

        chunk_rows = _rotation_grad_chunk_rows(hidden)
        grad_x = None
        grad_scale = None
        if ctx.needs_scale_grad:
            # The reference accumulates this product in FP32. Multiply two
            # FP16 operands in FP16 first can overflow even when the FP32
            # scale gradient is representable.  When the input-side gradient is
            # not an output, its fresh buffer can hold the product in place,
            # removing one full-size plane without changing the elementwise
            # rounding or the reduction order.
            x_view = x.reshape(batch_rows, hidden)
            consumed_grad = False
            if not ctx.needs_x_grad and x_view.dtype == torch.float32 and grad.dtype == torch.float32:
                grad.mul_(x_view)
                product = grad
                consumed_grad = True
            else:
                product = _rotation_scale_product(x_view, grad, chunk_rows=chunk_rows)
            grad_scale = (
                product.sum(0).to(dtype=scale_tensor.dtype, device=scale_tensor.device).reshape_as(scale_tensor)
            )
            del product
            if consumed_grad:
                grad = None
        if ctx.needs_x_grad:
            if ctx.has_scale:
                grad_x = _rotation_scale_grad(
                    grad,
                    scale_tensor.reshape(-1),
                    orig_shape=ctx.orig_shape,
                    orig_dtype=ctx.orig_dtype,
                    batch_rows=batch_rows,
                    hidden=hidden,
                    chunk_rows=chunk_rows,
                )
            else:
                grad_x = _rotation_cast_grad(
                    grad,
                    orig_shape=ctx.orig_shape,
                    orig_dtype=ctx.orig_dtype,
                    batch_rows=batch_rows,
                    hidden=hidden,
                    chunk_rows=chunk_rows,
                )

        return grad_x, None, grad_theta, grad_scale, None


def _paro_rotation_stage_inplace(
    state: torch.Tensor,
    gather_i: torch.Tensor,
    gather_j: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    valid_mask: torch.Tensor,
    rotated: torch.Tensor,
    product: torch.Tensor,
) -> None:
    """Apply one Givens stage to ``state`` in place.

    ``state`` is shaped ``[rows, num_groups, group_size]``.  The two gathered
    operands are copies, so scattering both rotated slots back into the same
    plane is safe and keeps the stage's scratch at one reusable result and one
    reusable product plane.  The elementwise expression order matches the
    reference rotation so the values stay bitwise identical.
    """

    xi = state.gather(2, gather_i)
    xj = state.gather(2, gather_j)
    torch.mul(xi, cos_t, out=rotated)
    torch.mul(xj, sin_t, out=product)
    rotated.add_(product)
    torch.where(valid_mask, rotated, xi, out=rotated)
    state.scatter_(2, gather_i, rotated)

    torch.mul(xj, cos_t, out=rotated)
    torch.mul(xi, sin_t, out=product)
    rotated.sub_(product)
    torch.where(valid_mask, rotated, xj, out=rotated)
    state.scatter_(2, gather_j, rotated)


class _ParoRotationFallbackFunction(torch.autograd.Function):
    """Bounded differentiable fallback for non-fused Paro rotations.

    The reference fallback clones the whole work plane for every Givens stage
    and keeps each clone alive in the autograd graph, so its peak grows with
    ``krot`` times the activation size.  This node runs the same tiled forward
    and, when the angle gradient is requested, keeps the ``krot + 1`` stage
    planes for one bounded row tile during backward.  The input and scale
    gradients are exact; the angle gradient follows the same per-stage
    expression and reduction, with only the row summation order bounded by the
    tile width.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        pairs: torch.Tensor,
        theta: torch.Tensor,
        scales: Optional[torch.Tensor],
        group_size: int,
    ) -> torch.Tensor:
        ctx.orig_shape = x.shape
        ctx.orig_dtype = x.dtype
        ctx.group_size = int(group_size)
        ctx.has_scales = scales is not None
        saved = [x, pairs, theta]
        if scales is not None:
            saved.append(scales)
        ctx.save_for_backward(*saved)
        # The inference path is bounded by the same row-tile budget and matches
        # the reference bitwise; inside this Function grad mode is disabled.
        return apply_paro_rotation_vectorized(
            x, pairs, theta, scales=scales, group_size=int(group_size)
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        x, pairs, theta = saved[0], saved[1], saved[2]
        scales = saved[3] if ctx.has_scales else None
        needs_x, needs_theta, needs_scales = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
        )
        if not (needs_x or needs_theta or needs_scales):
            return None, None, None, None, None

        orig_shape = ctx.orig_shape
        input_dtype = ctx.orig_dtype
        hidden = orig_shape[-1]
        group_size = ctx.group_size
        work_dtype = _paro_rotation_work_dtype(input_dtype)
        x2d = x.reshape(-1, hidden)
        rows = x2d.shape[0]
        grad_out = grad_output.reshape(rows, hidden)

        if rows == 0:
            grad_x = (
                torch.empty(orig_shape, dtype=input_dtype, device=x.device)
                if needs_x
                else None
            )
            grad_theta = torch.zeros_like(theta) if needs_theta else None
            grad_scales = torch.zeros_like(scales) if needs_scales else None
            return grad_x, None, grad_theta, grad_scales, None

        normalized_group_size = _normalize_group_size(group_size, hidden)
        num_groups = hidden // normalized_group_size
        half_group = normalized_group_size // 2
        krot = pairs.shape[0]
        pair_view = pairs.to(device=x.device, dtype=torch.int64).reshape(
            krot, num_groups, half_group, 2
        )
        local_i = pair_view[..., 0]
        local_j = pair_view[..., 1]
        valid = (
            (local_i >= 0)
            & (local_j >= 0)
            & (local_i < normalized_group_size)
            & (local_j < normalized_group_size)
        )
        safe_i = torch.where(valid, local_i, torch.zeros_like(local_i))
        safe_j = torch.where(valid, local_j, torch.zeros_like(local_j))
        # The reference converts the angles to FP32 before cos/sin and casts
        # the result to the work dtype, so every dtype keeps that precision.
        angles = theta.to(device=x.device, dtype=torch.float32).reshape(
            krot, num_groups, half_group
        )
        cos_all = torch.cos(angles).to(dtype=work_dtype)
        sin_all = torch.sin(angles).to(dtype=work_dtype)
        scale_work = (
            None
            if scales is None
            else scales.reshape(1, -1).to(device=x.device, dtype=work_dtype)
        )

        grad_x = (
            torch.empty(orig_shape, dtype=input_dtype, device=x.device)
            if needs_x
            else None
        )
        grad_x_flat = None if grad_x is None else grad_x.reshape(rows, hidden)
        theta_grad_acc = (
            torch.zeros(
                (krot, num_groups, half_group),
                dtype=torch.float32,
                device=x.device,
            )
            if needs_theta
            else None
        )
        scale_product = (
            torch.empty((rows, hidden), dtype=work_dtype, device=x.device)
            if needs_scales
            else None
        )

        itemsize = torch.empty(0, dtype=work_dtype).element_size()
        stage_planes = (krot + 1) if needs_theta else 1
        tile_rows = max(
            1,
            _PARO_ROTATION_BACKWARD_TILE_BYTES
            // max(1, stage_planes * hidden * itemsize),
        )

        for start in range(0, rows, tile_rows):
            stop = min(start + tile_rows, rows)
            tile_rows_actual = stop - start
            x_tile = x2d[start:stop]
            rotated = torch.empty(
                (tile_rows_actual, num_groups, half_group),
                dtype=work_dtype,
                device=x.device,
            )
            product = torch.empty_like(rotated)

            states = None
            if needs_theta:
                if scale_work is not None:
                    state = x_tile.to(dtype=work_dtype) * scale_work
                else:
                    state = x_tile.to(dtype=work_dtype).clone()
                states = [state]
                for rot_idx in range(krot):
                    nxt = states[-1].clone()
                    stage_state = nxt.view(
                        tile_rows_actual, num_groups, normalized_group_size
                    )
                    _paro_rotation_stage_inplace(
                        stage_state,
                        safe_i[rot_idx]
                        .view(1, num_groups, half_group)
                        .expand(tile_rows_actual, -1, -1),
                        safe_j[rot_idx]
                        .view(1, num_groups, half_group)
                        .expand(tile_rows_actual, -1, -1),
                        cos_all[rot_idx].unsqueeze(0),
                        sin_all[rot_idx].unsqueeze(0),
                        valid[rot_idx].view(1, num_groups, half_group),
                        rotated,
                        product,
                    )
                    states.append(nxt)

            grad_tile = grad_out[start:stop].to(
                dtype=work_dtype, copy=True
            )
            grad_stage = grad_tile.view(
                tile_rows_actual, num_groups, normalized_group_size
            )
            for rot_idx in range(krot - 1, -1, -1):
                gather_i = (
                    safe_i[rot_idx]
                    .view(1, num_groups, half_group)
                    .expand(tile_rows_actual, -1, -1)
                )
                gather_j = (
                    safe_j[rot_idx]
                    .view(1, num_groups, half_group)
                    .expand(tile_rows_actual, -1, -1)
                )
                valid_mask = valid[rot_idx].view(1, num_groups, half_group)
                gi = grad_stage.gather(2, gather_i)
                gj = grad_stage.gather(2, gather_j)
                if needs_theta:
                    xi = states[rot_idx].view(
                        tile_rows_actual, num_groups, normalized_group_size
                    ).gather(2, gather_i)
                    xj = states[rot_idx].view(
                        tile_rows_actual, num_groups, normalized_group_size
                    ).gather(2, gather_j)
                    grad_cos = ((gi * xi).sum(0) + (gj * xj).sum(0)) * valid[rot_idx]
                    grad_sin = ((gi * xj).sum(0) + (-gj * xi).sum(0)) * valid[rot_idx]
                    theta_grad_acc[rot_idx] += (
                        grad_cos * (-sin_all[rot_idx])
                        + grad_sin * cos_all[rot_idx]
                    ).to(dtype=torch.float32)
                    del xi, xj, grad_cos, grad_sin

                cos_t = cos_all[rot_idx].unsqueeze(0)
                sin_t = sin_all[rot_idx].unsqueeze(0)
                # Backward of the two overwritten slots.  The other positions
                # pass through unchanged because the forward clone copies them.
                torch.mul(gi, cos_t, out=rotated)
                torch.mul(gj, sin_t, out=product)
                rotated.sub_(product)
                torch.where(valid_mask, rotated, gi, out=rotated)
                grad_stage.scatter_(2, gather_i, rotated)

                torch.mul(gi, sin_t, out=rotated)
                torch.mul(gj, cos_t, out=product)
                rotated.add_(product)
                torch.where(valid_mask, rotated, gj, out=rotated)
                grad_stage.scatter_(2, gather_j, rotated)
                del gi, gj

            if needs_scales:
                x_work = x_tile.to(dtype=work_dtype)
                torch.mul(grad_tile, x_work, out=scale_product[start:stop])
                del x_work
            if needs_x:
                if scale_work is not None:
                    grad_x_flat[start:stop].copy_(
                        (grad_tile * scale_work).to(dtype=input_dtype)
                    )
                else:
                    grad_x_flat[start:stop].copy_(grad_tile.to(dtype=input_dtype))
            del states, grad_tile, grad_stage, rotated, product

        grad_theta = None
        if needs_theta:
            grad_theta = (
                theta_grad_acc.reshape(theta.shape)
                .to(device=theta.device, dtype=theta.dtype)
            )
        grad_scales = None
        if needs_scales:
            # Reduce the full row axis once so the summation order matches the
            # reference autograd product bit for bit.
            grad_scales = (
                scale_product.sum(0)
                .reshape(scales.shape)
                .to(device=scales.device, dtype=scales.dtype)
            )
            del scale_product
        return grad_x, None, grad_theta, grad_scales, None


def apply_paro_rotation_autograd(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Apply the fused rotation with custom backward support when available."""
    if _rotation_kernel_ready(x, pairs, theta, scales, group_size) and _rotation_extension_ready_for_call():
        return _ParoRotateTensorFunc.apply(x, pairs, theta, scales, int(group_size))
    if x.shape[-1] and not dynamo_is_compiling():
        return _ParoRotationFallbackFunction.apply(x, pairs, theta, scales, int(group_size))
    return apply_paro_rotation_reference(x, pairs, theta, scales=scales, group_size=group_size)


__all__ = [
    "apply_paro_rotation",
    "apply_paro_rotation_autograd",
    "apply_paro_rotation_reference",
    "apply_paro_rotation_vectorized",
    "_rotation_launch_config",
    "build_identity_rotation_buffers",
    "clear_paro_rotation_autotune_cache",
    "clear_paro_rotation_extension_cache",
    "is_identity_rotation",
    "prewarm_paro_rotation_extension",
]
