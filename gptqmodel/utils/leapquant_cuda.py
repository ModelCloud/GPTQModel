# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused CUDA kernels for the LeapQuant recurrent-state path.

The portable Torch implementation of :mod:`gptqmodel.utils.leapquant` is the
correctness reference. It replays every buffered delta-rule update into a
transient dense state and launches tens of small kernels per decoded token.
The kernels here keep the same arithmetic in registers:

* ``cutlass_leapquant_step`` dequantizes one ``[K, V]`` state slice, replays
  the in-window updates, computes the prediction, the new update and the
  readout, and stages the rounded key/update record. The caller commits the
  record only after the finiteness flag passes, so a rejected token leaves
  the packed state unchanged.
* ``cutlass_leapquant_sketch`` orthonormalizes the narrow randomized-fit sketch with
  modified Gram-Schmidt. It replaces the Cholesky and triangular-solve pair
  that dominates the compensator fit on accelerators.

Both kernels compute in FP32. The decode kernel reads the packed code
container directly and writes dense state only at a window boundary. On any
unsupported shape or runtime the callers return ``None`` and the Torch path
stays authoritative.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path
from typing import Optional

import torch

from .logger import setup_logger


log = setup_logger()

try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


CUDA_AVAILABLE = driver is not None and torch.version.hip is None
_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/leapquant"
_STEP_TYPES = (ctypes.c_void_p,) * 18 + (ctypes.c_int,) * 2
_SKETCH_TYPES = (ctypes.c_void_p,) * 2


@functools.cache
def _kernel(device, name, **defines):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}", *(f"-D{k}={v}" for k, v in defines.items())]
    try:
        return compile_cuda(_SOURCE / f"{name}.cu", f"cutlass_leapquant_{name}".encode(), flags)
    except (RuntimeError, OSError, ImportError) as exc:
        log.warning("LeapQuant %s kernel unavailable, using Torch: %s", name, exc)
        return None, None


_BUFFER_DTYPE_CODES = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}
_MAX_STEP_KEY_DIM = 256
_MAX_STEP_RANK = 16
_MAX_SKETCH_KEY_DIM = 256
_MAX_SKETCH_COLUMNS = 16
_STEP_BLOCK_V = 32


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return device.index
    return torch.cuda.current_device()


def _available(device: torch.device) -> bool:
    """Whether CUDA can target ``device``."""

    if not CUDA_AVAILABLE or device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    index = _device_index(device)
    return 0 <= index < torch.cuda.device_count()


def step_supported(
    device: torch.device,
    *,
    key_dim: int,
    value_dim: int,
    window: int,
    rank: int,
    gate_dim: int,
    bits: int,
    buffer_dtype: torch.dtype,
    tensors: tuple[torch.Tensor, ...],
) -> bool:
    """Return whether the fused decode kernel accepts this state geometry."""

    if not _available(device):
        return False
    if key_dim < 1 or value_dim < 1 or window < 1:
        return False
    if key_dim > _MAX_STEP_KEY_DIM or rank > _MAX_STEP_RANK:
        return False
    if gate_dim not in (1, key_dim) or bits not in (4, 6, 8):
        return False
    if buffer_dtype not in _BUFFER_DTYPE_CODES:
        return False
    return all(tensor.is_contiguous() for tensor in tensors)


def sketch_supported(device: torch.device, *, key_dim: int, columns: int) -> bool:
    """Return whether the fused sketch orthonormalization is usable."""

    if not _available(device):
        return False
    return 1 <= key_dim <= _MAX_SKETCH_KEY_DIM and 1 <= columns <= _MAX_SKETCH_COLUMNS


def launch_step(
    *,
    codes: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    factors_key: torch.Tensor,
    factors_value: torch.Tensor,
    buffer_keys: torch.Tensor,
    buffer_updates: torch.Tensor,
    buffer_alpha: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    window_count: int,
    window: int,
    rank: int,
    gate_dim: int,
    bits: int,
    buffer_dtype: torch.dtype,
    device: torch.device,
    scratch: Optional[dict] = None,
) -> Optional[
    tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    """Run one fused decode step, or return ``None`` for the Torch path."""

    state_tensors = (
        codes,
        key_scale,
        value_scale,
        factors_key,
        factors_value,
        buffer_keys,
        buffer_updates,
        buffer_alpha,
    )
    key_dim = key_scale.shape[-1]
    value_dim = value_scale.shape[-1]
    if not step_supported(
        device,
        key_dim=key_dim,
        value_dim=value_dim,
        window=window,
        rank=rank,
        gate_dim=gate_dim,
        bits=bits,
        buffer_dtype=buffer_dtype,
        tensors=state_tensors,
    ):
        return None

    batch, heads = codes.shape[0], codes.shape[1]
    boundary = window_count + 1 == window
    # Contiguous token views may still carry a sign flag invisible to raw CUDA pointers.
    query = query.contiguous().resolve_neg()
    key = key.contiguous().resolve_neg()
    value = value.contiguous().resolve_neg()
    alpha = alpha.contiguous().resolve_neg()
    beta = beta.contiguous().resolve_neg()

    def _scratch(name, shape, dtype):
        if scratch is None:
            return torch.empty(shape, dtype=dtype, device=device)
        tensor = scratch.get(name)
        if tensor is None or tensor.shape != shape or tensor.dtype != dtype:
            tensor = torch.empty(shape, dtype=dtype, device=device)
            scratch[name] = tensor
        return tensor

    # The caller owns the returned output; the other operands are internal and
    # can be reused between steps.
    output = torch.empty(batch, heads, value_dim, dtype=torch.float32, device=device)
    staged_key = _scratch("staged_key", (batch, heads, key_dim), buffer_dtype)
    staged_update = _scratch("staged_update", (batch, heads, value_dim), buffer_dtype)
    # Only a window boundary materializes the next dense state. Allocate it per
    # boundary instead of retaining a full-state FP32 buffer in ``scratch`` for
    # the lifetime of every cache layer.
    next_state = (
        torch.empty((batch, heads, key_dim, value_dim), dtype=torch.float32, device=device)
        if boundary
        else _scratch("next_state_dummy", (1,), torch.float32)
    )
    block_v = _STEP_BLOCK_V
    grid = batch * heads * ((value_dim + block_v - 1) // block_v)
    bad = _scratch("bad", (grid,), torch.int32)
    with torch.cuda.device(device):
        _, kernel = _kernel(
            codes.device, "step", K=key_dim, V=value_dim, R=rank, BITS=bits, GATE=gate_dim,
            WRITE=int(boundary), BUF=_BUFFER_DTYPE_CODES[buffer_dtype],
        )
        if kernel is None:
            return None
        tensors = (*state_tensors, query, key, value, alpha, beta, output, staged_key, staged_update, next_state, bad)
        args = tuple(t.data_ptr() for t in tensors) + (window_count, window)
        stream = torch.cuda.current_stream(device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, grid, 1, 1, 256, 1, 1, 0, stream, (args, _STEP_TYPES), 0))

    return output, next_state if boundary else None, bad, staged_key, staged_update


def orthonormalize(matrix: torch.Tensor) -> Optional[torch.Tensor]:
    """Return an orthonormal basis for ``matrix``'s columns, or ``None``."""

    batch, heads, key_dim, columns = matrix.shape
    if matrix.dtype != torch.float32 or not sketch_supported(matrix.device, key_dim=key_dim, columns=columns):
        return None
    if not matrix.is_contiguous():
        matrix = matrix.contiguous()
    out = torch.empty_like(matrix)
    with torch.cuda.device(matrix.device):
        _, kernel = _kernel(matrix.device, "sketch", K=key_dim, N=columns)
        if kernel is None:
            return None
        args = (matrix.data_ptr(), out.data_ptr())
        stream = torch.cuda.current_stream(matrix.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, batch * heads, 1, 1, 32, 1, 1, 0, stream, (args, _SKETCH_TYPES), 0))
    return out
