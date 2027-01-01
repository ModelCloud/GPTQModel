# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro optimization implementation adapted from the Paro paper and
# public project:
# https://arxiv.org/html/2511.10645v2
# https://github.com/z-lab/paroquant

"""Paro calibration-time optimization utilities.

This module implements the paper's transformed-domain PTQ lifecycle in a
direct way:
1. learn channel scales and Givens-rotation angles on calibration activations
2. initialize and optimize quantization parameters in the transformed domain
3. export packed runtime tensors that reproduce the pseudo-quantized layer
"""

from __future__ import annotations

import math
import random
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Literal, Optional, Sequence, cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ...utils.paro import (
    _normalize_group_size,
    apply_paro_rotation,
    apply_paro_rotation_autograd,
    build_identity_rotation_buffers,
)
from ...utils.rocm import IS_ROCM, rocm_amp_disabled
from ...utils.torch import dynamo_is_compiling
from .._ste import clamp_ste as _clamp_ste
from .._ste import round_ste as _round_ste
from ..config import PARO_OPT_SCALE_CLAMP_MAX_DEFAULT, PARO_OPT_SCALE_CLAMP_MIN_DEFAULT
from ..quantizer import FitLimits, _finite_code_bounds


_PARO_STAGE_PAIR_IMPLS: tuple[str, ...] = ("fast", "reference")
_PARO_QUANTIZER_IMPLS: tuple[str, ...] = ("fast", "reference")
_PARO_OPTIMIZERS: tuple[str, ...] = ("adamw", "adam", "sgd")
# Best-state snapshots are a separate memory policy from the always-fp32 live optimization path.
_PARO_BEST_STATE_DTYPES: tuple[str, ...] = ("fp16", "bf16", "fp32")
_PARO_LARGE_TRAIN_QUANT_COMPILE_MIN_NUMEL = 8_000_000
# Row-tile budget for the non-fused Paro rotation path. The rotation is
# row-independent, so the work plane and gathered pair operands can be bounded
# by one tile while the returned activation/weight plane is written in place.
_PARO_OPT_ROTATION_TILE_BYTES = 8 * 1024 * 1024
# Fixed number of row chunks the eager torch affine backward uses. Each chunk is
# processed and released before the next, bounding the transient working set.
# The compiled path keeps one chunk: dynamo's fused reductions can reorder the
# per-row sums when the loop is unrolled into several chunks, which breaks the
# bitwise parity contract, and materializing every chunk at once raises peak
# memory instead of lowering it.
_PARO_STE_BACKWARD_CHUNKS = 8
# Set once if the optional compiled accelerator is rejected at call time so the
# rest of the process runs the eager reference path instead of aborting.
_LARGE_TRAIN_QUANT_COMPILE_DISABLED = False


def _normalize_opt_impl(name: str, *, field: str) -> str:
    normalized = str(name).strip().lower()
    if normalized not in _PARO_STAGE_PAIR_IMPLS:
        raise ValueError(f"Paro optimization: `{field}` must be one of {_PARO_STAGE_PAIR_IMPLS}, got `{name}`.")
    return normalized


def _normalize_quantizer_impl(name: str) -> str:
    normalized = str(name).strip().lower()
    if normalized not in _PARO_QUANTIZER_IMPLS:
        raise ValueError(f"Paro optimization: `quantizer_impl` must be one of {_PARO_QUANTIZER_IMPLS}, got `{name}`.")
    return normalized


def _normalize_opt_optimizer(name: str) -> str:
    normalized = str(name).strip().lower()
    if normalized not in _PARO_OPTIMIZERS:
        raise ValueError(f"Paro optimization: `optimizer_name` must be one of {_PARO_OPTIMIZERS}, got `{name}`.")
    return normalized


def _normalize_best_state_dtype_name(best_state_dtype: Optional[str | torch.dtype]) -> str:
    """Normalize the requested best-state snapshot dtype into one of the supported policy names."""
    if best_state_dtype is None:
        return "fp32"
    if isinstance(best_state_dtype, str):
        normalized = best_state_dtype.strip().lower()
        if normalized in {"fp16", "float16"}:
            return "fp16"
        if normalized in {"bf16", "bfloat16"}:
            return "bf16"
        if normalized in {"fp32", "float32"}:
            return "fp32"
    elif isinstance(best_state_dtype, torch.dtype):
        if best_state_dtype == torch.float16:
            return "fp16"
        if best_state_dtype == torch.bfloat16:
            return "bf16"
        if best_state_dtype == torch.float32:
            return "fp32"
    raise ValueError(
        "Paro optimization: `best_state_dtype` must be one of "
        f"{_PARO_BEST_STATE_DTYPES} or torch.float16/torch.bfloat16/torch.float32."
    )


def _resolve_best_state_snapshot_dtype(
    *,
    best_state_dtype: Optional[str | torch.dtype],
    device: torch.device,
) -> torch.dtype:
    """Resolve the best-state snapshot dtype policy for the target snapshot device."""
    del device
    normalized = _normalize_best_state_dtype_name(best_state_dtype)
    if normalized == "fp16":
        return torch.float16
    if normalized == "bf16":
        return torch.bfloat16
    return torch.float32


def _snapshot_state_dtype(tensor: torch.Tensor, target_dtype: Optional[torch.dtype]) -> torch.dtype:
    """Resolve the snapshot dtype for one state tensor: floats compress, others pass through."""
    if target_dtype is not None and tensor.is_floating_point():
        return target_dtype
    return tensor.dtype


def _snapshot_model_state(
    model: nn.Module,
    *,
    target_device: Optional[torch.device] = None,
    target_dtype: Optional[torch.dtype] = None,
) -> dict[str, torch.Tensor]:
    """Capture a model state dict with optional float-only dtype compression for best-state snapshots.

    Every entry is a fresh tensor, so later in-place updates of the live state
    cannot leak into the snapshot. The copies are batched per (device, dtype)
    group through ``torch._foreach_copy_``, which costs one launch per group
    instead of one cast plus one clone per tensor.
    """
    state = model.state_dict()
    if not state:
        return {}
    keys = list(state)
    sources = [state[key] for key in keys]
    snapshots = [
        torch.empty(
            tuple(source.shape),
            dtype=_snapshot_state_dtype(source, target_dtype),
            device=target_device if target_device is not None else source.device,
        )
        for source in sources
    ]
    groups: dict[tuple[torch.device, torch.dtype, torch.dtype], list[int]] = {}
    for index, (source, snapshot) in enumerate(zip(sources, snapshots)):
        groups.setdefault((snapshot.device, snapshot.dtype, source.dtype), []).append(index)
    for indices in groups.values():
        torch._foreach_copy_(
            [snapshots[index] for index in indices],
            [sources[index] for index in indices],
        )
    return dict(zip(keys, snapshots))


def _active_param_names(
    model: nn.Module,
    param_groups: Sequence[dict[str, object]],
) -> tuple[str, ...]:
    """Return the model parameter names the stage's optimizer can mutate."""
    active_ids = {
        id(param)
        for group in param_groups
        for param in group.get("params", [])
        if isinstance(param, nn.Parameter) and param.requires_grad
    }
    return tuple(name for name, param in model.named_parameters() if id(param) in active_ids)


def _snapshot_active_state(
    model: nn.Module,
    active_names: Sequence[str],
    *,
    target_dtype: Optional[torch.dtype] = None,
) -> dict[str, torch.Tensor]:
    """Capture only the stage's mutable parameters as a best-state snapshot.

    Parameters outside the optimizer groups keep their values for the whole
    stage, so snapshotting them would retain full-weight copies that can never
    change. Each captured entry is a fresh tensor, optionally dtype-compressed
    like :func:`_snapshot_model_state`.
    """
    named = dict(model.named_parameters())
    snapshots: dict[str, torch.Tensor] = {}
    for name in active_names:
        source = named[name]
        dtype = _snapshot_state_dtype(source, target_dtype)
        snapshots[name] = source.detach().to(device=source.device, dtype=dtype, copy=True)
    return snapshots


def _update_active_snapshot(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    """Refresh an active-parameter snapshot in place without allocating a copy."""
    if not snapshot:
        return
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, target in snapshot.items():
            target.copy_(named[name])


def _restore_active_snapshot(model: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    """Restore a snapshot's mutable parameters into the live model."""
    if not snapshot:
        return
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, source in snapshot.items():
            named[name].copy_(source)


def _quantizer_sym_for_impl(sym: bool, quantizer_impl: str) -> bool:
    impl = _normalize_quantizer_impl(quantizer_impl)
    if impl == "reference":
        return False
    return bool(sym)


def _checkpointed_forward(function, *args: torch.Tensor, enabled: bool = False) -> torch.Tensor:
    """Recompute the train forward during backward when the stage opts into checkpointing."""
    if not enabled:
        return function(*args)
    return torch_checkpoint(function, *args, use_reentrant=False)


def _scale_clamp_bounds(
    dtype: torch.dtype,
    min_value: float = 1e-5,
    max_value: float = 1e5,
) -> tuple[float, float]:
    """Return scale clamp bounds that are representable in ``dtype``.

    ``Tensor.clamp`` converts a Python bound to the tensor dtype before it
    clamps. FP16's largest finite value is 65504, so a ``1e5`` upper bound
    raises ``RuntimeError`` instead of clamping. The reconstruction range is
    bounded separately through the integer codes, so this cap only has to be
    representable in the scale dtype.
    """
    if dtype.is_floating_point:
        max_value = min(float(max_value), float(torch.finfo(dtype).max))
    return float(min_value), max_value


def _clamp_scale(
    scale: torch.Tensor,
    min_value: float = 1e-5,
    max_value: float = 1e5,
) -> torch.Tensor:
    """Clamp a learned scale without narrowing the bound to an overflow."""
    lo, hi = _scale_clamp_bounds(scale.dtype, min_value, max_value)
    return scale.clamp(min=lo, max=hi)


def _clamp_scale_ste(
    scale: torch.Tensor,
    min_value: float = 1e-5,
    max_value: float = 1e5,
) -> torch.Tensor:
    """Straight-through form of :func:`_clamp_scale`."""
    lo, hi = _scale_clamp_bounds(scale.dtype, min_value, max_value)
    return _clamp_ste(scale, min_value=lo, max_value=hi)


def _finite_code_bounds_for_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    qmin: int,
    qmax: int,
    *,
    sym: bool,
) -> tuple[torch.Tensor | int, torch.Tensor | int]:
    """Bound integer codes so the reconstruction stays finite in ``weight.dtype``.

    A symmetric grid reconstructs ``qmin * scale`` at its negative endpoint,
    which is wider than the fitted ``amax`` and can exceed the source dtype's
    finite maximum. Bounding the selected codes (rather than clamping the
    narrowed tensor) keeps the replay weight and the codes the packers recover
    from it on the same grid.
    """
    limit = FitLimits.for_dtype(weight.dtype).max_abs_value
    if limit is None:
        return qmin, qmax
    grid_max = -qmin if sym else qmax
    lo, hi = _finite_code_bounds(scale.detach(), zero.detach(), grid_max, sym, limit)
    if lo is None or hi is None:
        return qmin, qmax
    lo = torch.maximum(lo, torch.full_like(lo, qmin))
    hi = torch.minimum(hi, torch.full_like(hi, qmax))
    return lo, hi


class _AffineQuantDequantSTE(torch.autograd.Function):
    """Fused asymmetric pseudo-quantize/dequantize with straight-through gradients.

    The affine branch of ``pseudo_quantize_dequant`` is the branch Paro
    actually runs: ``_quantizer_sym_for_impl`` returns ``False`` for the default
    ``reference`` quantizer implementation, so the composed reference graph
    (``clamp`` -> ``neg`` -> ``round`` -> ``clamp`` -> ``div`` -> ``round`` ->
    ``add`` -> ``clamp`` -> ``sub`` -> ``mul`` plus three STE nodes) is what every
    calibration optimizer step evaluates. Composing it out of a dozen autograd
    nodes costs fifteen backward kernels per call for what is a per-group
    elementwise transform, and the group stage runs thousands of those calls.

    Fusing the transform into a single node keeps the forward value and every
    parameter gradient bitwise identical to the composed graph while collapsing
    the backward to the kernels the algebra actually needs. With ``s`` the
    bounded scale, ``rzp`` the rounded zero point, ``d = w / s`` the scaled
    weight and ``q`` the integer codes, the composed graph's straight-through
    gradients are::

        grad_w     = (grad_out * s) / s
        grad_scale = sum(grad_out * (q - rzp)) + sum(grad_out * s * (-d / s))
        grad_zp    = 0

    ``grad_zero_point_float`` is exactly zero in the composed graph as well: the
    rounded zero point enters the output once additively (through ``q``) and once
    subtractively (through ``q - rzp``), and both straight-through paths cancel
    elementwise. The fused node returns that explicit zero tensor instead of
    ``None`` so the optimizer still sees a (zero) gradient for the parameter and
    keeps its weight-decay behavior.
    """

    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        scale: torch.Tensor,
        zero_point_float: torch.Tensor,
        qmin: int,
        qmax: int,
        group_size: int,
    ) -> torch.Tensor:
        view = weight.reshape(-1, group_size)
        bounded_scale = _clamp_scale(scale, 1e-5, 1e5)
        round_zero_point = (-zero_point_float).round().clamp(qmin, qmax)
        code_lo, code_hi = _finite_code_bounds_for_weight(
            weight, bounded_scale, round_zero_point, qmin, qmax, sym=False
        )
        scaled = view / bounded_scale
        quant = (scaled.round() + round_zero_point).clamp(code_lo, code_hi)
        centered = quant - round_zero_point
        # Save only the input weight and the small per-group parameters; the
        # backward recomputes ``centered`` and ``-scaled / bounded_scale`` in
        # bounded row chunks instead of holding two full-size intermediates.
        saved = [view, bounded_scale, round_zero_point]
        if isinstance(code_lo, torch.Tensor):
            saved.append(code_lo)
        if isinstance(code_hi, torch.Tensor):
            saved.append(code_hi)
        ctx.save_for_backward(*saved)
        ctx.group_size = group_size
        ctx.zero_point_shape = zero_point_float.shape
        ctx.code_lo_is_tensor = isinstance(code_lo, torch.Tensor)
        ctx.code_hi_is_tensor = isinstance(code_hi, torch.Tensor)
        ctx.code_lo_int = code_lo if not isinstance(code_lo, torch.Tensor) else None
        ctx.code_hi_int = code_hi if not isinstance(code_hi, torch.Tensor) else None
        return (centered * bounded_scale).reshape_as(weight)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        view, bounded_scale, round_zero_point = saved[:3]
        cursor = 3
        code_lo = ctx.code_lo_int
        if ctx.code_lo_is_tensor:
            code_lo = saved[cursor]
            cursor += 1
        code_hi = ctx.code_hi_int
        if ctx.code_hi_is_tensor:
            code_hi = saved[cursor]
        grad_view = grad_output.reshape(-1, ctx.group_size)
        grad_weight, grad_scale = _affine_chunked_torch_backward(
            view,
            bounded_scale,
            round_zero_point,
            grad_view,
            code_lo,
            code_hi,
        )
        grad_zero_point = grad_scale.new_zeros(ctx.zero_point_shape)
        return grad_weight.reshape_as(grad_output), grad_scale, grad_zero_point, None, None, None


def _row_chunks(tensor: torch.Tensor, chunks: int) -> tuple[torch.Tensor, ...]:
    """Split rows into fixed chunks, or keep one tensor for the compiled path."""
    if chunks == 1:
        return (tensor,)
    return tuple(torch.tensor_split(tensor, chunks, dim=0))


def _affine_chunked_torch_backward(
    weight_view: torch.Tensor,
    bounded_scale: torch.Tensor,
    round_zero_point: torch.Tensor,
    grad_view: torch.Tensor,
    code_lo,
    code_hi,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompute affine STE partials in a fixed number of bounded row chunks.

    The per-row reductions stay in torch, so ``grad_scale`` keeps the reference
    reduction order bitwise. Eager execution splits the rows into a fixed number
    of chunks to bound the transient working set; a compiled trace keeps a single
    chunk so dynamo cannot reassociate the per-row sums across chunk boundaries.
    """
    chunks = 1 if dynamo_is_compiling() else _PARO_STE_BACKWARD_CHUNKS
    grad_weight = torch.empty_like(weight_view)
    grad_scale = torch.empty(
        (weight_view.shape[0], 1),
        dtype=weight_view.dtype,
        device=weight_view.device,
    )
    weight_chunks = _row_chunks(weight_view, chunks)
    grad_chunks = _row_chunks(grad_view, chunks)
    scale_chunks = _row_chunks(bounded_scale, chunks)
    round_zero_point_chunks = _row_chunks(round_zero_point, chunks)
    grad_weight_chunks = _row_chunks(grad_weight, chunks)
    grad_scale_chunks = _row_chunks(grad_scale, chunks)
    if isinstance(code_lo, torch.Tensor):
        code_lo_chunks = _row_chunks(code_lo, chunks)
    else:
        code_lo_chunks = (code_lo,) * chunks
    if isinstance(code_hi, torch.Tensor):
        code_hi_chunks = _row_chunks(code_hi, chunks)
    else:
        code_hi_chunks = (code_hi,) * chunks
    for weight_chunk, grad_chunk, bounded, round_zp, grad_weight_chunk, grad_scale_chunk, lo, hi in zip(
        weight_chunks,
        grad_chunks,
        scale_chunks,
        round_zero_point_chunks,
        grad_weight_chunks,
        grad_scale_chunks,
        code_lo_chunks,
        code_hi_chunks,
    ):
        scaled = weight_chunk / bounded
        neg_scaled_over_scale = -scaled / bounded
        scaled.round_()
        scaled.add_(round_zp)
        scaled.clamp_(lo, hi)
        scaled.sub_(round_zp)
        centered = scaled
        grad_scale_mul = (grad_chunk * centered).sum(dim=1, keepdim=True)
        del centered, scaled
        grad_scaled = grad_chunk * bounded
        torch.div(grad_scaled, bounded, out=grad_weight_chunk)
        grad_scale_div = (grad_scaled * neg_scaled_over_scale).sum(dim=1, keepdim=True)
        grad_scale_chunk.copy_(grad_scale_mul + grad_scale_div)
    return grad_weight, grad_scale


def _get_cuda_affine_kernels():
    from .modules import ste

    return ste if ste.affine_quant_dequant_ste_available() else None


def _get_cuda_sym_kernels():
    from .modules import ste

    return ste if ste.sym_quant_dequant_ste_available() else None


def _affine_quant_dequant_ste_fused(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero_point_float: torch.Tensor,
    *,
    bits: int,
    group_size: int,
) -> Optional[torch.Tensor]:
    """Route the asymmetric STE path through the fused node when it is provably equivalent.

    The fused node reproduces the composed reference graph bit for bit, but only
    under the shapes and dtypes that graph is spelled for: float32 CUDA tensors,
    per-group ``(groups, 1)`` qparams, and an enabled autograd graph with at
    least one differentiable input. Everything else keeps the eager reference so
    no caller silently changes semantics.

    Eager CUDA replay can also use the fused forward without saving tensors.
    Compiled graphs and hosts without CUDA bindings keep the Torch path.
    """
    if weight.device.type != "cuda" or weight.dtype != torch.float32:
        return None
    if scale.dtype != torch.float32 or zero_point_float.dtype != torch.float32:
        return None
    numel = weight.numel()
    if numel == 0 or numel % group_size != 0:
        return None
    groups = numel // group_size
    if tuple(scale.shape) != (groups, 1) or tuple(zero_point_float.shape) != (groups, 1):
        return None
    grad_enabled = torch.is_grad_enabled()
    differentiable = weight.requires_grad or scale.requires_grad or zero_point_float.requires_grad
    if not grad_enabled or not differentiable:
        if grad_enabled or dynamo_is_compiling():
            return None
        kernels = _get_cuda_affine_kernels()
        if kernels is None:
            return None
        return kernels.affine_quant_dequant_ste_forward(
            weight,
            scale,
            zero_point_float,
            qmin=0,
            qmax=2**bits - 1,
            group_size=group_size,
        )
    if not dynamo_is_compiling():
        kernels = _get_cuda_affine_kernels()
        if kernels is not None:
            fused = kernels.affine_quant_dequant_ste(
                weight,
                scale,
                zero_point_float,
                qmin=0,
                qmax=2**bits - 1,
                group_size=group_size,
            )
            if fused is not None:
                return fused
    return _AffineQuantDequantSTE.apply(weight, scale, zero_point_float, 0, 2**bits - 1, group_size)


def _sym_quant_dequant_ste_fused(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    bits: int,
    group_size: int,
) -> Optional[torch.Tensor]:
    """Route the symmetric STE path through the fused node when it is provably equivalent.

    The fused node reproduces the composed reference graph bit for bit, but only
    under the shapes and dtypes that graph is spelled for: float32 CUDA tensors,
    a contiguous per-group ``(groups, 1)`` scale, and an enabled autograd graph
    with at least one differentiable input. Everything else keeps the eager
    reference so no caller silently changes semantics.

    Eager CUDA replay can also use the fused forward without saving tensors.
    Compiled graphs and hosts without CUDA bindings keep the Torch path.
    """
    if weight.device.type != "cuda" or weight.dtype != torch.float32:
        return None
    if scale.dtype != torch.float32 or not scale.is_contiguous():
        return None
    numel = weight.numel()
    if numel == 0 or numel % group_size != 0:
        return None
    groups = numel // group_size
    if tuple(scale.shape) != (groups, 1):
        return None
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1
    grad_enabled = torch.is_grad_enabled()
    differentiable = weight.requires_grad or scale.requires_grad
    if not grad_enabled or not differentiable:
        if grad_enabled or dynamo_is_compiling():
            return None
        kernels = _get_cuda_sym_kernels()
        if kernels is None:
            return None
        return kernels.sym_quant_dequant_ste_forward(
            weight,
            scale,
            qmin=qmin,
            qmax=qmax,
            group_size=group_size,
        )
    if not dynamo_is_compiling():
        kernels = _get_cuda_sym_kernels()
        if kernels is not None:
            fused = kernels.sym_quant_dequant_ste(
                weight,
                scale,
                qmin=qmin,
                qmax=qmax,
                group_size=group_size,
            )
            if fused is not None:
                return fused
    return None


def _require_paro_sym(sym: bool) -> None:
    """Reject asymmetric Paro configurations in this implementation."""
    if sym is not True:
        raise ValueError("Paro optimization: `sym=False` is disabled; use `sym=True`.")


def _select_independent_pairs(
    all_pairs: Sequence[tuple[int, int]],
    dim: int,
    num_rotations: int,
    num_pairs_each: int,
) -> list[list[tuple[int, int]]]:
    """Choose non-overlapping channel pairs for each rotation step."""
    available = torch.ones(dim, dim, dtype=torch.bool)
    available.fill_diagonal_(False)
    rotations: list[list[tuple[int, int]]] = []

    for _ in range(num_rotations):
        available_in_rotation = available.clone()
        selected: list[tuple[int, int]] = []

        for i, j in all_pairs:
            if len(selected) >= num_pairs_each:
                break
            if not bool(available_in_rotation[i, j]):
                continue

            selected.append((i, j))
            available_in_rotation[i, :] = False
            available_in_rotation[j, :] = False
            available_in_rotation[:, i] = False
            available_in_rotation[:, j] = False
            available[i, j] = False
            available[j, i] = False

        rotations.append(selected)

    return rotations


def _pad_rotation_group(
    selected_pairs: Sequence[tuple[int, int]],
    group_size: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a sparse rotation schedule with dummy identity pairs."""
    half_group = group_size // 2
    pairs = torch.zeros((half_group, 2), dtype=torch.int16, device=device)
    mask = torch.zeros((half_group,), dtype=torch.bool, device=device)
    used = torch.zeros((group_size,), dtype=torch.bool, device=device)

    count = 0
    for i, j in selected_pairs:
        if count >= half_group:
            break
        pairs[count, 0] = int(i)
        pairs[count, 1] = int(j)
        used[i] = True
        used[j] = True
        count += 1

    if count == half_group:
        return pairs, mask

    remaining = [idx for idx in range(group_size) if not bool(used[idx])]
    if len(remaining) % 2 != 0:
        raise ValueError(f"Paro optimization: unable to pad group of size {group_size}.")

    remaining_iter = iter(remaining)
    while count < half_group:
        try:
            i = next(remaining_iter)
            j = next(remaining_iter)
        except StopIteration as exc:
            raise ValueError(f"Paro optimization: incomplete dummy-pair padding for group size {group_size}.") from exc
        pairs[count, 0] = int(i)
        pairs[count, 1] = int(j)
        mask[count] = True
        count += 1

    return pairs, mask


def _build_random_rotation_buffers_cpu_legacy(
    *,
    in_features: int,
    group_size: int,
    krot: int,
    pair_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized_group_size = _normalize_group_size(group_size, in_features)
    if krot <= 0:
        raise ValueError(f"Paro optimization: `krot` must be positive, got {krot}.")
    if not (0.0 < float(pair_ratio) <= 0.5):
        raise ValueError("Paro optimization: `pair_ratio` must be in the interval (0, 0.5].")

    rng = random.Random(int(seed))
    num_groups = in_features // normalized_group_size
    num_pairs_each = max(1, int(normalized_group_size * float(pair_ratio)))
    num_pairs_each = min(num_pairs_each, normalized_group_size // 2)

    rotation_rows: list[torch.Tensor] = []
    mask_rows: list[torch.Tensor] = []

    for _ in range(krot):
        rotation_rows.append(torch.empty(0, dtype=torch.int16, device=torch.device("cpu")))
        mask_rows.append(torch.empty(0, dtype=torch.bool, device=torch.device("cpu")))

    for _ in range(num_groups):
        group_pairs = [(i, j) for i in range(normalized_group_size) for j in range(i + 1, normalized_group_size)]
        rng.shuffle(group_pairs)
        selected_per_rotation = _select_independent_pairs(
            group_pairs,
            normalized_group_size,
            krot,
            num_pairs_each,
        )

        for rot_idx in range(krot):
            padded_pairs, mask = _pad_rotation_group(
                selected_per_rotation[rot_idx],
                normalized_group_size,
                device=torch.device("cpu"),
            )
            rotation_rows[rot_idx] = torch.cat((rotation_rows[rot_idx], padded_pairs.reshape(-1)), dim=0)
            mask_rows[rot_idx] = torch.cat((mask_rows[rot_idx], mask), dim=0)

    pairs = torch.stack(rotation_rows, dim=0).contiguous()
    masks = torch.stack(mask_rows, dim=0).contiguous()
    return pairs, masks


@lru_cache(maxsize=32)
def _round_robin_pair_template(group_size: int) -> torch.Tensor:
    """Cache one-factorized full matchings for an even group size."""
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"Paro optimization: group_size ({group_size}) must be a positive even integer.")

    players = list(range(group_size))
    half_group = group_size // 2
    rounds: list[torch.Tensor] = []
    for _ in range(group_size - 1):
        round_pairs = torch.empty((half_group, 2), dtype=torch.long)
        for pair_idx in range(half_group):
            round_pairs[pair_idx, 0] = players[pair_idx]
            round_pairs[pair_idx, 1] = players[group_size - 1 - pair_idx]
        rounds.append(round_pairs)
        players = [players[0], players[-1], *players[1:-1]]
    return torch.stack(rounds, dim=0).contiguous()


def _build_random_rotation_buffers_cpu(
    *,
    in_features: int,
    group_size: int,
    krot: int,
    pair_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build randomized pair schedules using cached round-robin matchings plus per-group permutations."""
    normalized_group_size = _normalize_group_size(group_size, in_features)
    if krot <= 0:
        raise ValueError(f"Paro optimization: `krot` must be positive, got {krot}.")
    if not (0.0 < float(pair_ratio) <= 0.5):
        raise ValueError("Paro optimization: `pair_ratio` must be in the interval (0, 0.5].")
    if krot > normalized_group_size - 1:
        return _build_random_rotation_buffers_cpu_legacy(
            in_features=in_features,
            group_size=normalized_group_size,
            krot=krot,
            pair_ratio=pair_ratio,
            seed=seed,
        )

    half_group = normalized_group_size // 2
    num_groups = in_features // normalized_group_size
    num_pairs_each = max(1, int(normalized_group_size * float(pair_ratio)))
    num_pairs_each = min(num_pairs_each, half_group)
    template = _round_robin_pair_template(normalized_group_size)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    pair_rows = torch.empty((krot, in_features), dtype=torch.int16)
    mask_rows = torch.zeros((krot, in_features // 2), dtype=torch.bool)
    if num_pairs_each < half_group:
        for group_idx in range(num_groups):
            start = group_idx * half_group
            mask_rows[:, start + num_pairs_each : start + half_group] = True

    for group_idx in range(num_groups):
        round_order = torch.randperm(template.shape[0], generator=generator)[:krot]
        local_template = template.index_select(0, round_order)
        perm = torch.randperm(normalized_group_size, generator=generator)
        group_pairs = perm[local_template].to(dtype=torch.int16).reshape(krot, normalized_group_size)
        start = group_idx * normalized_group_size
        pair_rows[:, start : start + normalized_group_size] = group_pairs

    return pair_rows.contiguous(), mask_rows.contiguous()


def build_random_rotation_buffers(
    *,
    in_features: int,
    group_size: int,
    krot: int,
    pair_ratio: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build randomized pair schedules and masks for Paro angle learning."""
    if krot <= 0:
        raise ValueError(f"Paro optimization: `krot` must be positive, got {krot}.")
    if not (0.0 < float(pair_ratio) <= 0.5):
        raise ValueError("Paro optimization: `pair_ratio` must be in the interval (0, 0.5].")

    pairs_cpu, masks_cpu = _build_random_rotation_buffers_cpu(
        in_features=in_features,
        group_size=group_size,
        krot=krot,
        pair_ratio=float(pair_ratio),
        seed=int(seed),
    )

    if torch.device(device).type == "cuda":
        return pairs_cpu.to(device=device), masks_cpu.to(device=device)
    return pairs_cpu, masks_cpu


def _get_independent_channel_pairs_reference(
    pairs: torch.Tensor,
    dim: int,
    num_rotations: int,
    num_pairs_each: int,
) -> list[list[tuple[int, int]]]:
    pairs_cpu = pairs.cpu().tolist()
    rotations_pairs: list[list[tuple[int, int]]] = []
    available = torch.ones(dim, dim)
    available.fill_diagonal_(0)

    for _ in range(num_rotations):
        independent_pairs: list[tuple[int, int]] = []
        available_in_rotation = available.clone()
        for i, j in pairs_cpu:
            if len(independent_pairs) == num_pairs_each:
                break
            if available_in_rotation[i, j] == 0:
                continue
            independent_pairs.append((i, j))
            available_in_rotation[i, :] = 0
            available_in_rotation[j, :] = 0
            available_in_rotation[:, i] = 0
            available_in_rotation[:, j] = 0
            available[i, j] = 0
            available[j, i] = 0
        rotations_pairs.append(independent_pairs)
    return rotations_pairs


def _align_pairs_to_kernel_shape_reference(
    pair: torch.Tensor,
    angle: torch.Tensor,
    *,
    group_size: int,
    include_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if pair.size(0) != angle.size(0) or pair.size(1) != 2:
        raise ValueError("Paro optimization(reference): pair/angle shape mismatch.")

    group_idx = 0
    pair_ptr = 0
    pair_groups: list[torch.Tensor] = []
    angle_groups: list[torch.Tensor] = []
    mask_groups: list[torch.Tensor] = []

    while True:
        if pair_ptr >= pair.size(0):
            break
        occupied = torch.zeros((group_size), dtype=torch.int32)
        count = 0
        temp_pairs = torch.zeros((group_size // 2, 2), dtype=torch.int32, device=pair.device)
        temp_angle = torch.zeros((group_size // 2), dtype=torch.float, device=angle.device)
        temp_mask = torch.zeros((group_size // 2), dtype=torch.int32, device=angle.device)
        while count < group_size // 2:
            if (
                pair_ptr < pair.size(0)
                and pair[pair_ptr, 0] - group_idx * group_size < group_size
                and pair[pair_ptr, 1] - group_idx * group_size < group_size
            ):
                temp_pairs[count, :] = pair[pair_ptr, :]
                temp_angle[count] = angle[pair_ptr]
                if occupied[pair[pair_ptr, 0] % group_size] == 1 or occupied[pair[pair_ptr, 1] % group_size] == 1:
                    raise ValueError("Paro optimization(reference): illegal pair.")
                occupied[pair[pair_ptr, :] % group_size] = 1
                pair_ptr += 1
            else:
                t_pair = torch.tensor([-1, -1])
                for i in range(group_size):
                    if occupied[i] == 0:
                        t_pair[0] = i
                        occupied[i] = 1
                        break
                for i in range(group_size):
                    if occupied[i] == 0:
                        t_pair[1] = i
                        occupied[i] = 1
                        break
                if t_pair[0] == -1 or t_pair[1] == -1:
                    raise ValueError("Paro optimization(reference): unable to find dummy pair.")
                temp_pairs[count, :] = t_pair
                temp_angle[count] = float(0)
                temp_mask[count] = 1
            count += 1
        group_idx += 1
        pair_groups.append(temp_pairs)
        angle_groups.append(temp_angle)
        mask_groups.append(temp_mask)

    rotation_pairs = torch.cat(pair_groups, dim=0).view(-1).contiguous() % group_size
    angles = torch.cat(angle_groups, dim=0)
    masks = torch.cat(mask_groups, dim=0)
    if include_mask:
        return rotation_pairs, angles, masks
    return rotation_pairs, angles, None


def build_random_rotation_buffers_reference(
    *,
    in_features: int,
    group_size: int,
    krot: int,
    pair_ratio: float,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized_group_size = _normalize_group_size(group_size, in_features)
    if krot <= 0:
        raise ValueError(f"Paro optimization(reference): `krot` must be positive, got {krot}.")
    if not (0.0 < float(pair_ratio) <= 0.5):
        raise ValueError("Paro optimization(reference): `pair_ratio` must be in the interval (0, 0.5].")

    rng = random.Random(int(seed))
    group_num = in_features // normalized_group_size
    num_pairs_per_group = int(normalized_group_size * float(pair_ratio))
    pairs_by_rotation: list[list[tuple[int, int]]] = [[] for _ in range(krot)]

    for group_idx in range(group_num):
        all_pairs = [(i, j) for i in range(normalized_group_size) for j in range(i + 1, normalized_group_size)]
        rng.shuffle(all_pairs)
        selected_by_rotation = _get_independent_channel_pairs_reference(
            torch.tensor(all_pairs),
            normalized_group_size,
            krot,
            num_pairs_per_group,
        )
        offset = group_idx * normalized_group_size
        for rotation_idx in range(krot):
            for col1, col2 in selected_by_rotation[rotation_idx]:
                pairs_by_rotation[rotation_idx].append((col1 + offset, col2 + offset))

    pair_tensors = [torch.tensor(pairs, dtype=torch.int32, device=device) for pairs in pairs_by_rotation]
    angle_tensors = [torch.zeros((pairs.shape[0],), dtype=torch.float32, device=device) for pairs in pair_tensors]

    aligned_pairs: list[torch.Tensor] = []
    aligned_masks: list[torch.Tensor] = []
    for pair_tensor, angle_tensor in zip(pair_tensors, angle_tensors):
        pair, _angle, mask = _align_pairs_to_kernel_shape_reference(
            pair_tensor,
            angle_tensor,
            group_size=normalized_group_size,
            include_mask=True,
        )
        aligned_pairs.append(pair.to(dtype=torch.int16))
        aligned_masks.append(mask.to(dtype=torch.bool))

    return torch.stack(aligned_pairs, dim=0).contiguous(), torch.stack(aligned_masks, dim=0).contiguous()


def _sample_activation_rows(inputs: torch.Tensor, max_rows: int) -> torch.Tensor:
    """Downsample calibration activations to a bounded replay set."""
    rows = inputs.reshape(-1, inputs.shape[-1])
    if rows.shape[0] <= max_rows:
        return rows
    indices = torch.linspace(0, rows.shape[0] - 1, steps=max_rows, device=rows.device)
    indices = torch.round(indices).to(dtype=torch.long)
    return rows.index_select(0, indices)


def _paro_rotation_geometry(
    pairs: torch.Tensor,
    theta: torch.Tensor,
    hidden: int,
    group_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve per-group indices and angle tables for the non-fused rotation."""
    normalized_group_size = _normalize_group_size(group_size, hidden)
    num_groups = hidden // normalized_group_size
    half_group = normalized_group_size // 2
    offsets = torch.arange(num_groups, device=device, dtype=torch.long).unsqueeze(1) * normalized_group_size
    pair_view = pairs.to(device=device, dtype=torch.long).view(pairs.shape[0], num_groups, half_group, 2)
    theta_view = theta.to(device=device, dtype=dtype).view(theta.shape[0], num_groups, half_group)
    idx_i = (pair_view[:, :, :, 0] + offsets).reshape(pairs.shape[0], -1)
    idx_j = (pair_view[:, :, :, 1] + offsets).reshape(pairs.shape[0], -1)
    return num_groups, half_group, idx_i, idx_j, theta_view.cos(), theta_view.sin()


def _rotate_work_plane_inplace(
    work: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    *,
    rows: int,
    num_groups: int,
    half_group: int,
) -> None:
    """Apply one Givens stage to a row-independent work plane in place."""
    xi = work[:, idx_i].view(rows, num_groups, half_group)
    xj = work[:, idx_j].view(rows, num_groups, half_group)
    width = num_groups * half_group
    new_i = (xi * cos_t + xj * sin_t).reshape(rows, width)
    new_j = (-xi * sin_t + xj * cos_t).reshape(rows, width)
    work[:, idx_i] = new_i
    work[:, idx_j] = new_j


def _apply_rotation_tiled(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    scales: Optional[torch.Tensor],
    group_size: int,
) -> torch.Tensor:
    """Apply the non-fused rotation without an autograd graph, in row tiles."""
    if pairs.shape[0] == 0:
        if scales is None:
            return x
        return x * scales.view(1, -1)

    hidden = x.shape[-1]
    out_dtype = x.dtype if scales is None else torch.result_type(x, scales)
    num_groups, half_group, idx_i_all, idx_j_all, cos_all, sin_all = _paro_rotation_geometry(
        pairs, theta, hidden, group_size, device=x.device, dtype=out_dtype
    )
    scale_view = None if scales is None else scales.view(1, -1)
    result = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    rows = x.shape[0]
    item_bytes = torch.empty(0, dtype=out_dtype, device="cpu").element_size()
    tile_rows = max(1, _PARO_OPT_ROTATION_TILE_BYTES // max(1, hidden * item_bytes))
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile_rows_actual = stop - start
        tile = x[start:stop]
        work = tile * scale_view if scale_view is not None else tile.clone()
        for rot_idx in range(pairs.shape[0]):
            _rotate_work_plane_inplace(
                work,
                idx_i_all[rot_idx],
                idx_j_all[rot_idx],
                cos_all[rot_idx].unsqueeze(0),
                sin_all[rot_idx].unsqueeze(0),
                rows=tile_rows_actual,
                num_groups=num_groups,
                half_group=half_group,
            )
        result[start:stop].copy_(work)
        del tile, work
    return result


class _ParoRotationFunction(torch.autograd.Function):
    """Autograd wrapper for the non-fused rotation with bounded scratch.

    The reference graph cloned the whole plane per Givens stage and retained
    every stage's gathered pair operands for backward, so its transient peak
    grew with ``krot``. This node keeps only the input operands, rotates a
    tiled work plane in place, and recomputes the per-stage forward states
    during backward in bounded planes. The recomputation and gradient algebra
    follow the original expressions in the same order so every output and
    gradient stays bitwise identical.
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
        out = _apply_rotation_tiled(x, pairs, theta, scales, group_size)
        saved = [x, pairs, theta]
        if scales is not None:
            saved.append(scales)
        ctx.save_for_backward(*saved)
        ctx.has_scales = scales is not None
        ctx.group_size = group_size
        ctx.out_dtype = out.dtype
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        x, pairs, theta = saved[0], saved[1], saved[2]
        scales = saved[3] if ctx.has_scales else None
        needs_x = ctx.needs_input_grad[0]
        needs_theta = ctx.needs_input_grad[2]
        needs_scales = ctx.has_scales and ctx.needs_input_grad[3]
        if not (needs_x or needs_theta or needs_scales):
            return None, None, None, None, None

        hidden = x.shape[-1]
        rows = x.shape[0]
        dtype = ctx.out_dtype
        num_groups, half_group, idx_i_all, idx_j_all, cos_all, sin_all = _paro_rotation_geometry(
            pairs, theta, hidden, ctx.group_size, device=x.device, dtype=dtype
        )
        krot = pairs.shape[0]
        scale_view = None if scales is None else scales.view(1, -1)
        # ``grad_output`` can be a caller-owned tensor or a non-contiguous view;
        # keep one fresh plane and sweep it in place.
        grad = grad_output.clone()
        theta_grads: list[torch.Tensor] = []

        for rot_idx in range(krot - 1, -1, -1):
            cos_t = cos_all[rot_idx].unsqueeze(0)
            sin_t = sin_all[rot_idx].unsqueeze(0)
            idx_i = idx_i_all[rot_idx]
            idx_j = idx_j_all[rot_idx]

            if needs_theta:
                # Recompute this stage's exact input plane from the saved
                # operands; row-independent arithmetic reproduces the forward
                # bitwise without retaining one full plane per stage.
                work = x * scale_view if scale_view is not None else x.clone()
                for earlier in range(rot_idx):
                    _rotate_work_plane_inplace(
                        work,
                        idx_i_all[earlier],
                        idx_j_all[earlier],
                        cos_all[earlier].unsqueeze(0),
                        sin_all[earlier].unsqueeze(0),
                        rows=rows,
                        num_groups=num_groups,
                        half_group=half_group,
                    )
                xi = work[:, idx_i].view(rows, num_groups, half_group)
                xj = work[:, idx_j].view(rows, num_groups, half_group)
                gi = grad[:, idx_i].view(rows, num_groups, half_group)
                gj = grad[:, idx_j].view(rows, num_groups, half_group)
                grad_cos = (gi * xi).sum(0) + (gj * xj).sum(0)
                grad_sin = (gi * xj).sum(0) + (-gj * xi).sum(0)
                theta_grads.append(grad_cos * (-sin_all[rot_idx]) + grad_sin * cos_all[rot_idx])
                del work, xi, xj, gi, gj, grad_cos, grad_sin

            gi = grad[:, idx_i].view(rows, num_groups, half_group)
            gj = grad[:, idx_j].view(rows, num_groups, half_group)
            width = num_groups * half_group
            new_i = (gi * cos_t + (-gj * sin_t)).reshape(rows, width)
            new_j = (gi * sin_t + gj * cos_t).reshape(rows, width)
            grad[:, idx_i] = new_i
            grad[:, idx_j] = new_j
            del gi, gj, new_i, new_j

        theta_grad = None
        if needs_theta:
            theta_grad = torch.stack(list(reversed(theta_grads)), dim=0).reshape_as(theta)
            if theta_grad.dtype != theta.dtype:
                theta_grad = theta_grad.to(dtype=theta.dtype)

        grad_x = None
        if needs_x:
            grad_x = grad * scale_view if scale_view is not None else grad
            if grad_x.dtype != x.dtype:
                grad_x = grad_x.to(dtype=x.dtype)

        grad_scales = None
        if needs_scales:
            grad_scales = (grad * x).sum(0).reshape_as(scales)
            if grad_scales.dtype != scales.dtype:
                grad_scales = grad_scales.to(dtype=scales.dtype)

        return grad_x, None, theta_grad, grad_scales, None


def _apply_rotation(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    *,
    scales: Optional[torch.Tensor],
    group_size: int,
    fused_rotation: Optional[bool] = None,
) -> torch.Tensor:
    """Apply the forward Paro transform in the optimization domain."""
    if x.dim() != 2:
        raise ValueError(f"Paro optimization expects a rank-2 tensor, got {tuple(x.shape)}.")

    use_fused_rotation = True if fused_rotation is None else bool(fused_rotation)
    differentiable = torch.is_grad_enabled() and (
        x.requires_grad or theta.requires_grad or (scales is not None and scales.requires_grad)
    )

    if use_fused_rotation:
        scale_tensor = None if scales is None else scales.view(1, -1)
        if not differentiable:
            return apply_paro_rotation(
                x,
                pairs,
                theta,
                scales=scale_tensor,
                group_size=group_size,
            )
        return apply_paro_rotation_autograd(
            x,
            pairs,
            theta,
            scales=scale_tensor,
            group_size=group_size,
        )

    if not differentiable:
        return _apply_rotation_tiled(x, pairs, theta, scales, group_size)
    if pairs.shape[0] == 0:
        if scales is None:
            return x
        return x * scales.view(1, -1)
    return _ParoRotationFunction.apply(x, pairs, theta, scales, group_size)


def _apply_inverse_rotation(
    x: torch.Tensor,
    pairs: torch.Tensor,
    theta: torch.Tensor,
    *,
    group_size: int,
    fused_rotation: Optional[bool] = None,
) -> torch.Tensor:
    """Apply the inverse transform that maps export-domain weights back to input space."""
    if pairs.shape[0] == 0:
        return x
    return _apply_rotation(
        x,
        pairs.flip(0),
        -theta.flip(0),
        scales=None,
        group_size=group_size,
        fused_rotation=fused_rotation,
    )


def _reshape_group_params(weight: torch.Tensor, group_size: int, values: torch.Tensor) -> torch.Tensor:
    """Restore flat per-group quantizer values to the packed weight layout."""
    groups = weight.shape[1] // group_size
    return values.view(weight.shape[0], groups)


def _calc_affine_qparams(
    weight: torch.Tensor,
    *,
    group_size: int,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a zero-inclusive affine grid using at least float32 arithmetic.

    The asymmetric code range is ``[0, qmax]`` and the represented value at code
    ``c`` is ``(c - zero_point) * scale``. Fitting ``scale`` from
    ``(max - min) / qmax`` and then clamping the zero point into ``[0, qmax]``
    only works when zero already lies inside ``[min, max]``. A one-sided or
    constant group (all values positive or all negative) has no representable
    zero point, so the clamped zero point shifts the grid and the group's values
    are clipped to 0 or ``qmax``.

    Zero also carries no training signal here: the affine straight-through
    gradient with respect to ``zero_point_float`` cancels exactly, so a bad
    initial grid cannot be repaired by the optimizer. Fit the range, zero point
    and scale jointly instead:

    1. include zero in the fitted range so a valid integer zero point exists;
    2. round the zero point to that grid;
    3. re-fit the scale for each side with available codes.

    A small opposite-sign endpoint can round to zero when the integer zero point
    is 0 or ``qmax``. The existing scale bounds also permit saturation outside
    the representable range; this is not a lossless quantizer.

    Returns ``(scale, zero_point_float)`` where the runtime code zero point is
    ``-round(zero_point_float)``. Low-precision weights receive float32 qparams;
    the pseudo-quantized output retains the weight dtype.
    """
    view = weight.reshape(-1, group_size)
    min_val = view.amin(dim=1, keepdim=True)
    max_val = view.amax(dim=1, keepdim=True)
    # Reductions select exact stored values, but the range subtraction and grid
    # arithmetic must not overflow or round in the model's fp16/bf16 dtype.
    if weight.dtype in (torch.float16, torch.bfloat16):
        min_val = min_val.float()
        max_val = max_val.float()
    qmax = 2**bits - 1
    zeros = torch.zeros_like(min_val)
    # Include zero so a one-sided group still has a representable zero point.
    low = torch.minimum(min_val, zeros)
    high = torch.maximum(max_val, zeros)
    # Normalize before multiplying by qmax so an exactly balanced range keeps
    # its half-integer zero-point tie instead of dividing by a rounded scale.
    span = (high - low).clamp(min=1e-5)
    zero_point = (-low / span * qmax).round().clamp(0, qmax)
    # Re-fit around the integer zero point without clipping either side that
    # has a nonzero code budget.
    negative_scale = torch.where(
        zero_point > 0,
        -low / zero_point.clamp(min=1),
        zeros,
    )
    positive_scale = torch.where(
        zero_point < qmax,
        high / (qmax - zero_point).clamp(min=1),
        zeros,
    )
    scale = _clamp_scale(torch.maximum(negative_scale, positive_scale), 1e-5, 1e5)
    zero_point_float = -zero_point
    return scale, zero_point_float


class GroupLinearQuantizer(nn.Module):
    """Learnable per-group quantizer matching Paro's transformed-domain packing."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        bits: int,
        group_size: int,
        sym: bool,
    ) -> None:
        """Initialize either symmetric or affine groupwise quantization parameters."""
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.sym = bool(sym)

        if self.sym:
            view = weight.reshape(-1, self.group_size)
            qmax = 2 ** (self.bits - 1) - 1
            scale = view.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / qmax
            self.scale = nn.Parameter(scale)
            self.zero_point_float = None
        else:
            scale, zero_point_float = _calc_affine_qparams(weight, group_size=self.group_size, bits=self.bits)
            self.scale = nn.Parameter(scale)
            self.zero_point_float = nn.Parameter(zero_point_float)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Pseudo-quantize a transformed weight tensor with STE-enabled qparams."""
        return _maybe_compile_large_train_quant(
            weight,
            bits=self.bits,
            group_size=self.group_size,
            sym=self.sym,
            scale=self.scale,
            zero_point_float=self.zero_point_float,
            use_ste=True,
        )

    def optim_params(self) -> list[nn.Parameter]:
        """Return only the quantizer parameters that should receive optimizer updates."""
        params = [self.scale]
        if self.zero_point_float is not None:
            params.append(self.zero_point_float)
        return params

    def pack_params(self, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert learned qparams into the runtime scale/zero-point tensors."""
        # Export the effective scale used by pseudo quantization, including
        # learned parameters that an optimizer moved outside the bounds.
        bounded_scale = _clamp_scale(self.scale.detach(), 1e-5, 1e5)
        scales = _reshape_group_params(weight, self.group_size, bounded_scale)
        if self.sym:
            zeros = torch.full_like(scales, 2 ** (self.bits - 1))
        else:
            qmax = 2**self.bits - 1
            zeros = _clamp_ste(-self.zero_point_float.detach().round(), 0, qmax)
            zeros = _reshape_group_params(weight, self.group_size, zeros)
        return scales, zeros


def pseudo_quantize_dequant(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool,
    scale: Optional[torch.Tensor] = None,
    zero_point_float: Optional[torch.Tensor] = None,
    use_ste: bool,
) -> torch.Tensor:
    """Reference pseudo-quantization path shared by optimization and export tests."""
    dtype = weight.dtype
    weight_view = weight.reshape(-1, group_size)

    if sym:
        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1
        if scale is None:
            scale = weight_view.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / qmax
        if use_ste:
            fused = _sym_quant_dequant_ste_fused(
                weight,
                scale,
                bits=bits,
                group_size=group_size,
            )
            if fused is not None:
                return fused
            scale = _clamp_scale_ste(scale, 1e-5, 1e5)
            code_lo, code_hi = _finite_code_bounds_for_weight(
                weight, scale, torch.zeros_like(scale), qmin, qmax, sym=True
            )
            quant = _clamp_ste(_round_ste(weight_view / scale), code_lo, code_hi)
            dequant = quant * scale
        else:
            scale = _clamp_scale(scale, 1e-5, 1e5)
            code_lo, code_hi = _finite_code_bounds_for_weight(
                weight, scale, torch.zeros_like(scale), qmin, qmax, sym=True
            )
            if not torch.is_grad_enabled() or not (weight.requires_grad or scale.requires_grad):
                # Reuse the scaled plane as the quantized plane and dequantize
                # in place; the final cast to ``dtype`` is still fresh when
                # the stored dtype differs from the compute dtype.
                quant = weight_view / scale
                quant.round_()
                quant.clamp_(code_lo, code_hi)
                quant.mul_(scale)
                return quant.reshape_as(weight).to(dtype)
            quant = torch.clamp(torch.round(weight_view / scale), code_lo, code_hi)
            dequant = quant * scale
    else:
        qmin = 0
        qmax = 2**bits - 1
        if scale is None or zero_point_float is None:
            scale, zero_point_float = _calc_affine_qparams(weight, group_size=group_size, bits=bits)
        if use_ste:
            fused = _affine_quant_dequant_ste_fused(
                weight,
                scale,
                zero_point_float,
                bits=bits,
                group_size=group_size,
            )
            if fused is not None:
                return fused
            scale = _clamp_scale_ste(scale, 1e-5, 1e5)
            round_zero_point = _clamp_ste(-_round_ste(zero_point_float), qmin, qmax)
            code_lo, code_hi = _finite_code_bounds_for_weight(weight, scale, round_zero_point, qmin, qmax, sym=False)
            quant = _round_ste(weight_view / scale) + round_zero_point
            quant = _clamp_ste(quant, code_lo, code_hi)
        else:
            scale = _clamp_scale(scale, 1e-5, 1e5)
            round_zero_point = torch.clamp(-torch.round(zero_point_float), qmin, qmax)
            code_lo, code_hi = _finite_code_bounds_for_weight(weight, scale, round_zero_point, qmin, qmax, sym=False)
            if not torch.is_grad_enabled() or not (
                weight.requires_grad or scale.requires_grad or round_zero_point.requires_grad
            ):
                # One scaled plane is rounded, shifted, clamped and folded back
                # in place instead of materializing four full-size planes.
                quant = weight_view / scale
                quant.round_()
                quant.add_(round_zero_point)
                quant.clamp_(code_lo, code_hi)
                quant.sub_(round_zero_point)
                quant.mul_(scale)
                return quant.reshape_as(weight).to(dtype)
            quant = torch.round(weight_view / scale) + round_zero_point
            quant = torch.clamp(quant, code_lo, code_hi)
        dequant = (quant - round_zero_point) * scale

    return dequant.reshape_as(weight).to(dtype)


@lru_cache(maxsize=1)
def _get_large_train_quant_compile():
    """Lazily compile the large training-time quant path once per process."""
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        return None
    try:
        # `dynamic=True` builds one shape-generic graph instead of a specialized
        # graph per layer shape. Transformer layers come in many distinct shapes,
        # and under `fullgraph=True` every new shape is a Dynamo recompilation, so
        # a handful of large layers is enough to exhaust the recompile limit and
        # hard-fail the entire quantization lifecycle. The compiled region here is
        # elementwise, so the dynamic graph is numerically identical to the
        # specialized one.
        return compile_fn(pseudo_quantize_dequant, mode="default", fullgraph=True, dynamic=True)
    except Exception:
        return None


def _maybe_compile_large_train_quant(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    sym: bool,
    scale: Optional[torch.Tensor] = None,
    zero_point_float: Optional[torch.Tensor] = None,
    use_ste: bool = True,
    compile_quant: bool = True,
) -> torch.Tensor:
    """Compile large training calls when explicitly enabled and worth amortizing."""
    global _LARGE_TRAIN_QUANT_COMPILE_DISABLED

    should_compile = (
        bool(use_ste)
        and bool(compile_quant)
        and not _LARGE_TRAIN_QUANT_COMPILE_DISABLED
        and weight.device.type == "cuda"
        and weight.numel() >= _PARO_LARGE_TRAIN_QUANT_COMPILE_MIN_NUMEL
    )
    if should_compile:
        compiled = _get_large_train_quant_compile()
        if compiled is not None:
            try:
                return compiled(
                    weight,
                    bits=bits,
                    group_size=group_size,
                    sym=sym,
                    scale=scale,
                    zero_point_float=zero_point_float,
                    use_ste=use_ste,
                )
            except Exception as exc:
                # The compiled path is an optional accelerator on top of a
                # default-on optimization. If Dynamo rejects this call, degrade to
                # the eager reference for the rest of the process rather than
                # aborting the quantization lifecycle.
                _LARGE_TRAIN_QUANT_COMPILE_DISABLED = True
                warnings.warn(
                    "Paro: disabling the compiled large-train quant path after "
                    f"{type(exc).__name__}; falling back to the eager path. Reason: {exc}",
                    stacklevel=2,
                )
    return pseudo_quantize_dequant(
        weight,
        bits=bits,
        group_size=group_size,
        sym=sym,
        scale=scale,
        zero_point_float=zero_point_float,
        use_ste=use_ste,
    )


class _ParoOptimLinear(nn.Module):
    """Minimal layer wrapper used during Paro calibration optimization."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        *,
        bits: int,
        group_size: int,
        quantizer_sym: bool,
        pairs: torch.Tensor,
        theta_mask: torch.Tensor,
        scale_clamp_min: float = PARO_OPT_SCALE_CLAMP_MIN_DEFAULT,
        scale_clamp_max: float = PARO_OPT_SCALE_CLAMP_MAX_DEFAULT,
        fused_rotation: Optional[bool] = None,
        clone_weight: bool = True,
    ) -> None:
        """Materialize a replayable linear layer in the original input domain."""
        super().__init__()
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.quantizer_sym = bool(quantizer_sym)
        self.scale_clamp_min = float(scale_clamp_min)
        self.scale_clamp_max = float(scale_clamp_max)
        if self.scale_clamp_min <= 0 or self.scale_clamp_max <= 0:
            raise ValueError("Paro optimization: scale clamp bounds must be positive.")
        if self.scale_clamp_min >= self.scale_clamp_max:
            raise ValueError("Paro optimization: `scale_clamp_min` must be smaller than `scale_clamp_max`.")
        self.register_buffer("pairs", pairs)
        self.register_buffer("theta_mask", theta_mask)
        # ``reset_masked_angles`` runs once per optimizer step, and the fill is
        # only observable when the padded-pair layout actually reserved a dummy
        # angle slot. The mask is structural, so deciding that once here keeps
        # the per-step path launch-free for the fully-packed layouts that every
        # default Paro configuration produces.
        self._theta_mask_active = bool(theta_mask.any().item())
        self.weight = nn.Parameter(weight.clone() if clone_weight else weight)
        self.bias = None if bias is None else nn.Parameter(bias.clone())
        self.theta = nn.Parameter(
            torch.zeros((pairs.shape[0], weight.shape[1] // 2), device=weight.device, dtype=weight.dtype)
        )
        self.channel_scales_opt = nn.Parameter(
            torch.ones((weight.shape[1],), device=weight.device, dtype=weight.dtype)
        )
        self.quantizer: Optional[GroupLinearQuantizer] = None
        self.fused_rotation = fused_rotation

    def _safe_channel_scales(self, use_ste: bool) -> torch.Tensor:
        """Keep learned channel scales in a numerically safe range.

        During optimization we use an STE clamp so forward values stay bounded
        while gradients still flow to ``channel_scales_opt``. During export we
        switch to a hard clamp so the saved runtime tensors reflect the exact
        bounded values.
        """
        scales = self.channel_scales_opt.view(1, -1)
        if use_ste:
            return _clamp_ste(
                scales,
                min_value=self.scale_clamp_min,
                max_value=self.scale_clamp_max,
            )
        return scales.clamp(min=self.scale_clamp_min, max=self.scale_clamp_max)

    def transformed_weight(
        self,
        *,
        use_ste: bool = True,
        channel_scales: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project the learnable weight into Paro's transformed domain."""
        # Keep training-time scale updates differentiable while preventing
        # near-zero / exploding channel scales from destabilizing the transform.
        # `channel_scales` is a pure function of `channel_scales_opt`, so callers
        # that need it more than once per step can evaluate it once and hand the
        # same tensor down instead of rebuilding the STE clamp every time.
        if channel_scales is None:
            channel_scales = self._safe_channel_scales(use_ste=use_ste)
        # Hand the channel scales to the fused rotation instead of materializing a
        # scaled copy of the full weight first. The fused kernel already applies a
        # per-column scale while loading each group into shared memory, so
        # ``rotate(weight * scales)`` and ``rotate(weight, scales=scales)`` are the
        # same arithmetic with one full-weight multiply and one full-weight
        # intermediate removed from every optimization step. The fused backward
        # derives ``grad_scale`` from the already un-rotated gradient, so the
        # parameter gradients are identical to the pre-multiplied formulation.
        return _apply_rotation(
            self.weight,
            self.pairs,
            self.theta,
            scales=channel_scales,
            group_size=self.group_size,
            fused_rotation=self.fused_rotation,
        )

    def quantized_transformed_weight(self, *, channel_scales: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Pseudo-quantize the transformed weight using current learned qparams."""
        transformed = self.transformed_weight(use_ste=True, channel_scales=channel_scales)
        if self.quantizer is None:
            return _maybe_compile_large_train_quant(
                transformed,
                bits=self.bits,
                group_size=self.group_size,
                sym=self.quantizer_sym,
            )
        return self.quantizer(transformed)

    def pseudo_weight(self) -> torch.Tensor:
        """Map the transformed-domain quantized weight back to runtime input space."""
        channel_scales = self._safe_channel_scales(use_ste=True)
        quantized = self.quantized_transformed_weight(channel_scales=channel_scales)
        quantized = _apply_inverse_rotation(
            quantized,
            self.pairs,
            self.theta,
            group_size=self.group_size,
            fused_rotation=self.fused_rotation,
        )
        return quantized / channel_scales

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Replay calibration activations through the runtime-equivalent transformed-domain path."""
        if x.dim() < 2:
            raise ValueError(f"Paro optimization expects rank-2+ inputs, got {tuple(x.shape)}.")
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1]) if x.dim() > 2 else x
        # Rotate the minibatch instead of reconstructing full pseudo-weights on
        # every step. This preserves the runtime contract while shrinking the
        # per-step rotation work from weight-sized tensors to batch-sized ones.
        channel_scales = self._safe_channel_scales(use_ste=True)
        runtime_scales = channel_scales.reciprocal()
        rotated_inputs = _apply_rotation(
            x_2d,
            self.pairs,
            self.theta,
            scales=runtime_scales,
            group_size=self.group_size,
            fused_rotation=self.fused_rotation,
        )
        outputs = F.linear(
            rotated_inputs,
            self.quantized_transformed_weight(channel_scales=channel_scales),
            self.bias,
        )
        if x.dim() > 2:
            return outputs.view(*original_shape[:-1], outputs.shape[-1])
        return outputs

    def reset_masked_angles(self) -> None:
        """Force dummy padded pairs to stay at zero angle during optimization."""
        if not self._theta_mask_active:
            return
        with torch.no_grad():
            self.theta.masked_fill_(self.theta_mask, 0)

    def init_quantizer(self) -> None:
        """Bootstrap the transformed-domain quantizer from the current rotated weight."""
        with torch.no_grad():
            transformed = self.transformed_weight(use_ste=False)
        self.quantizer = GroupLinearQuantizer(
            transformed,
            bits=self.bits,
            group_size=self.group_size,
            sym=self.quantizer_sym,
        )

    def _export_runtime_state(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export quantized transformed weights and the exact runtime-equivalent pseudo weight in one pass."""
        with torch.no_grad():
            transformed = self.transformed_weight(use_ste=False)
        if self.quantizer is None:
            quantizer = GroupLinearQuantizer(
                transformed,
                bits=self.bits,
                group_size=self.group_size,
                sym=self.quantizer_sym,
            )
            pack_scales, pack_zeros = quantizer.pack_params(transformed)
            quantized = pseudo_quantize_dequant(
                transformed,
                bits=self.bits,
                group_size=self.group_size,
                sym=self.quantizer_sym,
                scale=quantizer.scale.detach(),
                zero_point_float=None if quantizer.zero_point_float is None else quantizer.zero_point_float.detach(),
                use_ste=False,
            )
        else:
            pack_scales, pack_zeros = self.quantizer.pack_params(transformed)
            quantized = pseudo_quantize_dequant(
                transformed,
                bits=self.bits,
                group_size=self.group_size,
                sym=self.quantizer_sym,
                scale=self.quantizer.scale.detach(),
                zero_point_float=(
                    None if self.quantizer.zero_point_float is None else self.quantizer.zero_point_float.detach()
                ),
                use_ste=False,
            )
        # The transformed copy has served both the packed qparams and the
        # quantized plane; release it before the inverse rotation allocates the
        # returned pseudo weight so the two full-size planes do not overlap.
        del transformed

        theta = self.theta.detach().masked_fill(self.theta_mask, 0)
        # Export the exact bounded inverse scales that runtime input rotation
        # multiplies into activations.
        runtime_channel_scales = self._safe_channel_scales(use_ste=False).detach().reciprocal()
        pseudo_weight = _apply_inverse_rotation(
            quantized,
            self.pairs,
            self.theta.detach(),
            group_size=self.group_size,
            fused_rotation=self.fused_rotation,
        )
        if pseudo_weight.data_ptr() == quantized.data_ptr():
            # An empty rotation schedule returns its input unchanged; the
            # caller needs both the quantized and the scaled pseudo weight.
            pseudo_weight = pseudo_weight * runtime_channel_scales
        else:
            pseudo_weight.mul_(runtime_channel_scales)
        return quantized, pack_scales, pack_zeros, theta, runtime_channel_scales, pseudo_weight

    def export_pack_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export runtime tensors that should match the pseudo-quantized layer exactly."""
        quantized, pack_scales, pack_zeros, theta, runtime_channel_scales, _pseudo_weight = (
            self._export_runtime_state()
        )
        return quantized, pack_scales, pack_zeros, theta, runtime_channel_scales


@dataclass
class ParoOptimizationResult:
    """All tensors and diagnostics produced by one Paro layer optimization run."""

    pseudo_weight: torch.Tensor
    pack_weight: torch.Tensor
    q_scales: torch.Tensor
    q_zeros: torch.Tensor
    pairs: torch.Tensor
    theta: torch.Tensor
    channel_scales: torch.Tensor
    train_loss: float
    val_loss: float
    used_identity: bool


def _chunk_rows(rows: torch.Tensor, batch_size: int) -> Iterable[torch.Tensor]:
    """Yield contiguous mini-batches from flattened calibration activations."""
    for start in range(0, rows.shape[0], batch_size):
        yield rows[start : start + batch_size]


@contextmanager
def _activate_stage_params(
    model: nn.Module,
    param_groups: Sequence[dict[str, object]],
) -> Iterable[None]:
    """Temporarily disable gradients for parameters that are inactive in the current stage."""
    active_param_ids = {
        id(param)
        for param_group in param_groups
        for param in param_group.get("params", [])
        if isinstance(param, nn.Parameter)
    }
    original_flags = [(param, param.requires_grad) for param in model.parameters()]
    for param, was_enabled in original_flags:
        should_enable = id(param) in active_param_ids
        if was_enabled != should_enable:
            param.requires_grad_(should_enable)
    try:
        yield
    finally:
        for param, was_enabled in original_flags:
            if param.requires_grad != was_enabled:
                param.requires_grad_(was_enabled)


def _evaluate_model(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    use_amp: bool = False,
) -> float:
    """Measure replay error for early stopping and stage selection."""
    if inputs.numel() == 0:
        return 0.0
    with torch.no_grad():
        autocast_ctx = torch.amp.autocast("cuda") if use_amp and inputs.device.type == "cuda" else nullcontext()
        with autocast_ctx:
            preds = model(inputs)
            loss = F.smooth_l1_loss(preds, targets)
        return float(loss.item())


def _fold_epoch_loss(
    accumulator: Optional[torch.Tensor],
    loss: torch.Tensor,
) -> torch.Tensor:
    """Fold one optimizer-step loss into the running epoch total without a device sync.

    ``epoch_loss += float(loss.item())`` reads the loss back to the host on every
    optimizer step, and a scalar read on CUDA synchronizes the stream. Paro
    runs one optimizer step per calibration batch and every stage is launch-bound,
    so that sync costs more than the kernels it waits on and stops the host from
    running ahead of the device. Keeping the running total on the device as an
    fp64 scalar and reading it once per epoch removes the per-step sync.

    The accumulation is fp64 over the exact fp32 step losses, folded in the same
    order the host used to fold them, so the epoch mean that reaches the result
    metadata is bitwise identical to the per-step host sum it replaces.

    The fold itself is in-place once the accumulator exists: ``accumulator + step``
    materializes the fp32-to-fp64 cast and the add as two kernels per optimizer
    step, while ``add_`` promotes the incoming step loss to the accumulator's
    dtype inside a single kernel. The accumulator is private to the stage loop and
    the first fold allocates with ``copy=True`` so it can never alias the live
    loss, which makes the in-place write invisible to every caller.

    MPS has no float64, so there the fp64 total lives on the host and each step
    loss is copied to it. The fold is the same binary64 sum; CUDA and CPU keep
    the device-side accumulator.
    """
    step_loss = loss.detach()
    if accumulator is None:
        if step_loss.device.type == "mps":
            # Two steps: the MPS copy path rejects a direct device+dtype change to float64.
            return step_loss.to(device="cpu").to(dtype=torch.float64)
        return step_loss.to(torch.float64, copy=True)
    accumulator.add_(step_loss.to(device=accumulator.device))
    return accumulator


_SCALAR_BACKWARD_SEEDS: dict[tuple[object, ...], torch.Tensor] = {}


def _scalar_backward_seed(loss: torch.Tensor) -> Optional[torch.Tensor]:
    """Return a reusable unit seed for a one-element loss backward, or ``None``.

    ``torch.autograd.backward`` seeds an implicit-gradient call with
    ``torch.ones_like`` of the output, so every optimizer step spends one fill
    launch on a single element before any real gradient work starts. Paro
    runs one optimizer step per calibration batch over two stages per layer and
    every stage is launch-bound on MI350X, so that seed is worth caching.

    The seed is only ever read: the engine hands it to the first backward node as
    ``grad_output``, and no backward in this pipeline writes into its incoming
    gradient. One tensor per (device, dtype, shape) therefore serves every step,
    and keying the cache on those three keeps a stage that switches device or
    dtype from reusing a seed of the wrong kind.

    Anything that is not a real tensor -- a duck-typed scaler double, for
    instance -- is left to its own ``backward``.
    """
    if not isinstance(loss, torch.Tensor) or not loss.requires_grad or loss.numel() != 1:
        return None
    key = (loss.device, loss.dtype, tuple(loss.shape))
    seed = _SCALAR_BACKWARD_SEEDS.get(key)
    if seed is None:
        seed = torch.ones_like(loss)
        _SCALAR_BACKWARD_SEEDS[key] = seed
    return seed


def _backward_scalar_loss(loss: torch.Tensor) -> None:
    """Run the backward of a one-element loss without materialising a fresh seed.

    ``loss.backward()`` stays the fallback for every case the cache cannot serve
    -- non-scalar losses, frozen graphs, or a loss that does not require grad --
    so the call site keeps the exact semantics of the call it replaces while the
    steady state saves one fill launch per optimizer step.
    """
    seed = _scalar_backward_seed(loss)
    if seed is None:
        loss.backward()
        return
    torch.autograd.backward(loss, seed)


def _normalize_optimizer_param_groups(
    param_groups: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    normalized_groups: list[dict[str, object]] = []
    for param_group in param_groups:
        params = [
            param for param in param_group.get("params", []) if isinstance(param, nn.Parameter) and param.requires_grad
        ]
        if not params:
            continue
        betas_obj = tuple(float(beta) for beta in param_group.get("betas", (0.9, 0.95)))
        normalized_groups.append(
            {
                "params": params,
                "lr": float(param_group["lr"]),
                "weight_decay": float(param_group.get("weight_decay", 0.01)),
                "betas": (betas_obj[0], betas_obj[1]),
                "eps": float(param_group.get("eps", 1e-10)),
                "amsgrad": bool(param_group.get("amsgrad", False)),
                "momentum": float(param_group.get("momentum", 0.0)),
                "dampening": float(param_group.get("dampening", 0.0)),
                "nesterov": bool(param_group.get("nesterov", False)),
            }
        )
    return _merge_identical_optimizer_param_groups(normalized_groups)


def _merge_identical_optimizer_param_groups(
    normalized_groups: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Fold param groups that agree on every hyperparameter into one group.

    ``torch.optim.AdamW`` runs the fused CUDA step once per ``(device, dtype)``
    grouping of the tensor list it is handed, and each of those calls is
    surrounded by a per-call ``_foreach_add_``/``_foreach_sub_`` on the step
    counters. Those three launches are per *call*, not per tensor, so Paro's
    rotation stage -- which splits ``channel_scales_opt`` and ``theta`` into two
    groups that carry byte-identical hyperparameters because both train at
    ``rotation_lr`` -- pays three extra launches on every optimizer step for two
    one-tensor lists that one grouped call would already process independently.
    Paro runs one optimizer step per calibration batch per stage, and both
    stages are launch-bound, so the split is pure launch overhead.

    The fold is only applied when the groups agree on every value AdamW reads
    (``lr``, ``weight_decay``, ``betas``, ``eps``, ``amsgrad`` and the SGD
    fields) *and* on the exact set of ``(device, dtype)`` pairs their tensors
    resolve to. AdamW derives each tensor's update from its own group scalars
    and never mixes values across tensors in a list, so merging identical-scalar
    groups leaves every parameter update bitwise unchanged; keeping the device
    and dtype signature in the key means the number of fused calls, and their
    grouping, is unchanged for groups that would not have shared one.
    """
    merged: list[dict[str, object]] = []
    merged_index: dict[tuple[object, ...], int] = {}
    for group in normalized_groups:
        params = cast("list[nn.Parameter]", group["params"])
        key = (
            group["lr"],
            group["weight_decay"],
            group["betas"],
            group["eps"],
            group["amsgrad"],
            group["momentum"],
            group["dampening"],
            group["nesterov"],
            tuple(sorted({(param.device.type, str(param.dtype)) for param in params})),
        )
        index = merged_index.get(key)
        if index is None:
            merged_index[key] = len(merged)
            merged.append(group)
            continue
        existing = cast("list[nn.Parameter]", merged[index]["params"])
        merged[index]["params"] = [*existing, *params]
    return merged


def _optimizer_param_groups_support_fused(
    normalized_groups: Sequence[dict[str, object]],
    *,
    device: torch.device,
) -> bool:
    return device.type == "cuda" and all(
        isinstance(param, nn.Parameter) and param.device.type == "cuda" and torch.is_floating_point(param)
        for group in normalized_groups
        for param in group.get("params", [])
    )


def _optimizer_lr_value(
    lr: float,
    *,
    device: torch.device,
    graph_capture: bool,
) -> float | torch.Tensor:
    if not graph_capture:
        return float(lr)
    return torch.tensor(float(lr), device=device, dtype=torch.float32)


def _set_optimizer_group_lr(param_group: dict[str, object], value: float) -> None:
    current = param_group.get("lr")
    if isinstance(current, torch.Tensor):
        current.fill_(float(value))
        param_group["lr"] = current
        return
    param_group["lr"] = float(value)


def _cosine_decay_lr(optimizer: torch.optim.Optimizer, base_lrs: Sequence[float], step: int, total_steps: int) -> None:
    """Decay every group's LR on a cosine from its base LR to 1/20 of it over ``total_steps``."""
    cosine_ratio = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        _set_optimizer_group_lr(group, (base_lr / 20.0) + ((base_lr - (base_lr / 20.0)) * cosine_ratio))


def _scaled_train_step(
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loss: torch.Tensor,
    epoch_loss: Optional[torch.Tensor],
    *,
    base_lrs: Sequence[float],
    step: int,
    total_steps: int,
    angle_modules: Iterable[nn.Module],
) -> torch.Tensor:
    """Run one GradScaler optimizer step, decay the LR, reset masked angles, and fold ``loss`` into ``epoch_loss``.

    Opens no autocast scope: each stage loop keeps its own around the forward.
    """
    _backward_scalar_loss(scaler.scale(loss))
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    _cosine_decay_lr(optimizer, base_lrs, step, total_steps)
    for module in angle_modules:
        module.reset_masked_angles()
    return _fold_epoch_loss(epoch_loss, loss)


def build_paro_optimizer(
    normalized_groups: Sequence[dict[str, object]],
    *,
    device: torch.device,
    optimizer_name: str,
    graph_capture: bool = False,
) -> torch.optim.Optimizer:
    normalized_name = _normalize_opt_optimizer(optimizer_name)
    use_fused = normalized_name in {"adamw", "adam", "sgd"} and _optimizer_param_groups_support_fused(
        normalized_groups,
        device=device,
    )

    def _base_groups() -> list[dict[str, object]]:
        groups: list[dict[str, object]] = []
        for group in normalized_groups:
            groups.append(
                {
                    "params": group["params"],
                    "lr": _optimizer_lr_value(float(group.get("lr", 0.0)), device=device, graph_capture=graph_capture),
                    "weight_decay": float(group.get("weight_decay", 0.01)),
                }
            )
        return groups

    if normalized_name in {"adamw", "adam"}:
        groups = _base_groups()
        for built_group, source_group in zip(groups, normalized_groups):
            betas_obj = tuple(float(beta) for beta in source_group.get("betas", (0.9, 0.95)))
            built_group["betas"] = (betas_obj[0], betas_obj[1])
            built_group["eps"] = float(source_group.get("eps", 1e-10))
            built_group["amsgrad"] = bool(source_group.get("amsgrad", False))

        optimizer_cls = torch.optim.AdamW if normalized_name == "adamw" else torch.optim.Adam
        optimizer_kwargs: dict[str, object] = {}
        if graph_capture:
            optimizer_kwargs["capturable"] = True
        if use_fused:
            optimizer_kwargs["fused"] = True
        try:
            return optimizer_cls(groups, **optimizer_kwargs)
        except (RuntimeError, TypeError, ValueError):
            if use_fused:
                optimizer_kwargs.pop("fused", None)
                return optimizer_cls(groups, **optimizer_kwargs)
            raise

    if normalized_name == "sgd":
        groups = _base_groups()
        for built_group, source_group in zip(groups, normalized_groups):
            built_group["momentum"] = float(source_group.get("momentum", 0.0))
            built_group["dampening"] = float(source_group.get("dampening", 0.0))
            built_group["nesterov"] = bool(source_group.get("nesterov", False))

        optimizer_kwargs = {"fused": True} if use_fused else {}
        try:
            return torch.optim.SGD(groups, **optimizer_kwargs)
        except (RuntimeError, TypeError, ValueError):
            if use_fused:
                return torch.optim.SGD(groups)
            raise

    raise AssertionError(f"Unhandled Paro optimizer `{normalized_name}`.")


def _resolve_stage_use_amp(inputs_train: torch.Tensor, use_amp: Optional[bool]) -> bool:
    """Resolve the requested AMP mode against the stage device.

    ``None`` means auto: ROCm hosts skip AMP because the autocast overhead was
    measured slower (and no more accurate) than the plain path on MI355X
    (gfx950), while other CUDA hosts keep the historical AMP default.  The
    decision comes from ``gptqmodel.utils.rocm.rocm_amp_disabled`` so that a
    future RDNA4 measurement can flip it in one place; RDNA4 currently keeps AMP
    off pending a real gfx120* measurement.
    """
    device = getattr(inputs_train, "device", None)
    on_cuda = getattr(device, "type", None) == "cuda"
    if use_amp is None:
        return on_cuda and not rocm_amp_disabled(device, is_rocm=IS_ROCM)
    return bool(use_amp) and on_cuda


def _run_stage_gptqmodel_impl(
    *,
    model: nn.Module,
    inputs_train: torch.Tensor,
    targets_train: torch.Tensor,
    inputs_val: torch.Tensor,
    targets_val: torch.Tensor,
    param_groups: Sequence[dict[str, object]],
    epochs: int,
    batch_size: int,
    optimizer_name: str,
    gradient_checkpointing: bool = False,
    best_state_dtype: Optional[str | torch.dtype] = "fp32",
    use_amp: Optional[bool] = None,
) -> tuple[float, float]:
    """Run one optimization stage with validation-based best-state selection."""
    normalized_groups = _normalize_optimizer_param_groups(param_groups)

    use_amp = _resolve_stage_use_amp(inputs_train, use_amp)
    if epochs <= 0 or not normalized_groups:
        train_loss = _evaluate_model(model, inputs_train, targets_train, use_amp=use_amp)
        val_loss = _evaluate_model(model, inputs_val, targets_val, use_amp=use_amp)
        return train_loss, val_loss

    optimizer = build_paro_optimizer(
        normalized_groups,
        device=inputs_train.device,
        optimizer_name=optimizer_name,
        graph_capture=False,
    )
    steps_per_epoch = max(1, math.ceil(max(1, inputs_train.shape[0]) / max(1, batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)
    base_lrs = [float(group["lr"]) for group in normalized_groups]
    scaler = torch.amp.GradScaler(enabled=use_amp)
    global_step = 0
    best_state_snapshot_dtype = _resolve_best_state_snapshot_dtype(
        best_state_dtype=best_state_dtype, device=inputs_train.device
    )

    active_names = _active_param_names(model, normalized_groups)
    best_state = _snapshot_active_state(model, active_names, target_dtype=best_state_snapshot_dtype)
    best_val_loss = float("inf")
    # The first epoch assigns `last_train_loss` before anything reads it, so
    # seeding it with an evaluation only buys a full forward pass plus a device
    # sync that no caller can observe.
    last_train_loss = 0.0

    for _epoch in range(epochs):
        epoch_loss: Optional[torch.Tensor] = None
        batch_count = 0

        for input_batch, target_batch in zip(
            _chunk_rows(inputs_train, batch_size), _chunk_rows(targets_train, batch_size)
        ):
            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with autocast_ctx:
                preds = _checkpointed_forward(model, input_batch, enabled=gradient_checkpointing)
                loss = F.smooth_l1_loss(preds, target_batch)
            _backward_scalar_loss(scaler.scale(loss))
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            _cosine_decay_lr(optimizer, base_lrs, global_step, total_steps)

            model.reset_masked_angles()
            epoch_loss = _fold_epoch_loss(epoch_loss, loss)
            batch_count += 1

        last_train_loss = 0.0 if epoch_loss is None else float(epoch_loss.item()) / max(1, batch_count)
        val_loss = _evaluate_model(model, inputs_val, targets_val, use_amp=use_amp)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _update_active_snapshot(model, best_state)

    _restore_active_snapshot(model, best_state)
    model.reset_masked_angles()
    return last_train_loss, best_val_loss


def _should_use_paro_stage_cudagraph(
    model: nn.Module,
    *,
    inputs_train: torch.Tensor,
    batch_size: int,
    stage_cudagraph: Optional[bool] = None,
) -> bool:
    """Use CUDA graphs only for real CUDA tensor stages where launch overhead is worth amortizing.

    ROCm hosts are excluded unconditionally. The captured train step runs a
    hipBLASLt GEMM, and hipBLASLt rejects work issued while a stream is
    capturing ("operation not permitted when stream is capturing"). That raise
    lands inside the shared cuBLASLt handle pool, where it deadlocks on the
    pool mutex instead of surfacing as an exception, so the eager fallback in
    ``_run_stage_gptqmodel`` never gets a chance to run and the whole
    quantization hangs. There is no eager/ROCm path to fall back to from a
    deadlock, so the capture is skipped before it starts.
    """
    if stage_cudagraph is None:
        stage_cudagraph = True
    if not bool(stage_cudagraph):
        return False
    if IS_ROCM:
        return False
    if not isinstance(inputs_train, torch.Tensor):
        return False
    if inputs_train.device.type != "cuda":
        return False
    if not bool(getattr(model, "fused_rotation", False)):
        return False
    return inputs_train.shape[0] >= max(1, int(batch_size))


def _run_stage_gptqmodel_cudagraph(
    *,
    model: nn.Module,
    inputs_train: torch.Tensor,
    targets_train: torch.Tensor,
    inputs_val: torch.Tensor,
    targets_val: torch.Tensor,
    param_groups: Sequence[dict[str, object]],
    epochs: int,
    batch_size: int,
    optimizer_name: str,
    best_state_dtype: Optional[str | torch.dtype] = "fp32",
) -> tuple[float, float]:
    """Replay fixed-size CUDA mini-batches through one captured train-step graph with eager tail fallback."""
    normalized_groups = _normalize_optimizer_param_groups(param_groups)

    if epochs <= 0 or not normalized_groups:
        train_loss = _evaluate_model(model, inputs_train, targets_train, use_amp=False)
        val_loss = _evaluate_model(model, inputs_val, targets_val, use_amp=False)
        return train_loss, val_loss

    optimizer = build_paro_optimizer(
        normalized_groups,
        device=inputs_train.device,
        optimizer_name=optimizer_name,
        graph_capture=True,
    )
    steps_per_epoch = max(1, math.ceil(max(1, inputs_train.shape[0]) / max(1, batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)
    base_lrs = [float(group["lr"]) for group in normalized_groups]
    global_step = 0
    best_state_snapshot_dtype = _resolve_best_state_snapshot_dtype(
        best_state_dtype=best_state_dtype, device=inputs_train.device
    )

    active_names = _active_param_names(model, normalized_groups)
    best_state = _snapshot_active_state(model, active_names, target_dtype=best_state_snapshot_dtype)
    best_val_loss = float("inf")
    # Overwritten by the first epoch before any read; see `_run_stage_gptqmodel_impl`.
    last_train_loss = 0.0

    static_input = torch.empty(
        (batch_size, inputs_train.shape[1]),
        device=inputs_train.device,
        dtype=inputs_train.dtype,
    )
    static_target = torch.empty(
        (batch_size, targets_train.shape[1]),
        device=targets_train.device,
        dtype=targets_train.dtype,
    )

    warmup_stream = torch.cuda.Stream(device=inputs_train.device)
    warmup_stream.wait_stream(torch.cuda.current_stream(inputs_train.device))
    with torch.cuda.stream(warmup_stream):
        warm_input = inputs_train[:batch_size]
        warm_target = targets_train[:batch_size]
        for _ in range(3):
            static_input.copy_(warm_input)
            static_target.copy_(warm_target)
            optimizer.zero_grad(set_to_none=True)
            preds = model(static_input)
            loss = F.smooth_l1_loss(preds, static_target)
            _backward_scalar_loss(loss)
            optimizer.step()
            model.reset_masked_angles()
            del preds, loss

    torch.cuda.current_stream(inputs_train.device).wait_stream(warmup_stream)
    torch.cuda.synchronize(inputs_train.device)

    graph = torch.cuda.CUDAGraph()
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.graph(graph):
        preds = model(static_input)
        static_loss = F.smooth_l1_loss(preds, static_target)
        static_loss.backward()
        optimizer.step()
        model.reset_masked_angles()

    for _epoch in range(epochs):
        epoch_loss: Optional[torch.Tensor] = None
        batch_count = 0

        for input_batch, target_batch in zip(
            _chunk_rows(inputs_train, batch_size), _chunk_rows(targets_train, batch_size)
        ):
            global_step += 1
            _cosine_decay_lr(optimizer, base_lrs, global_step, total_steps)

            if input_batch.shape[0] == batch_size:
                static_input.copy_(input_batch)
                static_target.copy_(target_batch)
                graph.replay()
                epoch_loss = _fold_epoch_loss(epoch_loss, static_loss)
            else:
                optimizer.zero_grad(set_to_none=True)
                preds = model(input_batch)
                loss = F.smooth_l1_loss(preds, target_batch)
                _backward_scalar_loss(loss)
                optimizer.step()
                model.reset_masked_angles()
                epoch_loss = _fold_epoch_loss(epoch_loss, loss)

            batch_count += 1

        last_train_loss = 0.0 if epoch_loss is None else float(epoch_loss.item()) / max(1, batch_count)
        val_loss = _evaluate_model(model, inputs_val, targets_val, use_amp=False)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _update_active_snapshot(model, best_state)

    _restore_active_snapshot(model, best_state)
    model.reset_masked_angles()
    return last_train_loss, best_val_loss


def _run_stage_gptqmodel(
    *,
    model: nn.Module,
    inputs_train: torch.Tensor,
    targets_train: torch.Tensor,
    inputs_val: torch.Tensor,
    targets_val: torch.Tensor,
    param_groups: Sequence[dict[str, object]],
    epochs: int,
    batch_size: int,
    stage_cudagraph: Optional[bool] = None,
    optimizer_name: str = "adamw",
    gradient_checkpointing: bool = False,
    best_state_dtype: Optional[str | torch.dtype] = "fp32",
    use_amp: Optional[bool] = None,
) -> tuple[float, float]:
    """Run the fast stage, preferring CUDA-graph replay on fused CUDA paths and falling back to eager.

    ``use_amp=None`` keeps the historical CUDA-only AMP default. The captured
    CUDA-graph path itself always replays in fp32.
    """
    if not _should_use_paro_stage_cudagraph(
        model,
        inputs_train=inputs_train,
        batch_size=batch_size,
        stage_cudagraph=False if gradient_checkpointing else stage_cudagraph,
    ):
        return _run_stage_gptqmodel_impl(
            model=model,
            inputs_train=inputs_train,
            targets_train=targets_train,
            inputs_val=inputs_val,
            targets_val=targets_val,
            param_groups=param_groups,
            epochs=epochs,
            batch_size=batch_size,
            optimizer_name=optimizer_name,
            gradient_checkpointing=gradient_checkpointing,
            best_state_dtype=best_state_dtype,
            use_amp=use_amp,
        )

    initial_state = _snapshot_active_state(model, _active_param_names(model, param_groups))

    try:
        return _run_stage_gptqmodel_cudagraph(
            model=model,
            inputs_train=inputs_train,
            targets_train=targets_train,
            inputs_val=inputs_val,
            targets_val=targets_val,
            param_groups=param_groups,
            epochs=epochs,
            batch_size=batch_size,
            optimizer_name=optimizer_name,
            best_state_dtype=best_state_dtype,
        )
    except Exception:
        _restore_active_snapshot(model, initial_state)
        if hasattr(model, "reset_masked_angles"):
            model.reset_masked_angles()
        return _run_stage_gptqmodel_impl(
            model=model,
            inputs_train=inputs_train,
            targets_train=targets_train,
            inputs_val=inputs_val,
            targets_val=targets_val,
            param_groups=param_groups,
            epochs=epochs,
            batch_size=batch_size,
            optimizer_name=optimizer_name,
            gradient_checkpointing=gradient_checkpointing,
            best_state_dtype=best_state_dtype,
            use_amp=use_amp,
        )


def _run_stage_reference(
    *,
    model: nn.Module,
    inputs_train: torch.Tensor,
    targets_train: torch.Tensor,
    inputs_val: torch.Tensor,
    targets_val: torch.Tensor,
    param_groups: Sequence[dict[str, object]],
    epochs: int,
    batch_size: int,
    optimizer_name: str,
    gradient_checkpointing: bool = False,
    best_state_dtype: Optional[str | torch.dtype] = "fp32",
    use_amp: Optional[bool] = None,
) -> tuple[float, float]:
    """Official-parity stage runner: AMP + GradScaler + cosine LR update."""
    normalized_groups = _normalize_optimizer_param_groups(param_groups)

    use_amp = _resolve_stage_use_amp(inputs_train, use_amp)
    if epochs <= 0 or not normalized_groups:
        train_loss = _evaluate_model(model, inputs_train, targets_train, use_amp=use_amp)
        val_loss = _evaluate_model(model, inputs_val, targets_val, use_amp=use_amp)
        return train_loss, val_loss

    optimizer = build_paro_optimizer(
        normalized_groups,
        device=inputs_train.device,
        optimizer_name=optimizer_name,
        graph_capture=False,
    )
    steps_per_epoch = max(1, math.ceil(max(1, inputs_train.shape[0]) / max(1, batch_size)))
    total_steps = max(1, epochs * steps_per_epoch)
    base_lrs = [float(group["lr"]) for group in normalized_groups]
    scaler = torch.amp.GradScaler(enabled=use_amp)
    global_step = 0
    best_state_snapshot_dtype = _resolve_best_state_snapshot_dtype(
        best_state_dtype=best_state_dtype, device=inputs_train.device
    )

    active_names = _active_param_names(model, normalized_groups)
    best_state = _snapshot_active_state(model, active_names, target_dtype=best_state_snapshot_dtype)
    best_val_loss = _evaluate_model(model, inputs_val, targets_val, use_amp=use_amp)
    # Overwritten by the first epoch before any read; see `_run_stage_gptqmodel_impl`.
    last_train_loss = 0.0

    for _ in range(epochs):
        epoch_loss: Optional[torch.Tensor] = None
        batch_count = 0
        optimizer.zero_grad(set_to_none=True)

        for input_batch, target_batch in zip(
            _chunk_rows(inputs_train, batch_size), _chunk_rows(targets_train, batch_size)
        ):
            autocast_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with autocast_ctx:
                preds = _checkpointed_forward(model, input_batch, enabled=gradient_checkpointing)
                loss = F.smooth_l1_loss(preds, target_batch)
            global_step += 1
            epoch_loss = _scaled_train_step(
                optimizer,
                scaler,
                loss,
                epoch_loss,
                base_lrs=base_lrs,
                step=global_step,
                total_steps=total_steps,
                angle_modules=(model,),
            )
            batch_count += 1

        last_train_loss = 0.0 if epoch_loss is None else float(epoch_loss.item()) / max(1, batch_count)
        val_loss = _evaluate_model(model, inputs_val, targets_val, use_amp=use_amp)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _update_active_snapshot(model, best_state)

    _restore_active_snapshot(model, best_state)
    model.reset_masked_angles()
    return last_train_loss, best_val_loss


def _run_stage(
    *,
    model: nn.Module,
    inputs_train: torch.Tensor,
    targets_train: torch.Tensor,
    inputs_val: torch.Tensor,
    targets_val: torch.Tensor,
    param_groups: Sequence[dict[str, object]],
    epochs: int,
    batch_size: int,
    stage_impl: str,
    stage_cudagraph: Optional[bool] = None,
    optimizer_name: str = "adamw",
    gradient_checkpointing: bool = False,
    best_state_dtype: Optional[str | torch.dtype] = "fp32",
    use_amp: Optional[bool] = None,
) -> tuple[float, float]:
    impl = _normalize_opt_impl(stage_impl, field="stage_impl")
    with _activate_stage_params(model, param_groups):
        if impl == "reference":
            return _run_stage_reference(
                model=model,
                inputs_train=inputs_train,
                targets_train=targets_train,
                inputs_val=inputs_val,
                targets_val=targets_val,
                param_groups=param_groups,
                epochs=epochs,
                batch_size=batch_size,
                optimizer_name=optimizer_name,
                gradient_checkpointing=gradient_checkpointing,
                best_state_dtype=best_state_dtype,
                use_amp=use_amp,
            )
        return _run_stage_gptqmodel(
            model=model,
            inputs_train=inputs_train,
            targets_train=targets_train,
            inputs_val=inputs_val,
            targets_val=targets_val,
            param_groups=param_groups,
            epochs=epochs,
            batch_size=batch_size,
            stage_cudagraph=stage_cudagraph,
            optimizer_name=optimizer_name,
            gradient_checkpointing=gradient_checkpointing,
            best_state_dtype=best_state_dtype,
            use_amp=use_amp,
        )


def _result_from_model(
    model: _ParoOptimLinear,
    *,
    train_loss: float,
    val_loss: float,
    used_identity: bool,
) -> ParoOptimizationResult:
    """Export one optimized linear replay module into the runtime tensor contract."""
    pack_weight, q_scales, q_zeros, theta, channel_scales, pseudo_weight = model._export_runtime_state()
    return ParoOptimizationResult(
        pseudo_weight=pseudo_weight.detach(),
        pack_weight=pack_weight.detach(),
        q_scales=q_scales.detach(),
        q_zeros=q_zeros.detach(),
        pairs=model.pairs.detach(),
        theta=theta.detach(),
        channel_scales=channel_scales.detach(),
        train_loss=float(train_loss),
        val_loss=float(val_loss),
        used_identity=used_identity,
    )


def _identity_result(
    *,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    bits: int,
    group_size: int,
    quantizer_sym: bool,
    krot: int,
) -> ParoOptimizationResult:
    """Return the no-optimization fallback used when calibration activations are missing."""
    del bias
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=weight.shape[1],
        group_size=group_size,
        krot=krot,
        device=weight.device,
        dtype=weight.dtype,
    )
    quantizer = GroupLinearQuantizer(
        weight,
        bits=bits,
        group_size=_normalize_group_size(group_size, weight.shape[1]),
        sym=quantizer_sym,
    )
    q_scales, q_zeros = quantizer.pack_params(weight)
    pack_weight = pseudo_quantize_dequant(
        weight,
        bits=bits,
        group_size=_normalize_group_size(group_size, weight.shape[1]),
        sym=quantizer_sym,
        scale=quantizer.scale.detach(),
        zero_point_float=None if quantizer.zero_point_float is None else quantizer.zero_point_float.detach(),
        use_ste=False,
    )
    return ParoOptimizationResult(
        pseudo_weight=pack_weight.detach(),
        pack_weight=pack_weight.detach(),
        q_scales=q_scales.detach(),
        q_zeros=q_zeros.detach(),
        pairs=pairs.detach(),
        theta=theta.detach(),
        channel_scales=channel_scales.detach(),
        train_loss=0.0,
        val_loss=0.0,
        used_identity=True,
    )


def identity_paro_result(
    *,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    bits: int,
    group_size: int,
    sym: bool,
    krot: int,
    quantizer_impl: Literal["fast", "reference"] = "fast",
) -> ParoOptimizationResult:
    """Return the data-independent (identity rotation + RTN) Paro result.

    This is the fallback used when calibration activations are missing and when
    a module received fewer rows than ``Fallback.threshold`` allows (#5510).
    """
    _require_paro_sym(sym)
    if weight.dim() != 2:
        raise ValueError(f"Paro optimization expects rank-2 weights, got {tuple(weight.shape)}.")
    return _identity_result(
        weight=weight,
        bias=bias,
        bits=bits,
        group_size=_normalize_group_size(group_size, weight.shape[1]),
        quantizer_sym=_quantizer_sym_for_impl(sym, quantizer_impl),
        krot=krot,
    )


def optimize_paro_linear(
    *,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    inputs: torch.Tensor,
    bits: int,
    group_size: int,
    sym: bool,
    krot: int,
    pair_ratio: float,
    train_rows: int,
    val_rows: int,
    batch_size: int,
    rotation_epochs: int,
    finetune_epochs: int,
    rotation_lr: float,
    weight_lr: float,
    quantizer_lr: float,
    seed: int,
    optimizer_name: str = "adamw",
    optimizer_weight_decay: float = 0.01,
    optimizer_betas: tuple[float, float] = (0.9, 0.95),
    optimizer_eps: float = 1e-10,
    optimizer_amsgrad: bool = False,
    sgd_momentum: float = 0.0,
    sgd_dampening: float = 0.0,
    sgd_nesterov: bool = False,
    fused_rotation: Optional[bool] = None,
    stage_cudagraph: Optional[bool] = None,
    stage_impl: Literal["fast", "reference"] = "fast",
    pair_impl: Literal["fast", "reference"] = "fast",
    quantizer_impl: Literal["fast", "reference"] = "fast",
    gradient_checkpointing: bool = False,
    best_state_dtype: Optional[str | torch.dtype] = "fp32",
    use_amp: Optional[bool] = None,
    scale_clamp_min: float = PARO_OPT_SCALE_CLAMP_MIN_DEFAULT,
    scale_clamp_max: float = PARO_OPT_SCALE_CLAMP_MAX_DEFAULT,
) -> ParoOptimizationResult:
    """Optimize one linear layer following the paper's two-stage PTQ schedule."""
    _require_paro_sym(sym)
    if weight.dim() != 2:
        raise ValueError(f"Paro optimization expects rank-2 weights, got {tuple(weight.shape)}.")

    normalized_group_size = _normalize_group_size(group_size, weight.shape[1])
    quantizer_sym = _quantizer_sym_for_impl(sym, quantizer_impl)
    normalized_optimizer_name = _normalize_opt_optimizer(optimizer_name)
    normalized_optimizer_betas = (float(optimizer_betas[0]), float(optimizer_betas[1]))
    rows = _sample_activation_rows(inputs, max_rows=max(1, int(train_rows) + int(val_rows)))
    if rows.numel() == 0:
        return identity_paro_result(
            weight=weight,
            bias=bias,
            bits=bits,
            group_size=group_size,
            sym=sym,
            krot=krot,
            quantizer_impl=quantizer_impl,
        )

    opt_device = weight.device
    opt_dtype = torch.float32
    weight_opt = weight.detach().to(device=opt_device, dtype=opt_dtype)
    bias_opt = None if bias is None else bias.detach().to(device=opt_device, dtype=opt_dtype)
    rows = rows.to(device=opt_device, dtype=opt_dtype)

    targets = F.linear(rows, weight_opt, bias_opt)
    train_count = min(rows.shape[0], max(1, int(train_rows)))
    val_count = min(max(1, int(val_rows)), max(1, rows.shape[0] - train_count))
    inputs_train = rows[:train_count]
    targets_train = targets[:train_count]
    inputs_val = rows[-val_count:]
    targets_val = targets[-val_count:]

    if inputs_train.numel() == 0 or targets_train.numel() == 0:
        raise ValueError("Paro optimization requires non-empty training activations.")

    normalized_pair_impl = _normalize_opt_impl(pair_impl, field="pair_impl")
    normalized_stage_impl = _normalize_opt_impl(stage_impl, field="stage_impl")
    _normalize_quantizer_impl(quantizer_impl)
    if normalized_pair_impl == "reference":
        pairs, theta_mask = build_random_rotation_buffers_reference(
            in_features=weight_opt.shape[1],
            group_size=normalized_group_size,
            krot=krot,
            pair_ratio=pair_ratio,
            seed=seed,
            device=opt_device,
        )
    else:
        pairs, theta_mask = build_random_rotation_buffers(
            in_features=weight_opt.shape[1],
            group_size=normalized_group_size,
            krot=krot,
            pair_ratio=pair_ratio,
            seed=seed,
            device=opt_device,
        )
    weight_aliases_input = weight_opt.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    model = _ParoOptimLinear(
        weight_opt,
        bias_opt,
        bits=bits,
        group_size=normalized_group_size,
        quantizer_sym=quantizer_sym,
        pairs=pairs,
        theta_mask=theta_mask,
        scale_clamp_min=scale_clamp_min,
        scale_clamp_max=scale_clamp_max,
        fused_rotation=fused_rotation,
        clone_weight=weight_aliases_input,
    ).to(device=opt_device, dtype=opt_dtype)
    del weight_opt, bias_opt
    model.reset_masked_angles()

    _run_stage(
        model=model,
        inputs_train=inputs_train,
        targets_train=targets_train,
        inputs_val=inputs_val,
        targets_val=targets_val,
        param_groups=[
            {
                "params": [model.channel_scales_opt],
                "lr": rotation_lr,
                "weight_decay": optimizer_weight_decay,
                "betas": normalized_optimizer_betas,
                "eps": optimizer_eps,
                "amsgrad": optimizer_amsgrad,
                "momentum": sgd_momentum,
                "dampening": sgd_dampening,
                "nesterov": sgd_nesterov,
            },
            {
                "params": [model.theta],
                "lr": rotation_lr,
                "weight_decay": optimizer_weight_decay,
                "betas": normalized_optimizer_betas,
                "eps": optimizer_eps,
                "amsgrad": optimizer_amsgrad,
                "momentum": sgd_momentum,
                "dampening": sgd_dampening,
                "nesterov": sgd_nesterov,
            },
        ],
        epochs=rotation_epochs,
        batch_size=batch_size,
        stage_impl=normalized_stage_impl,
        stage_cudagraph=stage_cudagraph,
        optimizer_name=normalized_optimizer_name,
        gradient_checkpointing=gradient_checkpointing,
        best_state_dtype=best_state_dtype,
        use_amp=use_amp,
    )

    model.init_quantizer()
    train_loss, val_loss = _run_stage(
        model=model,
        inputs_train=inputs_train,
        targets_train=targets_train,
        inputs_val=inputs_val,
        targets_val=targets_val,
        param_groups=[
            {
                "params": [model.weight],
                "lr": weight_lr,
                "weight_decay": optimizer_weight_decay,
                "betas": normalized_optimizer_betas,
                "eps": optimizer_eps,
                "amsgrad": optimizer_amsgrad,
                "momentum": sgd_momentum,
                "dampening": sgd_dampening,
                "nesterov": sgd_nesterov,
            },
            {
                "params": model.quantizer.optim_params(),
                "lr": quantizer_lr,
                "weight_decay": optimizer_weight_decay,
                "betas": normalized_optimizer_betas,
                "eps": optimizer_eps,
                "amsgrad": optimizer_amsgrad,
                "momentum": sgd_momentum,
                "dampening": sgd_dampening,
                "nesterov": sgd_nesterov,
            },
        ],
        epochs=finetune_epochs,
        batch_size=batch_size,
        stage_impl=normalized_stage_impl,
        stage_cudagraph=stage_cudagraph,
        optimizer_name=normalized_optimizer_name,
        gradient_checkpointing=gradient_checkpointing,
        best_state_dtype=best_state_dtype,
        use_amp=use_amp,
    )

    return _result_from_model(
        model,
        train_loss=train_loss,
        val_loss=val_loss,
        used_identity=False,
    )


__all__ = [
    "ParoOptimizationResult",
    "build_paro_optimizer",
    "build_random_rotation_buffers",
    "optimize_paro_linear",
    "pseudo_quantize_dequant",
]
