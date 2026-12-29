# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Clean-room SignRound weight-only quantizer (arXiv:2309.05516v5).

SignRound learns a per-weight rounding offset ``V`` and per-group clipping
multipliers ``alpha``/``beta`` by descending the sign of the reconstruction
loss gradient.  The exported integer codes, per-group FP16 scales and logical
zero points use the ordinary GPTQ_V2 affine layout, so inference needs no
training state and no new kernel.

This implementation trains each linear layer against its captured calibration
inputs.  It is the single-linear-layer specialization of the paper's block
objective: the block output error reduces to ``X (Wq - W)^T`` when the block
input and all other weights stay fixed.
"""

from __future__ import annotations

import contextlib
import math
import random
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.scale_storage import scale_storage_floor

from ..utils.device import get_device
from ..utils.fallback import should_use_fallback
from ..utils.p2p import safe_move_to
from ._ste import clamp_ste, round_ste
from .config import SignRoundConfig
from .device_order import ordered_partial_devices
from .gptq import GPTQ
from .quantizer import FitLimits, _finite_code_bounds


# Bounded scratch sizes for the calibration reservoir and the SignRound solver.
# The reservoir streams rows into CPU storage in bounded chunks; the solver
# targets 4M elements per chunk plane and caps the chunk count at 8 so small
# layers avoid per-chunk overhead while large layers stay bounded.
_RESERVOIR_CHUNK_ROWS = 256
_SOLVER_CHUNK_ELEMENTS = 4_000_000
_SOLVER_MAX_CHUNKS = 8
_ENERGY_CHUNK_ROWS = 512
_SIGN_BUFFER_DTYPE = torch.float16


@dataclass
class SignRoundResult:
    """Parameters and reconstruction produced by :func:`signround_train`."""

    quantized_weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    v: torch.Tensor
    max_scale: torch.Tensor
    min_scale: torch.Tensor
    codes: torch.Tensor
    best_loss: float
    best_step: int
    steps: int
    g_idx: torch.Tensor


def _group_count(columns: int, group_size: int) -> Tuple[int, int]:
    """Return ``(effective_group, group_count)`` for one input width."""

    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"SignRound group_size must be an integer, got {group_size!r}.")
    if columns < 1:
        raise ValueError("SignRound requires at least one input column.")
    if group_size == -1:
        return columns, 1
    if group_size <= 0:
        raise ValueError(f"SignRound group_size must be -1 or positive, got {group_size}.")
    effective = min(group_size, columns)
    return effective, (columns + effective - 1) // effective


def _pad_groups(tensor: torch.Tensor, group_size: int, columns: int) -> torch.Tensor:
    """Right-pad the input axis with zeros to a whole number of groups."""

    padded_columns = ((columns + group_size - 1) // group_size) * group_size
    if padded_columns == columns:
        return tensor
    pad = torch.zeros(
        (tensor.shape[0], padded_columns - columns),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat((tensor, pad), dim=1)


def _iter_flat_chunks(tensor: torch.Tensor, chunk_rows: int):
    """Yield the leading-axis rows of ``tensor`` in bounded chunks.

    The returned tensors have shape ``[rows, last_dim]``.  Contiguous inputs
    are flattened as a view; non-contiguous inputs are flattened per leading
    slice so the copy never exceeds one chunk.
    """

    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}.")
    last = tensor.shape[-1]
    if tensor.dim() == 1:
        yield tensor.reshape(1, last)
        return
    if tensor.is_contiguous():
        flat = tensor.reshape(-1, last)
        total = flat.shape[0]
        for start in range(0, total, chunk_rows):
            yield flat[start : start + chunk_rows]
        return
    if tensor.dim() == 2:
        for start in range(0, tensor.shape[0], chunk_rows):
            yield tensor[start : start + chunk_rows].reshape(-1, last)
        return
    outer_shape = tensor.shape[:-1]
    total_rows = _flat_row_count(tensor)
    for start in range(0, total_rows, chunk_rows):
        flat_indices = torch.arange(
            start, min(total_rows, start + chunk_rows), dtype=torch.long
        )
        coordinates = tuple(
            coordinate.to(device=tensor.device)
            for coordinate in torch.unravel_index(flat_indices, outer_shape)
        )
        yield tensor[coordinates]


def _flat_row_count(tensor: torch.Tensor) -> int:
    if tensor.dim() == 1:
        return 1
    rows = 1
    for size in tensor.shape[:-1]:
        rows *= size
    return rows


def _reservoir_storage_dtype(rows_dtype: torch.dtype, buffer_dtype: Optional[torch.dtype]) -> torch.dtype:
    """Pick a lossless CPU storage dtype for sampled calibration rows."""

    low_precision = rows_dtype in (torch.float16, torch.bfloat16)
    if buffer_dtype is None:
        return rows_dtype if low_precision else torch.float32
    if buffer_dtype == torch.float32 or not low_precision:
        return torch.float32
    if buffer_dtype == rows_dtype:
        return buffer_dtype
    return torch.float32


def _isfinite_in_chunks(tensor: torch.Tensor, work_dtype: torch.dtype) -> bool:
    """Check finiteness without materializing a full boolean plane."""

    finite = torch.ones((), dtype=torch.bool, device=tensor.device)
    for chunk in _iter_flat_chunks(tensor, _ENERGY_CHUNK_ROWS):
        if chunk.dtype != work_dtype:
            chunk = chunk.to(dtype=work_dtype)
        finite &= torch.isfinite(chunk).all()
    return bool(finite.item())


def _columns_any_in_chunks(tensor: torch.Tensor, work_dtype: torch.dtype, columns: int) -> torch.Tensor:
    """Return the per-column nonzero mask without widening the whole tensor."""

    any_columns = torch.zeros(columns, dtype=torch.bool, device=tensor.device)
    for chunk in _iter_flat_chunks(tensor, _ENERGY_CHUNK_ROWS):
        if chunk.dtype != work_dtype:
            chunk = chunk.to(dtype=work_dtype)
        any_columns |= chunk.any(dim=0)
    return any_columns


def _weight_chunk(
    source_weight: torch.Tensor,
    start: int,
    stop: int,
    work_dtype: torch.dtype,
    device: torch.device,
    dead_any: bool,
    dead_mask: torch.Tensor,
) -> torch.Tensor:
    """Cast one output-row slice of the weight and neutralize dead columns."""

    chunk = source_weight[start:stop].to(dtype=work_dtype, device=device)
    if dead_any:
        # The caller's FP32 weight may be returned unchanged by ``to``.
        if chunk.untyped_storage().data_ptr() == source_weight.untyped_storage().data_ptr():
            chunk = chunk.clone()
        chunk.masked_fill_(dead_mask.unsqueeze(0), 0.0)
    return chunk


def _signround_chunk_grads(
    weight_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    max_chunk: torch.Tensor,
    min_chunk: torch.Tensor,
    batch: torch.Tensor,
    score_rows: Optional[torch.Tensor],
    x_eval: Optional[torch.Tensor],
    *,
    bits: int,
    group_size: int,
    scale_dtype: torch.dtype,
    max_abs_value: Optional[float],
    denom_batch: float,
    denom_score: float,
    denom_x: float,
    sign_v_slice: torch.Tensor,
    sign_max_slice: torch.Tensor,
    sign_min_slice: torch.Tensor,
    compute_score: bool,
    compute_initial: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute one output-row chunk's loss and SignSGD directions."""

    dequant, _, _, _ = _decode_chunk(
        weight_chunk,
        v_chunk,
        max_chunk,
        min_chunk,
        bits=bits,
        group_size=group_size,
        scale_dtype=scale_dtype,
        max_abs_value=max_abs_value,
    )
    error = dequant - weight_chunk
    proj = batch @ error.T
    loss = proj.square().sum() / denom_batch
    score_value = None
    initial_value = None
    if compute_score or compute_initial:
        with torch.no_grad():
            detached_error = error.detach()
            if compute_score:
                score_value = (score_rows @ detached_error.T).square().sum() / denom_score
            if compute_initial:
                initial_value = (x_eval @ detached_error.T).square().sum() / denom_x
    grad_v, grad_max, grad_min = torch.autograd.grad(
        loss, (v_chunk, max_chunk, min_chunk), allow_unused=True
    )
    if grad_v is None:
        sign_v_slice.zero_()
    else:
        sign_v_slice.copy_(torch.sign(grad_v))
    if grad_max is None:
        sign_max_slice.zero_()
    else:
        sign_max_slice.copy_(torch.sign(grad_max))
    if grad_min is None:
        sign_min_slice.zero_()
    else:
        sign_min_slice.copy_(torch.sign(grad_min))
    return loss.detach(), score_value, initial_value


def _decode_chunk(
    weight_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    max_chunk: torch.Tensor,
    min_chunk: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    scale_dtype: torch.dtype,
    max_abs_value: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode one output-row chunk with the configured group grid."""

    return _signround_qdq(
        weight_chunk,
        v_chunk,
        max_chunk,
        min_chunk,
        bits=bits,
        group_size=group_size,
        scale_dtype=scale_dtype,
        max_abs_value=max_abs_value,
    )


def signround_qdq(
    weight: torch.Tensor,
    v: torch.Tensor,
    max_scale: torch.Tensor,
    min_scale: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    scale_dtype: torch.dtype = torch.float16,
    max_abs_value: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and dequantize a weight matrix with differentiable STE.

    ``max_scale`` and ``min_scale`` are the additive ``alpha - 1`` and
    ``beta - 1`` offsets used by the reference implementation; both live in
    ``[-1, 0]`` and are clamped before entering the forward.

    Returns ``(dequantized_weight, scale, zero, codes)`` where ``scale`` and
    ``zero`` have shape ``[out_features, groups]`` and ``codes`` has shape
    ``[out_features, in_features]`` in ``int32``.
    """

    dequantized, scale, zero, codes = _signround_qdq(
        weight, v, max_scale, min_scale, bits=bits, group_size=group_size,
        scale_dtype=scale_dtype, max_abs_value=max_abs_value,
    )
    return dequantized, scale, zero, codes.detach().to(torch.int32)


def _signround_qdq(
    weight: torch.Tensor,
    v: torch.Tensor,
    max_scale: torch.Tensor,
    min_scale: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    scale_dtype: torch.dtype,
    max_abs_value: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the differentiable group grid and floating-point codes."""
    if weight.dim() != 2:
        raise ValueError(f"SignRound expects a 2-D weight, got shape {tuple(weight.shape)}.")
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError(f"SignRound bits must be an integer in [2, 8], got {bits!r}.")
    rows, columns = weight.shape
    effective_group, groups = _group_count(columns, group_size)
    maxq = (1 << bits) - 1

    work_dtype = torch.float64 if weight.dtype is torch.float64 else torch.float32
    device = weight.device
    w = weight.to(dtype=work_dtype, device=device)
    v = v.to(dtype=work_dtype, device=device)
    if v.shape != w.shape:
        raise ValueError(
            f"SignRound rounding offset shape {tuple(v.shape)} must match weight {tuple(w.shape)}."
        )
    max_delta = max_scale.to(dtype=work_dtype, device=device)
    min_delta = min_scale.to(dtype=work_dtype, device=device)
    for name, delta in (("max_scale", max_delta), ("min_scale", min_delta)):
        if delta.shape != (rows, groups):
            raise ValueError(
                f"SignRound {name} shape {tuple(delta.shape)} must be {(rows, groups)}."
            )

    wg = _pad_groups(w, effective_group, columns).reshape(rows, groups, effective_group)
    vg = _pad_groups(v, effective_group, columns).reshape(rows, groups, effective_group)

    # The reference projects the increments outside autograd. Keep the gradient
    # at both endpoints so a projected update can move the increment inward.
    alpha = 1.0 + clamp_ste(max_delta, -1.0, 0.0)
    beta = 1.0 + clamp_ste(min_delta, -1.0, 0.0)

    zero = torch.zeros((), dtype=work_dtype, device=device)
    lower_bound = beta * torch.minimum(wg.amin(dim=-1), zero)
    upper_bound = alpha * torch.maximum(wg.amax(dim=-1), zero)
    empty_range = (lower_bound == 0) & (upper_bound == 0)
    lower_bound = torch.where(empty_range, torch.full_like(lower_bound, -1.0), lower_bound)
    upper_bound = torch.where(empty_range, torch.full_like(upper_bound, 1.0), upper_bound)

    max_code = float(maxq)
    scale_fp = ((upper_bound - lower_bound) / max_code).clamp(
        min=scale_storage_floor(scale_dtype), max=torch.finfo(scale_dtype).max,
    ).to(scale_dtype).to(work_dtype)
    zero_point = round_ste(-lower_bound / scale_fp).clamp(0.0, max_code)

    scale_group = scale_fp.unsqueeze(-1)
    zero_group = zero_point.unsqueeze(-1)
    rounded = round_ste(wg / scale_group + vg)
    lo, hi = _finite_code_bounds(scale_fp, zero_point, maxq, False, max_abs_value)
    if lo is None:
        codes_group = (rounded + zero_group).clamp(0.0, max_code)
    else:
        codes_group = (rounded + zero_group).clamp(min=lo.unsqueeze(-1), max=hi.unsqueeze(-1))
    dequant_group = scale_group * (codes_group - zero_group)
    dequantized = dequant_group.flatten(1)[:, :columns]
    codes = codes_group.flatten(1)[:, :columns]
    return dequantized, scale_fp, zero_point, codes


def signround_parameter_step(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    learning_rate: torch.Tensor | float,
) -> None:
    """Apply one in-place SignSGD update: ``p -= lr * sign(grad)``.

    Zero gradients leave the parameter untouched, matching ``sign(0) = 0``.
    """

    if parameter.shape != gradient.shape:
        raise ValueError("SignRound parameter and gradient shapes must match.")
    direction = torch.sign(gradient)
    parameter.add_(direction, alpha=-float(learning_rate))


def _reservoir_update(
    buffer: Optional[torch.Tensor],
    seen: int,
    rows: torch.Tensor,
    capacity: int,
    generator: random.Random,
) -> Tuple[torch.Tensor, int]:
    """Keep a deterministic uniform sample of rows up to ``capacity``."""

    last = rows.shape[-1]
    rows_detached = rows.detach()
    storage_dtype = _reservoir_storage_dtype(rows_detached.dtype, None if buffer is None else buffer.dtype)
    if rows_detached.numel() == 0:
        if buffer is None:
            return torch.empty((0, last), dtype=storage_dtype), seen
        return buffer, seen
    if buffer is None or buffer.numel() == 0:
        buffer = torch.empty((0, last), dtype=storage_dtype)
    elif buffer.dtype != storage_dtype:
        buffer = buffer.to(storage_dtype)

    total_seen = seen
    for chunk in _iter_flat_chunks(rows_detached, _RESERVOIR_CHUNK_ROWS):
        # Convert only one bounded chunk at a time so a large calibration batch
        # never materializes a full CPU FP32 copy.
        chunk = chunk.to(device="cpu", dtype=storage_dtype)
        count = chunk.shape[0]
        if count == 0:
            continue
        if buffer.shape[0] < capacity:
            take = min(capacity - buffer.shape[0], count)
            if take:
                buffer = torch.cat((buffer, chunk[:take]), dim=0)
            start = take
            seen_after_fill = total_seen + take
        else:
            start = 0
            seen_after_fill = total_seen
        if start < count:
            # Algorithm R draws from all rows seen through the current row.
            # Drawing against the end of the batch biases the sample and
            # changes it on rechunking. Batch the slot writes after the RNG
            # loop; later rows in the same chunk overwrite earlier ones.
            last_write = {}
            for offset, row_index in enumerate(range(start, count)):
                slot = generator.randrange(seen_after_fill + offset + 1)
                if slot < capacity:
                    last_write[slot] = row_index
            if last_write:
                slots = torch.tensor(list(last_write.keys()), dtype=torch.long)
                indices = torch.tensor(list(last_write.values()), dtype=torch.long)
                buffer[slots] = chunk[indices]
        total_seen += count
    return buffer, total_seen


def signround_train(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
    iters: int = 200,
    batch_size: int = 8,
    learning_rate: float = 0.005,
    seed: int = 42,
    use_best_mse: bool = True,
    scale_dtype: torch.dtype = torch.float16,
    replay_dtype: Optional[torch.dtype] = None,
    dead_columns: Optional[torch.Tensor] = None,
) -> SignRoundResult:
    """Train SignRound rounding/clipping parameters against captured inputs.

    The teacher output ``activations @ weight.T`` is detached.  Each iteration
    samples a batch without replacement, computes MSE between the teacher and
    quantized linear outputs, and applies a linear-decayed SignSGD step.  Best-
    snapshot selection scores the initial grid, every pre-update state, and the
    final post-update state on fixed rows (up to ``iters + 1`` candidates). The
    final state must also pass the full-reservoir guard before replacing the
    best pre-update snapshot.

    Output rows are decoded and backpropagated in bounded chunks so the
    transient dequantization, error and autograd planes stay bounded by
    ``_SOLVER_CHUNK_ELEMENTS``; the calibration reservoir is streamed to the
    compute device only for the sampled batch and the full-reservoir guards.
    """

    if weight.dim() != 2 or activations.dim() != 2:
        raise ValueError("SignRound requires 2-D weight and activation tensors.")
    if weight.shape[1] != activations.shape[1]:
        raise ValueError(
            f"SignRound weight columns {weight.shape[1]} do not match activation width "
            f"{activations.shape[1]}."
        )
    if activations.shape[0] == 0:
        raise ValueError("SignRound requires at least one calibration row.")
    for name, value in (("iters", iters), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"SignRound {name} must be a positive integer, got {value!r}.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("SignRound learning_rate must be finite and positive.")

    rows, columns = weight.shape
    effective_group, groups = _group_count(columns, group_size)
    max_abs_value = FitLimits.for_dtype(replay_dtype or weight.dtype).max_abs_value
    work_dtype = torch.float64 if weight.dtype is torch.float64 else torch.float32
    device = weight.device
    source_weight = weight.detach()
    source_activations = activations.detach()
    if not _isfinite_in_chunks(source_weight, work_dtype) or not _isfinite_in_chunks(
        source_activations, work_dtype
    ):
        raise ValueError("SignRound requires finite weights and calibration rows.")
    if dead_columns is None:
        any_columns = _columns_any_in_chunks(source_activations, work_dtype, columns)
        dead = (~any_columns).to(device=device)
    else:
        dead = dead_columns.to(device=device, dtype=torch.bool)
        if dead.shape != (columns,):
            raise ValueError(
                f"SignRound dead_columns shape {tuple(dead.shape)} must match "
                f"weight columns ({columns},)."
            )
    if bool(dead.all()):
        dead = torch.zeros_like(dead)
    dead_any = bool(dead.any())
    if rows == 0:
        # The full-plane solver computed a NaN mean for an empty weight.
        raise ValueError("SignRound initial calibration loss is non-finite.")

    v = torch.zeros((rows, columns), dtype=work_dtype, device=device, requires_grad=True)
    max_scale = torch.zeros((rows, groups), dtype=work_dtype, device=device, requires_grad=True)
    min_scale = torch.zeros_like(max_scale, requires_grad=True)
    parameters = (v, max_scale, min_scale)
    best = None if use_best_mse else tuple(parameter.detach() for parameter in parameters)
    best_score = float("inf")
    best_step = 0
    completed_steps = 0
    sign_v = torch.empty((rows, columns), dtype=_SIGN_BUFFER_DTYPE, device=device)
    sign_max = torch.empty((rows, groups), dtype=_SIGN_BUFFER_DTYPE, device=device)
    sign_min = torch.empty_like(sign_max)

    generator = torch.Generator(device="cpu").manual_seed(seed)
    sample_count = source_activations.shape[0]
    autocast = (
        torch.autocast(device_type=device.type, enabled=False)
        if torch.amp.is_autocast_available(device.type)
        else contextlib.nullcontext()
    )
    total_elements = max(1, rows * columns)
    chunk_count = max(
        1, (total_elements + _SOLVER_CHUNK_ELEMENTS - 1) // _SOLVER_CHUNK_ELEMENTS
    )
    chunk_count = min(chunk_count, _SOLVER_MAX_CHUNKS)
    chunk_rows = max(1, (rows + chunk_count - 1) // chunk_count)
    bounds = [
        (start, min(rows, start + chunk_rows)) for start in range(0, rows, chunk_rows)
    ]

    with autocast:
        if sample_count > batch_size:
            score_indices = torch.randperm(sample_count, generator=generator)[:batch_size]
            score_rows = source_activations[score_indices.to(source_activations.device)].to(
                device=device, dtype=work_dtype
            )
            score_rows_are_full = False
        else:
            score_rows = source_activations.to(device=device, dtype=work_dtype)
            score_rows_are_full = True
        denom_score = float(score_rows.shape[0] * rows)
        for step in range(iters):
            if sample_count > batch_size:
                indices = torch.randperm(sample_count, generator=generator)[:batch_size]
                batch = source_activations[indices.to(source_activations.device)].to(
                    device=device, dtype=work_dtype
                )
            else:
                batch = score_rows
            denom_batch = float(batch.shape[0] * rows)
            need_initial = step == 0
            x_eval = None
            denom_x = 1.0
            if need_initial:
                x_eval = (
                    score_rows
                    if score_rows_are_full
                    else source_activations.to(device=device, dtype=work_dtype)
                )
                denom_x = float(sample_count * rows)
            loss_total = torch.zeros((), dtype=work_dtype, device=device)
            score_total = (
                torch.zeros((), dtype=work_dtype, device=device)
                if use_best_mse
                else None
            )
            initial_total = (
                torch.zeros((), dtype=work_dtype, device=device) if need_initial else None
            )
            for start, stop in bounds:
                weight_chunk = _weight_chunk(
                    source_weight, start, stop, work_dtype, device, dead_any, dead
                )
                # Each slice is a leaf view; the update runs after all chunks
                # have produced their signs, so no graph survives the mutation.
                v_chunk = v[start:stop].detach().requires_grad_(True)
                max_chunk = max_scale[start:stop].detach().requires_grad_(True)
                min_chunk = min_scale[start:stop].detach().requires_grad_(True)
                loss_value, score_value, initial_value = _signround_chunk_grads(
                    weight_chunk,
                    v_chunk,
                    max_chunk,
                    min_chunk,
                    batch,
                    score_rows if use_best_mse else None,
                    x_eval,
                    bits=bits,
                    group_size=group_size,
                    scale_dtype=scale_dtype,
                    max_abs_value=max_abs_value,
                    denom_batch=denom_batch,
                    denom_score=denom_score,
                    denom_x=denom_x,
                    sign_v_slice=sign_v[start:stop],
                    sign_max_slice=sign_max[start:stop],
                    sign_min_slice=sign_min[start:stop],
                    compute_score=use_best_mse,
                    compute_initial=need_initial,
                )
                loss_total.add_(loss_value)
                if score_total is not None:
                    score_total.add_(score_value)
                if initial_total is not None:
                    initial_total.add_(initial_value)
                del weight_chunk, v_chunk, max_chunk, min_chunk
            loss_value = float(loss_total.item())
            if need_initial:
                initial_loss = float(initial_total.item())
                if not score_rows_are_full:
                    x_eval = None
                if not math.isfinite(initial_loss):
                    raise ValueError("SignRound initial calibration loss is non-finite.")
            if not math.isfinite(loss_value):
                break
            if use_best_mse:
                score = float(score_total.item())
                if score < best_score:
                    best_score = score
                    best_step = step
                    if best is None:
                        best = tuple(torch.zeros_like(parameter) for parameter in parameters)
                    for saved, parameter in zip(best, parameters):
                        saved.copy_(parameter)
            lr_t = float(learning_rate) * (1.0 - step / float(iters))
            with torch.no_grad():
                for start, stop in bounds:
                    v[start:stop].add_(sign_v[start:stop].to(v.dtype), alpha=-lr_t)
                    max_scale[start:stop].add_(
                        sign_max[start:stop].to(max_scale.dtype), alpha=-lr_t
                    )
                    min_scale[start:stop].add_(
                        sign_min[start:stop].to(min_scale.dtype), alpha=-lr_t
                    )
                max_scale.clamp_(-1.0, 0.0)
                min_scale.clamp_(-1.0, 0.0)
            completed_steps += 1

        with torch.no_grad():
            selected = False
            if use_best_mse and completed_steps > 0:
                candidate_score_total = torch.zeros((), dtype=work_dtype, device=device)
                for start, stop in bounds:
                    weight_chunk = _weight_chunk(
                        source_weight, start, stop, work_dtype, device, dead_any, dead
                    )
                    dequant, _, _, _ = _decode_chunk(
                        weight_chunk,
                        v[start:stop],
                        max_scale[start:stop],
                        min_scale[start:stop],
                        bits=bits,
                        group_size=group_size,
                        scale_dtype=scale_dtype,
                        max_abs_value=max_abs_value,
                    )
                    error = dequant - weight_chunk
                    candidate_score_total.add_(
                        (score_rows @ error.T).square().sum() / denom_score
                    )
                    del weight_chunk, dequant, error
                candidate_score = float(candidate_score_total.item())
                if candidate_score < best_score:
                    if score_rows_are_full:
                        final_loss = candidate_score
                    else:
                        x_eval = source_activations.to(device=device, dtype=work_dtype)
                        full_total = torch.zeros((), dtype=work_dtype, device=device)
                        for start, stop in bounds:
                            weight_chunk = _weight_chunk(
                                source_weight, start, stop, work_dtype, device, dead_any, dead
                            )
                            dequant, _, _, _ = _decode_chunk(
                                weight_chunk,
                                v[start:stop],
                                max_scale[start:stop],
                                min_scale[start:stop],
                                bits=bits,
                                group_size=group_size,
                                scale_dtype=scale_dtype,
                                max_abs_value=max_abs_value,
                            )
                            error = dequant - weight_chunk
                            full_total.add_(
                                (x_eval @ error.T).square().sum()
                                / float(sample_count * rows)
                            )
                            del weight_chunk, dequant, error
                        final_loss = float(full_total.item())
                        x_eval = None
                    if final_loss <= initial_loss:
                        selected = True
                        best = tuple(parameter.detach() for parameter in parameters)
                        best_step = completed_steps
                        best_loss = final_loss
            if not selected:
                if not use_best_mse:
                    best_step = completed_steps
                if best is None:
                    best = tuple(torch.zeros_like(parameter) for parameter in parameters)
                x_eval = source_activations.to(device=device, dtype=work_dtype)
                full_total = torch.zeros((), dtype=work_dtype, device=device)
                for start, stop in bounds:
                    weight_chunk = _weight_chunk(
                        source_weight, start, stop, work_dtype, device, dead_any, dead
                    )
                    dequant, _, _, _ = _decode_chunk(
                        weight_chunk,
                        best[0][start:stop],
                        best[1][start:stop],
                        best[2][start:stop],
                        bits=bits,
                        group_size=group_size,
                        scale_dtype=scale_dtype,
                        max_abs_value=max_abs_value,
                    )
                    error = dequant - weight_chunk
                    full_total.add_(
                        (x_eval @ error.T).square().sum() / float(sample_count * rows)
                    )
                    del weight_chunk, dequant, error
                best_loss = float(full_total.item())
                x_eval = None
                if use_best_mse and (not math.isfinite(best_loss) or best_loss > initial_loss):
                    best = tuple(torch.zeros_like(parameter) for parameter in parameters)
                    best_step = 0
                    best_loss = initial_loss
                if use_best_mse:
                    v = max_scale = min_scale = parameters = None
            if not math.isfinite(best_loss):
                raise ValueError("SignRound final calibration loss is non-finite.")
            sign_v = sign_max = sign_min = None
            if selected:
                v = max_scale = min_scale = parameters = None

            qdq = torch.empty((rows, columns), dtype=work_dtype, device=device)
            scales = torch.empty((rows, groups), dtype=work_dtype, device=device)
            zeros = torch.empty_like(scales)
            codes = torch.empty((rows, columns), dtype=torch.int32, device=device)
            for start, stop in bounds:
                weight_chunk = _weight_chunk(
                    source_weight, start, stop, work_dtype, device, dead_any, dead
                )
                dequant, scale, zero, chunk_codes = _decode_chunk(
                    weight_chunk,
                    best[0][start:stop],
                    best[1][start:stop],
                    best[2][start:stop],
                    bits=bits,
                    group_size=group_size,
                    scale_dtype=scale_dtype,
                    max_abs_value=max_abs_value,
                )
                qdq[start:stop] = dequant
                scales[start:stop] = scale
                zeros[start:stop] = zero
                codes[start:stop] = chunk_codes.to(torch.int32)
                del weight_chunk, dequant, scale, zero, chunk_codes

    g_idx = torch.arange(columns, dtype=torch.int32, device=device) // effective_group
    return SignRoundResult(
        quantized_weight=qdq,
        scales=scales,
        zeros=zeros,
        v=best[0],
        max_scale=best[1],
        min_scale=best[2],
        codes=codes,
        best_loss=best_loss,
        best_step=best_step,
        steps=completed_steps,
        g_idx=g_idx,
    )


class SignRound(GPTQ):
    """GPTQ-family layer solver using the SignRound training loop."""

    def __init__(self, module: nn.Module, qcfg: Optional[SignRoundConfig] = None, region_timer=None):
        if qcfg is None:
            qcfg = SignRoundConfig()
        if not isinstance(qcfg, SignRoundConfig):
            raise ValueError(
                "SignRound requires a SignRoundConfig; "
                f"got `{type(qcfg).__name__}`. Use `QuantizeConfig(method='signround', ...)`."
            )
        super().__init__(module, qcfg=qcfg, region_timer=region_timer)
        self._signround_rows: Optional[torch.Tensor] = None
        self._signround_seen = 0
        self._signround_generator = random.Random(qcfg.seed)
        self._signround_energy_partials: Dict[torch.device, torch.Tensor] = {}
        self._signround_energy_counts: Dict[torch.device, int] = {}
        self._signround_energy_ready: Dict[torch.device, Optional[torch.cuda.Event]] = {}
        self.signround_diagnostics = None

    def _signround_diagonal_capture(self) -> bool:
        """Whether only the per-column input energy is needed for this module."""

        return (
            isinstance(self.module, nn.Linear)
            and not isinstance(self.module, (nn.Embedding, nn.Conv1d, nn.Conv2d))
            and getattr(self.qcfg, "magr", None) is None
            and getattr(self, "_drq_capture", None) is None
            and getattr(self.qcfg.hessian, "staging_dtype", torch.float32) == torch.float32
        )

    def _add_diagonal_batch(
        self,
        inp: torch.Tensor,
        row_weights: Optional[torch.Tensor],
    ) -> None:
        """Accumulate only ``sum(x^2)`` per input column for SignRound."""

        if not self._hessian_capture_enabled:
            return
        total_rows = _flat_row_count(inp)
        source_device = torch.device(get_device(inp))
        row_scale = None
        if row_weights is not None:
            if (
                not torch.is_tensor(row_weights)
                or row_weights.ndim != 1
                or row_weights.numel() != total_rows
            ):
                raise ValueError(
                    "MoEQuant AGQ: row_weights must be a 1-D tensor with one entry per "
                    f"calibration row; got {type(row_weights).__name__} for {total_rows} rows."
                )
            if not torch.isfinite(row_weights).all():
                raise ValueError("MoEQuant AGQ: row_weights must be finite.")
            if bool((row_weights < 0).any()):
                raise ValueError("MoEQuant AGQ: row_weights must be non-negative.")
            if float(row_weights.sum().item()) <= 0.0 or total_rows == 0:
                return
            row_scale = torch.sqrt(row_weights.to(device=source_device, dtype=torch.float32))
        elif total_rows == 0:
            return

        energy = None
        offset = 0
        for chunk in _iter_flat_chunks(inp, _ENERGY_CHUNK_ROWS):
            count = chunk.shape[0]
            if count == 0:
                continue
            material = chunk.to(dtype=torch.float32) if chunk.dtype != torch.float32 else chunk
            if row_scale is not None:
                material = material * row_scale[offset : offset + count].unsqueeze(1)
            chunk_energy = material.square().sum(dim=0)
            energy = chunk_energy if energy is None else energy + chunk_energy
            offset += count
        if energy is None:
            return
        if energy.shape[0] < self.columns:
            energy = torch.cat(
                (energy, energy.new_zeros(self.columns - energy.shape[0])), dim=0
            )
        elif energy.shape[0] > self.columns:
            energy = energy[: self.columns]

        with self.lock:
            self._check_capture_valid()
            self.fwd_counter += 1
            existing = self._signround_energy_partials.get(source_device)
            if existing is None:
                self._signround_energy_partials[source_device] = energy
                self._signround_energy_counts[source_device] = total_rows
            else:
                ready = self._signround_energy_ready.get(source_device)
                if ready is not None:
                    if existing.device.type == "cuda":
                        torch.cuda.current_stream(existing.device).wait_event(ready)
                    else:
                        ready.synchronize()
                existing.add_(energy)
                self._signround_energy_counts[source_device] += total_rows
            event = self._cuda_event_for(source_device)
            if event is not None:
                event.record(torch.cuda.current_stream(source_device))
            self._signround_energy_ready[source_device] = event
            self.nsamples += total_rows
            self._hessian_dirty = True
            self._hessian_state.capture_failed = False

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        if self._signround_diagonal_capture():
            self._add_diagonal_batch(inp, row_weights)
        else:
            super().add_batch(inp, out, batch_index=batch_index, row_weights=row_weights)
            if isinstance(self.module, (nn.Embedding, nn.Conv1d, nn.Conv2d)):
                return
        if row_weights is not None:
            # MoE affinity weighting changes the Hessian objective; the plain
            # SignRound sample does not weight rows.
            return
        with torch.inference_mode(False), self.lock:
            self._signround_rows, self._signround_seen = _reservoir_update(
                self._signround_rows,
                self._signround_seen,
                inp,
                int(self.qcfg.calibration_rows),
                self._signround_generator,
            )

    def _captured_hessian_diagonal(self, device: torch.device) -> Optional[torch.Tensor]:
        if not self._signround_diagonal_capture() or not self._signround_energy_partials:
            return super()._captured_hessian_diagonal(device)
        device = torch.device(device)
        with self.lock:
            self._check_capture_valid()
            total_samples = sum(self._signround_energy_counts.values())
            if total_samples == 0:
                return None
            diagonal = torch.zeros(self.columns, dtype=torch.float32, device=device)
            for partial_device in ordered_partial_devices(self._signround_energy_partials):
                partial = self._signround_energy_partials[partial_device]
                ready = self._signround_energy_ready.get(torch.device(partial_device))
                if ready is not None:
                    if device.type == "cuda":
                        torch.cuda.current_stream(device).wait_event(ready)
                    else:
                        ready.synchronize()
                if partial.device != device or partial.dtype != torch.float32:
                    partial = safe_move_to(partial, device, dtype=torch.float32)
                diagonal.add_(partial, alpha=2.0 / float(total_samples))
            return diagonal

    def release_hessian_state(self) -> None:
        super().release_hessian_state()
        with self.lock:
            self._signround_energy_partials.clear()
            self._signround_energy_counts.clear()
            self._signround_energy_ready.clear()

    def free(self):
        super().free()
        self._signround_rows = None
        self._signround_seen = 0

    def _quantize_impl(self, blocksize: int = 128):
        if isinstance(self.module, (nn.Embedding, nn.Conv1d, nn.Conv2d)):
            return super()._quantize_impl(blocksize=blocksize)
        if self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        ):
            return super()._quantize_impl(blocksize=blocksize)

        rows = self._signround_rows
        if rows is None or rows.shape[0] < 1:
            return super()._quantize_impl(blocksize=blocksize)

        start_time = time.time()
        result_device = torch.device(self.module.weight.data.device)
        device = torch.device(result_device)
        if device.type == "meta":
            device = torch.device("cpu")

        # Retain only the Hessian diagonal needed to identify dead columns;
        # the SignRound solve itself only needs the reservoir.
        dead_columns = None
        try:
            hessian_diagonal = self._captured_hessian_diagonal(device)
            if hessian_diagonal is not None:
                dead_columns = hessian_diagonal[: self._original_columns] == 0
        finally:
            self.release_hessian_state()

        module_copy = self.module_copy
        self.module_copy = None

        def solve():
            # The looper runs in inference mode, while training needs autograd.
            with torch.inference_mode(False), torch.enable_grad():
                if module_copy is None:
                    weight = self.module.weight.data
                    if weight.device != device:
                        weight = safe_move_to(weight, device)
                else:
                    weight = safe_move_to(module_copy, device)
                return signround_train(
                    weight[:, :self._original_columns],
                    rows,
                    bits=int(self.qcfg.bits),
                    group_size=int(self.qcfg.group_size),
                    iters=int(self.qcfg.iters),
                    batch_size=int(self.qcfg.batch_size),
                    learning_rate=float(self.qcfg.learning_rate),
                    seed=int(self.qcfg.seed),
                    use_best_mse=self.qcfg.use_best_mse,
                    replay_dtype=self.module.weight.dtype,
                    dead_columns=(
                        None
                        if dead_columns is None
                        else dead_columns.to(device=device)
                    ),
                )

        def prepare_cpu(cpu_device):
            nonlocal device, module_copy
            device = cpu_device
            if module_copy is not None:
                module_copy = safe_move_to(module_copy, cpu_device)

        try:
            result, _ = self._run_with_accelerator_oom_cpu_fallback(
                solve, source_device=device, stage="SignRound solve", prepare_cpu=prepare_cpu
            )
        except Exception:
            self._signround_rows = None
            raise

        self._signround_rows = None
        scale = result.scales
        zero = result.zeros
        g_idx = result.g_idx
        quantized = self._narrow_reconstruction(result.quantized_weight)
        if not bool(torch.isfinite(quantized).all()):
            self.release_replay_pack()
            raise ValueError(f"SignRound: module `{self.name}` produced non-finite replay weights.")
        quantized = safe_move_to(quantized, result_device)

        duration = time.time() - start_time
        self.signround_diagnostics = {
            "best_loss": float(result.best_loss),
            "best_step": int(result.best_step),
            "steps": int(result.steps),
        }
        return (
            quantized,
            scale,
            zero,
            g_idx,
            duration,
            float(result.best_loss),
            0.0,
            self.nsamples,
        )


__all__ = [
    "SignRound",
    "SignRoundResult",
    "signround_parameter_step",
    "signround_qdq",
    "signround_train",
]
