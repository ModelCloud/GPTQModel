# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room QESC router calibration helpers.

QESC is a calibration-time procedure: a frozen teacher mask selects experts
from full-precision router logits, and an FP32 router copy is optimized so that
the quantized-prefix logits match the teacher logits on those selected experts.
This module contains only the mathematical kernel and teacher-capture helpers;
the GPTQ expert solve and packing reuse the ordinary GPTQ path.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from ..utils.deterministic_order import deterministic_topk
from .gptq import native_correction_precision


_QESC_VARIANTS = ("frozen_teacher", "shared_w")

# Bound transient [tokens, features] and [tokens, experts] planes to one
# reusable element budget instead of full-batch copies.
_QESC_INPUT_CHUNK_ELEMENTS = 1 << 23
_QESC_MASK_CHUNK_ELEMENTS = 1 << 20


def _validate_variant(variant: str) -> None:
    if variant not in _QESC_VARIANTS:
        raise ValueError(
            f"QESC variant must be one of {_QESC_VARIANTS}, got {variant!r}."
        )


def _isfinite_all(tensor: torch.Tensor, max_elements: int = _QESC_MASK_CHUNK_ELEMENTS) -> bool:
    """Check finiteness in bounded chunks instead of allocating a full mask."""
    if tensor.numel() == 0:
        return True
    if tensor.ndim == 0 or tensor.numel() <= max_elements:
        return bool(torch.isfinite(tensor).all())
    trailing = 1
    for size in tensor.shape[1:]:
        trailing *= size
    if trailing > max_elements and tensor.is_contiguous():
        flat = tensor.reshape(-1)
        for start in range(0, flat.numel(), max_elements):
            if not bool(torch.isfinite(flat[start:start + max_elements]).all()):
                return False
        return True
    step = max(1, max_elements // max(trailing, 1))
    for start in range(0, tensor.shape[0], step):
        if not bool(torch.isfinite(tensor[start:start + step]).all()):
            return False
    return True


def _mask_rows(logits: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-k on one already-converted row chunk with stable tie ordering."""
    if logits.dtype == torch.float64:
        # deterministic_topk's int64 key path is limited to <=32-bit floats.
        # A stable descending sort preserves input order for equal values, so
        # lower expert indices win ties at every device.
        sorted_values, sorted_indices = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        return sorted_values[..., :top_k], sorted_indices[..., :top_k]
    return deterministic_topk(logits.float(), top_k, dim=-1, largest=True)


def _teacher_value_dtype(dtype: torch.dtype) -> torch.dtype:
    """Rank FP64 teachers in FP64 and narrower logits in FP32."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _teacher_mask_from_logits(
    logits: torch.Tensor,
    top_k: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    store_values: bool = True,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Stream Top-K in teacher precision, then convert selected values to ``dtype``."""
    rows, experts = logits.shape
    values = torch.empty((rows, top_k), dtype=dtype, device=device) if store_values else None
    indices = torch.empty((rows, top_k), dtype=torch.int64, device=device)
    if rows == 0:
        return values, indices
    ranking_dtype = _teacher_value_dtype(logits.dtype)
    # MPS cannot hold FP64 logits, so rank those on their source device.
    ranking_device = logits.device if ranking_dtype == torch.float64 and device.type == "mps" else device
    narrows_values = ranking_dtype == torch.float64 and dtype == torch.float32
    step = max(1, _QESC_MASK_CHUNK_ELEMENTS // max(experts, 1))
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        chunk = logits[start:stop].to(device=ranking_device, dtype=ranking_dtype)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("QESC teacher logits contain non-finite values.")
        chunk_values, chunk_indices = _mask_rows(chunk, top_k)
        converted_values = chunk_values.to(dtype=dtype)
        if narrows_values and not bool(torch.isfinite(converted_values).all()):
            raise ValueError("QESC teacher logits contain non-finite values.")
        if values is not None:
            values[start:stop].copy_(converted_values)
        indices[start:stop].copy_(chunk_indices)
        del chunk, chunk_values, converted_values, chunk_indices
    return values, indices


def qesc_teacher_mask(logits: torch.Tensor, top_k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return Top-K teacher logits and expert indices with stable tie ordering.

    Ties resolve to the lower expert index by ``deterministic_topk``, matching
    the repository's deterministic-ordering contract.
    """
    if logits.ndim < 2:
        raise ValueError("qesc_teacher_mask expects router logits with a trailing expert axis")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"QESC teacher top-k must be a positive integer, got {top_k!r}.")
    if top_k > logits.shape[-1]:
        raise ValueError(
            f"QESC teacher top-k ({top_k}) exceeds the number of experts ({logits.shape[-1]})."
        )
    experts = logits.shape[-1]
    value_dtype = _teacher_value_dtype(logits.dtype)
    leading = logits.shape[:-1]
    if logits.ndim > 2 and not logits.is_contiguous():
        # Preserve the whole-tensor path for strided higher-rank inputs; the
        # common 2-D and contiguous inputs are streamed below.
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("QESC teacher logits contain non-finite values.")
        if logits.dtype == torch.float64:
            sorted_values, sorted_indices = torch.sort(
                logits, dim=-1, descending=True, stable=True
            )
            return sorted_values[..., :top_k], sorted_indices[..., :top_k]
        return deterministic_topk(logits.float(), top_k, dim=-1, largest=True)
    rows = math.prod(leading) if leading else 1
    values = torch.empty(leading + (top_k,), dtype=value_dtype, device=logits.device)
    indices = torch.empty(leading + (top_k,), dtype=torch.int64, device=logits.device)
    if rows == 0:
        return values, indices
    flat_logits = logits if logits.ndim == 2 else logits.reshape(rows, experts)
    flat_values = values.reshape(rows, top_k)
    flat_indices = indices.reshape(rows, top_k)
    step = max(1, _QESC_MASK_CHUNK_ELEMENTS // max(experts, 1))
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        chunk = flat_logits[start:stop].to(dtype=value_dtype)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("QESC teacher logits contain non-finite values.")
        chunk_values, chunk_indices = _mask_rows(chunk, top_k)
        flat_values[start:stop].copy_(chunk_values)
        flat_indices[start:stop].copy_(chunk_indices)
        del chunk, chunk_values, chunk_indices
    return values, indices


def _qesc_chunk_plans(row_counts: List[int], chunk_rows: int):
    """Plan ordered row chunks across per-batch captures without concatenation."""
    plans = []
    batch_index = 0
    offset = 0
    remaining_total = sum(row_counts)
    while remaining_total:
        chunk_len = min(chunk_rows, remaining_total)
        remaining = chunk_len
        segments = []
        dest = 0
        while remaining:
            while batch_index < len(row_counts) and row_counts[batch_index] == 0:
                batch_index += 1
                offset = 0
            available = row_counts[batch_index] - offset
            take = min(available, remaining)
            segments.append((batch_index, offset, offset + take, dest))
            offset += take
            dest += take
            remaining -= take
            remaining_total -= take
            if offset == row_counts[batch_index]:
                batch_index += 1
                offset = 0
        plans.append((chunk_len, segments))
    return plans


def _qesc_chunk_tensor(
    metas,
    segments,
    chunk_len: int,
    key: str,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if len(segments) == 1:
        batch_index, start, stop, dest = segments[0]
        source = metas[batch_index][key]
        if dest == 0 and source.device == device and source.dtype == dtype:
            return source[start:stop]
    out = torch.empty((chunk_len, width), dtype=dtype, device=device)
    for batch_index, start, stop, dest in segments:
        source = metas[batch_index][key][start:stop]
        if device.type == "mps" and source.dtype == torch.float64:
            source = source.to(dtype=dtype)
        out[dest:dest + (stop - start)].copy_(source)
    return out


def _qesc_chunk_inputs(
    metas,
    segments,
    chunk_len: int,
    *,
    hidden: int,
    top_k: int,
    compute_dtype: torch.dtype,
    device: torch.device,
    shared: bool,
):
    student = _qesc_chunk_tensor(
        metas, segments, chunk_len, "student_inputs", hidden, compute_dtype, device
    )
    if shared:
        teacher = _qesc_chunk_tensor(
            metas, segments, chunk_len, "teacher_inputs", hidden, compute_dtype, device
        )
        design = student - teacher
        del student, teacher
    else:
        design = student
    top_values = None if shared else _qesc_chunk_tensor(
        metas, segments, chunk_len, "top_values", top_k, compute_dtype, device
    )
    top_indices = _qesc_chunk_tensor(
        metas, segments, chunk_len, "top_indices", top_k, torch.int64, device
    )
    return design, top_values, top_indices


def _qesc_solve_batches(
    metas,
    initial_weight: torch.Tensor,
    *,
    top_k: int,
    steps: int,
    variant: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    original_dtype = initial_weight.dtype
    compute_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
    device = initial_weight.device
    experts, hidden = initial_weight.shape
    active = [meta for meta in metas if meta["student_inputs"].shape[0] > 0]
    total_rows = sum(meta["student_inputs"].shape[0] for meta in active)
    total_k = total_rows * top_k
    chunk_rows = max(1, _QESC_INPUT_CHUNK_ELEMENTS // max(hidden, experts, 1))
    plans = _qesc_chunk_plans(
        [meta["student_inputs"].shape[0] for meta in active], chunk_rows
    )
    shared = variant == "shared_w"
    weight = initial_weight.to(device=device, dtype=compute_dtype, copy=True)
    grad = torch.zeros_like(weight) if steps else None
    norm_sq = torch.zeros((), dtype=compute_dtype, device=device)
    loss_sum = torch.zeros((), dtype=compute_dtype, device=device)
    with native_correction_precision(device):
        for chunk_len, segments in plans:
            design, top_values, top_indices = _qesc_chunk_inputs(
                active,
                segments,
                chunk_len,
                hidden=hidden,
                top_k=top_k,
                compute_dtype=compute_dtype,
                device=device,
                shared=shared,
            )
            norm_sq.add_(design.square().sum())
            logits = design @ weight.T
            target = 0.0 if shared else top_values
            diff = logits.gather(-1, top_indices) - target
            loss_sum.add_(diff.square().sum())
            if steps:
                logits.zero_()
                logits.scatter_(-1, top_indices, diff)
                grad.addmm_(logits.T, design)
            del design, top_values, top_indices, logits, diff
        initial_loss = loss_sum / total_k
        norm_value = norm_sq.item()
        if not math.isfinite(norm_value):
            raise ValueError("QESC router calibration has a non-finite input norm.")
        if norm_value and steps:
            alpha = total_k / (2.0 * norm_sq)
            scale = 2.0 / total_k
            for step in range(steps):
                if step > 0:
                    grad.zero_()
                    for chunk_len, segments in plans:
                        design, top_values, top_indices = _qesc_chunk_inputs(
                            active,
                            segments,
                            chunk_len,
                            hidden=hidden,
                            top_k=top_k,
                            compute_dtype=compute_dtype,
                            device=device,
                            shared=shared,
                        )
                        logits = design @ weight.T
                        target = 0.0 if shared else top_values
                        diff = logits.gather(-1, top_indices) - target
                        logits.zero_()
                        logits.scatter_(-1, top_indices, diff)
                        grad.addmm_(logits.T, design)
                        del design, top_values, top_indices, logits, diff
                grad.mul_(scale)
                grad.mul_(alpha)
                weight.sub_(grad)
    updated = weight.to(dtype=original_dtype)
    if not _isfinite_all(updated) or not bool(torch.isfinite(initial_loss)):
        raise ValueError("QESC router calibration produced a non-finite loss or stored weight.")
    return updated, initial_loss.detach()


def qesc_calibrate_router(
    teacher_logits: Optional[torch.Tensor],
    student_inputs: torch.Tensor,
    initial_weight: torch.Tensor,
    *,
    top_k: int,
    steps: int = 20,
    variant: str = "frozen_teacher",
    teacher_inputs: Optional[torch.Tensor] = None,
    teacher_top_values: Optional[torch.Tensor] = None,
    teacher_top_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimize a router copy against frozen-teacher Top-K logits.

    Returns ``(weight, initial_loss)``. ``weight`` is cast back to the dtype of
    ``initial_weight``; the optimization itself runs in FP32 (or FP64 when the
    source copy is FP64 so independent double-precision oracles stay exact).
    """
    _validate_variant(variant)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"QESC teacher top-k must be a positive integer, got {top_k!r}.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"QESC steps must be a non-negative integer, got {steps!r}.")
    if not _isfinite_all(student_inputs) or not _isfinite_all(initial_weight):
        raise ValueError("QESC student inputs or router weights contain non-finite values.")
    if teacher_top_values is None and teacher_top_indices is None:
        if teacher_logits is None:
            raise ValueError("QESC calibration requires teacher logits or a precomputed top-k mask.")
        if not _isfinite_all(teacher_logits):
            raise ValueError("QESC teacher logits contain non-finite values.")
    else:
        if teacher_top_values is None or teacher_top_indices is None:
            raise ValueError(
                "QESC teacher_top_values and teacher_top_indices must be provided together."
            )
        if not _isfinite_all(teacher_top_values):
            raise ValueError("QESC teacher top-k values contain non-finite values.")
        if teacher_top_indices.shape != teacher_top_values.shape:
            raise ValueError("QESC teacher top-k values and indices must have the same shape.")

    original_dtype = initial_weight.dtype
    compute_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
    device = initial_weight.device

    if student_inputs.ndim != 2:
        raise ValueError("QESC router calibration expects a 2-D [tokens, features] student input.")
    experts = initial_weight.shape[0]
    if top_k > experts:
        raise ValueError(
            f"QESC teacher top-k ({top_k}) exceeds the number of experts ({experts})."
        )
    n_rows = student_inputs.shape[0]
    if teacher_top_indices is not None:
        if teacher_top_indices.ndim != 2:
            raise ValueError("QESC teacher top-k indices must be 2-D.")
        if teacher_top_indices.shape[0] != n_rows:
            raise ValueError("QESC teacher and student row counts must match.")
        if teacher_top_indices.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError("QESC teacher top-k indices must be integers.")
        if teacher_top_indices.numel() > 0:
            if teacher_top_indices.min().item() < 0:
                raise ValueError("QESC teacher top-k indices contain negative values.")
            if teacher_top_indices.max().item() >= experts:
                raise ValueError("QESC teacher top-k indices exceed the router expert count.")
            # scatter_ needs a unique destination for each selected expert.
            if top_k > 1:
                ordered = torch.sort(teacher_top_indices, dim=-1, stable=True).values
                if (ordered[:, 1:] == ordered[:, :-1]).any():
                    raise ValueError("QESC teacher top-k indices must be distinct within each row.")
    else:
        if teacher_logits.ndim != 2:
            raise ValueError("QESC router calibration expects 2-D [tokens, features] tensors.")
        if teacher_logits.shape[0] != n_rows:
            raise ValueError("QESC teacher and student row counts must match.")
        if teacher_logits.shape[1] != experts:
            raise ValueError(
                f"QESC teacher logits expert width {teacher_logits.shape[1]} does not match "
                f"router weight experts {experts}."
            )
    expected_shape = (experts, student_inputs.shape[1])
    if tuple(initial_weight.shape) != expected_shape:
        raise ValueError(
            f"QESC router weight shape {tuple(initial_weight.shape)} does not match "
            f"[experts, hidden] = {expected_shape}."
        )
    if student_inputs.shape[1] != initial_weight.shape[1]:
        raise ValueError("QESC student input width does not match router weight width.")

    if teacher_top_indices is None:
        top_values, top_indices = _teacher_mask_from_logits(
            teacher_logits, top_k, device=device, dtype=compute_dtype
        )
    else:
        top_values = teacher_top_values
        if top_values.dtype == torch.float64 and compute_dtype == torch.float32:
            top_values = top_values.float()
            if not _isfinite_all(top_values):
                raise ValueError("QESC teacher top-k values contain non-finite values.")
        top_values = top_values.to(device=device, dtype=compute_dtype)
        top_indices = teacher_top_indices.to(device=device, dtype=torch.int64)
        if top_indices.shape[1] != top_k:
            raise ValueError(
                f"QESC teacher top-k width {top_indices.shape[1]} does not match top_k={top_k}."
            )
    if n_rows == 0:
        raise ValueError("QESC router calibration received zero token rows.")

    if variant == "shared_w":
        if teacher_inputs is None:
            raise ValueError("QESC shared_w control requires teacher_inputs.")
        if teacher_logits is None:
            raise ValueError("Qesc shared_w control requires teacher_logits.")
        if teacher_inputs.shape != student_inputs.shape:
            raise ValueError("QESC shared_w teacher/student input shapes must match.")
    meta = {
        "student_inputs": student_inputs,
        "top_values": top_values,
        "top_indices": top_indices,
        "teacher_inputs": teacher_inputs if variant == "shared_w" else None,
    }
    return _qesc_solve_batches(
        [meta], initial_weight, top_k=top_k, steps=steps, variant=variant
    )


@torch.no_grad()
def qesc_calibrate_from_batches(
    batches: Iterable[Dict[str, Any]],
    initial_weight: torch.Tensor,
    *,
    top_k: int,
    steps: int = 20,
    variant: str = "frozen_teacher",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optimize a router copy from ordered per-batch captures without concatenation.

    Each batch provides ``student_inputs`` and either precomputed teacher
    ``teacher_top_values``/``teacher_top_indices`` or raw ``teacher_logits``
    (and ``teacher_inputs`` for the ``shared_w`` control). Rows are consumed
    in global order with chunk boundaries preserved across batch boundaries.
    The solver computes gradients explicitly and returns a detached weight.
    """
    _validate_variant(variant)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"QESC teacher top-k must be a positive integer, got {top_k!r}.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"QESC steps must be a non-negative integer, got {steps!r}.")
    if not _isfinite_all(initial_weight):
        raise ValueError("QESC student inputs or router weights contain non-finite values.")
    if initial_weight.ndim != 2:
        raise ValueError(
            f"QESC router weight shape {tuple(initial_weight.shape)} must be 2-D [experts, hidden]."
        )
    original_dtype = initial_weight.dtype
    compute_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
    device = initial_weight.device
    experts, hidden = initial_weight.shape
    if top_k > experts:
        raise ValueError(
            f"QESC teacher top-k ({top_k}) exceeds the number of experts ({experts})."
        )

    student_batches = []
    total_rows = 0
    for batch in batches:
        student = batch.get("student_inputs")
        if not isinstance(student, torch.Tensor):
            raise ValueError(
                "QESC router calibration requires a student_inputs tensor for each batch."
            )
        if not _isfinite_all(student):
            raise ValueError(
                "QESC student inputs or router weights contain non-finite values."
            )
        if student.ndim != 2:
            raise ValueError(
                "QESC router calibration expects a 2-D [tokens, features] student input."
            )
        if student.shape[1] != hidden:
            raise ValueError("QESC student input width does not match router weight width.")
        rows = student.shape[0]
        total_rows += rows
        student_batches.append((batch, student, rows))
    if total_rows == 0:
        raise ValueError("QESC router calibration received zero token rows.")

    metas = []
    for batch, student, rows in student_batches:
        teacher_top_values = batch.get("teacher_top_values")
        teacher_top_indices = batch.get("teacher_top_indices")
        teacher_logits = batch.get("teacher_logits")
        teacher_inputs = batch.get("teacher_inputs")
        if teacher_top_values is None and teacher_top_indices is None:
            if teacher_logits is None:
                raise ValueError(
                    "QESC calibration requires teacher logits or a precomputed top-k mask."
                )
            if not _isfinite_all(teacher_logits):
                raise ValueError("QESC teacher logits contain non-finite values.")
            if teacher_logits.ndim != 2:
                raise ValueError(
                    "QESC router calibration expects 2-D [tokens, features] tensors."
                )
            if teacher_logits.shape[0] != rows:
                raise ValueError("QESC teacher and student row counts must match.")
            if teacher_logits.shape[1] != experts:
                raise ValueError(
                    f"QESC teacher logits expert width {teacher_logits.shape[1]} does not match "
                    f"router weight experts {experts}."
                )
            # CPU captures keep their prepared mask on the host. Only the
            # current solver chunk needs to be resident on the router device.
            mask_device = teacher_logits.device if teacher_logits.device.type == "cpu" else device
            top_values, top_indices = _teacher_mask_from_logits(
                teacher_logits,
                top_k,
                device=mask_device,
                dtype=compute_dtype,
                store_values=variant == "frozen_teacher",
            )
        else:
            if teacher_top_values is None or teacher_top_indices is None:
                raise ValueError(
                    "QESC teacher_top_values and teacher_top_indices must be provided together."
                )
            if teacher_top_indices.shape != teacher_top_values.shape:
                raise ValueError(
                    "QESC teacher top-k values and indices must have the same shape."
                )
            if teacher_top_indices.ndim != 2:
                raise ValueError("QESC teacher top-k indices must be 2-D.")
            if teacher_top_indices.shape[0] != rows:
                raise ValueError("QESC teacher and student row counts must match.")
            if teacher_top_indices.shape[1] != top_k:
                raise ValueError(
                    f"QESC teacher top-k width {teacher_top_indices.shape[1]} does not match "
                    f"top_k={top_k}."
                )
            if teacher_top_indices.dtype not in (
                torch.uint8,
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
            ):
                raise ValueError("QESC teacher top-k indices must be integers.")
            if teacher_top_indices.numel() > 0:
                if teacher_top_indices.min().item() < 0:
                    raise ValueError(
                        "QESC teacher top-k indices contain negative values."
                    )
                if teacher_top_indices.max().item() >= experts:
                    raise ValueError(
                        "QESC teacher top-k indices exceed the router expert count."
                    )
            top_values = teacher_top_values
            top_indices = teacher_top_indices
            value_dtype = (
                compute_dtype if top_values.dtype == torch.float64 else top_values.dtype
            )
            check_rows = max(1, _QESC_MASK_CHUNK_ELEMENTS // top_k)
            for start in range(0, rows, check_rows):
                stop = min(start + check_rows, rows)
                values = top_values[start:stop].to(dtype=value_dtype)
                if not bool(torch.isfinite(values).all()):
                    raise ValueError("QESC teacher top-k values contain non-finite values.")
                del values
                if top_k > 1:
                    ordered = torch.sort(top_indices[start:stop], dim=-1, stable=True).values
                    if (ordered[:, 1:] == ordered[:, :-1]).any():
                        raise ValueError(
                            "QESC teacher top-k indices must be distinct within each row."
                        )
                    del ordered
        if variant == "shared_w":
            if teacher_inputs is None:
                raise ValueError("QESC shared_w control requires teacher_inputs.")
            if teacher_logits is None:
                raise ValueError("Qesc shared_w control requires teacher_logits.")
            if teacher_inputs.shape != student.shape:
                raise ValueError(
                    "QESC shared_w teacher/student input shapes must match."
                )
        metas.append(
            {
                "student_inputs": student,
                "top_values": top_values,
                "top_indices": top_indices,
                "teacher_inputs": teacher_inputs,
            }
        )

    return _qesc_solve_batches(
        metas, initial_weight, top_k=top_k, steps=steps, variant=variant
    )


def apply_router_calibration(
    router: torch.nn.Module,
    teacher_batch: Dict[str, Any],
    student_inputs: torch.Tensor,
    *,
    top_k: int,
    steps: int = 20,
    variant: str = "frozen_teacher",
) -> torch.Tensor:
    """Update a router's weight in place from one teacher/student batch.

    The live parameter keeps its dtype and shape. Optimization runs on a
    separate FP32 (or FP64) copy and is cast back before assignment.
    """
    weight = getattr(router, "weight", None)
    if not isinstance(weight, torch.nn.Parameter):
        raise ValueError("QESC router calibration requires a router with a 2-D `weight` parameter.")
    teacher_logits = teacher_batch.get("logits")
    teacher_inputs = teacher_batch.get("inputs")
    updated, _ = qesc_calibrate_router(
        teacher_logits,
        student_inputs,
        weight.detach(),
        top_k=top_k,
        steps=steps,
        variant=variant,
        teacher_inputs=teacher_inputs,
        teacher_top_values=teacher_batch.get("top_values"),
        teacher_top_indices=teacher_batch.get("top_indices"),
    )
    with torch.no_grad():
        weight.data.copy_(updated.to(device=weight.device, dtype=weight.dtype))
    return updated


def find_routers(model: torch.nn.Module) -> List[Tuple[str, torch.nn.Module]]:
    """Find learned router modules without relying on a model-specific name.

    The heuristic recognizes modules whose class name carries ``Router``/``Gate``
    or that expose ``top_k`` alongside a 2-D weight, as well as plain linear
    modules whose attribute path ends in ``router``. Callers must validate
    router outputs; unknown signatures fail closed.
    """
    routers: List[Tuple[str, torch.nn.Module]] = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 2:
            continue
        type_name = type(module).__name__
        leaf_name = name.rsplit(".", 1)[-1].lower()
        named_router = (
            leaf_name == "router"
            or leaf_name.startswith("router_")
            or leaf_name.endswith("_router")
        )
        if (
            "Router" in type_name
            or type_name.endswith("Gate")
            or getattr(module, "top_k", None) is not None
            or named_router
        ):
            routers.append((name, module))
    return routers


def validate_qesc_router(router: torch.nn.Module) -> None:
    """Reject router semantics that the plain-logit QESC objective cannot match.

    The objective updates only the router weight and uses unmodified logits for
    TopK selection. A learned bias or grouped TopK changes the actual expert
    set, so silently accepting it would calibrate against the wrong mask.
    """

    for module in router.modules():
        if isinstance(module, torch.nn.Linear) and module.bias is not None:
            raise NotImplementedError(
                "QESC router calibration does not support router bias; "
                "use a bias-free router or a plain logit router."
            )
    if getattr(router, "bias", None) is not None:
        raise NotImplementedError(
            "QESC router calibration does not support router bias; "
            "use a bias-free router or a plain logit router."
        )
    for name in ("e_score_correction_bias", "expert_bias"):
        bias = getattr(router, name, None)
        if torch.is_tensor(bias) and torch.count_nonzero(bias).item() != 0:
            raise NotImplementedError(
                f"QESC router calibration does not support non-zero {name}."
            )
    groups = None
    for name in ("num_group", "n_group", "num_expert_group"):
        value = getattr(router, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            groups = value
            break
    topk_group = getattr(router, "topk_group", None)
    if (
        isinstance(groups, int)
        and groups > 1
        and not (isinstance(topk_group, int) and topk_group >= groups)
    ):
        raise NotImplementedError(
            "QESC router calibration does not support group-limited TopK routing."
        )


def _extract_logits(
    output: Any,
    inputs: torch.Tensor,
    weight: torch.Tensor,
    valid: Optional[torch.Tensor],
) -> torch.Tensor:
    """Require an exposed raw projection, even when routing scores have the same shape."""
    rows, experts = inputs.shape[0], weight.shape[0]
    candidates = output if isinstance(output, (tuple, list)) else (output,)
    hidden = inputs.shape[-1]
    chunk_rows = max(1, _QESC_INPUT_CHUNK_ELEMENTS // max(hidden, experts, 1))
    for candidate in candidates:
        if not torch.is_tensor(candidate) or not candidate.is_floating_point() or not candidate.ndim:
            continue
        if candidate.shape[-1] != experts or candidate.numel() != rows * experts:
            continue
        candidate_rows = candidate.reshape(rows, experts)
        # Some routers project in their source dtype and widen the logits.
        # Others widen the operands before projecting.
        for dtype in dict.fromkeys((weight.dtype, candidate.dtype)):
            weight_dtype = weight.to(dtype)
            matched = True
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                if stop == start:
                    continue
                projected = torch.nn.functional.linear(
                    inputs[start:stop].to(dtype), weight_dtype
                )
                candidate_chunk = candidate_rows[start:stop]
                if valid is not None:
                    mask_chunk = valid[start:stop]
                    candidate_chunk = candidate_chunk[mask_chunk]
                    projected = projected[mask_chunk]
                if not torch.allclose(candidate_chunk, projected.to(candidate_chunk.dtype)):
                    matched = False
                    break
                del projected, candidate_chunk
                if valid is not None:
                    del mask_chunk
            if matched:
                return candidate_rows if valid is None else candidate_rows[valid]
    raise TypeError(
        "QESC teacher capture could not identify raw router logits from the router's "
        "input and weight. The router must expose its bias-free linear projection."
    )


def collect_qesc_teacher_cache(
    model: torch.nn.Module,
    batches: Iterable[Dict[str, Any]],
    *,
    top_k: int,
    device: Optional[torch.device] = None,
    variant: str = "frozen_teacher",
) -> Dict[int, Dict[int, Dict[str, torch.Tensor]]]:
    """Capture pre-quantization router targets, excluding padding rows.

    Frozen-teacher calibration stores only the Top-K values and indices, so
    memory scales with ``tokens * K`` rather than ``tokens * experts``. The
    ``shared_w`` negative control also stores the full logits and inputs.
    Returns ``{id(router): {batch_index: payload}}``.
    The tensors are detached CPU copies so the cache never retains a live model
    graph or accelerator memory.
    """
    _validate_variant(variant)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"QESC teacher top-k must be a positive integer, got {top_k!r}.")
    routers = find_routers(model)
    if not routers:
        raise ValueError("QESC teacher capture found no router modules.")
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    router_ids = {id(module) for _, module in routers}
    cache: Dict[int, Dict[int, Dict[str, torch.Tensor]]] = {
        rid: {} for rid in router_ids
    }
    batch_count = 0
    active_batch: Dict[str, Any] = {"mask": None}
    hooks = []

    def _make_hook(module: torch.nn.Module):
        rid = id(module)

        def hook(_module, args, kwargs, output):
            extra_tensors = [value for value in tuple(args[1:]) if torch.is_tensor(value)]
            for key, value in kwargs.items():
                if key in ("hidden_states", "x", "attention_mask", "padding_mask"):
                    continue
                if torch.is_tensor(value):
                    extra_tensors.append(value)
            if extra_tensors:
                raise NotImplementedError(
                    "QESC teacher capture only supports routers whose selection "
                    "depends on the hidden input and router weight alone."
                )
            inputs = None
            if args and isinstance(args[0], torch.Tensor):
                inputs = args[0]
            else:
                for key in ("hidden_states", "x"):
                    if isinstance(kwargs.get(key), torch.Tensor):
                        inputs = kwargs[key]
                        break
            if inputs is None:
                raise ValueError("QESC teacher capture saw a router without tensor input")
            experts = _module.weight.shape[0]
            inputs = inputs.reshape(-1, inputs.shape[-1])
            mask = active_batch.get("mask")
            valid = None
            if mask is not None:
                valid = mask.reshape(-1).to(device=inputs.device, dtype=torch.bool)
                if valid.numel() != inputs.shape[0]:
                    raise ValueError(
                        "QESC teacher capture attention mask row count "
                        f"({valid.numel()}) does not match router rows ({inputs.shape[0]})."
                    )
            logits = _extract_logits(output, inputs, _module.weight, valid)
            if variant == "frozen_teacher":
                top_values, top_indices = qesc_teacher_mask(logits, top_k)
                value_dtype = (
                    torch.float64 if logits.dtype == torch.float64 else torch.float32
                )
                index_dtype = (
                    torch.int16
                    if experts <= torch.iinfo(torch.int16).max
                    else torch.int32
                    if experts <= torch.iinfo(torch.int32).max
                    else torch.int64
                )
                payload = {
                    "top_values": top_values.detach().to(device="cpu", dtype=value_dtype, copy=True),
                    "top_indices": top_indices.detach().to(device="cpu", dtype=index_dtype, copy=True),
                }
            else:
                if valid is not None:
                    inputs = inputs[valid]
                value_dtype = (
                    torch.float64 if logits.dtype == torch.float64 else torch.float32
                )
                payload = {
                    "logits": logits.detach().to(device="cpu", dtype=value_dtype, copy=True),
                    "inputs": inputs.detach().to(device="cpu", dtype=value_dtype, copy=True),
                }
            if rid in active_batch:
                raise ValueError(
                    f"QESC teacher capture observed router {_module.__class__.__name__} "
                    "more than once in a single forward; shared or repeated routers "
                    "are not supported."
                )
            active_batch[rid] = payload

        return hook

    for _, module in routers:
        validate_qesc_router(module)
    for _, module in routers:
        hooks.append(module.register_forward_hook(_make_hook(module), with_kwargs=True))

    training_states = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.no_grad(), native_correction_precision(device):
            for batch_index, raw_batch in enumerate(batches):
                batch_count = batch_index + 1
                batch = dict(raw_batch)
                active_batch.clear()
                active_batch["mask"] = None
                mask = batch.get("attention_mask")
                if mask is not None:
                    active_batch["mask"] = mask.to(device=device)
                if "hidden" in batch:
                    hidden = batch["hidden"].to(device=device)
                    model(hidden)
                else:
                    ids = batch.get("input_ids")
                    if ids is None and batch.get("inputs_embeds") is None:
                        raise ValueError(
                            "QESC teacher capture requires each batch to provide "
                            "`input_ids`, `inputs_embeds` or `hidden`."
                        )
                    model_kwargs = {"use_cache": False}
                    for key in (
                        "input_ids",
                        "inputs_embeds",
                        "attention_mask",
                        "position_ids",
                        "position_embeddings",
                        "past_key_values",
                        "cache",
                    ):
                        value = batch.get(key)
                        if value is not None:
                            model_kwargs[key] = (
                                value.to(device=device) if torch.is_tensor(value) else value
                            )
                    model(**model_kwargs)
                for rid, payload in active_batch.items():
                    if not isinstance(rid, int):
                        continue
                    if rid in cache:
                        cache[rid][batch_index] = payload
    finally:
        for handle in hooks:
            handle.remove()
        for module, was_training in training_states.items():
            module.train(was_training)
    if batch_count == 0:
        raise ValueError("QESC teacher capture requires at least one calibration batch.")
    for per_batch in cache.values():
        if len(per_batch) != batch_count:
            raise ValueError(
                "QESC teacher capture did not observe every router on every batch "
                f"(observed {len(per_batch)}/{batch_count})."
            )
    return cache


def clear_qesc_teacher_cache(cache: Optional[Dict[int, Dict[int, Dict[str, torch.Tensor]]]]) -> None:
    if not cache:
        return
    for per_batch in cache.values():
        per_batch.clear()
    cache.clear()


__all__ = [
    "QESC_VARIANTS",
    "apply_router_calibration",
    "clear_qesc_teacher_cache",
    "collect_qesc_teacher_cache",
    "find_routers",
    "qesc_calibrate_from_batches",
    "qesc_calibrate_router",
    "qesc_teacher_mask",
    "validate_qesc_router",
]

QESC_VARIANTS = _QESC_VARIANTS
