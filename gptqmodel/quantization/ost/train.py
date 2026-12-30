# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""KL-Top distillation loop for the OSTQuant transformation parameters."""

from __future__ import annotations

from heapq import nlargest
from itertools import islice, repeat
from typing import Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from ...utils.attn_mask import position_ids_from_mask
from ...utils.deterministic_order import deterministic_topk
from ...utils.logger import setup_logger
from ..config import OST_TEACHER_CACHE_MODES
from .common import extract_logits as _extract_logits
from .optim import OstOptimizer, orthogonal_parameters, scaling_parameters
from .state import OstState, effective_outer_parameters, streamed_layer_parameters


log = setup_logger()

_TEACHER_CACHE_INDEX_DTYPE = torch.int32
_TEACHER_CACHE_INDEX_BYTES = 4
_TEACHER_CACHE_ROW_OVERHEAD_BYTES = 64
# Boundary ties can require full-vocabulary integer keys for a chunk.
_TEACHER_TOPK_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _teacher_topk(
    teacher_logits: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select the teacher's top-k classes for already-masked token rows."""

    vocab = teacher_logits.shape[-1]
    top_k = min(int(top_k), vocab)
    if teacher_logits.element_size() > 4:
        indices = teacher_logits.argsort(dim=-1, descending=True, stable=True)[..., :top_k].clone()
        return teacher_logits.gather(-1, indices), indices
    return deterministic_topk(teacher_logits, top_k)


def _kl_chunk_size(chunk_size: int, vocab: int) -> int:
    return min(chunk_size, max(1, _TEACHER_TOPK_CHUNK_ELEMENTS // max(1, vocab)))


def _kl_top_chunk(
    student_chunk: torch.Tensor,
    top_teacher: torch.Tensor,
    indices: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    top_student = (
        student_chunk.gather(-1, indices)
        if positions is None
        else student_chunk[positions[:, None], indices]
    )
    return F.kl_div(
        F.log_softmax(top_student.float(), dim=-1),
        F.softmax(top_teacher.float(), dim=-1),
        reduction="sum",
    )


def kl_top_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *,
    top_k: int = 1000,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """KL divergence over the teacher's top-k classes only.

    The teacher's top-k indices select the classes for both models. Each
    distribution is normalized over those classes.
    """

    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "OSTQuant: student and teacher logits have different shapes "
            f"({tuple(student_logits.shape)} vs {tuple(teacher_logits.shape)})."
        )
    if top_k < 1:
        raise ValueError(f"OSTQuant: `top_k` must be >= 1, got {top_k!r}.")
    if chunk_size < 1:
        raise ValueError(f"OSTQuant: `chunk_size` must be >= 1, got {chunk_size!r}.")

    vocab = teacher_logits.shape[-1]
    top_k = min(int(top_k), vocab)
    chunk_size = _kl_chunk_size(chunk_size, vocab)
    student = student_logits.reshape(-1, vocab)
    teacher = teacher_logits.reshape(-1, vocab)
    mask = None
    if attention_mask is not None:
        mask = attention_mask.reshape(-1).to(dtype=torch.bool)
        if mask.numel() != student.shape[0]:
            raise ValueError("OSTQuant: the attention mask does not match the logits.")

    total = student.new_zeros(())
    count = 0
    mask_chunks = repeat(None) if mask is None else mask.split(chunk_size)
    for teacher_chunk, student_chunk, keep in zip(teacher.split(chunk_size), student.split(chunk_size), mask_chunks):
        # Filter the teacher rows, but pass student positions so autograd does
        # not retain a filtered full-vocabulary student copy until backward.
        positions = None
        if keep is not None:
            if not bool(keep.all()):
                positions = keep.nonzero(as_tuple=True)[0]
                if positions.numel() == 0:
                    continue
                teacher_chunk = teacher_chunk[positions]
        top_teacher, indices = _teacher_topk(teacher_chunk, top_k)
        total = total + _kl_top_chunk(student_chunk, top_teacher, indices, positions)
        count += teacher_chunk.shape[0]
    if count == 0:
        # Keep the graph alive without reading excluded logits: reducing them
        # in FP32 can overflow to infinity before multiplying by zero.
        return student_logits.reshape(-1)[:0].float().sum()
    return total / count


def _cacheable_teacher_topk(
    logits: torch.Tensor,
    mask: torch.Tensor,
    valid_tokens: int,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select valid-token top-k for one row without copying full-width logits."""

    if logits.shape[:2] != mask.shape:
        raise ValueError("OSTQuant: the attention mask does not match the logits.")
    return _teacher_topk_bundle(logits, mask, valid_tokens, top_k)


def _teacher_topk_bundle(
    logits: torch.Tensor,
    mask: Optional[torch.Tensor],
    valid_tokens: int,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract compact top-k rows so the full-width teacher logits can go."""

    vocab = logits.shape[-1]
    top_k = min(int(top_k), vocab)
    if mask is not None and logits.shape[:2] != mask.shape:
        raise ValueError("OSTQuant: the attention mask does not match the logits.")
    chunk_size = _kl_chunk_size(4096, vocab)
    rows = logits.reshape(-1, vocab)
    mask_rows = None if mask is None else mask.reshape(-1)
    values = rows.new_empty((valid_tokens, top_k))
    indices = torch.empty((valid_tokens, top_k), dtype=torch.long, device=logits.device)
    count = 0
    mask_chunks = repeat(None) if mask_rows is None else mask_rows.split(chunk_size)
    for teacher_chunk, keep in zip(rows.split(chunk_size), mask_chunks):
        if keep is not None and not bool(keep.all()):
            positions = keep.nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                continue
            teacher_chunk = teacher_chunk[positions]
        top_values, top_indices = _teacher_topk(teacher_chunk, top_k)
        take = top_values.shape[0]
        if take == 0:
            continue
        values[count:count + take].copy_(top_values)
        indices[count:count + take].copy_(top_indices)
        count += take
    if count != valid_tokens:
        raise ValueError(
            "OSTQuant: teacher top-k extraction did not match the valid token count "
            f"({count} != {valid_tokens})."
        )
    return values, indices


def _kl_top_cached_loss(
    student_logits: torch.Tensor,
    mask: torch.Tensor,
    teacher_row: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """KL over cached teacher top-k, gathering only selected student classes."""

    if student_logits.shape[:2] != mask.shape:
        raise ValueError("OSTQuant: the attention mask does not match the logits.")
    top_teacher, indices = teacher_row
    device = student_logits.device
    vocab = student_logits.shape[-1]
    student_rows = student_logits.reshape(-1, vocab)
    mask_rows = mask.reshape(-1)
    # Batch transfers within the KL element budget. Larger rows stage one
    # chunk at a time to bound the extra device memory for teacher values.
    if top_teacher.device != device and top_teacher.numel() <= _TEACHER_TOPK_CHUNK_ELEMENTS:
        top_teacher = top_teacher.to(device)
        indices = indices.to(device=device, dtype=torch.int64)
    chunk_size = _kl_chunk_size(4096, vocab)
    total = student_logits.new_zeros(())
    all_valid = top_teacher.shape[0] == mask_rows.numel()
    count = 0
    for student, keep in zip(student_rows.split(chunk_size), mask_rows.split(chunk_size)):
        positions = None if all_valid else keep.nonzero(as_tuple=True)[0]
        tokens = student.shape[0] if positions is None else positions.numel()
        if tokens == 0:
            continue
        end = count + tokens
        total = total + _kl_top_chunk(
            student,
            top_teacher[count:end].to(device),
            indices[count:end].to(device=device, dtype=torch.int64),
            positions,
        )
        count = end
    if count != top_teacher.shape[0]:
        raise ValueError("OSTQuant: the teacher cache does not match the student's valid tokens.")
    if count == 0:
        return student_logits.reshape(-1)[:0].float().sum()
    return total / count


_TOKEN_KEYS = frozenset({"input_ids", "attention_mask", "position_ids", "labels"})


def _iter_batch_rows(batch: Dict[str, torch.Tensor]) -> Iterable[Dict[str, torch.Tensor]]:
    """Yield the usable, trimmed rows from a prepared calibration batch.

    Prepared batches are already padded to a common width. Splitting them into
    rows lets the training loop regroup rows across source batches, so the
    optimizer batch size no longer has to match ``CalibrationConfig.batch_size``.
    """

    input_ids = batch.get("input_ids")
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError("OSTQuant: every calibration batch must carry an `input_ids` tensor.")
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.dim() != 2:
        raise ValueError(
            "OSTQuant: calibration `input_ids` must be one or two dimensional, "
            f"got {tuple(input_ids.shape)}."
        )
    token_fields = {"input_ids": input_ids}
    for key in ("attention_mask", "position_ids", "labels"):
        value = batch.get(key)
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"OSTQuant: calibration `{key}` must be a tensor.")
        if value.dim() == 1:
            value = value.unsqueeze(0)
        if key == "position_ids" and value.shape == (1, input_ids.shape[1]):
            value = value.expand_as(input_ids)
        if value.shape != input_ids.shape:
            raise ValueError(
                f"OSTQuant: calibration `{key}` must match `input_ids`, "
                f"got {tuple(value.shape)} and {tuple(input_ids.shape)}."
            )
        token_fields[key] = value

    if input_ids.shape[1] == 0:
        return
    rows = input_ids.shape[0]
    for index in range(rows):
        row = {key: value[index : index + 1] for key, value in token_fields.items()}
        for key, value in batch.items():
            if key in _TOKEN_KEYS:
                continue
            if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == rows:
                row[key] = value[index : index + 1]
            else:
                row[key] = value
        trimmed = _trim_row(row)
        if trimmed is not None:
            yield trimmed


def _trim_row(row: Dict[str, torch.Tensor]) -> Optional[Dict[str, torch.Tensor]]:
    """Drop padding at the edges so a regrouped micro-batch stays tight."""

    mask = row.get("attention_mask")
    if mask is None:
        return row
    keep = mask[0].to(dtype=torch.bool)
    if bool(keep.all()):
        return row
    positions = keep.nonzero(as_tuple=False).flatten()
    if positions.numel() == 0:
        return None
    start = int(positions[0])
    end = int(positions[-1]) + 1
    if start == 0 and end == int(row["input_ids"].shape[1]):
        return row
    return {
        key: value[:, start:end] if key in _TOKEN_KEYS else value
        for key, value in row.items()
    }


def _collate_rows(
    rows: Sequence[Dict[str, torch.Tensor]],
    *,
    padding_side: str,
    pad_token_id: int,
) -> Dict[str, torch.Tensor]:
    """Pad and stack single rows into one micro-batch."""

    if not rows:
        raise ValueError("OSTQuant: a micro-batch must contain at least one row.")
    if padding_side not in ("left", "right"):
        raise ValueError(f"OSTQuant: unsupported calibration padding side {padding_side!r}.")
    input_ids = [row["input_ids"][0] for row in rows]
    masks = [
        row["attention_mask"][0].bool() if "attention_mask" in row else torch.ones_like(ids, dtype=torch.bool)
        for row, ids in zip(rows, input_ids)
    ]
    positions = [
        row["position_ids"][0] if "position_ids" in row else position_ids_from_mask(mask)
        for row, mask in zip(rows, masks)
    ]
    batch = {
        "input_ids": pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id, padding_side=padding_side),
        "attention_mask": pad_sequence(masks, batch_first=True, padding_side=padding_side),
        "position_ids": pad_sequence(positions, batch_first=True, padding_value=1, padding_side=padding_side),
    }
    collated_keys = frozenset(batch)
    extra_keys = rows[0].keys() - collated_keys
    if any(row.keys() - collated_keys != extra_keys for row in rows[1:]):
        raise ValueError("OSTQuant: extra calibration keys must match across rows in a micro-batch.")
    for key in sorted(extra_keys):
        values = [row[key] for row in rows]
        if key == "labels":
            batch[key] = pad_sequence(
                [value[0] for value in values],
                batch_first=True,
                padding_value=-100,
                padding_side=padding_side,
            )
        elif all(isinstance(value, torch.Tensor) and value.shape[:1] == (1,) for value in values):
            batch[key] = torch.cat(values, dim=0)
        elif len(values) == 1 or (
            not isinstance(values[0], torch.Tensor)
            and all(not isinstance(value, torch.Tensor) and value == values[0] for value in values[1:])
        ):
            batch[key] = values[0]
        else:
            raise ValueError(f"OSTQuant: cannot collate calibration key `{key}`.")
    return batch


def _valid_token_count(batch: Dict[str, torch.Tensor]) -> int:
    mask = batch.get("attention_mask")
    if mask is None:
        return int(batch["input_ids"].numel())
    return int(mask.to(dtype=torch.bool).sum().item())


def _iter_keyed_batch_rows(
    batches: Sequence[Dict[str, torch.Tensor]],
) -> Iterable[Tuple[Tuple[int, int], Dict[str, torch.Tensor]]]:
    """Yield every usable row with a stable key for the teacher cache."""

    for batch_index, batch in enumerate(batches):
        for row_index, row in enumerate(_iter_batch_rows(batch)):
            yield (batch_index, row_index), row


def _keyed_row_iter(
    batches: Sequence[Dict[str, torch.Tensor]],
    seed: int,
) -> Iterable[Tuple[Tuple[int, int], Dict[str, torch.Tensor]]]:
    """Cycle shuffled batches while each sweep contains usable rows."""

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    while True:
        found_row = False
        for index in torch.randperm(len(batches), generator=generator).tolist():
            for row_index, row in enumerate(_iter_batch_rows(batches[index])):
                found_row = True
                yield (index, row_index), row
        if not found_row:
            raise ValueError("OSTQuant: no valid calibration tokens were found.")


def _row_iter(
    batches: Sequence[Dict[str, torch.Tensor]],
    seed: int,
) -> Iterable[Dict[str, torch.Tensor]]:
    """Cycle shuffled batches while each sweep contains usable rows."""

    for _, row in _keyed_row_iter(batches, seed):
        yield row


def _calibration_row_counts(
    batches: Sequence[Dict[str, torch.Tensor]],
) -> Dict[Tuple[int, int], int]:
    """Count valid tokens once per calibration row before training starts."""

    counts: Dict[Tuple[int, int], int] = {}
    for key, row in _iter_keyed_batch_rows(batches):
        counts[key] = _valid_token_count(row)
    if not counts:
        raise ValueError("OSTQuant: no valid calibration tokens were found.")
    return counts


class _TeacherTopKCache:
    """Per-row teacher top-k storage that survives optimizer steps."""

    def __init__(self, mode: str, device: torch.device, max_bytes: Optional[int]):
        self.mode = mode
        self.device = device
        self.max_bytes = max_bytes
        self.entries: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.teacher_forwards = 0
        self.teacher_rows = 0
        self.hits = 0
        self.misses = 0
        self.stored_bytes = 0

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    def check_budget(self, row_bytes: int) -> bool:
        if self.max_bytes is None:
            return True
        required = self.stored_bytes + row_bytes + (len(self.entries) + 1) * _TEACHER_CACHE_ROW_OVERHEAD_BYTES
        if required <= self.max_bytes:
            return True
        self.entries.clear()
        self.stored_bytes = 0
        self.mode = "none"
        log.warn("OSTQuant: the actual teacher top-k cache exceeds its budget and will be disabled.")
        return False

    def store(
        self,
        key: Tuple[int, int],
        values: torch.Tensor,
        indices: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        storage_device = torch.device("cpu") if self.mode == "cpu" else self.device
        values = values.detach().to(storage_device)
        indices = indices.detach().to(device=storage_device, dtype=_TEACHER_CACHE_INDEX_DTYPE)
        self.entries[key] = (values, indices)
        self.stored_bytes += (
            values.numel() * values.element_size()
            + indices.numel() * indices.element_size()
        )
        return values, indices


def _estimate_teacher_cache_bytes(
    *,
    top_k: int,
    value_size: int,
    row_counts: Sequence[int],
    max_rows: int,
) -> int:
    # A partial sweep can draw the longest rows first.
    tokens = sum(row_counts) if max_rows >= len(row_counts) else sum(nlargest(max_rows, row_counts))
    per_token = top_k * (value_size + _TEACHER_CACHE_INDEX_BYTES)
    return tokens * per_token + max_rows * _TEACHER_CACHE_ROW_OVERHEAD_BYTES


def _resolve_teacher_cache(
    mode: str,
    max_mb: int,
    *,
    top_k: int,
    value_size: int,
    row_counts: Sequence[int],
    steps: int,
    batch_size: int,
) -> Tuple[str, int]:
    if mode == "none":
        return "none", 0
    max_rows = min(len(row_counts), steps * batch_size)
    estimated = _estimate_teacher_cache_bytes(
        top_k=top_k,
        value_size=value_size,
        row_counts=row_counts,
        max_rows=max_rows,
    )
    budget = int(max_mb) * 1024 * 1024
    if mode == "auto":
        if estimated > budget:
            log.warn(
                "OSTQuant: the teacher top-k cache is estimated at %.1f MiB, "
                "above the %.1f MiB budget; disabling it. Set "
                "`ost_teacher_cache='cpu'` to keep it.",
                estimated / (1024 * 1024),
                budget / (1024 * 1024),
            )
            return "none", estimated
        return "cpu", estimated
    if estimated > budget:
        log.warn(
            "OSTQuant: the teacher top-k cache is estimated at %.1f MiB, "
            "above the %.1f MiB `ost_teacher_cache_max_mb` budget; "
            "keeping the explicitly requested `%s` placement.",
            estimated / (1024 * 1024),
            budget / (1024 * 1024),
            mode,
        )
    return mode, estimated


def _has_stateful_rope(model: torch.nn.Module) -> bool:
    for module in model.modules():
        rope_type = getattr(module, "rope_type", None)
        types = rope_type.values() if isinstance(rope_type, dict) else (rope_type,)
        if any(isinstance(mode, str) and ("dynamic" in mode or mode == "longrope") for mode in types):
            return True
    return False


def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            value = value.to(device, non_blocking=True)
            # Calibration may have been prepared under inference mode.
            moved[key] = value.clone() if value.is_inference() else value
        else:
            moved[key] = value
    moved.setdefault("use_cache", False)
    return moved


def _verification_batch(
    batches: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    micro_batch_size: int,
    padding_side: str,
    pad_token_id: int,
) -> Dict[str, torch.Tensor]:
    """Use up to one micro-batch from the first prepared batch with valid rows."""

    for batch in batches:
        rows = list(islice(_iter_batch_rows(batch), micro_batch_size))
        if rows:
            return _move_batch(
                _collate_rows(rows, padding_side=padding_side, pad_token_id=pad_token_id),
                device,
            )
    raise ValueError("OSTQuant: no valid calibration tokens were found.")


def train_ost_transforms(
    state: OstState,
    model: torch.nn.Module,
    batches: Sequence[Dict[str, torch.Tensor]],
    *,
    steps: int,
    learning_rate: float,
    scaling_learning_rate: float,
    top_k: int,
    seed: int,
    device: torch.device,
    batch_size: int = 8,
    micro_batch_size: int = 1,
    padding_side: str = "right",
    pad_token_id: int = 0,
    teacher_cache: str = "auto",
    teacher_cache_max_mb: int = 2048,
) -> Dict[str, float]:
    """Optimize the transformations against the teacher in evaluation mode.

    ``batch_size`` is the number of calibration rows that contribute to one
    optimizer step. Those rows are processed in ``micro_batch_size`` chunks and
    their token-weighted KL gradients are accumulated before the step, so a
    large optimizer batch does not require a matching forward batch in memory.
    ``teacher_cache`` stores the teacher's per-row top-k logits so a row that
    reappears in a later step does not rerun the frozen teacher forward.
    """

    if steps <= 0:
        return {"steps": 0, "initial_loss": 0.0, "final_loss": 0.0, "orthogonality_error": 0.0}
    if not batches:
        raise ValueError("OSTQuant: at least one calibration batch is required.")
    if top_k < 1:
        raise ValueError(f"OSTQuant: `top_k` must be >= 1, got {top_k!r}.")
    for name, value in (("batch_size", batch_size), ("micro_batch_size", micro_batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"OSTQuant: `{name}` must be an integer >= 1, got {value!r}.")
    if micro_batch_size > batch_size:
        raise ValueError(
            f"OSTQuant: `micro_batch_size` ({micro_batch_size}) must not exceed "
            f"`batch_size` ({batch_size})."
        )
    if not isinstance(teacher_cache, str) or teacher_cache not in OST_TEACHER_CACHE_MODES:
        raise ValueError(
            f"OSTQuant: `teacher_cache` must be one of {list(OST_TEACHER_CACHE_MODES)}, "
            f"got {teacher_cache!r}."
        )
    if (
        isinstance(teacher_cache_max_mb, bool)
        or not isinstance(teacher_cache_max_mb, int)
        or teacher_cache_max_mb < 1
    ):
        raise ValueError(
            f"OSTQuant: `teacher_cache_max_mb` must be an integer >= 1, "
            f"got {teacher_cache_max_mb!r}."
        )

    transform_parameters = [parameter for _, parameter in state.parameters()]
    optimizer = OstOptimizer(
        orthogonal_parameters(state),
        scaling_parameters(state),
        rotation_learning_rate=learning_rate,
        scaling_learning_rate=scaling_learning_rate,
    )
    row_counts = _calibration_row_counts(batches)
    if teacher_cache != "none":
        if model.training:
            log.warn("OSTQuant: disabling the teacher cache because the model is in training mode.")
            teacher_cache = "none"
        elif micro_batch_size > 1 or _has_stateful_rope(model):
            # Padding, batch shape or prior sequence lengths can change teacher logits.
            log.warn("OSTQuant: disabling the teacher cache, which requires single-row micro-batches and fixed RoPE.")
            teacher_cache = "none"

    cache_mode, cache_bytes = _resolve_teacher_cache(
        teacher_cache,
        teacher_cache_max_mb,
        top_k=top_k,
        value_size=next(model.parameters()).element_size(),
        row_counts=tuple(row_counts.values()),
        steps=steps,
        batch_size=batch_size,
    )
    cache = _TeacherTopKCache(
        cache_mode,
        device,
        max_bytes=teacher_cache_max_mb * 1024 * 1024 if teacher_cache == "auto" else None,
    )
    if cache.enabled:
        log.info(
            "OSTQuant: teacher top-k cache=%s (estimated %.1f MiB).",
            cache.mode,
            cache_bytes / (1024 * 1024),
        )
    iterator = _keyed_row_iter(batches, seed)
    initial_loss: Optional[float] = None
    final_loss = 0.0
    log_every = max(1, steps // 10)

    for step in range(steps):
        keyed_rows = [next(iterator) for _ in range(batch_size)]
        global_count = sum(row_counts[key] for key, _ in keyed_rows)
        optimizer.zero_grad()
        step_loss = torch.zeros((), device=device, dtype=torch.float32)
        for start in range(0, len(keyed_rows), micro_batch_size):
            chunk = keyed_rows[start : start + micro_batch_size]
            chunk_rows = [row for _, row in chunk]
            micro_count = sum(row_counts[key] for key, _ in chunk)
            batch = _move_batch(
                _collate_rows(
                    chunk_rows,
                    padding_side=padding_side,
                    pad_token_id=pad_token_id,
                ),
                device,
            )
            key = chunk[0][0]
            teacher_row = cache.entries.get(key)
            if teacher_row is None:
                with torch.no_grad():
                    teacher_logits = _extract_logits(model(**batch))
                cache.teacher_forwards += 1
                cache.teacher_rows += len(chunk)
                store_teacher = False
                if cache.enabled:
                    cache.misses += 1
                    k = min(top_k, teacher_logits.shape[-1])
                    row_bytes = micro_count * k * (teacher_logits.element_size() + _TEACHER_CACHE_INDEX_BYTES)
                    store_teacher = cache.check_budget(row_bytes)
                compact = _teacher_topk_bundle(
                    teacher_logits,
                    batch["attention_mask"],
                    micro_count,
                    top_k,
                )
                del teacher_logits
                if store_teacher:
                    teacher_row = cache.store(key, *compact)
                else:
                    teacher_row = compact
                del compact
            else:
                cache.hits += 1

            with torch.enable_grad(), streamed_layer_parameters(state, fake_quant=True):
                student_logits = _extract_logits(
                    torch.func.functional_call(
                        model,
                        effective_outer_parameters(state, fake_quant=True, include_head=state.lm_head),
                        args=(),
                        kwargs=batch,
                    )
                )
                loss = _kl_top_cached_loss(student_logits, batch["attention_mask"], teacher_row)
                del student_logits
                del teacher_row
                weight = micro_count / global_count
                (loss * weight).backward(inputs=transform_parameters)
            step_loss += loss.detach().float() * weight
            del batch, loss
        optimizer.step(steps)
        optimizer.zero_grad()
        value = float(step_loss)
        if initial_loss is None:
            initial_loss = value
        final_loss = value
        del keyed_rows

        if step % log_every == 0 or step == steps - 1:
            log.info(
                "OSTQuant: step %d/%d loss=%.6f", step + 1, steps, value
            )

    error = optimizer.orthogonality_error()
    if error > 1e-3:
        log.warn("OSTQuant: orthogonal transform drift after training is %.3e", error)
    return {
        "steps": steps,
        "initial_loss": float(initial_loss or 0.0),
        "final_loss": float(final_loss),
        "orthogonality_error": float(error),
        "optimizer_batch_size": batch_size,
        "micro_batch_size": micro_batch_size,
        "teacher_cache": cache.mode,
        "teacher_forwards": cache.teacher_forwards,
        "teacher_rows": cache.teacher_rows,
        "teacher_cache_hits": cache.hits,
        "teacher_cache_misses": cache.misses,
        "teacher_cache_estimated_mb": cache_bytes / (1024 * 1024),
        "teacher_cache_stored_mb": cache.stored_bytes / (1024 * 1024),
    }


__all__ = ["kl_top_loss", "train_ost_transforms"]
