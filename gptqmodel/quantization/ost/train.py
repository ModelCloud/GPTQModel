# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""KL-Top distillation loop for the OSTQuant transformation parameters."""

from __future__ import annotations

from itertools import islice
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from ...utils.attn_mask import position_ids_from_mask
from ...utils.logger import setup_logger
from ..config import OST_TEACHER_CACHE_MODES
from .optim import OstOptimizer, orthogonal_parameters, scaling_parameters
from .state import OstState, effective_outer_parameters, streamed_layer_parameters


log = setup_logger()

_TEACHER_CACHE_INDEX_DTYPE = torch.int32
_TEACHER_CACHE_INDEX_BYTES = 4
_TEACHER_CACHE_ROW_OVERHEAD_BYTES = 64


def _extract_logits(outputs) -> torch.Tensor:
    logits = getattr(outputs, "logits", None)
    if logits is None and isinstance(outputs, (tuple, list)):
        logits = outputs[0]
    if not isinstance(logits, torch.Tensor):
        raise TypeError("OSTQuant: the model forward did not return logits.")
    return logits


def _teacher_topk(
    teacher_logits: torch.Tensor,
    top_k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select the teacher's top-k classes for already-masked token rows."""

    vocab = teacher_logits.shape[-1]
    top_k = min(int(top_k), vocab)
    return teacher_logits.topk(top_k, dim=-1, sorted=False)


def _kl_top_chunk(
    student_chunk: torch.Tensor,
    top_teacher: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    top_student = student_chunk.gather(-1, indices)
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
    student = student_logits.reshape(-1, vocab)
    teacher = teacher_logits.reshape(-1, vocab)
    mask = None
    if attention_mask is not None:
        mask = attention_mask.reshape(-1).to(dtype=torch.bool)
        if mask.numel() != student.shape[0]:
            raise ValueError("OSTQuant: the attention mask does not match the logits.")

    total = student.new_zeros(())
    count = 0
    for start in range(0, student.shape[0], chunk_size):
        end = min(start + chunk_size, student.shape[0])
        teacher_chunk = teacher[start:end]
        student_chunk = student[start:end]
        if mask is not None:
            keep = mask[start:end]
            if not bool(keep.any()):
                continue
            teacher_chunk = teacher_chunk[keep]
            student_chunk = student_chunk[keep]
        top_teacher, indices = _teacher_topk(teacher_chunk, top_k)
        total = total + _kl_top_chunk(student_chunk, top_teacher, indices)
        count += teacher_chunk.shape[0]
    if count == 0:
        # Keep the graph alive without changing the parameters.
        return student_logits.float().sum() * 0.0
    return total / count


def _kl_top_cached_loss(
    student_logits: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    teacher_rows: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """KL over cached teacher top-k rows, aligned by the student's valid tokens."""

    if chunk_size < 1:
        raise ValueError(f"OSTQuant: `chunk_size` must be >= 1, got {chunk_size!r}.")
    if len(teacher_rows) != student_logits.shape[0]:
        raise ValueError(
            "OSTQuant: the teacher cache does not match the student batch "
            f"({len(teacher_rows)} rows vs {student_logits.shape[0]})."
        )

    vocab = student_logits.shape[-1]
    total = student_logits.new_zeros(())
    count = 0
    for row_index, (top_teacher, indices) in enumerate(teacher_rows):
        student_row = student_logits[row_index]
        if attention_mask is not None:
            keep = attention_mask[row_index].to(dtype=torch.bool)
            student_row = student_row[keep]
        else:
            student_row = student_row.reshape(-1, vocab)
        if student_row.shape[0] != top_teacher.shape[0]:
            raise ValueError(
                "OSTQuant: the teacher cache does not match the student's valid tokens "
                f"({top_teacher.shape[0]} vs {student_row.shape[0]})."
            )
        top_teacher = top_teacher.to(student_row.device)
        indices = indices.to(student_row.device, dtype=torch.int64)
        for start in range(0, student_row.shape[0], chunk_size):
            end = min(start + chunk_size, student_row.shape[0])
            total = total + _kl_top_chunk(
                student_row[start:end],
                top_teacher[start:end],
                indices[start:end],
            )
            count += end - start
    if count == 0:
        return student_logits.float().sum() * 0.0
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
) -> Tuple[Dict[Tuple[int, int], int], int]:
    """Count valid tokens once per calibration row before training starts."""

    counts: Dict[Tuple[int, int], int] = {}
    total_tokens = 0
    for key, row in _iter_keyed_batch_rows(batches):
        count = _valid_token_count(row)
        counts[key] = count
        total_tokens += count
    if not counts:
        raise ValueError("OSTQuant: no valid calibration tokens were found.")
    return counts, total_tokens


class _TeacherTopKCache:
    """Per-row teacher top-k storage that survives optimizer steps."""

    def __init__(self, mode: str, device: torch.device):
        self.mode = mode
        self.device = device
        self.entries: Dict[Hashable, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.teacher_forwards = 0
        self.teacher_rows = 0
        self.hits = 0
        self.misses = 0
        self.stored_bytes = 0

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    def lookup(self, key: Hashable) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        return self.entries.get(key)

    def store(
        self,
        key: Hashable,
        values: torch.Tensor,
        indices: torch.Tensor,
    ) -> None:
        values = values.detach()
        indices = indices.detach().to(dtype=_TEACHER_CACHE_INDEX_DTYPE)
        if self.mode == "cpu":
            values = values.to("cpu")
            indices = indices.to("cpu")
        elif self.mode == "device":
            values = values.to(self.device)
            indices = indices.to(self.device)
        self.entries[key] = (values, indices)
        self.teacher_rows += 1
        self.stored_bytes += (
            values.numel() * values.element_size()
            + indices.numel() * indices.element_size()
        )


def _estimate_teacher_cache_bytes(
    *,
    top_k: int,
    value_size: int,
    corpus_rows: int,
    total_tokens: int,
    max_rows: int,
) -> int:
    if corpus_rows <= 0:
        return 0
    if max_rows >= corpus_rows:
        tokens = total_tokens
    else:
        tokens = (total_tokens * max_rows + corpus_rows - 1) // corpus_rows
    per_token = top_k * (value_size + _TEACHER_CACHE_INDEX_BYTES)
    return tokens * per_token + max_rows * _TEACHER_CACHE_ROW_OVERHEAD_BYTES


def _resolve_teacher_cache(
    mode: str,
    max_mb: int,
    *,
    top_k: int,
    value_size: int,
    corpus_rows: int,
    total_tokens: int,
    steps: int,
    batch_size: int,
) -> Tuple[str, int]:
    if mode == "none":
        return "none", 0
    max_rows = min(corpus_rows, steps * batch_size)
    estimated = _estimate_teacher_cache_bytes(
        top_k=top_k,
        value_size=value_size,
        corpus_rows=corpus_rows,
        total_tokens=total_tokens,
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
    row_counts, total_tokens = _calibration_row_counts(batches)
    value_size = torch.empty((), dtype=next(model.parameters()).dtype).element_size()
    if teacher_cache != "none" and model.training:
        log.warn(
            "OSTQuant: the teacher cache requires evaluation mode; disabling it."
        )
        teacher_cache = "none"
    cache_mode, cache_bytes = _resolve_teacher_cache(
        teacher_cache,
        teacher_cache_max_mb,
        top_k=top_k,
        value_size=value_size,
        corpus_rows=len(row_counts),
        total_tokens=total_tokens,
        steps=steps,
        batch_size=batch_size,
    )
    cache = _TeacherTopKCache(cache_mode, device)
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
        rows = [row for _, row in keyed_rows]
        global_count = sum(row_counts[key] for key, _ in keyed_rows)
        optimizer.zero_grad()
        step_loss = 0.0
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
            if cache.enabled:
                cached_rows: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
                missing: List[Tuple[int, Tuple[int, int], Dict[str, torch.Tensor]]] = []
                for local_index, (key, row) in enumerate(chunk):
                    entry = cache.lookup(key)
                    if entry is None:
                        missing.append((local_index, key, row))
                        cached_rows.append(None)
                    else:
                        cached_rows.append(entry)
                        cache.hits += 1
                if missing:
                    cache.misses += len(missing)
                    teacher_batch = _move_batch(
                        _collate_rows(
                            [row for _, _, row in missing],
                            padding_side=padding_side,
                            pad_token_id=pad_token_id,
                        ),
                        device,
                    )
                    with torch.no_grad():
                        teacher_logits = _extract_logits(model(**teacher_batch))
                    cache.teacher_forwards += 1
                    teacher_mask = teacher_batch.get("attention_mask")
                    for local_index, key, _ in missing:
                        teacher_row = teacher_logits[local_index]
                        if teacher_mask is not None:
                            teacher_row = teacher_row[
                                teacher_mask[local_index].to(dtype=torch.bool)
                            ]
                        else:
                            teacher_row = teacher_row.reshape(-1, teacher_row.shape[-1])
                        top_teacher, indices = _teacher_topk(teacher_row, top_k)
                        cache.store(key, top_teacher, indices)
                        cached_rows[local_index] = cache.lookup(key)
                    del teacher_batch, teacher_logits
                teacher_rows = [entry for entry in cached_rows if entry is not None]
                if len(teacher_rows) != len(chunk):
                    raise RuntimeError("OSTQuant: the teacher cache did not fill every row.")
                with torch.enable_grad(), streamed_layer_parameters(state, fake_quant=True):
                    student_logits = _extract_logits(
                        torch.func.functional_call(
                            model,
                            effective_outer_parameters(
                                state, fake_quant=True, include_head=state.lm_head
                            ),
                            args=(),
                            kwargs=batch,
                        )
                    )
                    loss = _kl_top_cached_loss(
                        student_logits,
                        batch.get("attention_mask"),
                        teacher_rows,
                    )
                    weight = micro_count / global_count
                    (loss * weight).backward(inputs=transform_parameters)
            else:
                with torch.no_grad():
                    teacher_logits = _extract_logits(model(**batch))
                cache.teacher_forwards += 1
                cache.teacher_rows += len(chunk)
                with torch.enable_grad(), streamed_layer_parameters(state, fake_quant=True):
                    student_logits = _extract_logits(
                        torch.func.functional_call(
                            model,
                            effective_outer_parameters(
                                state, fake_quant=True, include_head=state.lm_head
                            ),
                            args=(),
                            kwargs=batch,
                        )
                    )
                    loss = kl_top_loss(
                        student_logits,
                        teacher_logits,
                        batch.get("attention_mask"),
                        top_k=top_k,
                    )
                    weight = micro_count / global_count
                    (loss * weight).backward(inputs=transform_parameters)
            step_loss += float(loss.detach()) * weight
            del batch, student_logits, loss
            if not cache.enabled:
                del teacher_logits
        optimizer.step(steps)
        optimizer.zero_grad()
        value = step_loss
        if initial_loss is None:
            initial_loss = value
        final_loss = value
        del keyed_rows, rows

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
