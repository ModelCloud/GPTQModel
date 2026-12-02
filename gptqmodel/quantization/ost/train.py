# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""KL-Top distillation loop for the OSTQuant transformation parameters."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn.functional as F

from ...utils.logger import setup_logger
from .optim import OstOptimizer, orthogonal_parameters, scaling_parameters
from .state import OstState, effective_outer_parameters, streamed_layer_parameters


log = setup_logger()


def _extract_logits(outputs) -> torch.Tensor:
    logits = getattr(outputs, "logits", None)
    if logits is None and isinstance(outputs, (tuple, list)):
        logits = outputs[0]
    if not isinstance(logits, torch.Tensor):
        raise TypeError("OSTQuant: the model forward did not return logits.")
    return logits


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
        top_teacher, indices = teacher_chunk.topk(top_k, dim=-1, sorted=False)
        top_student = student_chunk.gather(-1, indices)
        total = total + F.kl_div(
            F.log_softmax(top_student.float(), dim=-1),
            F.softmax(top_teacher.float(), dim=-1),
            reduction="sum",
        )
        count += teacher_chunk.shape[0]
    if count == 0:
        # Keep the graph alive without changing the parameters.
        return student_logits.float().sum() * 0.0
    return total / count


def _batch_iter(batches: Sequence[Dict[str, torch.Tensor]], seed: int) -> Iterable[Dict[str, torch.Tensor]]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    order = list(range(len(batches)))
    while True:
        permutation = torch.randperm(len(order), generator=generator).tolist()
        for index in permutation:
            yield batches[index]


def _iter_batch_rows(batch: Dict[str, torch.Tensor]) -> Iterable[Dict[str, torch.Tensor]]:
    """Yield one single-row calibration item from a prepared batch.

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
    rows = int(input_ids.shape[0])
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor):
            raise TypeError("OSTQuant: calibration `attention_mask` must be a tensor.")
        if attention_mask.dim() == 1:
            attention_mask = attention_mask.unsqueeze(0)
        if attention_mask.dim() != 2 or attention_mask.shape[0] != rows:
            raise ValueError(
                "OSTQuant: calibration `attention_mask` must match the `input_ids` rows, "
                f"got {tuple(attention_mask.shape)} and {tuple(input_ids.shape)}."
            )
    for index in range(rows):
        row = {"input_ids": input_ids[index : index + 1]}
        if attention_mask is not None:
            row["attention_mask"] = attention_mask[index : index + 1]
        for key, value in batch.items():
            if key in ("input_ids", "attention_mask"):
                continue
            if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == rows:
                row[key] = value[index : index + 1]
            else:
                row[key] = value
        yield row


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
    trimmed = dict(row)
    trimmed["input_ids"] = row["input_ids"][:, start:end]
    trimmed["attention_mask"] = mask[:, start:end]
    return trimmed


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
    first_ids = rows[0]["input_ids"]
    max_length = max(int(row["input_ids"].shape[1]) for row in rows)
    input_ids = torch.full((len(rows), max_length), int(pad_token_id), dtype=first_ids.dtype)
    first_mask = rows[0].get("attention_mask")
    mask_dtype = first_mask.dtype if isinstance(first_mask, torch.Tensor) else torch.bool
    attention_mask = torch.zeros((len(rows), max_length), dtype=mask_dtype)
    for index, row in enumerate(rows):
        row_ids = row["input_ids"]
        length = int(row_ids.shape[1])
        start = max_length - length if padding_side == "left" else 0
        input_ids[index, start : start + length] = row_ids[0]
        row_mask = row.get("attention_mask")
        if isinstance(row_mask, torch.Tensor):
            attention_mask[index, start : start + length] = row_mask[0]
        else:
            attention_mask[index, start : start + length] = True
    batch = {"input_ids": input_ids, "attention_mask": attention_mask}
    for key in rows[0]:
        if key in ("input_ids", "attention_mask"):
            continue
        values = [row.get(key) for row in rows]
        if all(isinstance(value, torch.Tensor) and value.shape[:1] == (1,) for value in values):
            batch[key] = torch.cat(values, dim=0)
        elif all(not isinstance(value, torch.Tensor) and value == values[0] for value in values[1:]):
            batch[key] = values[0]
        else:
            raise ValueError(f"OSTQuant: cannot collate calibration key `{key}`.")
    return batch


def _valid_token_count(batch: Dict[str, torch.Tensor]) -> int:
    mask = batch.get("attention_mask")
    if mask is None:
        return int(batch["input_ids"].numel())
    return int(mask.to(dtype=torch.bool).sum().item())


def _row_iter(
    batches: Sequence[Dict[str, torch.Tensor]],
    seed: int,
) -> Iterable[Dict[str, torch.Tensor]]:
    """Yield trimmed single rows in the seeded, endlessly cycled batch order."""

    for batch in _batch_iter(batches, seed):
        for row in _iter_batch_rows(batch):
            trimmed = _trim_row(row)
            if trimmed is not None:
                yield trimmed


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
) -> Dict[str, float]:
    """Optimize the transformations against the teacher in evaluation mode.

    ``batch_size`` is the number of calibration rows that contribute to one
    optimizer step. Those rows are processed in ``micro_batch_size`` chunks and
    their token-weighted KL gradients are accumulated before the step, so a
    large optimizer batch does not require a matching forward batch in memory.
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

    transform_parameters = [parameter for _, parameter in state.parameters()]
    optimizer = OstOptimizer(
        orthogonal_parameters(state),
        scaling_parameters(state),
        rotation_learning_rate=learning_rate,
        scaling_learning_rate=scaling_learning_rate,
    )
    iterator = _row_iter(batches, seed)
    initial_loss: Optional[float] = None
    final_loss = 0.0
    log_every = max(1, steps // 10)

    for step in range(steps):
        rows: List[Dict[str, torch.Tensor]] = [next(iterator) for _ in range(batch_size)]
        global_count = sum(_valid_token_count(row) for row in rows)
        if global_count <= 0:
            raise ValueError("OSTQuant: an optimizer batch contained no valid calibration tokens.")
        optimizer.zero_grad()
        step_loss = 0.0
        for start in range(0, len(rows), micro_batch_size):
            chunk = rows[start : start + micro_batch_size]
            micro_count = sum(_valid_token_count(row) for row in chunk)
            batch = _move_batch(
                _collate_rows(
                    chunk,
                    padding_side=padding_side,
                    pad_token_id=pad_token_id,
                ),
                device,
            )
            with torch.no_grad():
                teacher_logits = _extract_logits(model(**batch))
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
            del batch, teacher_logits, student_logits, loss
        optimizer.step(steps)
        optimizer.zero_grad()
        value = step_loss
        if initial_loss is None:
            initial_loss = value
        final_loss = value
        del rows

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
    }


__all__ = ["kl_top_loss", "train_ost_transforms"]
