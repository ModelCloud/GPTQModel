# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""KL-Top distillation loop for the OSTQuant transformation parameters."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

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
) -> Dict[str, float]:
    """Optimize the transformations against the teacher in evaluation mode."""

    if steps <= 0:
        return {"steps": 0, "initial_loss": 0.0, "final_loss": 0.0, "orthogonality_error": 0.0}
    if not batches:
        raise ValueError("OSTQuant: at least one calibration batch is required.")

    transform_parameters = [parameter for _, parameter in state.parameters()]
    optimizer = OstOptimizer(
        orthogonal_parameters(state),
        scaling_parameters(state),
        rotation_learning_rate=learning_rate,
        scaling_learning_rate=scaling_learning_rate,
    )
    iterator = _batch_iter(batches, seed)
    initial_loss: Optional[float] = None
    final_loss = 0.0
    log_every = max(1, steps // 10)

    for step in range(steps):
        batch = _move_batch(next(iterator), device)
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
            loss.backward(inputs=transform_parameters)

        optimizer.step(steps)
        optimizer.zero_grad()
        value = float(loss.detach())
        if initial_loss is None:
            initial_loss = value
        final_loss = value
        del student_logits, loss, teacher_logits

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
    }


__all__ = ["kl_top_loss", "train_ost_transforms"]
