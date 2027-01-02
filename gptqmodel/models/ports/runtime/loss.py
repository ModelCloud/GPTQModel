# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Task losses used by the package-owned model base.

Implements the losses the ports call through ``self.loss_function`` so the
modeling runtime no longer depends on ``transformers.loss.loss_utils``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn as nn
from torch.nn import BCEWithLogitsLoss, MSELoss
from torch.nn import functional as F

from .attention import slice_logits_to_keep
from .import_utils import requires


def fixed_cross_entropy(
    source: torch.Tensor,
    target: torch.Tensor,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    **kwargs,
) -> torch.Tensor:
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = nn.functional.cross_entropy(source, target, ignore_index=ignore_index, reduction=reduction)
    if reduction == "sum":
        if torch.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(loss.device)
        loss = loss / num_items_in_batch
    return loss


def seq2seq_logits_and_loss(lm_head, hidden_states, labels, logits_to_keep, *, bias=None):
    """Project generation positions or score every aligned target in a labeled batch."""
    if labels is None:
        hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
    logits = lm_head(hidden_states)
    if bias is not None:
        logits = logits + bias.to(device=logits.device)
    if labels is None:
        return logits, None

    return logits, aligned_cross_entropy(logits, labels)


def aligned_cross_entropy(logits, labels):
    """Score one target per projected row, including packed position selections."""
    scores = logits.reshape(-1, logits.shape[-1])
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    return fixed_cross_entropy(scores, labels.flatten().to(logits.device))


def ForCausalLMLoss(
    logits,
    labels,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    logits = logits.float()

    if shift_labels is None:
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    logits = logits.view(-1, vocab_size)
    shift_labels = shift_labels.view(-1).to(logits.device)
    return fixed_cross_entropy(logits, shift_labels, num_items_in_batch, ignore_index, **kwargs)


_RESERVED_CAUSAL_KEYS = frozenset({"logits", "labels", "vocab_size"})
_CAUSAL_OPTION_KEYS = frozenset({"shift_labels", "ignore_index", "num_items_in_batch"})


def score_causal_loss(
    loss_function: Callable[..., torch.Tensor], logits: torch.Tensor, labels: torch.Tensor | None,
    vocab_size: int, *, loss_kwargs: Mapping[str, Any],
) -> torch.Tensor | None:
    """Forward extracted causal loss options and custom kwargs to ``loss_function``."""
    if not callable(loss_function):
        raise TypeError("loss_function must be callable")
    if not isinstance(loss_kwargs, Mapping):
        raise TypeError("loss_kwargs must be a mapping")
    if labels is None:
        return None
    extracted, extra = {}, {}
    for key, value in loss_kwargs.items():
        if key in _RESERVED_CAUSAL_KEYS:
            raise TypeError(f"loss_kwargs must not override {key!r}")
        (extracted if key in _CAUSAL_OPTION_KEYS else extra)[key] = value
    return loss_function(logits, labels, vocab_size, **extracted, **extra)


def ForMaskedLMLoss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    **kwargs,
):
    logits = logits.float().view(-1, vocab_size)
    labels = labels.view(-1).to(logits.device)
    return fixed_cross_entropy(logits, labels, num_items_in_batch, ignore_index, **kwargs)


def ForSequenceClassificationLoss(labels: torch.Tensor, pooled_logits: torch.Tensor, config, **kwargs) -> torch.Tensor:
    num_labels = config.num_labels
    if config.problem_type is None:
        if num_labels == 1:
            config.problem_type = "regression"
        elif num_labels > 1 and (labels.dtype in (torch.long, torch.int)):
            config.problem_type = "single_label_classification"
        else:
            config.problem_type = "multi_label_classification"

    labels = labels.to(pooled_logits.device)
    if config.problem_type == "regression":
        loss_fct = MSELoss()
        if num_labels == 1:
            return loss_fct(pooled_logits.squeeze(), labels.squeeze())
        return loss_fct(pooled_logits, labels)
    if config.problem_type == "single_label_classification":
        return fixed_cross_entropy(pooled_logits.view(-1, num_labels), labels.view(-1), **kwargs)
    if config.problem_type == "multi_label_classification":
        return BCEWithLogitsLoss()(pooled_logits, labels)
    raise RuntimeError(f"Invalid problem type: {config.problem_type}")


def ForQuestionAnsweringLoss(start_logits, end_logits, start_positions, end_positions, **kwargs):
    total_loss = None
    if start_positions is not None and end_positions is not None:
        if len(start_positions.size()) > 1:
            start_positions = start_positions.squeeze(-1).to(start_logits.device)
        if len(end_positions.size()) > 1:
            end_positions = end_positions.squeeze(-1).to(end_logits.device)
        ignored_index = start_logits.size(1)
        start_positions = start_positions.clamp(0, ignored_index)
        end_positions = end_positions.clamp(0, ignored_index)

        start_loss = fixed_cross_entropy(start_logits, start_positions, ignore_index=ignored_index, **kwargs)
        end_loss = fixed_cross_entropy(end_logits, end_positions, ignore_index=ignored_index, **kwargs)
        total_loss = (start_loss + end_loss) / 2
    return total_loss


def ForTokenClassification(logits: torch.Tensor, labels, config, **kwargs):
    logits = logits.view(-1, config.num_labels).float()
    labels = labels.view(-1).to(logits.device)
    return fixed_cross_entropy(logits, labels, **kwargs)


def ForSemanticSegmentationLoss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = 255,
    num_items_in_batch: torch.Tensor | None = None,
    auxiliary_logits: torch.Tensor | None = None,
    auxiliary_loss_weight: float = 0.4,
    **kwargs,
) -> torch.Tensor:
    upsampled_logits = nn.functional.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
    loss = fixed_cross_entropy(
        upsampled_logits, labels, num_items_in_batch=num_items_in_batch, ignore_index=ignore_index
    )
    if auxiliary_logits is not None:
        upsampled_auxiliary_logits = nn.functional.interpolate(
            auxiliary_logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
        )
        loss = loss + auxiliary_loss_weight * fixed_cross_entropy(
            upsampled_auxiliary_logits, labels, num_items_in_batch=num_items_in_batch, ignore_index=ignore_index
        )
    return loss


def masked_log_softmax(scores: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
    """Compute stable log probabilities over the active options of each question."""
    scores = scores.float().masked_fill(~option_mask, -torch.inf)
    maximum = scores.argmax(-1, keepdim=True)
    is_maximum = torch.arange(scores.shape[-1], device=scores.device) == maximum
    shifted = torch.where(is_maximum, 0.0, scores - scores.gather(-1, maximum))
    others = shifted.exp().masked_fill(is_maximum, 0.0).sum(-1, keepdim=True)
    return (shifted - torch.log1p(others)).masked_fill(~option_mask, 0.0)


def ranked_probability_score(
    probabilities: torch.Tensor, targets: torch.Tensor, num_options: torch.Tensor
) -> torch.Tensor:
    difference = probabilities.cumsum(-1) - targets.cumsum(-1)
    gaps = torch.arange(probabilities.shape[-1], device=probabilities.device) < (num_options - 1)[:, None]
    return (difference.square() * gaps).sum(-1) / (num_options - 1).clamp_min(1)


def JevForDecisionLoss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_options: torch.Tensor,
    is_score: torch.Tensor,
    loss_weights: torch.Tensor | None = None,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = -100,
    **kwargs,
) -> torch.Tensor:
    """KL(target || model) plus ordinal ranked probability score over each question's active slots."""
    labels = labels.to(logits.device).reshape(-1)
    num_options = num_options.to(logits.device).reshape(-1)
    soft_labels = labels.is_floating_point()
    expected_size = logits.numel() if soft_labels else num_options.numel()
    if labels.numel() != expected_size:
        raise ValueError("Expected one soft label per active option or one integer label per question.")

    valid = torch.ones_like(num_options, dtype=torch.bool) if soft_labels else labels != ignore_index
    if not soft_labels and torch.any(valid & ((labels < 0) | (labels >= num_options))):
        raise ValueError("Each integer label must select an active option of its question.")

    positions = torch.arange(num_options.max(), device=logits.device)
    option_mask = positions < num_options[:, None]
    starts = num_options.cumsum(0) - num_options
    indices = (starts[:, None] + positions).clamp_max(logits.numel() - 1)
    log_probabilities = masked_log_softmax(logits[indices], option_mask)

    if soft_labels:
        targets = labels[indices].float().clamp_min(0).masked_fill(~option_mask, 0.0)
    else:
        targets = F.one_hot(labels.masked_fill(~valid, 0).long(), num_classes=positions.numel()).float()
        targets = targets * valid[:, None]

    losses = F.kl_div(log_probabilities, targets, reduction="none").sum(-1)
    rps = ranked_probability_score(log_probabilities.exp() * option_mask, targets, num_options)
    losses = losses + 0.5 * rps * is_score.to(logits.device).reshape(-1)

    if loss_weights is not None:
        losses = losses * loss_weights.to(logits.device).reshape(-1)

    normalizer = valid.sum().clamp_min(1) if num_items_in_batch is None else num_items_in_batch
    normalizer = torch.as_tensor(normalizer, device=logits.device)
    return (losses * valid).sum() / normalizer


def ForCTCLoss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    logit_lengths: torch.Tensor,
    blank_token_id: int,
    reduction: str = "mean",
    zero_infinity: bool = False,
    ignore_index: int = -100,
    **kwargs,
) -> torch.Tensor:
    labels = labels.to(logits.device)
    labels_mask = (labels != ignore_index) & (labels != blank_token_id)
    target_lengths = labels_mask.sum(-1)
    flattened_targets = labels.masked_select(labels_mask)

    log_probs = nn.functional.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)

    with torch.backends.cudnn.flags(enabled=False):
        return nn.functional.ctc_loss(
            log_probs,
            flattened_targets,
            logit_lengths,
            target_lengths,
            blank=blank_token_id,
            reduction=reduction,
            zero_infinity=zero_infinity,
        )


@requires(backends=("torchaudio",))
def rnnt_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_token_id: int,
    reduction: str = "mean_volume",
) -> torch.Tensor:
    import torchaudio

    valid_reductions = ("mean_volume", "mean_batch", "mean", "sum", "none")
    if reduction not in valid_reductions:
        raise ValueError(
            f'Invalid reduction mode "{reduction}". Expected one of {", ".join(repr(r) for r in valid_reductions)}.'
        )

    target_lengths = target_lengths.to(logits.device)
    losses = torchaudio.functional.rnnt_loss(
        logits=logits.float().contiguous(),
        targets=targets.to(logits.device).int(),
        logit_lengths=logit_lengths.to(logits.device).int(),
        target_lengths=target_lengths.int(),
        blank=blank_token_id,
        reduction="none",
    )

    if reduction == "mean_volume":
        return losses.sum() / target_lengths.float().sum()
    if reduction == "mean_batch":
        return losses.mean()
    if reduction == "mean":
        return (losses / target_lengths.float()).mean()
    if reduction == "sum":
        return losses.sum()
    return losses


def ParakeetForRNNTLoss(
    logits,
    labels,
    logit_lengths,
    label_lengths,
    blank_token_id,
    reduction="mean_volume",
    **kwargs,
):
    return rnnt_loss(
        logits=logits,
        targets=labels,
        logit_lengths=logit_lengths,
        target_lengths=label_lengths,
        blank_token_id=blank_token_id,
        reduction=reduction,
    )


def tdt_loss(
    token_logits: torch.Tensor,
    duration_logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_token_id: int,
    durations: list[int],
    sigma: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Token-and-Duration Transducer loss over anti-diagonals."""
    valid_reductions = ("mean_volume", "mean_batch", "mean", "sum", "none")
    if reduction not in valid_reductions:
        raise ValueError(
            f'Invalid reduction mode "{reduction}". Expected one of {", ".join(repr(r) for r in valid_reductions)}.'
        )

    device = token_logits.device
    batch_size, max_t, max_u, _ = token_logits.shape

    token_logits = token_logits.float()
    duration_logits = duration_logits.float()

    token_log_probs = torch.log_softmax(token_logits, dim=-1) - sigma
    duration_log_probs = torch.log_softmax(duration_logits, dim=-1)

    log_alpha = torch.full((batch_size, max_t, max_u), float("-inf"), device=device)
    log_alpha[:, 0, 0] = 0.0

    blank_log_probs = token_log_probs[:, :, :, blank_token_id]

    if max_u > 1:
        targets_expanded = targets.unsqueeze(1).expand(-1, max_t, -1)
        label_log_probs = torch.gather(
            token_log_probs[:, :, : max_u - 1, :],
            dim=3,
            index=targets_expanded.unsqueeze(-1),
        ).squeeze(-1)

    neg_inf = torch.tensor(float("-inf"), device=device)

    for n in range(1, max_t + max_u - 1):
        u_start = max(0, n - max_t + 1)
        u_end = min(n + 1, max_u)
        u_indices = torch.arange(u_start, u_end, device=device)

        t_indices = n - u_indices
        all_candidates = []
        for i, dur in enumerate(durations):
            t_prev = t_indices - dur
            valid_t = t_prev >= 0
            if not valid_t.any():
                continue
            t_src = t_prev.clamp(min=0)

            if dur > 0:
                contrib = (
                    log_alpha[:, t_src, u_indices]
                    + blank_log_probs[:, t_src, u_indices]
                    + duration_log_probs[:, t_src, u_indices, i]
                )
                contrib = torch.where(valid_t.unsqueeze(0), contrib, neg_inf)
                all_candidates.append(contrib)

            valid_u = u_indices > 0
            valid_both = valid_t & valid_u
            if valid_both.any():
                u_src = (u_indices - 1).clamp(min=0)
                u_src_label = u_src.clamp(max=max_u - 2) if max_u > 1 else u_src

                contrib = (
                    log_alpha[:, t_src, u_src]
                    + label_log_probs[:, t_src, u_src_label]
                    + duration_log_probs[:, t_src, u_src, i]
                )
                contrib = torch.where(valid_both.unsqueeze(0), contrib, neg_inf)
                all_candidates.append(contrib)

        if all_candidates:
            stacked = torch.stack(all_candidates, dim=0)
            log_alpha[:, t_indices, u_indices] = torch.logsumexp(stacked, dim=0)

    batch_idx = torch.arange(batch_size, device=device)
    log_probs = torch.full((batch_size,), float("-inf"), device=device)
    for i, dur in enumerate(durations):
        if dur == 0:
            continue
        t_final = logit_lengths - dur
        valid = t_final >= 0
        if not valid.any():
            continue

        t_clamped = t_final.clamp(min=0)
        terminal = (
            log_alpha[batch_idx, t_clamped, target_lengths]
            + token_log_probs[batch_idx, t_clamped, target_lengths, blank_token_id]
            + duration_log_probs[batch_idx, t_clamped, target_lengths, i]
        )
        combined = torch.stack([log_probs, terminal], dim=0)
        log_probs = torch.where(valid, torch.logsumexp(combined, dim=0), log_probs)

    losses = -log_probs

    target_lengths = target_lengths.float()
    if reduction == "mean_volume":
        return losses.sum() / target_lengths.sum()
    if reduction == "mean_batch":
        return losses.mean()
    if reduction == "mean":
        return (losses / target_lengths).mean()
    if reduction == "sum":
        return losses.sum()
    return losses


def ParakeetForTDTLoss(
    token_logits,
    duration_logits,
    labels,
    logit_lengths,
    label_lengths,
    blank_token_id,
    durations,
    sigma=0.0,
    reduction="mean",
    **kwargs,
):
    device = token_logits.device
    return tdt_loss(
        token_logits=token_logits,
        duration_logits=duration_logits,
        targets=labels.to(device).int(),
        logit_lengths=logit_lengths.to(device).int(),
        target_lengths=label_lengths.to(device).int(),
        blank_token_id=blank_token_id,
        durations=durations,
        sigma=sigma,
        reduction=reduction,
    )


LOSS_MAPPING = {
    "JevForDecision": JevForDecisionLoss,
    "ForSemanticSegmentation": ForSemanticSegmentationLoss,
    "ForCausalLM": ForCausalLMLoss,
    "ForMaskedLM": ForMaskedLMLoss,
    "ForQuestionAnswering": ForQuestionAnsweringLoss,
    "ForSequenceClassification": ForSequenceClassificationLoss,
    "ForImageClassification": ForSequenceClassificationLoss,
    "ForVideoClassification": ForSequenceClassificationLoss,
    "ForAudioClassification": ForSequenceClassificationLoss,
    "ForTokenClassification": ForTokenClassification,
    "ForCTC": ForCTCLoss,
    "ForConditionalGeneration": ForCausalLMLoss,
    "CsmForConditionalGeneration": ForCausalLMLoss,
    "ParakeetForRNNT": ParakeetForRNNTLoss,
    "ParakeetForTDT": ParakeetForTDTLoss,
}


__all__ = [
    "ForCTCLoss",
    "ForCausalLMLoss",
    "ForMaskedLMLoss",
    "ForQuestionAnsweringLoss",
    "ForSemanticSegmentationLoss",
    "ForSequenceClassificationLoss",
    "ForTokenClassification",
    "JevForDecisionLoss",
    "LOSS_MAPPING",
    "ParakeetForRNNTLoss",
    "ParakeetForTDTLoss",
    "fixed_cross_entropy",
    "masked_log_softmax",
    "ranked_probability_score",
    "rnnt_loss",
    "score_causal_loss",
    "tdt_loss",
]
