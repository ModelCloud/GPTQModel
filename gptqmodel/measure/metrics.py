# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Divergence metrics between a quantized model and its reference.

Everything here operates on tensors: next-token logits and token ids. No model,
tokenizer or dataset is involved, which is what makes the arithmetic testable on
its own - the identity case (a model compared with itself) must produce exact
zeros, and a test that cannot express that is not measuring what it claims.

The four metrics answer "did quantization change the computation", not "is the
model good". End-to-end quality is a benchmark's job (Evalution); these are the
fast numbers that catch a kernel or packing change moving the math.

Input contract: every public entry point requires a non-empty batch. The
next-token likelihood needs at least two token positions (one transition).
The distribution metrics need at least one scored position; a one-token
sequence has no next-token position, so it is rejected like an empty sequence.
Invalid inputs raise ``ValueError`` with a documented message instead of
returning ``NaN`` or ``inf``.
"""

import math
from operator import index
from typing import Iterator, Optional, Tuple

import torch
import torch.nn.functional as F

from ..utils.deterministic_order import deterministic_topk


__all__ = [
    "mean_negative_log_likelihood",
    "kl_divergence",
    "kl_divergence_sum",
    "topk_overlap",
    "topk_overlap_sum",
    "logit_rmse",
    "logit_rmse_sums",
]


#: A one-token sequence has no next-token position, so distribution metrics
#: require one scored position and the NLL requires two token positions.
_MIN_SCORED_POSITIONS = 1
_MIN_NLL_POSITIONS = 2
_SCORED_INPUT_MESSAGE = (
    "measurement metrics need a non-empty batch and at least 1 scored position, "
    "got batch={batch}, positions={positions}"
)
_NLL_INPUT_MESSAGE = (
    "mean_negative_log_likelihood needs a non-empty batch and at least 2 token "
    "positions (one next-token transition), got batch={batch}, positions={positions}"
)


def _require_metric_extent(
    batch: int, positions: int, *, minimum: int, message: str
) -> None:
    if batch < 1 or positions < minimum:
        raise ValueError(message.format(batch=batch, positions=positions))


def _require_logits(tensor: torch.Tensor, name: str) -> None:
    if tensor.dim() != 3:
        raise ValueError(f"{name} must be [batch, sequence, vocab], got {tuple(tensor.shape)}")
    _require_metric_extent(
        tensor.shape[0],
        tensor.shape[1],
        minimum=_MIN_SCORED_POSITIONS,
        message=_SCORED_INPUT_MESSAGE,
    )


def _shifted(logits: torch.Tensor, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align next-token logits with the tokens they predict.

    ``logits[:, i]`` predicts ``input_ids[:, i + 1]``, so both sides drop one
    position. Doing the shift here means every metric compares the same pairs.
    """

    if logits.dim() != 3:
        raise ValueError(f"logits must be [batch, sequence, vocab], got {tuple(logits.shape)}")
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [batch, sequence], got {tuple(input_ids.shape)}")
    if logits.shape[:2] != input_ids.shape:
        raise ValueError(
            f"logits {tuple(logits.shape[:2])} and input_ids {tuple(input_ids.shape)} disagree"
        )
    _require_metric_extent(
        logits.shape[0],
        logits.shape[1],
        minimum=_MIN_NLL_POSITIONS,
        message=_NLL_INPUT_MESSAGE,
    )

    return logits[:, :-1, :], input_ids[:, 1:]


# Two FP32 tensors exist per NLL tile: the cast logits and their log-softmax.
# The full-vocabulary copies used to scale with batch size and sequence length,
# including padded positions, so one long row could add hundreds of MiB of
# scratch for a single scalar per target. Bound the pair by a byte budget and
# accumulate the sums on the logits' device instead.
_NLL_FP32_TILE_BYTES = 32 * 1024 * 1024


def _nll_tile_rows(vocab: int) -> int:
    """Rows per NLL tile, bounded by the two FP32 temporaries it creates."""

    return max(1, _NLL_FP32_TILE_BYTES // (2 * vocab * 4))


def mean_negative_log_likelihood(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    ignore_index: Optional[int] = None,
    attention_mask: Optional[torch.Tensor] = None,
    score_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, int]:
    """``(sum of -log p(token), number of scored tokens)`` over next-token pairs.

    Returned as a sum and a count rather than a mean so several batches can be
    accumulated without weighting mistakes.

    ``attention_mask`` marks real tokens so padding is not scored. ``score_mask``
    is the window's own coverage mask: position ``j`` is True when ``j`` is a
    target this window is responsible for. Overlapping windows pass their mask
    so a target shared as context by a later window is not counted twice.

    The FP32 work runs in row tiles, so a long sequence or a large batch cannot
    allocate a full-vocabulary copy of every logit at once. Per-tile sums,
    counts and target validation stay on the logits' device until all tiles
    have been processed. Scored targets must be integer token IDs in the
    vocabulary. A target equal to ``ignore_index`` is excluded from scoring.
    """

    shifted_logits, targets = _shifted(logits, input_ids)
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"attention_mask {tuple(attention_mask.shape)} does not match "
            f"input_ids {tuple(input_ids.shape)}"
        )
    if score_mask is not None and score_mask.shape != input_ids.shape:
        raise ValueError(
            f"score_mask {tuple(score_mask.shape)} does not match "
            f"input_ids {tuple(input_ids.shape)}"
        )
    if input_ids.dtype not in (
        torch.int8, torch.int16, torch.int32, torch.int64,
        torch.uint8, torch.uint16, torch.uint32, torch.uint64,
    ):
        raise ValueError(f"input_ids must have an integer dtype, got {input_ids.dtype}")

    batch, sequence, vocab = shifted_logits.shape
    if vocab == 0:
        raise ValueError("mean_negative_log_likelihood needs a non-empty vocabulary")

    ignore_target = None
    if ignore_index is not None:
        ignore_index = index(ignore_index)
        limits = torch.iinfo(input_ids.dtype)
        if limits.min <= ignore_index <= limits.max:
            ignore_target = ignore_index
            if ignore_target > torch.iinfo(torch.long).max:
                # Match the signed representation of a uint64 ID after casting.
                ignore_target -= 1 << 64

    row_budget = _nll_tile_rows(vocab)
    # Split the row budget across the batch so one tile never exceeds it.
    batch_step = min(batch, row_budget)
    sequence_step = max(1, row_budget // batch_step)

    total = torch.zeros((), dtype=torch.float32, device=shifted_logits.device)
    count = torch.zeros((), dtype=torch.long, device=shifted_logits.device)
    invalid_target = torch.zeros((), dtype=torch.bool, device=shifted_logits.device)

    for batch_start in range(0, batch, batch_step):
        batch_end = min(batch_start + batch_step, batch)
        for sequence_start in range(0, sequence, sequence_step):
            sequence_end = min(sequence_start + sequence_step, sequence)
            tile_logits = shifted_logits[
                batch_start:batch_end, sequence_start:sequence_end, :
            ].float()
            tile_targets = targets[batch_start:batch_end, sequence_start:sequence_end]
            if tile_targets.dtype != torch.long:
                tile_targets = tile_targets.to(dtype=torch.long)

            keep = torch.ones_like(tile_targets, dtype=torch.bool)
            if ignore_target is not None:
                keep &= tile_targets != ignore_target
            if attention_mask is not None:
                # A transition is scored only when both its source and its target
                # are real tokens. Checking the target alone still scores the
                # padding-to-first-token step of a left-padded row (#7816).
                keep &= attention_mask[
                    batch_start:batch_end, sequence_start:sequence_end
                ].bool()
                keep &= attention_mask[
                    batch_start:batch_end, 1 + sequence_start:1 + sequence_end
                ].bool()
            if score_mask is not None:
                # A target belongs to exactly one window. Windows overlap for
                # context, not to score the same transition again.
                keep &= score_mask[
                    batch_start:batch_end, 1 + sequence_start:1 + sequence_end
                ].bool()

            # Quarantine invalid targets before cross-entropy and check the
            # accumulated flag after the loop to avoid synchronizing per tile.
            out_of_range = (tile_targets < 0) | (tile_targets >= vocab)
            invalid_target |= (keep & out_of_range).any()
            keep &= ~out_of_range

            # Flatten the batch and sequence rows for cross-entropy. Every
            # excluded target is outside the reduction and the token count.
            total += F.cross_entropy(
                tile_logits.reshape(-1, vocab),
                tile_targets.masked_fill(~keep, -1).reshape(-1),
                reduction="sum",
                ignore_index=-1,
            )
            count += keep.sum()

    if invalid_target:
        raise ValueError(f"target token ids must be in [0, {vocab}) for unmasked positions")
    tokens = int(count)
    if tokens == 0:
        return 0.0, 0
    return float(total), tokens


_KL_TILE_BYTES = 32 * 1024 * 1024


def _kl_tile_rows(vocab: int, element_bytes: int) -> int:
    # Allow for both normalized logits, the log-ratio arithmetic, and the
    # temporary masks and casts. A full row is the minimum unit of work.
    return max(1, _KL_TILE_BYTES // (12 * max(1, vocab) * element_bytes))


def _kl_tile(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    temperature: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    ref_log = F.log_softmax(reference_logits.to(dtype) / temperature, dim=-1)
    cand_log = F.log_softmax(candidate_logits.to(dtype) / temperature, dim=-1)
    delta = cand_log - ref_log
    distance = delta.abs()
    small = distance < (1e-2 if dtype == torch.float32 else 1e-3)

    # The Bregman term is p * (expm1(delta) - delta). For positive delta,
    # factor out q instead so exp only sees nonpositive arguments.
    exp_difference = (-distance).expm1()
    factor = torch.where(
        delta > 0,
        -exp_difference - distance * (-distance).exp(),
        exp_difference + distance,
    )
    # Near zero, use the Taylor series relative to p to avoid subtraction.
    taylor = delta.square() * (0.5 + delta * (1.0 / 6.0 + delta / 24.0))
    log_mass = torch.where(small, ref_log, torch.maximum(ref_log, cand_log))
    # Applying the factor in log space keeps a finite contribution when the
    # reference probability itself rounds to zero or to a subnormal.
    terms = (log_mass + torch.where(small, taylor, factor).log()).exp()

    # A masked reference contributes q (including zero for two masked
    # entries). A finite reference log probability still has positive mass.
    terms = torch.where(ref_log == -torch.inf, cand_log.exp(), terms)
    terms.masked_fill_(torch.isfinite(ref_log) & (cand_log == -torch.inf), math.inf)
    terms.masked_fill_(ref_log.isnan() | cand_log.isnan(), math.nan)
    return terms.sum(dim=-1)


@torch.no_grad()
def _kl_per_position(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    _require_logits(reference_logits, "reference_logits")
    _require_logits(candidate_logits, "candidate_logits")
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError(
            f"logit shapes differ: {tuple(reference_logits.shape)} vs "
            f"{tuple(candidate_logits.shape)}"
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    batch, sequence, vocab = reference_logits.shape
    dtype = torch.float32 if reference_logits.device.type == "mps" else torch.float64
    element_bytes = 4 if dtype == torch.float32 else 8
    row_budget = _kl_tile_rows(vocab, element_bytes)
    sequence_step = min(sequence, row_budget)
    batch_step = max(1, row_budget // sequence_step)
    out = torch.empty((batch, sequence), dtype=dtype, device=reference_logits.device)

    # Slice the original layout first so strided logits need at most tile-sized
    # copies. Each call releases its vocabulary-sized work before the next tile.
    for batch_start in range(0, batch, batch_step):
        batch_slice = slice(batch_start, batch_start + batch_step)
        for sequence_start in range(0, sequence, sequence_step):
            sequence_slice = slice(sequence_start, sequence_start + sequence_step)
            out[batch_slice, sequence_slice] = _kl_tile(
                reference_logits[batch_slice, sequence_slice],
                candidate_logits[batch_slice, sequence_slice],
                temperature=temperature,
                dtype=dtype,
            )
    return out


def kl_divergence(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> float:
    """Mean ``KL(reference ‖ candidate)`` over the leading positions.

    Both sides are already aligned (same token stream), so this is a pure
    distribution comparison. Tiled log-space arithmetic preserves small KL
    values and distinguishes underflow from exact-zero candidate mass.
    """

    return float(_kl_per_position(reference_logits, candidate_logits, temperature=temperature).mean())


def kl_divergence_sum(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> Tuple[float, int]:
    """``(sum of per-position KL, position count)`` for pooling batches.

    Summing and counting lets the runner weight every sampled position once,
    however the rows were split into batches, instead of averaging per-batch
    means that each carried a different number of positions.
    """

    per_position = _kl_per_position(reference_logits, candidate_logits, temperature=temperature)
    return float(per_position.sum()), int(per_position.numel())


def topk_overlap(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    k: int,
) -> float:
    """Mean ``|topk(reference) ∩ topk(candidate)| / k`` over positions.

    Set overlap rather than ordered equality: near-tied logits flip ordering
    under a rounding change that does not move the model. Equal logits are
    ranked by ascending vocabulary index, so ``k=1`` is exactly top-1
    accuracy and a tie crossing the ``k``-th boundary selects the same set on
    every device.
    """

    _require_logits(reference_logits, "reference_logits")
    _require_logits(candidate_logits, "candidate_logits")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    vocab = reference_logits.shape[-1]
    if k > vocab:
        raise ValueError(f"k={k} exceeds the vocabulary size {vocab}")
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError(
            f"logit shapes differ: {tuple(reference_logits.shape)} vs "
            f"{tuple(candidate_logits.shape)}"
        )

    return float(_topk_overlap_per_position(reference_logits, candidate_logits, k=k).mean())


def _topk_indices(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Top-``k`` vocabulary indices with ties resolved by lower index."""

    if logits.is_floating_point() and logits.element_size() <= 4:
        _, indices = deterministic_topk(logits, k, dim=-1)
        return indices
    # deterministic_topk only accepts float32 and narrower. Wider floats and
    # integer logits still need a device-independent tie rule.
    return torch.sort(logits, dim=-1, descending=True, stable=True).indices[..., :k]


# Bound the number of logits examined by any one selection. Boundary ties can
# require an int64 key per logit, and the stable-sort fallback uses int64 indices.
_TOPK_TILE_ELEMENTS = 1 << 20


def _topk_overlap_per_position(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    k: int,
) -> torch.Tensor:
    if k == 1:
        # max(dim) returns the first maximum and only emits one index per row.
        reference_top = reference_logits.max(dim=-1).indices
        candidate_top = candidate_logits.max(dim=-1).indices
        return (reference_top == candidate_top).to(torch.float32)

    batch, sequence, vocab = reference_logits.shape
    row_budget = max(1, _TOPK_TILE_ELEMENTS // vocab)
    if batch * sequence <= row_budget:
        return _topk_overlap_tile(reference_logits, candidate_logits, k=k)

    # Slice before flattening the leading dimensions so strided inputs do not
    # need a contiguous copy of the whole sample.
    sequence_step = min(sequence, row_budget)
    batch_step = row_budget // sequence_step
    overlaps = torch.empty((batch, sequence), dtype=torch.float32, device=reference_logits.device)
    for batch_start in range(0, batch, batch_step):
        for sequence_start in range(0, sequence, sequence_step):
            rows = (
                slice(batch_start, batch_start + batch_step),
                slice(sequence_start, sequence_start + sequence_step),
            )
            overlaps[rows] = _topk_overlap_tile(reference_logits[rows], candidate_logits[rows], k=k)
    return overlaps


def _topk_overlap_tile(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    k: int,
) -> torch.Tensor:
    reference_top = _topk_indices(reference_logits, k)
    candidate_top = _topk_indices(candidate_logits, k)
    vocab = reference_logits.shape[-1]
    # For small k a k x k pairwise comparison is cheaper than a full
    # vocabulary membership mask.
    if k * k <= vocab:
        matches = (reference_top.unsqueeze(-1) == candidate_top.unsqueeze(-2)).any(-1)
    else:
        # Membership mask instead of a positions x k x k broadcast (#7815): the
        # workspace is one bool per vocabulary entry, not one per index pair.
        membership = torch.zeros(
            (*reference_top.shape[:-1], vocab), dtype=torch.bool, device=reference_top.device,
        )
        membership.scatter_(-1, reference_top, True)
        matches = membership.gather(-1, candidate_top)
    return matches.sum(dim=-1).to(torch.float32).div(k)


def topk_overlap_sum(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    k: int,
) -> Tuple[float, int]:
    """``(sum of per-position overlap, position count)`` for pooling batches."""

    _require_logits(reference_logits, "reference_logits")
    _require_logits(candidate_logits, "candidate_logits")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    vocab = reference_logits.shape[-1]
    if k > vocab:
        raise ValueError(f"k={k} exceeds the vocabulary size {vocab}")
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError(
            f"logit shapes differ: {tuple(reference_logits.shape)} vs "
            f"{tuple(candidate_logits.shape)}"
        )

    per_position = _topk_overlap_per_position(reference_logits, candidate_logits, k=k)
    return float(per_position.sum()), int(per_position.numel())


#: Elements per FP64 temporary while accumulating squared logit errors. A
#: bounded chunk keeps the widened difference and square independent of the
#: full logit tensor size.
_RMSE_FP64_CHUNK_ELEMENTS = 1 << 18


def _logit_rmse_chunks(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Yield matching slices of at most the RMSE FP64 chunk budget."""

    batch, sequence, vocab = reference_logits.shape
    vocab_step = min(max(1, vocab), _RMSE_FP64_CHUNK_ELEMENTS)
    rows_per_chunk = max(1, _RMSE_FP64_CHUNK_ELEMENTS // vocab_step)
    sequence_step = min(sequence, rows_per_chunk)
    batch_step = max(1, rows_per_chunk // sequence_step)
    for batch_start in range(0, batch, batch_step):
        batch_end = min(batch_start + batch_step, batch)
        for sequence_start in range(0, sequence, sequence_step):
            sequence_end = min(sequence_start + sequence_step, sequence)
            for vocab_start in range(0, vocab, vocab_step):
                vocab_end = min(vocab_start + vocab_step, vocab)
                yield (
                    reference_logits[
                        batch_start:batch_end,
                        sequence_start:sequence_end,
                        vocab_start:vocab_end,
                    ],
                    candidate_logits[
                        batch_start:batch_end,
                        sequence_start:sequence_end,
                        vocab_start:vocab_end,
                    ],
                )


def logit_rmse_sums(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    normalize: bool = False,
) -> Tuple[float, float, int]:
    """``(squared error, squared reference, element count)`` for pooling batches.

    Accumulating the squared errors and the element count lets the caller take
    one square root over the whole sample. Averaging per-batch RMSE values would
    weight a short final batch as heavily as a full one. ``squared reference``
    is zero unless ``normalize`` is set, so the reference RMS is only
    materialised when it is actually needed.

    Squared sums are accumulated in FP64 over bounded chunks. Squaring finite
    FP32 logits in FP32 can overflow a large error to infinity or underflow a
    small nonzero error to zero; every finite FP32 square fits in FP64.
    """

    _require_logits(reference_logits, "reference_logits")
    _require_logits(candidate_logits, "candidate_logits")
    if reference_logits.shape != candidate_logits.shape:
        raise ValueError(
            f"logit shapes differ: {tuple(reference_logits.shape)} vs "
            f"{tuple(candidate_logits.shape)}"
        )

    squared_error = 0.0
    squared_reference = 0.0
    count = int(reference_logits.numel())
    for reference_chunk, candidate_chunk in _logit_rmse_chunks(
        reference_logits, candidate_logits
    ):
        # Widen before subtracting and squaring. Never mutate the caller's
        # tensors: a view cast returns a new tensor.
        reference = reference_chunk.to(torch.float64)
        if normalize:
            squared_reference += float((reference * reference).sum())
        difference = reference - candidate_chunk.to(torch.float64)
        squared_error += float((difference * difference).sum())
    return squared_error, squared_reference, count


def logit_rmse(
    reference_logits: torch.Tensor,
    candidate_logits: torch.Tensor,
    *,
    normalize: bool = False,
) -> float:
    """Root-mean-square logit difference, optionally normalised by the reference RMS."""

    squared_error, squared_reference, count = logit_rmse_sums(
        reference_logits, candidate_logits, normalize=normalize
    )
    difference = math.sqrt(squared_error / count)
    if not normalize:
        return difference

    reference_scale = math.sqrt(squared_reference / count)
    if reference_scale == 0:
        raise ValueError("cannot normalise by a reference logit RMS of zero")
    return difference / reference_scale
