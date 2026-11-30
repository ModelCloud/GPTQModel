# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room NVFP4 weight quantization with Schur Replay.

Reference: "Replay the Curvature: Accurate and Scalable NVFP4 Quantization
for Large Language Model Inference", arXiv:2609.36654, Section 4.1 and
Appendix Algorithm 1/2.  The implementation below follows the paper's
equations and does not copy an upstream implementation.

The module is deliberately solver-only: it quantizes one ``[out, in]`` weight
matrix against an input Hessian and returns the dequantized weights plus the
per-block effective E4M3-grid scales.  Checkpoint packing, kernels and the
model lifecycle live outside this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch


NVFP4_BLOCK = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
# The paper's tensor-wide scale: gamma = 448 * 6 / amax.  The stored
# multiplier used by NVFP4 runtimes is its inverse, amax / 2688.
NVFP4_GLOBAL_DIVISOR = E4M3_MAX * E2M1_MAX

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_DEFAULT_HALF_WINDOW = 4
_DEFAULT_ITERATIONS = 3
_DEFAULT_DAMP_PERCENT = 0.01
_SCORE_FLOOR = 1e-30


@dataclass(frozen=True)
class SchurReplayStats:
    """Per-layer diagnostics for the scale selector."""

    groups: int
    changed_groups: int
    old_score: float
    new_score: float

    @property
    def score_improvement(self) -> float:
        return self.old_score - self.new_score


@dataclass(frozen=True)
class NVFP4QuantResult:
    """One layer's NVFP4 solve result."""

    weight: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor
    stats: Optional[SchurReplayStats]


@lru_cache(maxsize=1)
def _e4m3_positive_values_cpu() -> tuple[float, ...]:
    """The 126 positive finite E4M3 values in ascending order.

    E4M3 codes 1..126 are the positive finite non-zero encodings; code 0 is
    zero and code 127 is NaN.  Decoding the bits here keeps the table
    independent of the torch build's float8 support.
    """

    values = []
    for code in range(1, 127):
        exponent = (code >> 3) & 0xF
        mantissa = code & 0x7
        if exponent == 0:
            value = (mantissa / 8.0) * 2.0**-6
        else:
            value = (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
        values.append(value)
    return tuple(values)


def e4m3_positive_values(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the sorted 126-point E4M3 scale grid."""

    values = torch.tensor(_e4m3_positive_values_cpu(), dtype=dtype)
    if device is not None:
        values = values.to(device=device)
    return values


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to the E2M1 value set with round-to-nearest-even.

    E2M1 has the magnitudes ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``.  Values above
    six saturate; the sign is preserved.  The midpoint rule is the standard
    round-to-nearest-even rule on the encoded mantissa, which this interval
    formulation reproduces without native float4 support.
    """

    levels = x.new_tensor(_E2M1_LEVELS)
    magnitude = x.abs().clamp(max=E2M1_MAX)

    # Sub-normal range [0, 1): the two E2M1 encodings are 0 and 0.5.
    result = torch.zeros_like(magnitude)
    result = torch.where(magnitude >= 0.75, torch.ones_like(magnitude), result)
    result = torch.where(
        (magnitude > 0.25) & (magnitude < 0.75),
        torch.full_like(magnitude, 0.5),
        result,
    )

    # Normal range [1, 6]: pick the adjacent pair, then break exact midpoints
    # toward the even encoded mantissa.  ``searchsorted`` returns the upper
    # index, so an even upper index is the even-mantissa level.
    upper_index = torch.searchsorted(levels, magnitude).clamp(1, len(_E2M1_LEVELS) - 1)
    lower = levels[upper_index - 1]
    upper = levels[upper_index]
    midpoint = (lower + upper) * 0.5
    choose_upper = (magnitude > midpoint) | (
        (magnitude == midpoint) & (upper_index.remainder(2) == 0)
    )
    normal = torch.where(choose_upper, upper, lower)
    result = torch.where(magnitude >= 1.0, normal, result)
    result = torch.where(magnitude >= E2M1_MAX, torch.full_like(magnitude, E2M1_MAX), result)

    # ``sign`` keeps signed zero, matching the hardware encoding.
    return torch.sign(x) * result


def nvfp4_global_scale(amax: torch.Tensor | float) -> torch.Tensor:
    """Return the per-tensor multiplier applied to E4M3 block scales.

    ``amax`` is the largest absolute weight in the tensor.  The returned
    value is ``amax / (448 * 6)``; a zero tensor uses one so every block
    scale remains finite.
    """

    if not torch.is_tensor(amax):
        amax = torch.tensor(float(amax), dtype=torch.float32)
    amax = amax.to(torch.float32)
    if not bool(torch.isfinite(amax).all()):
        raise ValueError("NVFP4 global scale requires a finite weight maximum")
    if float(amax) <= 0.0:
        return torch.ones((), dtype=torch.float32, device=amax.device)
    return amax / NVFP4_GLOBAL_DIVISOR


def _nearest_grid_index(values: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Nearest index in ``grid`` for every element of ``values``."""

    upper = torch.searchsorted(grid, values).clamp(0, grid.numel() - 1)
    lower = (upper - 1).clamp(0, grid.numel() - 1)
    lower_distance = (values - grid[lower]).abs()
    upper_distance = (grid[upper] - values).abs()
    # Deterministic: ties select the lower (smaller) scale.
    return torch.where(upper_distance < lower_distance, upper, lower)


def project_e4m3_scale(scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Project effective scales onto the exportable E4M3 grid."""

    grid = e4m3_positive_values(device=scale.device, dtype=torch.float32)
    global_scale = global_scale.to(device=scale.device, dtype=torch.float32)
    codes = scale.to(torch.float32) / global_scale.clamp_min(torch.finfo(torch.float32).tiny)
    index = _nearest_grid_index(codes, grid)
    return grid[index] * global_scale


def max_scale_per_block(
    weight: torch.Tensor,
    global_scale: torch.Tensor,
    block_size: int = NVFP4_BLOCK,
) -> torch.Tensor:
    """Max-scaled NVFP4 initialization, one scale per output row and block."""

    if weight.shape[-1] % block_size:
        raise ValueError(
            f"NVFP4 requires the input width to be divisible by {block_size}, "
            f"got {weight.shape[-1]}."
        )
    rows = weight.shape[0]
    blocks = weight.shape[-1] // block_size
    amax = weight.detach().to(torch.float32).reshape(rows, blocks, block_size).abs().amax(-1)
    scale = amax / E2M1_MAX
    return project_e4m3_scale(scale, global_scale)


def _candidate_indices(
    scale: torch.Tensor,
    old_scale: torch.Tensor,
    global_scale: torch.Tensor,
    half_window: int,
) -> torch.Tensor:
    """The paper's proposal-centered window plus the projected old scale.

    Candidate order is old scale first, then the window in ascending scale
    order.  ``argmin``'s first-minimum rule therefore implements the paper's
    "prefer the old scale, then the smaller scale" tie break.
    """

    grid = e4m3_positive_values(device=scale.device, dtype=torch.float32)
    global_scale = global_scale.to(device=scale.device, dtype=torch.float32)
    center = torch.searchsorted(grid, scale / global_scale).clamp(0, grid.numel() - 1)
    old_index = _nearest_grid_index(old_scale / global_scale, grid)

    indices = [old_index]
    for offset in range(-half_window, half_window + 1):
        indices.append((center + offset).clamp(0, grid.numel() - 1))
    return torch.stack(indices, dim=-1)


def schur_replay_group(
    w0: torch.Tensor,
    u_gg: torch.Tensor,
    old_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    s_g: Optional[torch.Tensor] = None,
    half_window: int = _DEFAULT_HALF_WINDOW,
    iterations: int = _DEFAULT_ITERATIONS,
    tie_tolerance: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select one NVFP4 block scale per output row.

    ``w0`` is the compensated group-entry state ``[rows, 16]``; ``u_gg`` is
    the diagonal block of ``U = chol(H^-1, upper=True)``; ``old_scale`` is
    the incoming max-scaled block scale per row.

    Returns ``(selected_scale, old_score, new_score)``.  The selected scale
    is always a member of the exportable E4M3 grid.
    """

    if w0.ndim != 2 or w0.shape[1] != NVFP4_BLOCK:
        raise ValueError(f"Schur Replay expects a [rows, {NVFP4_BLOCK}] group, got {tuple(w0.shape)}.")
    if u_gg.shape != (NVFP4_BLOCK, NVFP4_BLOCK):
        raise ValueError(f"Schur Replay expects a {NVFP4_BLOCK}x{NVFP4_BLOCK} U block.")
    if old_scale.shape != (w0.shape[0],):
        raise ValueError("Schur Replay expects one incoming scale per output row.")

    device = w0.device
    w0 = w0.to(torch.float32)
    u_gg = u_gg.to(device=device, dtype=torch.float32).contiguous()
    old_scale = old_scale.to(device=device, dtype=torch.float32)
    global_scale = global_scale.to(device=device, dtype=torch.float32)

    # S_G = (U_GG^T U_GG)^-1, the conditional curvature after the future is
    # eliminated.  ``cholesky_inverse`` accepts the upper triangular factor.
    if s_g is None:
        s_g = torch.cholesky_inverse(u_gg)
        s_g = (s_g + s_g.transpose(-1, -2)) * 0.5
    else:
        s_g = s_g.to(device=device, dtype=torch.float32)

    # Fixed-code proposal: J iterations from the incoming scale.
    scale = old_scale.clone()
    for _ in range(max(1, int(iterations))):
        codes = round_e2m1(w0 / scale[:, None])
        weighted = codes @ s_g
        numerator = (weighted * w0).sum(-1)
        denominator = (weighted * codes).sum(-1)
        valid = denominator > 1e-12
        updated = numerator / denominator.clamp_min(_SCORE_FLOOR)
        updated = torch.where(torch.isfinite(updated) & (updated > 0.0), updated, scale)
        scale = torch.where(valid, updated, scale)

    indices = _candidate_indices(scale, old_scale, global_scale, int(half_window))
    grid = e4m3_positive_values(device=device, dtype=torch.float32) * global_scale
    candidate_scales = grid[indices]

    rows, candidates = candidate_scales.shape
    replay = w0[:, None, :].expand(rows, candidates, NVFP4_BLOCK).clone()
    quantized = torch.empty_like(replay)
    diagonal = u_gg.diagonal().clamp_min(_SCORE_FLOOR)
    for column in range(NVFP4_BLOCK):
        q = round_e2m1(replay[:, :, column] / candidate_scales) * candidate_scales
        quantized[:, :, column] = q
        error = (replay[:, :, column] - q) / diagonal[column]
        if column + 1 < NVFP4_BLOCK:
            replay[:, :, column + 1 :] -= (
                error[:, :, None] * u_gg[column, column + 1 :][None, None, :]
            )

    residual = quantized - w0[:, None, :]
    scores = torch.einsum("mkb,bc,mkc->mk", residual, s_g, residual)
    old_scores = scores[:, 0]
    best_scores = scores.min(dim=-1).values
    # Exact ties prefer the old scale (candidate 0).  The tolerance only
    # affects near-ties; choosing the old scale always keeps the per-group
    # guarantee because its score is the right-hand side.
    tolerance = float(tie_tolerance) * best_scores.abs().clamp_min(_SCORE_FLOOR)
    use_old = old_scores <= best_scores + tolerance
    best = torch.argmin(scores, dim=-1)
    best = torch.where(use_old, torch.zeros_like(best), best)
    selected = candidate_scales[torch.arange(rows, device=device), best]
    selected_scores = scores[torch.arange(rows, device=device), best]
    return selected, old_scores, selected_scores


def _damped_inverse_factor(hessian: torch.Tensor, damp_percent: float) -> torch.Tensor:
    """Return ``U = chol((H + damping)^-1, upper=True)``."""

    hessian = hessian.to(torch.float32)
    hessian = (hessian + hessian.transpose(-1, -2)) * 0.5
    diagonal = hessian.diagonal()
    if not bool(torch.isfinite(diagonal).all()) or float(diagonal.mean()) <= 0.0:
        raise ValueError("NVFP4 Hessian must be finite and have a positive diagonal mean")

    damping = float(damp_percent)
    attempts = (damping, max(damping * 10.0, 0.1), max(damping * 100.0, 1.0))
    last_error: Optional[BaseException] = None
    for value in attempts:
        work = hessian.clone()
        work.diagonal().add_(value * diagonal.mean())
        try:
            cholesky = torch.linalg.cholesky(work)
            inverse = torch.cholesky_inverse(cholesky)
            return torch.linalg.cholesky(inverse, upper=True)
        except (torch._C._LinAlgError, RuntimeError) as exc:
            last_error = exc
    raise RuntimeError("NVFP4 Hessian inverse failed after increasing damping") from last_error


@torch.no_grad()
def gptq_nvfp4_quantize(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    selector: str = "schur_replay",
    half_window: int = _DEFAULT_HALF_WINDOW,
    iterations: int = _DEFAULT_ITERATIONS,
    damp_percent: float = _DEFAULT_DAMP_PERCENT,
) -> NVFP4QuantResult:
    """Quantize one weight matrix with GPTQ and NVFP4 block scales.

    ``weight`` is ``[out_features, in_features]`` and ``hessian`` is the
    input covariance ``[in_features, in_features]``.  ``selector`` is
    ``"schur_replay"`` or ``"max"`` (the max-scaled GPTQ baseline).
    """

    if selector not in {"schur_replay", "max"}:
        raise ValueError(f"Unknown NVFP4 scale selector {selector!r}.")
    if weight.ndim != 2:
        raise ValueError("NVFP4 quantization expects a 2-D weight matrix.")
    if hessian.shape != (weight.shape[1], weight.shape[1]):
        raise ValueError(
            f"NVFP4 Hessian shape {tuple(hessian.shape)} does not match "
            f"weight input width {weight.shape[1]}."
        )
    if weight.shape[1] % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 requires input width divisible by {NVFP4_BLOCK}.")

    work = weight.detach().to(torch.float32).clone()
    rows, columns = work.shape
    groups = columns // NVFP4_BLOCK

    amax = work.abs().amax()
    global_scale = nvfp4_global_scale(amax)
    initial_scales = max_scale_per_block(work, global_scale)
    u = _damped_inverse_factor(hessian.to(work.device), damp_percent)

    s_blocks = torch.empty(
        (groups, NVFP4_BLOCK, NVFP4_BLOCK), dtype=torch.float32, device=work.device
    )
    for group in range(groups):
        start = group * NVFP4_BLOCK
        u_block = u[start : start + NVFP4_BLOCK, start : start + NVFP4_BLOCK].contiguous()
        s_blocks[group] = torch.cholesky_inverse(
            u_block
        )
        s_blocks[group] = (s_blocks[group] + s_blocks[group].transpose(-1, -2)) * 0.5

    scales = torch.empty((rows, groups), dtype=torch.float32, device=work.device)
    quantized = torch.empty_like(work)
    changed = 0
    old_score_total = 0.0
    new_score_total = 0.0

    for group in range(groups):
        start = group * NVFP4_BLOCK
        stop = start + NVFP4_BLOCK
        group_state = work[:, start:stop].clone()
        old_scale = initial_scales[:, group]
        if selector == "schur_replay":
            selected, old_scores, new_scores = schur_replay_group(
                group_state,
                u[start:stop, start:stop],
                old_scale,
                global_scale,
                s_g=s_blocks[group],
                half_window=half_window,
                iterations=iterations,
            )
            changed += int((selected != old_scale).sum().item())
            old_score_total += float(old_scores.sum().item())
            new_score_total += float(new_scores.sum().item())
        else:
            selected = old_scale
        scales[:, group] = selected

        for offset in range(NVFP4_BLOCK):
            column = start + offset
            current = work[:, column]
            q = round_e2m1(current / selected) * selected
            quantized[:, column] = q
            error = (current - q) / u[column, column].clamp_min(_SCORE_FLOOR)
            work[:, column:] -= error[:, None] * u[column, column:]

    stats = None
    if selector == "schur_replay":
        stats = SchurReplayStats(
            groups=groups * rows,
            changed_groups=changed,
            old_score=old_score_total,
            new_score=new_score_total,
        )
    return NVFP4QuantResult(
        weight=quantized,
        scales=scales,
        global_scale=global_scale.detach(),
        stats=stats,
    )


__all__ = [
    "NVFP4_BLOCK",
    "NVFP4QuantResult",
    "SchurReplayStats",
    "e4m3_positive_values",
    "gptq_nvfp4_quantize",
    "max_scale_per_block",
    "nvfp4_global_scale",
    "project_e4m3_scale",
    "round_e2m1",
    "schur_replay_group",
]
