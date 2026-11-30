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

import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch

from ..utils.logger import setup_logger


log = setup_logger()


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
    """One layer's NVFP4 solve result.

    ``weight`` is the dequantized reconstruction used for calibration replay.
    ``packed`` and ``scale_codes`` are the checkpoint payload: E2M1 nibbles
    (low nibble first) and E4M3 scale codes 1..126. ``global_scale`` is the
    ModelOpt ``weight_scale_2`` multiplier, so a block's effective scale is
    ``e4m3_value(scale_code) * global_scale``.
    """

    weight: torch.Tensor
    packed: torch.Tensor
    scale_codes: torch.Tensor
    global_scale: torch.Tensor
    stats: Optional[SchurReplayStats]

    @property
    def scales(self) -> torch.Tensor:
        """Effective block scales (``e4m3_value * global_scale``)."""

        return decode_e4m3_codes(self.scale_codes) * self.global_scale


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


def decode_e4m3_codes(codes: torch.Tensor) -> torch.Tensor:
    """Map E4M3 code bytes 1..126 to their positive finite value.

    Code 0 is the format's zero and is clamped to the smallest positive
    scale: a stored zero block scale would erase the block.
    """

    table = e4m3_positive_values(device=codes.device, dtype=torch.float32)
    index = codes.to(torch.int64).clamp(1, table.numel()) - 1
    return table[index]


def encode_e4m3_codes(scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Map effective scales onto the E4M3 code grid (1..126).

    ``scale`` must already be a member of the grid times ``global_scale``;
    callers that start from a continuous estimate use
    :func:`project_e4m3_scale` first.
    """

    grid = e4m3_positive_values(device=scale.device, dtype=torch.float32)
    global_scale = global_scale.to(device=scale.device, dtype=torch.float32)
    codes = scale.to(torch.float32) / global_scale.clamp_min(torch.finfo(torch.float32).tiny)
    return (_nearest_grid_index(codes, grid) + 1).to(torch.uint8)


def e2m1_codes(values: torch.Tensor) -> torch.Tensor:
    """E2M1 encoding of ``values`` already divided by their block scale."""

    levels = values.new_tensor(_E2M1_LEVELS)
    magnitude = values.abs().clamp(max=E2M1_MAX)
    index = torch.searchsorted(levels, round_e2m1(values).abs().clamp(max=E2M1_MAX))
    index = index.clamp(0, len(_E2M1_LEVELS) - 1)
    # ``round_e2m1`` saturates at six; guard a magnitude that rounded up.
    index = torch.where(magnitude >= E2M1_MAX, torch.full_like(index, 7), index)
    sign = torch.signbit(values).to(torch.uint8) << 3
    return (index.to(torch.uint8) | sign).to(torch.uint8)


def pack_e2m1_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack ``[rows, columns]`` E2M1 codes into ``[rows, columns / 2]`` bytes.

    The low nibble holds the even column and the high nibble the odd column,
    which is the layout NVIDIA FP4 checkpoints and ``torchao`` use.
    """

    if codes.shape[-1] % 2:
        raise ValueError("E2M1 packing requires an even column count")
    pairs = codes.to(torch.uint8).reshape(*codes.shape[:-1], codes.shape[-1] // 2, 2)
    return pairs[..., 0] | (pairs[..., 1] << 4)


def unpack_e2m1_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``[rows, columns / 2]`` bytes back into E2M1 codes."""

    low = (packed & 0x0F).to(torch.uint8)
    high = ((packed >> 4) & 0x0F).to(torch.uint8)
    return torch.stack((low, high), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def dequantize_nvfp4(
    packed: torch.Tensor,
    scale_codes: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    block_size: int = NVFP4_BLOCK,
    target_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode packed NVFP4 weights into a dense matrix.

    Used by the Torch oracle and by the portable kernel; it returns a new
    tensor and never caches a decoded copy.
    """

    if packed.ndim != 2 or scale_codes.ndim != 2:
        raise ValueError("NVFP4 decode expects 2-D packed weights and scale codes")
    rows = packed.shape[0]
    columns = packed.shape[-1] * 2
    if columns % block_size:
        raise ValueError(
            f"NVFP4 decode requires the input width to be divisible by {block_size}"
        )
    if tuple(scale_codes.shape) != (rows, columns // block_size):
        raise ValueError(
            f"NVFP4 scale grid {tuple(scale_codes.shape)} does not match "
            f"packed weight {tuple(packed.shape)}"
        )
    codes = unpack_e2m1_codes(packed)
    values = torch.tensor(_E2M1_LEVELS, dtype=torch.float32, device=packed.device)[
        (codes & 0x07).to(torch.int64)
    ]
    values = torch.where(
        (codes & 0x08) != 0, -values, values
    )
    scale = (decode_e4m3_codes(scale_codes) * global_scale.to(torch.float32)).to(torch.float32)
    blocks = values.view(rows, columns // block_size, block_size)
    return (blocks * scale.unsqueeze(-1)).reshape(rows, columns).to(target_dtype)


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
    codes = torch.empty((rows, columns), dtype=torch.uint8, device=work.device)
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
            column_codes = e2m1_codes(current / selected)
            codes[:, column] = column_codes
            q = torch.tensor(
                _E2M1_LEVELS, dtype=torch.float32, device=work.device
            )[(column_codes & 0x07).to(torch.int64)]
            q = torch.where((column_codes & 0x08) != 0, -q, q) * selected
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
        packed=pack_e2m1_codes(codes),
        scale_codes=encode_e4m3_codes(scales, global_scale),
        global_scale=global_scale.detach(),
        stats=stats,
    )


class NVFP4Task:
    """Hessian capture and NVFP4 solve for one ``nn.Linear`` module.

    The capture half mirrors the MACaQ task: per-device ``X^T X`` partials
    merged on demand, so a multi-device run never moves calibration batches
    back to the owner device. The solve half reuses the same GPTQ recursion
    as ``gptq_nvfp4_quantize``.
    """

    def __init__(self, module, qcfg=None):
        from .config import NVFP4Config

        self.qcfg = qcfg if qcfg is not None else NVFP4Config()

        from ..looper.named_module import NamedModule

        if isinstance(module, NamedModule):
            self._named_module = module
            self.layer = module.module
            self.name = module.name
        else:
            self._named_module = None
            self.layer = module
            self.name = getattr(module, "name", module.__class__.__name__)

        import transformers

        if not isinstance(self.layer, (torch.nn.Linear, transformers.Conv1D)):
            raise ValueError(
                "NVFP4 supports only `nn.Linear` and `transformers.Conv1D` layers, "
                f"got `{self.layer.__class__.__name__}`."
            )

        weight = self.layer.weight
        if isinstance(self.layer, transformers.Conv1D):
            rows, columns = weight.shape[1], weight.shape[0]
        else:
            rows, columns = weight.shape[0], weight.shape[1]
        self.rows = int(rows)
        self.columns = int(columns)
        if self.columns % NVFP4_BLOCK:
            raise ValueError(
                f"NVFP4 requires `in_features` divisible by {NVFP4_BLOCK}, "
                f"got {self.columns} for `{self.name}`."
            )

        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.fallback = getattr(self.qcfg, "fallback", None)
        self.expected_nsamples: Optional[float] = None
        self.lock = threading.Lock()
        self.hessian: Optional[torch.Tensor] = None
        self._device_partials: dict = {}
        self._device_counts: dict = {}
        self.quant_result: Optional[NVFP4QuantResult] = None

    def free(self) -> None:
        self.hessian = None
        self._device_partials.clear()
        self._device_counts.clear()

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> None:
        """Accumulate ``H = sum(x^T x)`` for one calibration batch."""

        del out
        if inp.dim() == 0:
            raise ValueError("NVFP4Task.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(
                f"NVFP4Task.add_batch expected {self.columns} input features, "
                f"got {inp.shape[-1]}."
            )
        flat = inp.reshape(-1, self.columns).t()
        device = flat.device
        tokens = flat.shape[1]
        flat = flat.to(dtype=torch.float32)

        with self.lock:
            self.fwd_counter += 1
            partial = self._device_partials.get(device)
            if partial is None:
                partial = torch.zeros(
                    (self.columns, self.columns), dtype=torch.float32, device=device
                )
                self._device_partials[device] = partial
            partial.addmm_(flat, flat.t(), beta=1.0, alpha=1.0)
            self._device_counts[device] = self._device_counts.get(device, 0) + tokens
            self.nsamples += tokens

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Merge per-device partials into the summed Hessian on ``target_device``."""

        if target_device is None:
            target_device = self.dev
        target_device = torch.device(target_device)
        if not self._device_partials:
            if self.hessian is not None:
                return self.hessian.to(target_device, dtype=torch.float32)
            self.hessian = torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=target_device
            )
            return self.hessian

        merged = torch.zeros(
            (self.columns, self.columns), dtype=torch.float32, device=target_device
        )
        while self._device_partials:
            device, partial = self._device_partials.popitem()
            merged.add_(partial.to(target_device) if partial.device != target_device else partial)
            del partial
        self.hessian = merged
        return self.hessian

    def adopt_hessian_from(self, leader: "NVFP4Task") -> None:
        """Replace this task's Hessian with a private copy of ``leader``'s."""

        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"NVFP4: cannot share Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )
        source = leader.materialize_hessian(self.dev)
        with leader.lock:
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            copy = source.detach().to(self.dev, dtype=torch.float32, copy=True)
        with self.lock:
            self.hessian = copy
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._device_partials.clear()
            self._device_counts.clear()

    def _layer_weight(self) -> torch.Tensor:
        import transformers

        weight = self.layer.weight.data
        if isinstance(self.layer, transformers.Conv1D):
            weight = weight.t()
        return weight.float()

    @torch.no_grad()
    def quantize(self) -> tuple[NVFP4QuantResult, float, float]:
        """Solve one layer and return ``(result, duration_seconds, loss)``."""

        from ..utils.fallback import resolve_fallback_strategy, should_use_fallback

        started = time.time()
        weight = self._layer_weight().to(self.dev)
        hessian = self.materialize_hessian(self.dev)

        usable = bool(torch.isfinite(hessian).all()) and bool(
            hessian.diagonal().abs().sum() != 0
        )
        fallback_requested = should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )
        if not usable and not fallback_requested:
            raise ValueError(
                f"NVFP4: Hessian for `{self.name}` has no usable calibration signal; "
                "increase calibration data or set a `fallback` threshold."
            )
        fallback_used = fallback_requested or not usable
        if fallback_used:
            strategy = resolve_fallback_strategy(self.fallback)
            log.warning(
                "NVFP4: Module `%s` -> using `%s` fallback quantization "
                "(observed %s calibration tokens); max-scaled RTN.",
                self.name,
                strategy.value,
                self.nsamples,
            )
            hessian = torch.eye(self.columns, dtype=torch.float32, device=self.dev)

        result = gptq_nvfp4_quantize(
            weight,
            hessian,
            selector="max" if fallback_used else str(self.qcfg.scale_selector),
            half_window=int(self.qcfg.half_window),
            iterations=int(self.qcfg.iterations),
            damp_percent=float(self.qcfg.damp_percent),
        )

        delta = (result.weight - weight).to(torch.float64)
        metric = hessian.to(torch.float64)
        error = float((delta @ metric * delta).sum().item())
        energy = float((weight.to(torch.float64) @ metric * weight.to(torch.float64)).sum().item())
        loss = error / energy if energy > 0.0 else error
        duration = time.time() - started
        self.quant_result = result
        return result, duration, loss


__all__ = [
    "NVFP4_BLOCK",
    "NVFP4QuantResult",
    "NVFP4Task",
    "SchurReplayStats",
    "decode_e4m3_codes",
    "dequantize_nvfp4",
    "e2m1_codes",
    "encode_e4m3_codes",
    "e4m3_positive_values",
    "gptq_nvfp4_quantize",
    "max_scale_per_block",
    "nvfp4_global_scale",
    "pack_e2m1_codes",
    "project_e4m3_scale",
    "round_e2m1",
    "schur_replay_group",
    "unpack_e2m1_codes",
]
