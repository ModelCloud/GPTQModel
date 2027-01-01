# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Opt-in refinement on an existing GPTQ scalar grid.

The checkpoint still uses GPTQ scales, zero-points, group indices and packers.
This is a local reconstruction objective, not the paper's full block-training
schedule. The baseline is retained unless a hard, export-aware candidate wins.

Integer codes are searched by Gauss-Seidel coordinate descent scored on the
exported hard weight, and every output row is accepted separately. The
Gumbel-Softmax relaxation is not used to move codes: sampling a soft mixture of
codes descends an expectation that the packer never stores, so from a GPTQ
initializer it only ever lost to the initializer and the refiner returned it
unchanged (#4592). Scales are continuous and are refit in closed form instead.
"""

from dataclasses import dataclass

import pcre
import torch

from ..utils.gemv import awq_gemv_codes
from ..utils.logger import setup_logger
from ..utils.metal_linalg import cholesky_ex as _metal_cholesky_ex
from ..utils.packing_math import awq_packed_codes, awq_storage_dtype
from .config import normalize_gsq_config
from .quantizer import _finite_code_bounds


log = setup_logger()


# Bounded finiteness scan: CUDA ``torch.isfinite`` materializes a full-size
# reduction workspace, so validating a large weight, Hessian or activation
# plane directly costs several full-plane temporaries. Every GSQ validator
# uses this chunked predicate instead.
_FINITE_CHUNK_ELEMENTS = 1024 * 1024
_CANDIDATE_STEP_BUDGET_BYTES = 32 * 1024 * 1024


def _finite_chunks(tensor):
    budget = _FINITE_CHUNK_ELEMENTS
    if tensor.numel() == 0:
        return
    if tensor.is_contiguous():
        flat = tensor.view(-1)
        for start in range(0, flat.numel(), budget):
            yield flat[start:start + budget]
        return
    if tensor.numel() <= budget:
        yield tensor
        return
    dimension = max(range(tensor.ndim), key=lambda index: tensor.shape[index])
    other = tensor.numel() // tensor.shape[dimension]
    step = max(1, budget // max(1, other))
    for start in range(0, tensor.shape[dimension], step):
        part = tensor.narrow(
            dimension, start, min(step, tensor.shape[dimension] - start),
        )
        yield from _finite_chunks(part)


def _all_finite(tensor):
    if tensor.numel() == 0 or not (tensor.is_floating_point() or tensor.is_complex()):
        return True
    finite = None
    for part in _finite_chunks(tensor):
        flag = torch.isfinite(part).all()
        finite = flag if finite is None else finite.logical_and_(flag)
    return bool(finite)


# Sweep cap for the hard code search. Real layers converge within a handful of
# sweeps, so this bounds the added cost to a small multiple of one quantization
# pass instead of running the configured step budget with no effect.
_HARD_SWEEP_CAP = 8
# Columns advanced together per sweep. Wider blocks need more sweeps for the
# same objective; narrower blocks cost more scalar launches.
_HARD_SWEEP_BLOCK = 8
# Code moves per column, counted as the half width of the search window. Only
# immediate neighbours transfer off the calibration Gram: wider windows lower
# the calibration score further but lose accuracy on held-out activations.
_HARD_SWEEP_WINDOW = 1
# Fractional hard-score gain a row must clear before its codes are replaced.
# The exported objective is measured on the calibration Gram, so a marginal
# gain there is inside the sampling noise of that Gram; only large row gains
# reproduced on held-out activations in the measurements behind this constant.
_HARD_ACCEPT_MARGIN = 0.05
# Scale refits move the grid under the codes, so they alternate with the code
# sweeps. Each round is one code sweep plus one closed-form scale refit; the
# measured gain is reached in two and later rounds only re-optimize.
_HARD_SCALE_ROUNDS = 2


@dataclass
class ScalarGSQResult:
    weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    g_idx: torch.Tensor
    before: float | None
    after: float | None
    history: list[float]
    #: True when the search was provably unable to beat the baseline and was
    #: skipped (calibration-free weight MSE with fixed scales, #4691).
    skipped: bool = False


@dataclass
class _HardExport:
    """One hard candidate after every export conversion has been applied.

    ``weight`` is the exact tensor the packer consumes, ``scales`` is the scale
    table in the dtype the public result returns, and ``objective`` is the
    per-row loss of the layout-specific export decoded from those tensors.
    Ineligible rows carry ``+inf`` so a caller cannot accept them by accident.
    """

    weight: torch.Tensor
    scales: torch.Tensor
    objective: torch.Tensor


def _hard_storage_dtype(packing, returned_dtype, scale_dtype):
    """Storage dtype the layout's packer uses for the returned scale table.

    The AWQ packers choose their storage from the table they receive, so a
    return dtype that differs from the caller's hint must not silently score a
    different grid.  GPTQ's packer is FP16-only in the checkpoint layout and
    keeps the caller's declared storage dtype for its recovery path.
    """

    if packing == "awq_gemm":
        return awq_storage_dtype(returned_dtype, gemm=True)
    if packing in ("awq_gemv", "awq_gemv_fast"):
        return torch.float16
    return scale_dtype


def _hard_scale_table(scales, *, scales_dtype, scale_dtype, packing):
    """Round a scale table through the return dtype and the packer storage dtype.

    The public result carries ``scales_dtype``; the packer then casts that table
    to its own storage dtype.  Both roundings are part of the export, so the
    same pair must drive the code bounds, the replay tensor and the objective.
    """

    returned = scales.detach().to(scales_dtype)
    return returned, returned.to(
        _hard_storage_dtype(packing, returned.dtype, scale_dtype)
    )


def _recovery_scale_table(returned, stored, packing):
    """Scales the layout's packer uses to recover codes from the export source.

    GPTQ's ``pack_original`` recovers codes with the source table it is given
    (widened to FP32) and only stores FP16 for inference.  The AWQ packers cast
    the source table to their storage dtype before recovering, so their
    recovery and decode grids are the stored one.
    """

    return returned if packing == "gptq" else stored


def _decode_export_codes(codes, stored_scales, zeros, group, packing):
    """Decode integer codes with the checkpoint arithmetic for ``packing``."""

    scale = stored_scales.float()[:, group]
    if packing == "awq_gemv_fast":
        offset = -(stored_scales * zeros.float()).half().float()
        if not bool(torch.isfinite(offset).all()):
            raise ValueError("GSQ GEMV_FAST offsets must be finite in FP16 storage")
        return scale * codes.float() + offset[:, group]
    return scale * (codes.float() - zeros.float()[:, group])


def _score_hard_export(
    scales,
    zeros,
    group,
    *,
    codes=None,
    weight=None,
    bits,
    packing,
    weight_dtype,
    scale_dtype,
    scales_dtype,
    row_loss,
):
    """Evaluate one hard candidate through its actual export.

    Supply exactly one source: ``codes`` for a candidate the search proposed,
    or ``weight`` for the initializer that must be kept verbatim when a trial
    fails.  Scales are rounded through the return and storage dtypes first, the
    finite code bounds are derived on that stored grid, and the replay tensor is
    formed (or taken verbatim) before the layout-specific recovery and decode
    arithmetic measure the objective.  A row whose proposed codes leave the
    grid, whose replay leaves the replay dtype's finite range, or whose export
    is non-finite is ineligible (``objective`` is ``+inf``).
    """

    if (codes is None) == (weight is None):
        raise ValueError("GSQ hard candidate needs exactly one of codes or weight")
    returned, stored = _hard_scale_table(
        scales, scales_dtype=scales_dtype, scale_dtype=scale_dtype, packing=packing,
    )
    if not bool(torch.isfinite(stored).all()) or bool((stored <= 0).any()):
        raise ValueError("GSQ scales must be finite and positive in the checkpoint dtype")

    code_lo, code_hi = _finite_code_bounds(
        stored.float(), zeros.float(), 2**bits - 1, False, torch.finfo(weight_dtype).max,
    )
    group_lo = code_lo[:, group]
    group_hi = code_hi[:, group]
    if weight is None:
        fits = ((codes >= group_lo) & (codes <= group_hi)).all(dim=1)
        replay = _decode_export_codes(codes, stored, zeros, group, packing).to(weight_dtype)
    else:
        if weight.dtype != weight_dtype:
            raise ValueError("GSQ hard initializer must already be in the replay dtype")
        # The initializer is kept verbatim: its recovered code may reconstruct
        # outside the finite grid (a finite -65504 endpoint whose code decodes
        # to -65536) but the tensor the packer receives is still finite.
        fits = torch.ones(weight.shape[0], dtype=torch.bool, device=weight.device)
        replay = weight

    recovered = affine_codes(
        replay, _recovery_scale_table(returned, stored, packing), zeros, group, bits,
        packing=packing,
        scale_dtype=_hard_storage_dtype(packing, returned.dtype, scale_dtype),
    )
    if weight is None:
        # The packer recovers codes from the narrowed replay tensor, so that
        # tensor must round-trip onto the same representable grid.
        fits = fits & ((recovered >= group_lo) & (recovered <= group_hi)).all(dim=1)
    exported = _decode_export_codes(recovered, stored, zeros, group, packing)
    objective = row_loss(exported)
    valid = fits & torch.isfinite(replay).all(dim=1) & torch.isfinite(objective)
    objective = torch.where(valid, objective, torch.full_like(objective, torch.inf))
    return _HardExport(replay, returned, objective)


def _match_inference_mode(result: ScalarGSQResult, source: torch.Tensor) -> ScalarGSQResult:
    """Return ``result`` in the inference mode its caller is using (#4690).

    The search runs under ``torch.inference_mode(False)`` so autograd works.
    Callers that hand it inference tensors (the AWQ staging path runs inside
    ``torch.inference_mode()``) assign the result through ``Parameter.data``;
    handing back a normal tensor flips that Parameter out of inference mode and
    the next calibration replay raises
    ``RuntimeError: Inference tensors do not track version counter``. Re-create
    the outputs under inference mode when the inputs were inference tensors so
    the Parameter keeps the mode it was created in.
    """

    if not source.is_inference():
        return result
    with torch.inference_mode():
        return ScalarGSQResult(
            result.weight.clone(),
            result.scales.clone(),
            result.zeros.clone(),
            result.g_idx.clone(),
            result.before,
            result.after,
            list(result.history),
            result.skipped,
        )


def asymmetric_error_term(weight_error, teacher, cross_moment, alpha=1.0):
    """Unnormalized linear correction for native versus propagated inputs."""
    if weight_error.ndim != 2 or teacher.shape != weight_error.shape:
        raise ValueError("Asymmetric GSQ requires matching weight errors and teachers")
    width = teacher.shape[1]
    if cross_moment.shape != (width, width):
        raise ValueError("Asymmetric GSQ cross moment must be [in,in]")
    if any(t.device != teacher.device for t in (weight_error, cross_moment)):
        raise ValueError("Asymmetric GSQ tensors must share a device")
    if not all(t.is_floating_point() and _all_finite(t)
               for t in (weight_error, teacher, cross_moment)) or not torch.isfinite(torch.tensor(alpha)):
        raise ValueError("Asymmetric GSQ requires finite floating inputs")
    return -2 * alpha * (weight_error * (teacher @ cross_moment)).sum()


def gsq_enabled_for(config, module_name: str) -> bool:
    config = normalize_gsq_config(config)
    return config is not None and config.enabled and (
        config.modules is None or any(pcre.search(pattern, module_name) for pattern in config.modules)
    )


def affine_codes(weight, scales, zeros, g_idx, bits, *, packing, scale_dtype=torch.float16):
    """Recover integer codes using the arithmetic used by the target packer."""
    if packing == "gptq":
        scale = scales[:, g_idx].float()
        values = (weight.float() + zeros[:, g_idx].float() * scale) / scale
    elif packing == "awq_gemm":
        return awq_packed_codes(
            weight, scales, zeros, g_idx, bits=bits,
            scale_dtype=awq_storage_dtype(scale_dtype, gemm=True),
        )
    elif packing in ("awq_gemv", "awq_gemv_fast"):
        if bits != 4 or scale_dtype != torch.float16:
            raise ValueError("AWQ GEMV GSQ requires 4 bits and FP16 scales")
        return awq_gemv_codes(weight, scales, zeros, g_idx)
    else:
        raise ValueError("Unknown affine GSQ packing format")
    # GPTQ's pack_original clamps its codes.
    return values.round().clamp(0, 2**bits - 1)


_DAMP_START = 1e-6
_DAMP_STEPS = 4
_DAMP_GROWTH = 10.0


def _cholesky_succeeded(factor: torch.Tensor, info: torch.Tensor) -> bool:
    """Accept a Cholesky factor only when it is usable, not just when ``info`` is 0.

    The CUDA ``cholesky_ex`` reports ``info == 0`` and returns a NaN final
    diagonal entry when only the last pivot is non-positive (#6617). That is the
    shape of a rank-deficient routed-expert Gram whose fp32 accumulation left
    the last Schur complement slightly negative. The host LAPACK path reports
    the same matrix as failed. A non-positive pivot always produces a
    non-finite diagonal entry, so checking the diagonal is enough.
    """

    return int(info) == 0 and bool(torch.isfinite(factor.diagonal()).all())


def _metric_factor(hessian: torch.Tensor) -> torch.Tensor:
    """Factor a positive-semidefinite calibration Gram.

    Symmetrization materializes one C^2 buffer and scales it in place.  The
    undamped fp32 Cholesky is tried first, so a well-conditioned Gram produces
    the same factor as before.  An ill-conditioned or rank-deficient Gram (the
    undamped factor fails on real ``down_proj`` layers) retries the Cholesky
    with a diagonal jitter ladder before any eigendecomposition.  The factor
    only weights a local reconstruction objective, so ``H + eps * I`` is
    equivalent to ``H`` at the tolerance GSQ needs.  The eigendecomposition is
    a host-side fp64 fallback: fp64 matrix/vector/syevd workspace on the
    accelerator used to cost roughly 14x the Hessian.
    """
    h = hessian.detach()
    if h.dtype is not torch.float32:
        h = h.float()
    h = h + h.T
    h.mul_(0.5)
    factor, info = _metal_cholesky_ex(h)
    if _cholesky_succeeded(factor, info):
        return factor
    del factor
    mean_diag = h.diagonal().mean()
    if not bool(torch.isfinite(mean_diag)) or float(mean_diag) <= 0.0:
        mean_diag = h.diagonal().abs().max()
    jitter = float(mean_diag) * _DAMP_START
    added = 0.0
    for _ in range(_DAMP_STEPS):
        h.diagonal().add_(jitter)
        added += jitter
        factor, info = _metal_cholesky_ex(h)
        if _cholesky_succeeded(factor, info):
            return factor
        del factor
        jitter *= _DAMP_GROWTH
    # Restore the undamped Gram before the fallback so its PSD check still
    # rejects genuinely indefinite inputs.
    h.diagonal().sub_(added)
    values, vectors = torch.linalg.eigh(h.cpu().double())
    tolerance = torch.finfo(torch.float32).eps * h.shape[0] * values.abs().max()
    if values.min() < -tolerance:
        raise ValueError("GSQ requires a positive-semidefinite calibration Hessian")
    factor = (vectors * values.clamp_min(0).sqrt().unsqueeze(0)).float()
    return factor.to(hessian.device)


def refine_gptq_scalar(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor,
    *,
    target: torch.Tensor,
    bits: int,
    config,
    hessian: torch.Tensor,
    scale_dtype: torch.dtype = torch.float16,
) -> ScalarGSQResult:
    """Fit codes and optional scales, then accept only a better hard export.

    ``weight`` is the ordinary GPTQ initializer. ``target`` and ``hessian``
    use the original input-column order, including when GPTQ used act order.
    No score is interpreted as model quality; it is a local reconstruction
    objective weighted by the calibration Gram.
    """
    config = normalize_gsq_config(config)
    if config is None or not config.enabled:
        return ScalarGSQResult(weight.clone(), scales.clone(), zeros.clone(), g_idx.clone(), None, None, [])
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("GSQ bits must be an integer in [2, 8]")
    if weight.ndim != 2 or target.shape != weight.shape or not weight.is_floating_point():
        raise ValueError("GSQ requires floating [out,in] weights and a matching teacher")
    rows, columns = weight.shape
    if scales.ndim != 2 or scales.shape[0] != rows or zeros.shape != scales.shape:
        raise ValueError("GSQ scales and zeros must have shape [out,groups]")
    if g_idx.shape != (columns,) or g_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("GSQ requires an integer group index for each input column")
    if bool((g_idx < 0).any()) or bool((g_idx >= scales.shape[1]).any()):
        raise ValueError("GSQ group index is outside the scale table")
    if hessian.shape != (columns, columns):
        raise ValueError("GSQ Hessian must have shape [in,in]")
    tensors = (weight, target, scales, zeros, g_idx, hessian)
    if any(t.device != weight.device for t in tensors):
        raise ValueError("GSQ tensors must share a device")
    if not all(t.is_floating_point() and _all_finite(t) for t in (weight, target, scales, zeros, hessian)):
        raise ValueError("GSQ weights, target, scales, zeros and Hessian must be finite")
    if bool((scales <= 0).any()) or bool((zeros != zeros.round()).any()):
        raise ValueError("GSQ requires positive scales and integer zero-points")
    if bool((zeros < 0).any()) or bool((zeros > 2**bits - 1).any()):
        raise ValueError("GSQ zero-points must be within the target grid")

    choices = min(2**bits, config.candidates)
    bytes_per_row = choices * columns * 4
    if bytes_per_row > config.max_candidate_bytes:
        raise ValueError("GSQ candidate bank for one output row exceeds max_candidate_bytes")
    rows_per_chunk = max(1, config.max_candidate_bytes // bytes_per_row)

    from .gptq import native_correction_precision

    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        native_correction_precision(weight.device, hessian.device),
    ):
        group = g_idx.detach().long().clone()
        factor = _metric_factor(hessian.detach())
        refined_weights = []
        refined_scales = []
        before_sum = 0.0
        after_sum = 0.0
        energy_sum = 0.0
        weighted_history = [0.0] * (config.steps + 1)
        for row_start in range(0, rows, rows_per_chunk):
            row_end = min(rows, row_start + rows_per_chunk)
            result, energy = _refine_rows(
                weight[row_start:row_end], scales[row_start:row_end], zeros[row_start:row_end],
                target[row_start:row_end], group, factor, bits, choices, config, scale_dtype,
                row_start,
            )
            refined_weights.append(result.weight)
            refined_scales.append(result.scales)
            before_sum += result.before
            after_sum += result.after
            energy_sum += energy
            for step, score in enumerate(result.history):
                weighted_history[step] += score
        # Apply the near-zero convention to the layer total, not to each
        # chunk: a zero-energy row must not add a fictitious unit of teacher
        # energy to whichever chunk happens to hold it (#5693).
        normalizer = energy_sum if energy_sum > torch.finfo(torch.float32).eps else 1.0
        return ScalarGSQResult(
            torch.cat(refined_weights), torch.cat(refined_scales), zeros.detach().clone(),
            g_idx.detach().clone(), before_sum / normalizer, after_sum / normalizer,
            [score / normalizer for score in weighted_history],
        )


def hard_code_sweep(
    codes: torch.Tensor,
    column_scale: torch.Tensor,
    *,
    metric: torch.Tensor,
    teacher: torch.Tensor,
    decode,
    row_loss,
    bits: int,
    offsets: torch.Tensor,
    block: int = _HARD_SWEEP_BLOCK,
    code_lo: torch.Tensor | None = None,
    code_hi: torch.Tensor | None = None,
) -> torch.Tensor:
    """One Gauss-Seidel sweep over exported integer codes, accepted per row.

    ``decode(codes)`` returns the weight the packer stores for those codes and
    ``row_loss(weight)`` returns one hard reconstruction score per output row.
    ``column_scale`` holds the stored scale of every ``[out, in]`` column, so a
    code step of ``d`` moves the reconstruction by ``column_scale * d``;
    ``metric`` is the factor ``row_loss`` projects through.
    ``code_lo``/``code_hi`` optionally bound the codes whose reconstruction
    the destination dtype can hold; without them the grid's own range is used.

    Blocks advance one after another inside the sweep, so the residual
    projection carries the off-diagonal Gram coupling that earlier blocks
    already moved. A row keeps its new codes only when its exact hard score
    improves, so one bad row cannot veto the rest of the chunk.
    """
    limit = 2**bits - 1
    # ``row_loss`` projects through ``metric``, so the Gram is ``metric @
    # metric.T`` and its diagonal is the column sum of ``metric`` squared.
    curvature = metric.square().sum(dim=1)
    current_weight = decode(codes)
    best_codes = codes.clone()
    best_rows = row_loss(current_weight)
    if not bool(torch.isfinite(best_rows).all()):
        raise ValueError("non-finite GSQ hard objective")
    current = codes.clone()
    projected = (current_weight.float() - teacher) @ metric
    for start in range(0, codes.shape[1], block):
        stop = min(codes.shape[1], start + block)
        width = stop - start
        gradient = projected @ metric[start:stop].T
        lo_block = 0 if code_lo is None else code_lo[:, start:stop].unsqueeze(-1)
        hi_block = limit if code_hi is None else code_hi[:, start:stop].unsqueeze(-1)
        shifted = current[:, start:stop].unsqueeze(-1) + offsets.view(1, 1, -1)
        valid = (shifted >= lo_block) & (shifted <= hi_block)
        shifted = shifted.clamp(lo_block, hi_block)
        delta = column_scale[:, start:stop].unsqueeze(-1) * (
            shifted - current[:, start:stop].unsqueeze(-1)
        )
        step = delta.square() * curvature[start:stop].view(1, width, 1)
        step = step + 2 * delta * gradient.unsqueeze(-1)
        step = step.masked_fill(~valid, torch.inf)
        choice = step.argmin(-1)
        proposed = shifted.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
        move = column_scale[:, start:stop] * (proposed - current[:, start:stop])
        current[:, start:stop] = proposed
        projected = projected + move @ metric[start:stop]
    candidate_rows = row_loss(decode(current))
    if not bool(torch.isfinite(candidate_rows).all()):
        raise ValueError("non-finite GSQ hard objective")
    accepts = candidate_rows < best_rows
    return torch.where(accepts.unsqueeze(-1), current, best_codes)


def _refine_rows(weight, scales, zeros, target, group, factor, bits, choices, config, scale_dtype, row_start):
    rows, columns = weight.shape
    teacher = target.detach().float().clone()
    baseline = weight.detach().clone()
    base_scales = scales.detach().float().clone()
    zero = zeros.detach().float().clone()
    # A finite code grid can still reconstruct outside the replay dtype's
    # range; the selected codes must stay inside it (#6000).
    value_limit = torch.finfo(weight.dtype).max
    teacher_projected = teacher @ factor
    teacher_energy = teacher_projected.square().sum()
    if not bool(torch.isfinite(teacher_energy)):
        raise ValueError("non-finite GSQ teacher energy")

    def row_loss(matrix):
        # One raw projection score per output row. Summing these reproduces
        # the chunk loss exactly, so a per-row acceptance decision is the same
        # objective the checkpoint is reported against.
        error = matrix.float() - teacher
        return (error @ factor).square().sum(dim=1)

    def decode(codes, candidate_scales):
        stored = candidate_scales.to(scale_dtype).float()
        return _decode_export_codes(codes, stored, zero, group, "gptq")

    def score_rows(candidate_codes, candidate_scales):
        # Every acceptance decision goes through the same hard-export
        # operation: scale rounding, finite bounds, narrowed replay and the
        # packer's own code recovery. Proposal generation stays local.
        return _score_hard_export(
            candidate_scales, zero, group,
            codes=candidate_codes, bits=bits, packing="gptq",
            weight_dtype=weight.dtype, scale_dtype=scale_dtype,
            scales_dtype=scales.dtype, row_loss=row_loss,
        )

    # Score the initializer through the same export path, but retain the
    # initializer tensor verbatim: a finite -65504 endpoint is valid even when
    # regenerating it from its recovered code would narrow to -inf.
    base_export = _score_hard_export(
        base_scales, zero, group,
        weight=baseline, bits=bits, packing="gptq",
        weight_dtype=weight.dtype, scale_dtype=scale_dtype,
        scales_dtype=scales.dtype, row_loss=row_loss,
    )
    before = float(base_export.objective.sum())
    if not torch.isfinite(torch.tensor(before)):
        raise ValueError("non-finite GSQ baseline objective")

    base_codes = affine_codes(
        baseline, base_export.scales, zero, group, bits,
        packing="gptq", scale_dtype=scale_dtype,
    ).float()
    best_codes = base_codes.clone()
    best_scales = base_export.scales.clone()
    best_weight = base_export.weight.clone()
    best_rows = base_export.objective.clone()
    accepted = torch.zeros(rows, dtype=torch.bool, device=weight.device)
    history = []
    offsets = torch.tensor(
        [0] + [((-1) ** i) * ((i + 1) // 2) for i in range(1, 2 * _HARD_SWEEP_WINDOW + 1)],
        device=weight.device,
    )

    # Hard code search on the exported weight. A GPTQ initializer is already a
    # local optimum of the same Gram, so an accepted move needs the exported
    # score of a complete candidate; the relaxed expectation of a code
    # distribution cannot describe the export and is never used to accept one.
    #
    # Two candidate families are scored every round and merged per row: codes
    # alone, and codes with a refit scale table. Refitting scales moves the
    # grid under the codes, so the accepted state always has its codes
    # re-searched at those scales before the next round.
    rounds = min(config.steps, _HARD_SCALE_ROUNDS) if config.learn_scales else min(config.steps, _HARD_SWEEP_CAP)
    floor = 1.0 - _HARD_ACCEPT_MARGIN
    for _ in range(rounds):
        # Candidate 1: move codes on the current scale table.
        stored_scales = best_scales.to(scale_dtype).float()
        code_lo, code_hi = _finite_code_bounds(
            stored_scales, zero, 2**bits - 1, False, value_limit,
        )
        searched = hard_code_sweep(
            best_codes,
            stored_scales[:, group],
            metric=factor,
            teacher=teacher,
            decode=lambda codes: _decode_export_codes(
                codes, stored_scales, zero, group, "gptq",
            ),
            # ``hard_code_sweep`` passes a decoded *weight* to ``row_loss``, so
            # hand it the weight-based scorer. Passing the codes-based
            # ``score_rows`` decoded a weight as if it were codes, and the
            # inflated ``best_rows`` made the sweep accept unconditionally.
            row_loss=row_loss,
            bits=bits,
            offsets=offsets,
            code_lo=code_lo[:, group],
            code_hi=code_hi[:, group],
        )
        candidate = score_rows(searched, best_scales)
        accepts = torch.isfinite(candidate.objective) & (
            candidate.objective < best_rows * floor
        )
        best_codes = torch.where(accepts.unsqueeze(-1), searched, best_codes)
        best_weight = torch.where(accepts.unsqueeze(-1), candidate.weight, best_weight)
        best_scales = torch.where(accepts.unsqueeze(-1), candidate.scales, best_scales)
        best_rows = torch.where(accepts, candidate.objective, best_rows)
        accepted = accepted | accepts
        # Continue from each row's best accepted state so a rejected candidate
        # never feeds its worse codes or scales into the next candidate family.
        history.append(float(best_rows.sum()))
        if not config.learn_scales:
            break
        # Candidate 2: refit the scale table under those codes. Scales move the
        # grid, so the next round re-searches the codes on the new table.
        # Every row gets its own scale trial even when its codes were already
        # optimal; whether a neighbour improved must not decide this row (#5692).
        scaled = _fit_group_scales(
            best_codes, zero, group, teacher, factor, decode,
            scale_dtype, best_scales,
        )
        candidate = score_rows(best_codes, scaled)
        accepts = torch.isfinite(candidate.objective) & (
            candidate.objective < best_rows * floor
        )
        if not bool(accepts.any()):
            break
        best_weight = torch.where(accepts.unsqueeze(-1), candidate.weight, best_weight)
        best_scales = torch.where(accepts.unsqueeze(-1), candidate.scales, best_scales)
        best_rows = torch.where(accepts, candidate.objective, best_rows)
        accepted = accepted | accepts
        history.append(float(best_rows.sum()))

    # Final per-row acceptance against the initializer. A row whose best state
    # cannot be represented on the hard grid, or that never accepted a
    # candidate, keeps the initializer tensor verbatim instead of a regenerated
    # decode of its recovered code.
    final = score_rows(best_codes, best_scales)
    keep = accepted & torch.isfinite(final.objective) & (final.objective <= best_rows)
    best_weight = torch.where(keep.unsqueeze(-1), final.weight, base_export.weight)
    best_scales = torch.where(keep.unsqueeze(-1), final.scales, base_export.scales)
    after_rows = torch.where(keep, final.objective, base_export.objective)
    # The aggregate history has one entry per configured step plus the
    # initializer. A converged sweep stops early and scale learning may add its
    # own entries, so normalize the length here instead of per chunk.
    history = history[:config.steps]
    while len(history) < config.steps:
        history.append(history[-1] if history else before)

    after = float(after_rows.sum())
    if not torch.isfinite(torch.tensor(after)):
        raise ValueError("non-finite GSQ hard objective")
    if after > before:
        raise ValueError("GSQ hard export regressed from its initializer")
    return ScalarGSQResult(
        best_weight,
        best_scales.detach().to(scales.dtype),
        zeros.detach().clone(),
        group.detach().clone(),
        before,
        after,
        [before] + history,
    ), float(teacher_energy)


def _fit_group_scales(codes, zero, group, teacher, metric, decode, scale_dtype, fallback):
    """Closed-form per-group scale refit with the integer codes held fixed.

    The objective is quadratic in one group scale, but a group's columns still
    enter every output coordinate through the Gram, so the minimizer is not a
    block-diagonal ratio. Hold the group's own reconstruction at zero, project
    the remaining residual, and solve the resulting scalar least squares:

    ``s* = -<d metric, residual> / ||d metric||^2`` over that group's columns.

    Codes are frozen, which is what makes this exact; it also keeps the cost to
    one projection per group instead of a learning-rate schedule.
    """
    # Start from the incoming table so groups the search never visits
    # (padding rows, unused ids) keep their stored value.
    stored = fallback.to(codes.dtype).clone()
    current = decode(codes, fallback)
    for group_id in sorted({int(value) for value in group.tolist()}):
        columns = (group == group_id).nonzero().squeeze(-1)
        delta_codes = codes[:, columns] - zero[:, group_id].unsqueeze(1)
        # Residual with this group's own contribution removed, in metric space.
        without = current.clone()
        without[:, columns] = 0
        residual = (without.float() - teacher) @ metric
        basis = delta_codes @ metric[columns]
        numerator = -(basis * residual).sum(dim=1)
        denominator = basis.square().sum(dim=1)
        # A small positive basis energy still determines the least-squares
        # ratio. Only absent or nonfinite curvature leaves the scale alone.
        valid = (denominator > 0) & torch.isfinite(denominator) & torch.isfinite(numerator)
        divisor = torch.where(valid, denominator, 1.0)
        scale = torch.where(valid, numerator / divisor, fallback[:, group_id])
        stored[:, group_id] = scale
    refined = stored.to(scale_dtype).float()
    usable = torch.isfinite(refined).all(dim=1) & (refined > 0).all(dim=1)
    refined = torch.where(usable.unsqueeze(1), refined, fallback.to(scale_dtype).float())
    if not bool(torch.isfinite(decode(codes, refined)).all()):
        raise ValueError("GSQ scale refit produced a non-finite export")
    return refined


def refine_affine_scalar(
    weight, scales, zeros, g_idx, *, target, bits, config=None,
    hessian=None, inputs=None, packing="gptq", scale_dtype=torch.float16,
    cross_moment=None, cross_alpha=1.0, _metric=None, _row_start=0,
):
    """Refine [out,in] weights and [out,groups] scales on their actual grid.

    ``g_idx`` maps original columns to groups, including GPTQ activation-order
    permutations. Supply either real activations or their Hessian; neither means
    weight reconstruction (the explicit calibration-free RTN objective).
    Hard checkpoints are scored after weight casting, code reconstruction by the
    selected packer convention, and scale casting to the checkpoint dtype.
    The original baseline tensors are returned unchanged unless that score improves.
    A calibration-free objective with fixed scales is skipped outright: nearest
    rounding already minimizes it, so the search could only reproduce the baseline.
    An optional native-minus-current cross moment adds the asymmetric linear
    term. Scores then omit a candidate-independent constant and can be negative;
    they are not absolute normalized reconstruction errors.
    """
    config = normalize_gsq_config(config)
    if config is None or not config.enabled:
        return _match_inference_mode(
            ScalarGSQResult(weight.clone(), scales.clone(), zeros.clone(), g_idx.clone(), None, None, []),
            weight,
        )
    if isinstance(bits, bool) or not isinstance(bits, int) or not 1 <= bits <= 8:
        raise ValueError("scalar GSQ bits must be an integer in [1,8]")
    if packing in ("awq_gemm", "awq_gemv", "awq_gemv_fast"):
        if packing != "awq_gemm" and scale_dtype != torch.float16:
            raise ValueError("AWQ GEMV GSQ requires FP16 scales")
        # Resolve the checkpoint scale dtype once so code recovery and the
        # export score use the same stored values the packer will write.
        scale_dtype = awq_storage_dtype(scale_dtype, gemm=(packing == "awq_gemm"))
    if weight.ndim != 2 or target.shape != weight.shape or not weight.is_floating_point():
        raise ValueError("scalar GSQ requires floating [out,in] weights and a matching teacher")
    n, k = weight.shape
    if scales.ndim != 2 or scales.shape[0] != n or zeros.shape != scales.shape:
        raise ValueError("scalar GSQ scales/zeros must have shape [out,groups]")
    if g_idx.shape != (k,) or g_idx.dtype not in (torch.int32, torch.int64):
        raise ValueError("scalar GSQ g_idx must be an integer vector of input width")
    if g_idx.min() < 0 or g_idx.max() >= scales.shape[1]:
        raise ValueError("scalar GSQ group index is outside the scale table")
    tensors = (weight, target, scales, zeros, g_idx)
    if any(t.device != weight.device for t in tensors):
        raise ValueError("scalar GSQ tensors must share a device")
    if not all(t.is_floating_point() and _all_finite(t) for t in tensors[:-1]):
        raise ValueError("scalar GSQ weights, target, scales and zeros must be finite floating point")
    if (scales <= 0).any() or (zeros != zeros.round()).any() or (zeros < 0).any() or (zeros > 2**bits-1).any():
        raise ValueError("scalar GSQ requires positive scales and in-range integer zero-points")
    if hessian is not None and inputs is not None:
        raise ValueError("supply inputs or hessian, not both")
    if hessian is not None and (hessian.shape not in ((k, k), (k,)) or not _all_finite(hessian)):
        raise ValueError("scalar GSQ Hessian must be finite [in,in] or diagonal [in]")
    if hessian is not None and hessian.ndim == 1 and (hessian < 0).any():
        raise ValueError("scalar GSQ diagonal Hessian must be nonnegative")
    if inputs is not None and (inputs.ndim != 2 or inputs.shape[1] != k or inputs.shape[0] == 0
                               or not _all_finite(inputs)):
        raise ValueError("scalar GSQ inputs must be finite nonempty [tokens,in]")
    count = min(2**bits, config.candidates)
    bytes_per_row = count * k * 4
    if bytes_per_row > config.max_candidate_bytes:
        raise ValueError("scalar GSQ candidate bank for one output row exceeds max_candidate_bytes")
    rows_per_chunk = max(1, config.max_candidate_bytes // bytes_per_row)
    from .gptq import native_correction_precision

    stage_devices = (
        weight.device,
        None if hessian is None else hessian.device,
        None if inputs is None else inputs.device,
        None if cross_moment is None else cross_moment.device,
    )
    if n > rows_per_chunk:
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            native_correction_precision(*stage_devices),
        ):
            if _metric is None:
                if hessian is not None:
                    h = hessian.detach().to(device=weight.device)
                    _metric = (None, h.float().sqrt()) if h.ndim == 1 else (_metric_factor(h), None)
                elif inputs is not None:
                    _metric = (inputs.detach().to(device=weight.device, dtype=torch.float32).T.contiguous(), None)
                else:
                    _metric = (None, None)
            weight_out = torch.empty_like(weight)
            scales_out = torch.empty_like(scales)
            before_sum = 0.0
            after_sum = 0.0
            normalizer_total = 0.0
            history_sums = None
            skipped = None
            factor, diagonal = _metric
            for start in range(0, n, rows_per_chunk):
                end = min(start + rows_per_chunk, n)
                part = refine_affine_scalar(
                    weight[start:end], scales[start:end], zeros[start:end], g_idx,
                    target=target[start:end], bits=bits, config=config, hessian=hessian,
                    inputs=inputs, packing=packing, scale_dtype=scale_dtype,
                    cross_moment=cross_moment, cross_alpha=cross_alpha,
                    _metric=_metric, _row_start=_row_start + start,
                )
                teacher = target[start:end].float()
                projected = teacher * diagonal if diagonal is not None else (
                    teacher if factor is None else teacher @ factor)
                energy = float(projected.square().sum())
                normalizer = energy if energy > torch.finfo(torch.float32).eps else 1.0
                weight_out[start:end].copy_(part.weight)
                scales_out[start:end].copy_(part.scales)
                before_sum += part.before * normalizer
                after_sum += part.after * normalizer
                normalizer_total += normalizer
                if history_sums is None:
                    history_sums = [0.0] * len(part.history)
                    skipped = part.skipped
                for step, score in enumerate(part.history):
                    history_sums[step] += score * normalizer
                del part, projected, teacher
            total = normalizer_total
            return _match_inference_mode(
                ScalarGSQResult(
                    weight_out, scales_out, zeros.detach().clone(), g_idx.detach().clone(),
                    before_sum / total, after_sum / total,
                    [score / total for score in history_sums],
                    skipped=skipped,
                ),
                weight,
            )

    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        native_correction_precision(*stage_devices),
    ):
        teacher = target.detach().float().clone()
        groups = g_idx.detach().long().clone()
        base_scales = scales.detach().float().clone()
        zero = zeros.detach().float().clone()
        baseline = weight.detach().clone()
        factor = None
        diagonal = None
        if _metric is not None:
            factor, diagonal = _metric
        elif hessian is not None:
            h = hessian.detach()
            if h.ndim == 1:
                diagonal = h.to(device=weight.device, dtype=torch.float32).sqrt()
            else:
                factor = _metric_factor(h.to(device=weight.device))
        elif inputs is not None:
            factor = inputs.detach().to(device=weight.device, dtype=torch.float32).T.contiguous()
        def project(matrix):
            if diagonal is not None:
                return matrix * diagonal
            return matrix if factor is None else matrix @ factor

        teacher_output = project(teacher)
        energy = teacher_output.square().sum()
        # Near-zero teacher energy is not a useful normalization scale. Use
        # the unnormalized quadratic, retaining any asymmetric linear term.
        denominator = torch.where(energy > torch.finfo(torch.float32).eps, energy, torch.ones_like(energy))
        correction = None
        if cross_moment is not None:
            if hessian is None and inputs is None:
                raise ValueError("asymmetric GSQ requires matching calibration moments or inputs")
            cross = cross_moment.detach().to(device=weight.device, dtype=torch.float32).clone()
            asymmetric_error_term(torch.zeros_like(teacher), teacher, cross, cross_alpha)
            correction = cross_alpha * (teacher @ cross)

        def loss(matrix):
            error = project(matrix - teacher)
            value = error.square().sum()
            if correction is not None:
                value = value - 2 * ((matrix-teacher) * correction).sum()
            return value / denominator

        def row_loss(matrix):
            # The per-row form of ``loss``; summing the rows reproduces it.
            error = project(matrix - teacher)
            value = error.square().sum(dim=1)
            if correction is not None:
                value = value - 2 * ((matrix - teacher) * correction).sum(dim=1)
            return value / denominator

        # The initializer is scored through the same hard export the packer
        # writes, but the tensor itself is retained verbatim. That keeps a
        # finite -65504 endpoint even though its recovered code decodes to
        # -65536, which would narrow to -inf in the replay dtype.
        base_export = _score_hard_export(
            base_scales, zero, groups,
            weight=baseline, bits=bits, packing=packing,
            weight_dtype=weight.dtype, scale_dtype=scale_dtype,
            scales_dtype=scales.dtype, row_loss=row_loss,
        )
        base_storage = _hard_storage_dtype(
            packing, base_export.scales.dtype, scale_dtype,
        )
        base_stored = base_export.scales.to(base_storage)
        base_codes = affine_codes(
            baseline,
            _recovery_scale_table(base_export.scales, base_stored, packing),
            zero, groups, bits, packing=packing, scale_dtype=base_storage,
        ).float()
        if count == 2**bits:
            codes = torch.arange(count, device=weight.device, dtype=torch.uint8).expand(n, k, count)
            # The full grid is entirely valid; keep no all-true boolean plane.
            valid = None
        else:
            offsets = torch.tensor([0] + [((-1)**i) * ((i+1)//2) for i in range(1, count)], device=weight.device)
            codes_fp = base_codes.unsqueeze(-1) + offsets
            valid = (codes_fp >= 0) & (codes_fp < 2**bits)
            codes_fp.clamp_(0, 2**bits-1)
            # Codes are small integers; a compact uint8 plane avoids holding a
            # full FP32 candidate tensor beside logits, probabilities and Adam
            # state while mixed-dtype arithmetic still promotes to FP32.
            codes = codes_fp.to(torch.uint8)
            del codes_fp
        # A scalar grid has a distance structure: distant codes must not start
        # as equally plausible alternatives to adjacent rounding choices. Use
        # the author's quadratic-distance prior, without its random initial
        # perturbation (sampling below already uses the private seeded RNG).
        logits = codes - base_codes.unsqueeze(-1)
        logits.square_().mul_(-0.5).requires_grad_()
        scale_delta = torch.zeros_like(base_scales, requires_grad=config.learn_scales)
        parameters = [logits] + ([scale_delta] if config.learn_scales else [])
        optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
        rng = torch.Generator(device=weight.device).manual_seed(config.seed + _row_start)
        before = float(base_export.objective.sum())
        if not torch.isfinite(torch.tensor(before)):
            raise ValueError("non-finite scalar GSQ baseline objective")
        best, best_weight, best_scales = before, baseline, base_export.scales
        history = [before]
        step_plane_bytes = max(1, k * codes.shape[-1] * 4)
        step_rows = max(
            1,
            min(n, _CANDIDATE_STEP_BUDGET_BYTES // step_plane_bytes),
        )
        chunk_steps = n > step_rows
        if hessian is None and inputs is None and cross_moment is None and not config.learn_scales:
            # The objective is plain weight MSE and the scales are fixed, so it
            # is separable per element: the nearest-rounding code RTN/AWQ
            # already produced is the exact minimizer, and no candidate this
            # loop can export scores strictly better. Skipping keeps the
            # checkpoint bit-identical while dropping the whole step budget
            # (RTN+GSQ was 6.7x slower for 0 changed tensors, #4691).
            log.info(
                "GSQ: weight-MSE objective with fixed scales cannot improve nearest "
                "rounding; skipping the code search for this module."
            )
            return _match_inference_mode(
                ScalarGSQResult(
                    best_weight.detach().to(weight.dtype), best_scales.detach().to(scales.dtype),
                    zeros.detach().clone(), g_idx.detach().clone(), before, best, history,
                    skipped=True,
                ),
                weight,
            )
        for step in range(config.steps):
            tau = config.temperature_start * (config.temperature_end / config.temperature_start) ** (
                step / max(config.steps-1, 1))
            noise = torch.rand(logits.shape, device=weight.device, generator=rng)
            noise.clamp_(1e-6, 1-1e-6)
            noise.log_().neg_().log_().neg_()
            # Reuse the Gumbel draw as the score plane: add the logits and
            # divide by tau in place, then mask invalid entries. The elementwise
            # values and softmax inputs are unchanged, without a second plane.
            scores = noise
            scores.add_(logits).div_(tau)
            if valid is not None:
                scores.masked_fill_(~valid, -torch.inf)
            probabilities = scores.softmax(-1)
            del scores, noise
            current_scales = base_scales * scale_delta.exp()
            if chunk_steps:
                soft_codes = torch.empty(
                    (n, k), dtype=probabilities.dtype, device=probabilities.device,
                )
                for row_start in range(0, n, step_rows):
                    row_end = min(row_start + step_rows, n)
                    product = probabilities[row_start:row_end] * codes[row_start:row_end]
                    soft_codes[row_start:row_end].copy_(product.sum(-1))
                    del product
            else:
                soft_codes = (probabilities * codes).sum(-1)
            objective = loss(current_scales[:, groups] * (soft_codes - zero[:, groups]))
            if not torch.isfinite(objective):
                raise ValueError("non-finite scalar GSQ relaxed objective")
            optimizer.zero_grad()
            objective.backward()
            if any(not torch.isfinite(p.grad).all() for p in parameters):
                raise ValueError("non-finite scalar GSQ gradient")
            del objective, probabilities, soft_codes, current_scales
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                raw_scales = base_scales * scale_delta.exp()
                # Mask logits on the same grid the shared acceptance operation
                # uses: the scale is rounded through the returned dtype and
                # then the packer's storage dtype.
                _, hard_stored = _hard_scale_table(
                    raw_scales, scales_dtype=scales.dtype, scale_dtype=scale_dtype,
                    packing=packing,
                )
                code_lo, code_hi = _finite_code_bounds(
                    hard_stored.float(), zero, 2**bits - 1, False,
                    torch.finfo(weight.dtype).max,
                )
                code_lo = code_lo[:, groups].unsqueeze(-1)
                code_hi = code_hi[:, groups].unsqueeze(-1)
                if chunk_steps:
                    hard_codes = torch.empty(
                        (n, k), dtype=code_lo.dtype, device=weight.device,
                    )
                    for row_start in range(0, n, step_rows):
                        row_end = min(row_start + step_rows, n)
                        step_valid = (
                            (codes[row_start:row_end] >= code_lo[row_start:row_end])
                            & (codes[row_start:row_end] <= code_hi[row_start:row_end])
                        )
                        if valid is not None:
                            step_valid.logical_and_(valid[row_start:row_end])
                        selected = logits[row_start:row_end].masked_fill(
                            ~step_valid, -torch.inf,
                        ).argmax(-1, keepdim=True)
                        hard_codes[row_start:row_end] = codes[row_start:row_end].gather(
                            -1, selected,
                        ).squeeze(-1)
                        del step_valid, selected
                    hard_codes.clamp_(code_lo.squeeze(-1), code_hi.squeeze(-1))
                else:
                    step_valid = (codes >= code_lo) & (codes <= code_hi)
                    if valid is not None:
                        step_valid = valid & step_valid
                    selected = logits.masked_fill(
                        ~step_valid, -torch.inf,
                    ).argmax(-1, keepdim=True)
                    hard_codes = codes.gather(-1, selected).squeeze(-1)
                    hard_codes = hard_codes.clamp(
                        code_lo.squeeze(-1), code_hi.squeeze(-1),
                    )
                candidate = _score_hard_export(
                    raw_scales, zero, groups,
                    codes=hard_codes, bits=bits, packing=packing,
                    weight_dtype=weight.dtype, scale_dtype=scale_dtype,
                    scales_dtype=scales.dtype, row_loss=row_loss,
                )
                if not bool(torch.isfinite(candidate.objective).all()):
                    # The replay dtype cannot hold this reconstruction or the
                    # packer recovers an out-of-grid code; keep the current
                    # best instead of scoring a different export.
                    history.append(best)
                    continue
                score = float(candidate.objective.sum())
                if not torch.isfinite(torch.tensor(score)):
                    raise ValueError("non-finite scalar GSQ hard objective")
                history.append(score)
                if score < best:
                    best, best_weight, best_scales = score, candidate.weight, candidate.scales
        return _match_inference_mode(
            ScalarGSQResult(best_weight.detach().to(weight.dtype), best_scales.detach().to(scales.dtype),
                            zeros.detach().clone(), g_idx.detach().clone(), before, best, history),
            weight,
        )
