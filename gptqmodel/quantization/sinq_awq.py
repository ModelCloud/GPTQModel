# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Activation-aware A-SINQ calibration.

A-SINQ reuses the project's AWQ activation-aware scale objective.  For every
target linear it captures the native input activations, scores the same
``x_mean ** alpha / w_mean ** (1 - alpha)`` grid AWQ uses, and selects the
candidate whose SINQ-quantized replay best matches the dense output.  The
selected scale is folded into the weight before the affine fit; its inverse is
folded into ``sinq_scale`` so the inference path is unchanged.  The calibrated
scale supplies the input-column axis, so the Sinkhorn walk is skipped.

The search is a calibration pre-pass.  It runs on the dense model before the
weight-only looper mutates any layer, so every module sees the same input it
would see in a native forward.  A module with no captured rows (an unexecuted
MoE expert, for example) falls back to plain SINQ.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from itertools import islice
from typing import Callable, Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import is_conv1d

from .awq.search import AWQ_SCALE_GRID, weight_mean
from .awq.search import candidate_scales as awq_scale_candidates
from .config import SINQConfig, clone_weight_only_config_for_module
from .sinq import SINQ, _kurtosis_tensor, apply_sinq_scale


# A-SINQ calibrates both projection layouts the weight-only looper quantizes.
# Upper bound for captured calibration rows held on the host at once. Larger
# models replay the calibration batches in target chunks instead of keeping
# every projection's rows resident until the search finishes.
_CAPTURE_BUDGET_BYTES = 1024 * 1024 * 1024
#: Row-tile element budgets for the A-SINQ weight-mean and proxy-step planes.
_WEIGHT_MEAN_TILE_ELEMENTS = 1 << 21
_CANDIDATE_STEP_TILE_ELEMENTS = 1 << 21


class SinqAwqLayoutError(ValueError):
    """A target's captured activations do not match its weight layout."""


def _is_sinq_target(module: nn.Module) -> bool:
    return isinstance(module, nn.Linear) or is_conv1d(module)


def _find_sinq_targets(module: nn.Module, name: str = "") -> Dict[str, nn.Module]:
    if _is_sinq_target(module):
        return {name: module}
    targets: Dict[str, nn.Module] = {}
    for child_name, child in module.named_children():
        child_path = f"{name}.{child_name}" if name else child_name
        targets.update(_find_sinq_targets(child, child_path))
    return targets


@dataclass
class SinqAwqCalibration:
    """Measured A-SINQ calibration result for one quantization run."""

    scales: Dict[str, torch.Tensor] = field(default_factory=dict)
    samples: int = 0
    tokens: int = 0
    capture_seconds: float = 0.0
    search_seconds: float = 0.0
    peak_mib: float = 0.0
    grid: int = AWQ_SCALE_GRID
    search: str = "full"
    skipped: List[str] = field(default_factory=list)
    plain: List[str] = field(default_factory=list)

    def summary(self) -> str:
        calibrated = len(self.scales)
        detail = []
        if self.plain:
            detail.append(f"{len(self.plain)} kept plain SINQ")
        if self.skipped:
            detail.append(f"{len(self.skipped)} skipped")
        suffix = f", {', '.join(detail)}" if detail else ""
        return (
            f"A-SINQ: calibrated {calibrated} linear layers "
            f"({self.samples} samples, {self.tokens} tokens, "
            f"{self.grid} grid points, {self.search} search) in "
            f"{self.capture_seconds + self.search_seconds:.1f}s "
            f"(capture {self.capture_seconds:.1f}s, search {self.search_seconds:.1f}s, "
            f"peak {self.peak_mib:.0f} MiB{suffix})"
        )


def _awq_weight_mean(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    """Per-input-channel mean of the AWQ-normalized weight magnitude.

    The AWQ search normalizes each quantization group by its largest weight
    before averaging over output rows.  Reuse that helper for the divisible
    layouts the AWQ planner supports; a trailing partial group has no AWQ
    equivalent, so it is normalized separately.
    """

    columns = weight.shape[1]
    effective = columns if group_size <= 0 else min(group_size, columns)
    tail = columns % effective
    if not tail:
        return _bounded_weight_mean(weight.detach(), effective)

    prefix, suffix = weight.detach().split((columns - tail, tail), dim=1)
    return torch.cat((_bounded_weight_mean(prefix, effective), _bounded_weight_mean(suffix, -1)))


def _bounded_weight_mean(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    """``weight_mean`` over row tiles so half/float weights do not copy twice."""

    rows, columns = weight.shape
    if weight.device.type == "cuda" and weight.dtype in (torch.float16, torch.bfloat16):
        # ``weight_mean`` already tiles half-precision CUDA weights itself and
        # switches that path to FP64 accumulation; keep its exact policy.
        return weight_mean([weight], group_size).float()
    if rows == 0:
        return weight_mean([weight], group_size).float()
    tile_rows = max(1, _WEIGHT_MEAN_TILE_ELEMENTS // max(1, columns))
    if rows <= tile_rows:
        return weight_mean([weight], group_size).float()
    return weight_mean(list(weight.split(tile_rows, dim=0)), group_size).float()


def _candidate_step_error_tensor(
    weight: torch.Tensor,
    x_mean: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    maxq: int,
) -> torch.Tensor:
    """Score one A-SINQ candidate on its device without running the affine fit.

    The proxy is the AWQ activation-weighted quantization-step variance.  It
    folds the candidate scale, measures the affine grid step of every group,
    unfolds the step back into the weight domain, and weights it by the
    captured per-channel activation magnitude.  It is only a ranking
    heuristic: the selected candidates are always scored with the real
    quantizer before one is chosen.

    Returning a scalar tensor keeps candidate ranking on the device. Reading
    the value back to the host happens once, after the grid is ranked.
    """

    out_features, in_features = weight.shape
    folded_dtype = torch.result_type(weight, scale)
    full_groups, remainder = divmod(in_features, group_size)
    full_width = full_groups * group_size
    group_max = group_min = tail_max = tail_min = None
    if full_groups:
        group_max = torch.empty(
            (out_features, full_groups), dtype=folded_dtype, device=weight.device
        )
        group_min = torch.empty(
            (out_features, full_groups), dtype=folded_dtype, device=weight.device
        )
    if remainder:
        tail_max = torch.empty(
            out_features, dtype=folded_dtype, device=weight.device
        )
        tail_min = torch.empty(
            out_features, dtype=folded_dtype, device=weight.device
        )
    tile_rows = max(1, _CANDIDATE_STEP_TILE_ELEMENTS // max(1, in_features))
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        rows = stop - start
        folded = torch.empty_like(
            weight[start:stop],
            dtype=folded_dtype,
            memory_format=torch.contiguous_format,
        )
        torch.mul(weight[start:stop], scale.unsqueeze(0), out=folded)
        if full_groups:
            blocks = folded[:, :full_width].view(rows, full_groups, group_size)
            group_max[start:stop].copy_(blocks.amax(dim=2))
            group_min[start:stop].copy_(blocks.amin(dim=2))
            del blocks
        if remainder:
            tail = folded[:, full_width:]
            tail_max[start:stop].copy_(tail.amax(dim=1))
            tail_min[start:stop].copy_(tail.amin(dim=1))
            del tail
        del folded

    # Every column in a group shares the same step. Reduce the activation
    # weights first, so scoring only needs one value per row and group.
    score_dtype = torch.float64 if weight.device.type in ("cpu", "cuda") else torch.float32
    column_weight = (x_mean.to(score_dtype) / scale).square()
    numerator = weight.new_zeros((), dtype=score_dtype)
    if full_groups:
        step = (group_max.to(score_dtype) - group_min) / maxq
        group_weight = column_weight[:full_width].reshape(full_groups, group_size).sum(dim=1)
        numerator = (step.square() * group_weight).sum()
    if remainder:
        step = (tail_max.to(score_dtype) - tail_min) / maxq
        numerator = numerator + step.square().sum() * column_weight[full_width:].sum()
    return numerator / (12.0 * out_features * in_features)


def _candidate_step_error(
    weight: torch.Tensor,
    x_mean: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    maxq: int,
) -> float:
    """Return the scalar proxy score for one A-SINQ candidate."""

    return float(_candidate_step_error_tensor(weight, x_mean, scale, group_size, maxq).item())

def _top_candidates(
    weight: torch.Tensor,
    x_mean: torch.Tensor,
    candidates: List[torch.Tensor],
    group_size: int,
    maxq: int,
    topk: int,
) -> List[int]:
    """Return the ascending grid indices of the proxy's top ``topk`` candidates."""

    if not candidates:
        return []
    scores = torch.stack([
        _candidate_step_error_tensor(weight, x_mean, scale, group_size, maxq)
        for scale in candidates
    ])
    # The proxy accumulates in FP64 on CPU/CUDA, so a stable sort preserves
    # exact tie order without narrowing the scores to a 32-bit top-k key.
    ranked = torch.sort(scores, stable=True).indices[: min(topk, len(candidates))]
    return torch.sort(ranked, stable=True).values.tolist()


def _check_activation_width(linear: nn.Module, width: int) -> None:
    in_features = linear.weight.shape[0 if is_conv1d(linear) else 1]
    if width != in_features:
        raise SinqAwqLayoutError(
            f"A-SINQ activation width {width} does not match "
            f"{type(linear).__name__} in_features {in_features}."
        )


@torch.inference_mode()
def compute_sinq_awq_scale(
    linear: nn.Module,
    activations: torch.Tensor,
    qcfg: SINQConfig,
    *,
    grid: int = AWQ_SCALE_GRID,
    search: str = "full",
    topk: int = 4,
) -> tuple[Optional[torch.Tensor], float]:
    """Search one projection's A-SINQ scale and return it with the best loss.

    ``None`` means the identity candidate (plain SINQ) won, so the module
    keeps its calibration-free path.

    ``search="full"`` evaluates every grid candidate with the real quantizer.
    ``search="two-stage"`` first ranks the grid with a cheap step proxy and
    only fully evaluates its top ``topk`` candidates.  The two-stage mode is
    limited to 1D uniform SINQ; 2D tiling and the NF4/NF3 codebooks keep the
    full grid because the proxy does not model their fit.
    """

    if not _is_sinq_target(linear):
        raise TypeError(
            "A-SINQ requires an nn.Linear or transformers.Conv1D target, got "
            f"{type(linear).__name__}."
        )
    _check_activation_width(linear, activations.shape[-1])
    weight = linear.weight.detach().float()
    if is_conv1d(linear):
        # ``Conv1D`` stores ``[in_features, out_features]`` and computes
        # ``x @ weight``; the search and the SINQ fit use ``[out, in]``.
        weight = weight.t().contiguous()
    in_features = weight.shape[1]
    flat = activations.reshape(-1, activations.shape[-1]).float().to(weight.device)

    absolute = flat.abs()
    low_weight, high_weight = weight.aminmax()
    activation_peak, weight_peak, kurtosis = torch.stack((
        absolute.amax(),
        torch.maximum(low_weight.abs(), high_weight.abs()),
        _kurtosis_tensor(weight),
    )).tolist()
    peak_product = activation_peak * weight_peak
    fp32 = torch.finfo(torch.float32)
    # Reserve room for both projections' residuals and their squared sum.
    # Near the low end, normalize before computing a subnormal squared loss.
    output_values = max(flat.shape[0] * weight.shape[0], 1)
    projection_limit = math.sqrt(fp32.max / output_values) / (4 * in_features)
    normalize = (
        peak_product > projection_limit
        or 0 < peak_product < math.sqrt(fp32.tiny)
        or activation_peak > fp32.max / max(flat.shape[0], 1)
    )
    if normalize:
        activation_unit = math.ldexp(1.0, max(math.frexp(activation_peak)[1] - 1, -126))
        weight_unit = math.ldexp(1.0, max(math.frexp(weight_peak)[1] - 1, -126))
        score_mean = absolute.div_(activation_unit).mean(dim=0)
        x_mean = score_mean * activation_unit
        score_inputs = flat / activation_unit
        score_weight = weight / weight_unit
    else:
        activation_unit = weight_unit = 1.0
        x_mean = score_mean = absolute.mean(dim=0)
        score_inputs = flat
        score_weight = weight
    del absolute
    w_mean = _awq_weight_mean(weight, qcfg.group_size)
    with torch.autocast(device_type=weight.device.type, enabled=False):
        reference = score_inputs @ score_weight.t()

    codebook = qcfg.codebook != "uniform"
    task = SINQ(linear, qcfg, replay_stored_codebook_scale=codebook)
    group_size = in_features if qcfg.group_size == -1 else qcfg.group_size
    weight_finite = torch.isfinite(weight).all()

    def score(scale: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tiles = task._quantize_tensor(
            weight,
            linear.weight.dtype,
            awq_scale=scale,
            kurtosis=kurtosis,
            group_size=group_size,
            validate=False,
        )
        # The checkpoint stores every row scale as FP16, so a candidate that
        # cannot be stored must not win the search for either codebook.
        stored = tiles.scale.to(torch.float16)
        storable = (torch.isfinite(stored) & (stored > 0)).all()
        fit_valid = (
            torch.isfinite(tiles.replay).all()
            & torch.isfinite(tiles.scale).all()
            & torch.isfinite(tiles.zero).all()
            & torch.isfinite(tiles.sinq_scale).all()
            & (tiles.sinq_scale > 0).all()
            & weight_finite
        )
        if scale is not None:
            fit_valid = fit_valid & torch.isfinite(scale).all() & (scale > 0).all()

        # The fitted replay and column scale are fresh candidate tensors. Fold
        # the one-dimensional scale in place and release the replay before the
        # projection so the candidate never pins two full FP32 planes.
        replay = tiles.replay
        candidate_scale = tiles.sinq_scale
        tile_rows = tiles.group_size
        del tiles
        if candidate_scale.ndim == 1:
            replay.mul_(candidate_scale)
            effective = replay
        else:
            effective = apply_sinq_scale(replay, candidate_scale, tile_rows)
            del replay
        with torch.autocast(device_type=weight.device.type, enabled=False):
            if normalize:
                effective.div_(weight_unit)
            error = score_inputs @ effective.t()
            error.sub_(reference)
            error.square_()
            error = error.mean()
        del effective
        loss_valid = torch.isfinite(error) | ~storable
        error = torch.where(storable, error, float("inf"))
        return error, fit_valid, loss_valid

    if search not in ("full", "two-stage"):
        raise ValueError(
            f"A-SINQ search must be 'full' or 'two-stage', got {search!r}."
        )
    if type(topk) is not int or topk <= 0:
        raise ValueError(f"A-SINQ topk must be a positive integer, got {topk!r}.")

    candidates = list(awq_scale_candidates(x_mean, w_mean, n_grid=grid))
    if (
        search == "two-stage"
        and topk < len(candidates)
        and qcfg.tiling_mode == "1d"
        and qcfg.codebook == "uniform"
    ):
        selected = _top_candidates(
            score_weight,
            score_mean,
            candidates,
            group_size,
            2**qcfg.bits - 1,
            topk,
        )
    else:
        selected = list(range(len(candidates)))

    del score_weight

    # Plain SINQ is a candidate so the calibration pass can never pick a
    # scale that scores worse than the calibration-free path.
    plain_error, plain_valid, losses_valid = score(None)
    errors = [plain_error]
    candidate_valid = torch.ones((), dtype=torch.bool, device=weight.device)
    for index in selected:
        value, valid, loss_valid = score(candidates[index])
        errors.append(value)
        candidate_valid = candidate_valid & valid
        losses_valid = losses_valid & loss_valid

    # Transfer the scores and fit-validity flags together: one host sync for
    # the whole search instead of one per candidate.
    errors_tensor = torch.stack(errors)
    payload = torch.cat((
        torch.stack((plain_valid, candidate_valid, losses_valid)).to(errors_tensor.dtype),
        errors_tensor,
    )).cpu().tolist()
    if payload[0] == 0.0:
        raise ValueError(
            "SINQ fit produced non-finite values or a non-positive column scale."
        )
    if payload[1] == 0.0:
        raise ValueError(
            "SINQ A-SINQ scale fold produced non-finite values or a "
            "non-positive column scale; awq_scale is outside the "
            "representable range."
        )
    if payload[2] == 0.0:
        raise ValueError("A-SINQ search produced a non-finite loss.")
    values = payload[3:]
    best_error = values[0]
    best_index = 0
    for offset, value in enumerate(values[1:], start=1):
        if value < best_error:
            best_error = value
            best_index = offset
    if not math.isfinite(best_error):
        raise ValueError("A-SINQ search found no candidate with finite positive FP16 row scales.")
    if best_index == 0:
        best_scale: Optional[torch.Tensor] = None
    else:
        best_scale = candidates[selected[best_index - 1]].detach().to(
            device="cpu", dtype=torch.float32
        )

    return best_scale, best_error * (activation_unit * weight_unit) ** 2


def _resolve_output_head_name(
    model: nn.Module,
    modules: Dict[str, nn.Module],
    lm_head_name: Optional[str],
) -> str:
    """Resolve the model-relative name of the output head to exclude."""

    if lm_head_name:
        return lm_head_name

    names_by_id = {id(module): name for name, module in modules.items()}
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        try:
            head = getter()
        except NotImplementedError:
            head = None
        if head is not None:
            name = names_by_id.get(id(head))
            if name is not None:
                return name

    head = getattr(model, "lm_head", None)
    if isinstance(head, str):
        return head
    if head is not None:
        name = names_by_id.get(id(head))
        if name is not None:
            return name
    return "lm_head"


def _target_linears(
    model: nn.Module,
    *,
    lm_head: bool,
    qcfg: SINQConfig,
    lm_head_name: Optional[str] = None,
) -> Dict[str, nn.Module]:
    """Return the quantizable projections by model-relative name.

    A module excluded by the per-layer dynamic configuration is not quantized,
    so calibrating it would only waste capture memory and search time. When
    ``lm_head`` is false, exclude the model's resolved output head rather than
    assuming it is named ``lm_head``.
    """

    modules = _find_sinq_targets(model)
    targets = {
        name: module
        for name, module in modules.items()
        if qcfg.dynamic_get(layer_name=name) is not False
    }
    if not lm_head:
        targets.pop(_resolve_output_head_name(model, modules, lm_head_name), None)
    return targets


@torch.inference_mode(False)
@torch.no_grad()
def capture_linear_inputs(
    model: nn.Module,
    batches: Iterable[Dict[str, torch.Tensor]],
    targets: Dict[str, nn.Module],
    *,
    device: torch.device,
    max_samples: int,
    forward_module: Optional[nn.Module] = None,
    is_routed: Optional[Callable[[str], bool]] = None,
    logger=None,
) -> tuple[Dict[str, torch.Tensor], int, int]:
    """Capture native rows from at most `max_samples` calibration batches.

    ``device`` is the execution device that receives each calibration batch.
    Captured rows are copied to host CPU memory in the model compute dtype so
    accelerator memory holds only one batch at a time. A projection with any
    captured width mismatch is omitted from the result.
    """

    captured: Dict[str, List[torch.Tensor]] = {name: [] for name in targets}
    incompatible = set()
    snapshots: Dict[tuple[int, int, bool], tuple[torch.Tensor, torch.Tensor]] = {}
    keep_mask = None
    keep_shape = None
    handles = []
    compute_dtype = next(model.parameters()).dtype

    def make_hook(name):
        routed = is_routed is not None and is_routed(name)

        def hook(module, args, _output):
            if name in incompatible or not args or not torch.is_tensor(args[0]) or args[0].ndim < 2:
                return
            feature = args[0]
            try:
                _check_activation_width(module, feature.shape[-1])
            except SinqAwqLayoutError as exc:
                # Validate before reusing a snapshot shared by sibling projections.
                incompatible.add(name)
                captured[name].clear()
                if logger is not None:
                    logger.warn(f"A-SINQ: skipping `{name}`: {exc}")
                return
            keep = None
            if keep_mask is not None and not routed:
                if (
                    feature.shape[:-1] == keep_shape
                    or (feature.ndim == 2 and feature.shape[0] == keep_mask.numel())
                ):
                    keep = keep_mask
            # The same tensor can be rewritten between sibling calls. A
            # distinct version needs its own snapshot, and an inference input
            # from outside this forward has no trustworthy version.
            key = None if torch.is_inference(feature) else (id(feature), feature._version, keep is not None)
            if key in snapshots:
                captured[name].append(snapshots[key][1])
                return
            rows = feature.detach().flatten(end_dim=-2)
            if keep is not None:
                rows = rows[keep.to(rows.device)]
            if not rows.shape[0]:
                return
            host = rows.to(device="cpu", dtype=compute_dtype, copy=True)
            if key is not None:
                snapshots[key] = (feature, host)
            captured[name].append(host)

        return hook

    try:
        for name, module in targets.items():
            handles.append(module.register_forward_hook(make_hook(name)))

        samples = 0
        tokens = 0
        for batch in batches:
            if samples >= max_samples:
                break
            inputs = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            keep_mask = None
            input_ids = batch.get("input_ids")
            mask = batch.get("attention_mask")
            if torch.is_tensor(input_ids):
                if torch.is_tensor(mask) and mask.ndim == 2 and mask.shape == input_ids.shape:
                    real_tokens = int(mask.count_nonzero())
                    if real_tokens != input_ids.numel():
                        keep_shape = mask.shape
                        keep_mask = inputs["attention_mask"].ne(0).reshape(-1)
                    tokens += real_tokens
                else:
                    tokens += input_ids.numel()
            (forward_module or model)(**inputs)
            samples += 1
            snapshots.clear()
    finally:
        for handle in handles:
            handle.remove()

    features = {}
    combined = {}
    for name, chunks in captured.items():
        if chunks:
            key = tuple(id(chunk) for chunk in chunks)
            if key not in combined:
                combined[key] = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            features[name] = combined[key]
        chunks.clear()
    return features, samples, tokens


def _capture_rows_upper_bound(batches: List[Dict[str, torch.Tensor]]) -> Optional[int]:
    """Return the total token rows the calibration batches can contribute."""

    rows = 0
    for batch in batches:
        input_ids = batch.get("input_ids")
        mask = batch.get("attention_mask")
        if torch.is_tensor(input_ids):
            rows += input_ids.numel()
        elif torch.is_tensor(mask):
            rows += mask.numel()
        else:
            return None
    return rows


def _capture_target_chunks(
    targets: Dict[str, nn.Module],
    *,
    rows: int,
    dtype_bytes: int,
    budget_bytes: int,
) -> List[Dict[str, nn.Module]]:
    """Split target projections into groups bounded by estimated host bytes."""

    chunks: List[Dict[str, nn.Module]] = []
    current: Dict[str, nn.Module] = {}
    current_bytes = 0
    rows = max(rows, 1)
    for name, module in targets.items():
        in_features = module.weight.shape[0] if is_conv1d(module) else module.in_features
        estimate = rows * max(int(in_features), 1) * dtype_bytes
        if current and current_bytes + estimate > budget_bytes:
            chunks.append(current)
            current = {}
            current_bytes = 0
        current[name] = module
        current_bytes += estimate
    if current:
        chunks.append(current)
    return chunks


def compute_sinq_awq_scales(
    model: nn.Module,
    batches: Iterable[Dict[str, torch.Tensor]],
    qcfg: SINQConfig,
    *,
    device: torch.device,
    max_samples: int,
    grid: int = AWQ_SCALE_GRID,
    logger=None,
    is_routed: Optional[Callable[[str], bool]] = None,
    capture_budget_bytes: Optional[int] = None,
    lm_head_name: Optional[str] = None,
) -> SinqAwqCalibration:
    """Run the A-SINQ calibration pass and return per-module scales.

    Target projections are captured in chunks whose estimated host rows fit
    ``capture_budget_bytes``. Each chunk is searched and released before the
    next one is captured, so peak host memory does not grow with model depth.
    """

    if max_samples <= 0:
        raise ValueError(f"A-SINQ max_samples must be positive, got {max_samples}.")
    if grid < 2:
        raise ValueError(f"A-SINQ grid must be at least 2, got {grid}.")
    budget_bytes = _CAPTURE_BUDGET_BYTES if capture_budget_bytes is None else capture_budget_bytes
    if type(budget_bytes) is not int or budget_bytes <= 0:
        raise ValueError(
            f"A-SINQ capture budget must be a positive integer, got {budget_bytes!r}."
        )

    result = SinqAwqCalibration(grid=grid, search=qcfg.awq_search)
    targets = _target_linears(
        model,
        lm_head=bool(qcfg.lm_head),
        qcfg=qcfg,
        lm_head_name=lm_head_name,
    )
    if not targets:
        if logger is not None:
            logger.warn(
                "A-SINQ: no `nn.Linear` or `transformers.Conv1D` modules to "
                "calibrate; every layer will use plain SINQ."
            )
        return result

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    decoder = model.get_decoder() if hasattr(model, "get_decoder") else None
    forward_module = None
    if isinstance(decoder, nn.Module):
        decoder_modules = {id(module) for module in decoder.modules()}
        if all(id(module) in decoder_modules for module in targets.values()):
            forward_module = decoder

    batches = list(islice(batches, max_samples))
    rows = _capture_rows_upper_bound(batches)
    if rows is None:
        # Tensor-only calibration rows do not expose a token count. Assume the
        # default 512-token window per batch when splitting targets.
        rows = max(len(batches), 1) * 512
    compute_dtype = next(model.parameters()).dtype
    chunks = _capture_target_chunks(
        targets,
        rows=rows,
        dtype_bytes=torch.empty((), dtype=compute_dtype).element_size(),
        budget_bytes=budget_bytes,
    )

    capture_seconds = 0.0
    search_seconds = 0.0
    samples = 0
    tokens = 0
    for chunk_index, chunk_targets in enumerate(chunks):
        capture_started = time.perf_counter()
        features, chunk_samples, chunk_tokens = capture_linear_inputs(
            model,
            batches,
            chunk_targets,
            device=device,
            max_samples=max_samples,
            forward_module=forward_module,
            is_routed=is_routed,
            logger=logger,
        )
        capture_seconds += time.perf_counter() - capture_started
        if chunk_index == 0:
            samples, tokens = chunk_samples, chunk_tokens

        search_started = time.perf_counter()
        for name, module in chunk_targets.items():
            activation = features.pop(name, None)
            try:
                if activation is None:
                    result.skipped.append(name)
                    continue
                resolved = qcfg.resolve_module_config(name)
                in_features = module.weight.shape[0] if is_conv1d(module) else module.in_features
                module_config = clone_weight_only_config_for_module(
                    qcfg, name, resolved_cfg=resolved, in_features=in_features,
                )
                if module_config is None:
                    continue
                try:
                    scale, _loss = compute_sinq_awq_scale(
                        module,
                        activation,
                        module_config,
                        grid=grid,
                        search=module_config.awq_search,
                        topk=module_config.awq_topk,
                    )
                except SinqAwqLayoutError as exc:
                    # The weight layout may have changed since the input was captured.
                    if logger is not None:
                        logger.warn(f"A-SINQ: skipping `{name}`: {exc}")
                    result.skipped.append(name)
                    continue
                if scale is None:
                    result.plain.append(name)
                else:
                    result.scales[name] = scale
            finally:
                del activation
        search_seconds += time.perf_counter() - search_started

    result.capture_seconds = capture_seconds
    result.samples = samples
    result.tokens = tokens
    result.search_seconds = search_seconds

    if device.type == "cuda":
        result.peak_mib = torch.cuda.max_memory_allocated(device) / (1 << 20)
    return result


__all__ = [
    "AWQ_SCALE_GRID",
    "SinqAwqCalibration",
    "SinqAwqLayoutError",
    "awq_scale_candidates",
    "capture_linear_inputs",
    "compute_sinq_awq_scale",
    "compute_sinq_awq_scales",
]
