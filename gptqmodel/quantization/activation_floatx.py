# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Input-only W4A floating activation policies used during GPTQ replay."""

from __future__ import annotations

import math
import warnings
from contextlib import nullcontext

import torch

from gptqmodel_torch.mx import nearest_e2m1 as _e2m1_nearest_values


FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
# The least positive FP32 subnormal, `torch.finfo(torch.float32).smallest_normal
# * 2**-23`. A positive activation maximum can be small enough that the
# `amax / (448 * E2M1 maximum)` global-scale quotient rounds to zero even
# though the E4M3 local scale and E2M1 code can still carry the block (#5652).
FP32_MIN_SUBNORMAL = 2.0**-149
NVFP4_E4M3_SEARCH_RADIUS = 8
# Each block-scale candidate owns several block-shaped FP32 planes.  Process
# blocks in bounded slices so those temporary planes never scale with the whole
# activation tensor; the per-block math is unchanged.
_NVFP4_SEARCH_CHUNK_ELEMENTS = 4 << 20
_NVFP4_QDQ_CHUNK_ELEMENTS = 2 << 20
# FP8 per-token QDQ is independent per leading row.  Bound its FP32 cast and
# dequantize work plane to this many elements when the activation is wider.
# Eight million elements keeps the FP32 work plane under 32 MiB while the
# larger chunk amortizes the per-chunk launch and validation cost.
_FP8_QDQ_CHUNK_ELEMENTS = 8 << 20
NVFP4_RECIPES = {
    "nvidia", "nvidia_headroom", "four_six", "least_squares", "least_squares_headroom", "least_squares_grid"
}
_LEGACY_NVFP4_RECIPE_ALIASES = {
    "lsq": "least_squares",
    "lsq_headroom": "least_squares_headroom",
    "lsq_grid": "least_squares_grid",
}


def normalize_nvfp4_recipe(recipe: str) -> str:
    """Expand legacy checkpoint names; this is fitting, not learned-scale QAT."""
    if not isinstance(recipe, str):
        raise ValueError(f"Unsupported NVFP4 scale recipe: {recipe!r}.")
    recipe = _LEGACY_NVFP4_RECIPE_ALIASES.get(recipe, recipe)
    if recipe not in NVFP4_RECIPES:
        raise ValueError(f"Unsupported NVFP4 scale recipe: {recipe!r}.")
    return recipe


def nvfp4_kernel_recipe(recipe: str) -> str:
    """Return the local block-scale algorithm used by a complete recipe."""
    recipe = normalize_nvfp4_recipe(recipe)
    return {
        "nvidia_headroom": "nvidia",
        "least_squares_headroom": "least_squares",
    }.get(recipe, recipe)


def nvfp4_uses_headroom(recipe: str | None) -> bool:
    if recipe is not None:
        recipe = normalize_nvfp4_recipe(recipe)
    return recipe in {"nvidia_headroom", "least_squares_headroom"}


class NVFP4ActivationHeadroom:
    """Bounded histogram implementation of NVIDIA's activation scale calibration.

    The histogram records one maximum per 16-value input block.  It is small
    and fixed size regardless of calibration token count, so collecting the
    scale does not retain activation tensors or weaken the memory guard.
    Blocks outside the histogram domain keep their exact count, minimum, and
    maximum, so a percentile that resolves into an edge bin still reports a
    real tail magnitude instead of that bin's midpoint.
    """

    _FP8_NORMAL_DYNAMIC_RANGE = 28672.0
    _ANCHOR_FLOOR_RATIO = 1e6

    def __init__(self, *, anchor_percentile: float = 1.0,
                 upper_percentile: float = 99.99, rho: float = 16384.0,
                 num_bins: int = 512, log2_min: float = -40.0,
                 log2_max: float = 40.0):
        if not 0.0 < anchor_percentile <= 100.0:
            raise ValueError("anchor_percentile must be in (0, 100].")
        if not 0.0 < upper_percentile <= 100.0:
            raise ValueError("upper_percentile must be in (0, 100].")
        if not 0.0 < rho < self._FP8_NORMAL_DYNAMIC_RANGE:
            raise ValueError("rho must be in (0, 28672).")
        self.anchor_percentile = float(anchor_percentile)
        self.upper_percentile = float(upper_percentile)
        self.rho = float(rho)
        self.num_bins = int(num_bins)
        self.log2_min = float(log2_min)
        self.log2_max = float(log2_max)
        self.hist: torch.Tensor | None = None
        self.running_max: torch.Tensor | None = None
        self.running_min: torch.Tensor | None = None
        # Exact count/min/max of the blocks outside the histogram domain,
        # ordered underflow then overflow.
        self.tail_count: torch.Tensor | None = None
        self.tail_min: torch.Tensor | None = None
        self.tail_max: torch.Tensor | None = None

    def _bin_index(self, values: torch.Tensor) -> torch.Tensor:
        fraction = (values - self.log2_min) / (self.log2_max - self.log2_min)
        return (fraction * self.num_bins).floor().long().clamp_(0, self.num_bins - 1)

    @torch.no_grad()
    def collect(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        if x.shape[-1] % 16:
            raise ValueError("NVFP4 headroom calibration requires input K divisible by 16.")
        blocks = x.detach().reshape(-1, 16)
        # The infinity norm avoids a full-size abs() plane and matches
        # abs().amax() for finite, infinite and NaN blocks.
        block_amax = torch.linalg.vector_norm(blocks, ord=float("inf"), dim=-1).float()
        if not bool(torch.isfinite(block_amax).all()):
            raise ValueError("NVFP4 headroom calibration input contains NaN or infinity.")
        current = block_amax.max()
        self.running_max = current if self.running_max is None else torch.maximum(
            self.running_max.to(current.device), current
        )
        nonzero = block_amax[block_amax > 0]
        if nonzero.numel() == 0:
            return
        current_min = nonzero.min()
        self.running_min = current_min if self.running_min is None else torch.minimum(
            self.running_min.to(current_min.device), current_min
        )
        log2_values = torch.log2(nonzero)
        underflow = log2_values < self.log2_min
        overflow = log2_values >= self.log2_max
        counts = torch.bincount(
            self._bin_index(log2_values[~(underflow | overflow)]), minlength=self.num_bins
        )
        if self.hist is None:
            self.hist = torch.zeros(
                self.num_bins, dtype=torch.int64, device=block_amax.device
            )
            # The edge bins would fold every out-of-domain block into one count
            # whose midpoint is decades away from the data (#5651).
            self.tail_count = torch.zeros(2, dtype=torch.int64, device=self.hist.device)
            self.tail_min = torch.full(
                (2,), float("inf"), dtype=torch.float32, device=self.hist.device
            )
            self.tail_max = torch.zeros(2, dtype=torch.float32, device=self.hist.device)
        self.hist += counts.to(self.hist.device)
        for region, mask in ((0, underflow), (1, overflow)):
            values = nonzero[mask].to(self.hist.device)
            if values.numel():
                self.tail_count[region] += values.numel()
                self.tail_min[region] = torch.minimum(self.tail_min[region], values.min())
                self.tail_max[region] = torch.maximum(self.tail_max[region], values.max())

    def _tail_percentile(self, region: int, fraction: float) -> float:
        """Interpolate a percentile inside the observed under/overflow range."""
        lo = float(self.tail_min[region].item())
        hi = float(self.tail_max[region].item())
        if lo == hi or fraction <= 0.0:
            return lo
        if fraction >= 1.0:
            return hi
        return float(2.0 ** (math.log2(lo) + fraction * (math.log2(hi) - math.log2(lo))))

    def _clamp_to_observed(self, value: float) -> float:
        """A percentile estimate must stay inside the block magnitudes seen."""
        if self.running_min is not None:
            value = max(value, float(self.running_min.item()))
        if self.running_max is not None:
            value = min(value, float(self.running_max.item()))
        return value

    def _percentile(self, percentile: float,
                    floor_value: float | None = None) -> float | None:
        if self.hist is None:
            return None
        counts = self.hist.clone()
        under_count = int(self.tail_count[0].item())
        over_count = int(self.tail_count[1].item())
        if floor_value is not None and floor_value > 0:
            floor = torch.tensor(
                floor_value, device=counts.device, dtype=torch.float32
            )
            floor_bin = int(self._bin_index(torch.log2(floor)).item())
            counts[:floor_bin] = 0
            if floor_bin > 0:
                # The floor sits above the histogram's first edge, so every
                # underflow block is below it.
                under_count = 0
        total = int(counts.sum().item()) + under_count + over_count
        if total == 0:
            return None
        target = percentile / 100.0 * total
        if under_count and target <= under_count:
            return self._tail_percentile(0, target / under_count)
        target -= under_count
        cumulative = counts.cumsum(0)
        in_range_total = int(cumulative[-1].item())
        if over_count and target > in_range_total:
            return self._tail_percentile(1, (target - in_range_total) / over_count)
        index = int(torch.searchsorted(
            cumulative, torch.tensor(target, dtype=torch.float32, device=counts.device)
        ).clamp(
            0, self.num_bins - 1
        ).item())
        exponent = self.log2_min + (index + 0.5) / self.num_bins * (
            self.log2_max - self.log2_min
        )
        return self._clamp_to_observed(2.0 ** exponent)

    @torch.no_grad()
    def compute_amax(self) -> torch.Tensor:
        if self.hist is None or self.running_max is None:
            raise ValueError("NVFP4 headroom calibration observed no nonzero activation blocks.")
        upper = (float(self.running_max.item()) if self.upper_percentile >= 100.0
                 else self._percentile(self.upper_percentile))
        anchor = self._percentile(
            self.anchor_percentile,
            floor_value=upper / self._ANCHOR_FLOOR_RATIO if upper else None,
        )
        if not upper or not anchor:
            return self.running_max.float()
        headroom = self.rho * anchor
        if headroom <= upper:
            warnings.warn(
                "NVFP4 block range leaves no requested activation headroom; "
                "using the calibrated upper percentile.",
                stacklevel=2,
            )
            headroom = upper
        return torch.tensor(
            headroom, device=self.running_max.device, dtype=torch.float32
        )


def _fp8_token_qdq_work(
    x: torch.Tensor, *, validate: bool = True, reuse_input: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the FP32 QDQ work plane and a scalar non-finite flag."""
    x32 = x.float()
    # The infinity norm equals `abs().amax()` for every finite, infinite and
    # NaN row while avoiding a full-tensor absolute-value plane.  The same
    # reduction also detects non-finite rows without a separate isfinite pass.
    amax = torch.linalg.vector_norm(x32, ord=float("inf"), dim=-1, keepdim=True)
    bad = ~torch.isfinite(amax).all()
    if validate and bool(bad):
        raise ValueError("W4AFP8 Linear input contains NaN or infinity.")
    scale = amax / FP8_E4M3_MAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    # Reuse one FP32 work plane for the scale/clamp and the dequantize
    # multiply.  When the input is already FP32, write the division into a
    # fresh plane so the caller's tensor stays untouched; when it was cast
    # from a model dtype, the cast itself is ours to modify.
    if x32 is x and not reuse_input:
        work = torch.empty_like(x32, memory_format=torch.contiguous_format)
        torch.div(x32, scale, out=work)
    else:
        work = x32
        work.div_(scale)
    work.clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    rounded = work.to(torch.float8_e4m3fn)
    work.copy_(rounded)
    work.mul_(scale)
    return work, bad


def fp8_token_qdq_fp32(x: torch.Tensor, *, owned: bool = False) -> torch.Tensor:
    """Return the FP32 QDQ replay carrier without a second full-size plane.

    This is the arithmetic of ``fp8_token_qdq(x.float())`` when the caller
    needs an FP32 operand.  When ``x`` is not FP32 the cast plane is private,
    so the scale/clamp/dequantize work reuses it.  When ``x`` is FP32 and
    ``owned`` is true, the caller has handed over a private plane and the
    in-place path may reuse it; otherwise the input stays untouched.
    """
    if x.numel() == 0:
        return x.float()
    if torch.is_grad_enabled() and x.requires_grad:
        # Mirror the differentiable out-of-place path of fp8_token_qdq while
        # keeping the FP32 carrier dtype the replay GEMM consumes.
        x32 = x.float()
        if not bool(torch.isfinite(x32).all()):
            raise ValueError("W4AFP8 Linear input contains NaN or infinity.")
        amax = x32.abs().amax(dim=-1, keepdim=True)
        scale = amax / FP8_E4M3_MAX
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        rounded = (x32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return (rounded.float() * scale).to(x32.dtype)
    if not (owned and x.dtype == torch.float32 and x.is_contiguous()):
        return _fp8_token_qdq_work(x, reuse_input=False)[0]
    return _fp8_token_qdq_work(x, reuse_input=True)[0]


def fp8_token_qdq(x: torch.Tensor) -> torch.Tensor:
    """Round each Linear input row to E4M3 with its own dynamic scale.

    A finite row always produces a finite result.  ``amax / 448`` can underflow
    to zero while ``amax`` is still a positive FP32 subnormal, and dividing by
    that zero turns the row's zero elements into ``0 / 0`` NaN.  Every value in
    such a row is below E4M3's smallest subnormal, so the unscaled fallback
    still rounds it to zero; the fallback only removes the NaN.

    Rows are independent, so a large activation is quantized in bounded
    leading-axis chunks that write directly into one output plane; each
    chunk's FP32 work plane never grows with the whole activation.
    """
    if x.shape[-1] == 0 or x.numel() == 0:
        return x
    if torch.is_grad_enabled() and x.requires_grad:
        # Keep the differentiable out-of-place path when a caller trains
        # through the replay quantizer.
        x32 = x.float()
        if not bool(torch.isfinite(x32).all()):
            raise ValueError("W4AFP8 Linear input contains NaN or infinity.")
        amax = x32.abs().amax(dim=-1, keepdim=True)
        scale = amax / FP8_E4M3_MAX
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        rounded = (x32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return (rounded.float() * scale).to(x.dtype)

    if (
        x.dtype == torch.float32
        or x.ndim < 2
        or x.numel() <= _FP8_QDQ_CHUNK_ELEMENTS
    ):
        # An FP32 input already owns an FP32 output plane, so the single-pass
        # path reuses it for the work plane and is strictly smaller.  A
        # half-precision input would instead materialize a full FP32 cast
        # beside the output, so it chunks.
        return _fp8_token_qdq_work(x)[0].to(x.dtype)

    row_elements = math.prod(x.shape[1:])
    chunk_rows = max(1, _FP8_QDQ_CHUNK_ELEMENTS // max(1, row_elements))
    if chunk_rows >= x.shape[0]:
        return _fp8_token_qdq_work(x)[0].to(x.dtype)

    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    bad = None
    for start in range(0, x.shape[0], chunk_rows):
        stop = min(x.shape[0], start + chunk_rows)
        work, chunk_bad = _fp8_token_qdq_work(x[start:stop], validate=False)
        bad = chunk_bad if bad is None else (bad | chunk_bad)
        out[start:stop].copy_(work)
        del work
    if bool(bad):
        raise ValueError("W4AFP8 Linear input contains NaN or infinity.")
    return out


def nvfp4_global_scale(amax: torch.Tensor | float, *, grid_dtype: torch.dtype | None = None,
                       recipe: str = "least_squares") -> torch.Tensor:
    """Return an FP32 global scale, optionally rounded on the source tensor grid.

    Retain a positive finite FP32 scale when source-grid rounding would
    underflow it to zero or overflow it to infinity, as can happen for small
    or large but representable activations.

    The same underflow can happen before any grid rounding: a positive maximum
    below `448 * E2M1 maximum * 2**-149` divides to zero in FP32, yet the block
    is still encodable because the global scale may be a subnormal. Such a
    quotient is floored at the least positive FP32 subnormal instead of
    returning a zero scale that every consumer rejects (#5652). A zero maximum
    keeps the existing `1.0` convention.
    """
    value = torch.as_tensor(amax, dtype=torch.float32)
    if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
        raise ValueError("NVFP4 activation maximum must be finite and nonnegative.")
    return _nvfp4_global_scale_from_amax(value, grid_dtype=grid_dtype, recipe=recipe)


def _nvfp4_global_scale_from_amax(value: torch.Tensor, *, grid_dtype: torch.dtype | None,
                                 recipe: str) -> torch.Tensor:
    """Compute the scale from a nonnegative FP32 activation maximum."""
    local_recipe = nvfp4_kernel_recipe(recipe)
    # NVIDIA's reference uses the complete E2M1 range. The optimized recipes
    # reserve E4M3 headroom for their additional M=4 candidate.
    denominator = (
        FP4_E2M1_MAX
        if local_recipe == "nvidia" or nvfp4_uses_headroom(recipe)
        else 4.0
    )
    scale = torch.where(value > 0, value / (FP8_E4M3_MAX * denominator), torch.ones_like(value))
    # `2**-140` is exact with global `2**-149`, E4M3 local `128` and E2M1 code
    # `4`, so an underflowing quotient is a scale-representation limit, not a
    # block-range limit. Keep the block encodable with the smallest positive
    # scale instead of emitting zero.
    scale = torch.where(
        (value > 0) & (scale == 0),
        torch.full_like(scale, FP32_MIN_SUBNORMAL),
        scale,
    )
    if grid_dtype is not None:
        if grid_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("NVFP4 global-scale grid must be FP16, BF16, or FP32.")
        rounded = scale.to(grid_dtype).float()
        scale = torch.where(torch.isfinite(rounded) & (rounded > 0), rounded, scale)
    return scale


def _nvfp4_mse_quantize_block_chunk(
    blocks: torch.Tensor, global_scale: torch.Tensor, recipe: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the block-scale search on one bounded slice of blocks."""
    value_dtype = torch.promote_types(blocks.dtype, torch.float32)
    # Every E2M1 level is exactly representable in E4M3.  On the non-grad path,
    # retain candidate E2M1 assignments in that compact one-byte form instead
    # of keeping three full FP32 candidate planes live at once.  The
    # differentiable path stays out-of-place so autograd sees the original
    # graph and no in-place op mutates a graph input.
    grad_scale = isinstance(global_scale, torch.Tensor) and global_scale.requires_grad
    compact = not (
        torch.is_grad_enabled() and (blocks.requires_grad or grad_scale)
    )
    block_amax = torch.linalg.vector_norm(blocks, ord=float("inf"), dim=-1, keepdim=True)
    # Compare candidates and solve the least-squares scale in units of a
    # per-block power of two.  Scaling by 2**-e is exact for finite values, so
    # this keeps both the ranking and the optimal scale identical to the
    # absolute arithmetic while preventing FP32 overflow for large activations.
    # The refinement must use the same coordinates as the error: its numerator
    # grows with the activation magnitude and overflows for activations that are
    # finite only because the global scale is large, which silently drops the
    # otherwise representable E4M3 optimum.
    _, block_exponent = torch.frexp(block_amax)
    block_exponent = block_exponent.to(torch.int32)
    best_error = torch.full_like(block_amax, torch.inf)
    best_local = torch.ones_like(block_amax).to(torch.float8_e4m3fn)
    best_values = (
        torch.zeros_like(blocks, dtype=torch.float8_e4m3fn)
        if compact else torch.zeros_like(blocks)
    )
    seeds = []

    def normalized(value: torch.Tensor) -> torch.Tensor:
        # ``ldexp`` scales exactly, which ``2**-e`` cannot for subnormal blocks
        # (the power itself can overflow), but it launches on the *current*
        # device and faults when ``blocks`` lives on another GPU (#5263). Enter
        # the tensors' device so the launch targets the right one.
        with torch.cuda.device(blocks.device) if blocks.is_cuda else nullcontext():
            return torch.ldexp(value, -block_exponent)

    def normalized_global_scale() -> torch.Tensor:
        # A scalar or single-element global scale broadcasts against the block
        # shape in `evaluate`; materialize that broadcast here so the exact
        # power-of-two scaling does not resize a 0-dim operand.
        scale = torch.as_tensor(global_scale, device=blocks.device)
        return normalized(torch.broadcast_tensors(scale, block_amax)[0])

    def evaluate(local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = local.float() * global_scale
        values = _e2m1_nearest_values(blocks / scale)
        scaled_blocks = normalized(blocks)
        scaled_scale = normalized(scale)
        reconstructed = values * scaled_scale
        if compact:
            # Reconstructed values, residuals and squares are owned temporaries
            # of this candidate; overwrite them in place to keep one FP32 plane
            # per operation instead of holding every intermediate at once.
            # A zero code reconstructs to exactly zero; avoid 0 * inf when the
            # candidate scale itself overflows.
            reconstructed.masked_fill_(values == 0, 0.0)
            error = reconstructed.sub_(scaled_blocks).square_().sum(
                dim=-1, keepdim=True
            )
        else:
            # A zero code reconstructs to exactly zero; avoid 0 * inf when the
            # candidate scale itself overflows.
            reconstructed = torch.where(
                values == 0, torch.zeros_like(reconstructed), reconstructed
            )
            error = (reconstructed - scaled_blocks).square().sum(
                dim=-1, keepdim=True
            )
        # A zero or non-finite scale cannot produce a meaningful candidate.
        valid = torch.isfinite(scale) & (scale > 0)
        return values, torch.where(valid, error, torch.full_like(error, torch.inf))

    def require_finite(error: torch.Tensor) -> None:
        if not bool(torch.isfinite(error).all()):
            raise ValueError(
                "NVFP4 block-scale search produced no finite candidate; "
                "the activation magnitude is not representable."
            )

    def refine(values: torch.Tensor) -> torch.Tensor:
        denominator = values.square().sum(dim=-1, keepdim=True)
        # The scalar least-squares optimum ``sum(x * c) / sum(c**2)`` is a
        # value on the activation scale, so its FP32 numerator overflows for
        # activations that stay finite only because the global scale absorbs
        # their magnitude.  Solve in the same per-block power-of-two
        # coordinates as the error and divide by the equally normalized global
        # scale: the ratio is unchanged, and the division and the later E4M3
        # rounding both happen at a safe magnitude.
        scaled = normalized(blocks)
        if compact:
            scaled.mul_(values)
            optimal = scaled.sum(dim=-1, keepdim=True) / denominator.clamp_min(1.0)
        else:
            optimal = (scaled * values).sum(dim=-1, keepdim=True) / \
                denominator.clamp_min(1.0)
        inverse = optimal / normalized_global_scale()
        inverse = torch.where(
            denominator > 0,
            inverse.clamp(min=2.0**-9, max=FP8_E4M3_MAX),
            torch.ones_like(inverse),
        )
        # ``0 / 0`` can only appear when the normalized global scale underflows
        # to zero while the block contributes no signal; saturation there keeps
        # the same E4M3 upper bound the absolute division clamped to.
        return inverse.to(torch.float8_e4m3fn)

    def keep_best(
        incumbent: torch.Tensor, values: torch.Tensor, use: torch.Tensor
    ) -> torch.Tensor:
        if compact:
            packed = values.to(torch.float8_e4m3fn)
            return torch.where(use, packed, incumbent, out=incumbent)
        return torch.where(use, values, incumbent)

    maxima = (FP4_E2M1_MAX,) if recipe == "nvidia" else (4.0, FP4_E2M1_MAX)
    for maximum in maxima:
        inverse = block_amax / (maximum * global_scale)
        inverse = torch.where(
            block_amax > 0,
            inverse.clamp(min=2.0**-9, max=FP8_E4M3_MAX),
            torch.ones_like(inverse),
        )
        local = inverse.to(torch.float8_e4m3fn)
        values, error = evaluate(local)
        seeds.append((
            local,
            values.to(torch.float8_e4m3fn) if compact else values,
        ))
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_local = torch.where(use, local, best_local)
        best_values = keep_best(best_values, values, use)
        del values

    if recipe in {"nvidia", "four_six"}:
        require_finite(best_error)
        if compact:
            return best_local, best_values.to(value_dtype)
        return best_local, best_values

    for _local, packed in seeds:
        values = packed.to(value_dtype) if compact else packed
        local = refine(values)
        del values
        values, error = evaluate(local)
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_local = torch.where(use, local, best_local)
        best_values = keep_best(best_values, values, use)
        del values

    values = best_values.to(value_dtype) if compact else best_values
    local = refine(values)
    del values
    values, error = evaluate(local)
    use = error < best_error
    best_error = torch.where(use, error, best_error)
    best_local = torch.where(use, local, best_local)
    best_values = keep_best(best_values, values, use)
    del values

    if recipe == "least_squares":
        require_finite(best_error)
        if compact:
            return best_local, best_values.to(value_dtype)
        return best_local, best_values

    # Coordinate refinement can stop at a local E2M1 assignment.  Search a
    # small, fixed neighborhood on the actual positive E4M3 bit grid.  E4M3FN
    # encodings 1..126 are monotonically increasing finite values, so this is
    # an exact hardware-scale search with bounded work and no synthetic scale.
    center = best_local.view(torch.uint8).to(torch.int16)
    for offset in range(-NVFP4_E4M3_SEARCH_RADIUS,
                        NVFP4_E4M3_SEARCH_RADIUS + 1):
        candidate = (center + offset).clamp_(1, 126).to(torch.uint8).view(
            torch.float8_e4m3fn
        )
        values, error = evaluate(candidate)
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_local = torch.where(use, candidate, best_local)
        best_values = keep_best(best_values, values, use)
        del values
    require_finite(best_error)
    if compact:
        return best_local, best_values.to(value_dtype)
    return best_local, best_values


def _nvfp4_mse_quantize_blocks(
    blocks: torch.Tensor, global_scale: torch.Tensor, recipe: str = "least_squares"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose an E4M3 block scale by monotone least-squares refinement.

    The two Four-Over-Six scales seed separate E2M1 code assignments.  For
    each assignment, solve the scalar least-squares problem, round the result
    back to E4M3, and retain it only when its true block SSE is lower.  One
    final refinement of the winning assignment makes this a strict superset
    of the old two-candidate search without introducing a non-hardware scale.
    """
    recipe = nvfp4_kernel_recipe(recipe)
    scale = torch.as_tensor(global_scale)
    grad_scale = isinstance(global_scale, torch.Tensor) and global_scale.requires_grad
    if (
        (torch.is_grad_enabled() and (blocks.requires_grad or grad_scale))
        or blocks.numel() <= _NVFP4_SEARCH_CHUNK_ELEMENTS
        or scale.numel() != 1
        or blocks.ndim < 2
    ):
        return _nvfp4_mse_quantize_block_chunk(blocks, global_scale, recipe)

    leading = blocks.shape[:-1]
    width = blocks.shape[-1]
    max_blocks = max(1, _NVFP4_SEARCH_CHUNK_ELEMENTS // width)
    value_dtype = torch.promote_types(blocks.dtype, torch.float32)
    out_local = torch.empty(
        leading + (1,), dtype=torch.float8_e4m3fn, device=blocks.device
    )
    out_values = torch.empty(
        blocks.shape, dtype=value_dtype, device=blocks.device
    )
    if blocks.is_contiguous():
        flat_blocks = blocks.view(-1, width)
        flat_local = out_local.view(-1, 1)
        flat_values = out_values.view(-1, width)
        for start in range(0, flat_blocks.shape[0], max_blocks):
            stop = min(flat_blocks.shape[0], start + max_blocks)
            local, values = _nvfp4_mse_quantize_block_chunk(
                flat_blocks[start:stop], global_scale, recipe
            )
            flat_local[start:stop].copy_(local)
            flat_values[start:stop].copy_(values)
        return out_local, out_values

    # A non-contiguous view cannot be flattened without copying the whole
    # activation.  Slice its largest leading axis when the remaining outer and
    # inner blocks still fit the chunk budget; otherwise keep the one-pass path.
    dim = max(range(len(leading)), key=lambda axis: leading[axis])
    outer = math.prod(leading[:dim]) if dim else 1
    inner = math.prod(leading[dim + 1:])
    step = max_blocks // max(1, outer * inner)
    if step < 1:
        return _nvfp4_mse_quantize_block_chunk(blocks, global_scale, recipe)
    for start in range(0, leading[dim], step):
        stop = min(start + step, leading[dim])
        index = [slice(None)] * blocks.ndim
        index[dim] = slice(start, stop)
        key = tuple(index)
        local, values = _nvfp4_mse_quantize_block_chunk(
            blocks[key], global_scale, recipe
        )
        out_local[key].copy_(local)
        out_values[key].copy_(values)
    return out_local, out_values


def _nvfp4_block_qdq_impl(
    x: torch.Tensor, global_scale: torch.Tensor | float, recipe: str,
    out_dtype: torch.dtype, *, owned: bool = False,
) -> torch.Tensor:
    """Shared NVFP4 block QDQ with an explicit output carrier dtype."""
    if x.numel() == 0:
        return x.to(out_dtype)
    if x.shape[-1] % 16:
        raise ValueError("NVFP4 Linear input K must be divisible by 16.")
    peak = torch.linalg.vector_norm(x, ord=float("inf"))
    if not bool(torch.isfinite(peak).all()):
        raise ValueError("NVFP4 Linear input contains NaN or infinity.")
    global_scale = torch.as_tensor(global_scale, device=x.device, dtype=torch.float32)
    if not bool(torch.isfinite(global_scale).all()) or bool((global_scale <= 0).any()):
        raise ValueError("NVFP4 global scale must be positive and finite.")
    recipe = nvfp4_kernel_recipe(recipe)
    if (
        global_scale.numel() != 1
        or (
            torch.is_grad_enabled()
            and (x.requires_grad or global_scale.requires_grad)
        )
    ):
        x32 = x.float()
        blocks = x32.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
        local, values = _nvfp4_mse_quantize_blocks(blocks, global_scale, recipe)
        result = values * local.float()
        result.mul_(global_scale)
        return result.reshape_as(x).to(out_dtype)

    reuse = owned and out_dtype == torch.float32 and x.dtype == torch.float32 and x.is_contiguous()
    out = x if reuse else torch.empty(x.shape, dtype=out_dtype, device=x.device)
    flat = x.reshape(-1, 16)
    out_flat = out.view(-1, 16)
    chunk_blocks = max(1, _NVFP4_QDQ_CHUNK_ELEMENTS // 16)
    for start in range(0, flat.shape[0], chunk_blocks):
        stop = min(flat.shape[0], start + chunk_blocks)
        chunk = flat[start:stop].float()
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("NVFP4 Linear input contains NaN or infinity.")
        local, values = _nvfp4_mse_quantize_block_chunk(
            chunk, global_scale, recipe
        )
        result = values * local.float()
        result.mul_(global_scale)
        out_flat[start:stop].copy_(result)
    return out


def nvfp4_block_qdq(x: torch.Tensor, global_scale: torch.Tensor | float,
                    recipe: str = "least_squares") -> torch.Tensor:
    """Quantize block-16 values with hardware-scale least-squares refinement."""
    return _nvfp4_block_qdq_impl(x, global_scale, recipe, x.dtype)


def nvfp4_block_qdq_fp32(x: torch.Tensor, global_scale: torch.Tensor | float,
                         recipe: str = "least_squares", *, owned: bool = False) -> torch.Tensor:
    """Run the NVFP4 block QDQ and return an FP32 replay carrier.

    Bitwise equivalent to ``nvfp4_block_qdq(x.float(), ...)``.  It avoids the
    full FP32 input cast by converting only the bounded chunk being searched,
    and when ``owned`` is true and ``x`` is a private contiguous FP32 plane it
    writes the result back into that plane instead of allocating another one.
    """
    return _nvfp4_block_qdq_impl(x, global_scale, recipe, torch.float32, owned=owned)
