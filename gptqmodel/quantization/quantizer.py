# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# adapted from @qwopqwop200 's [GPTQ-for-LLaMa](https://github.com/qwopqwop200/GPTQ-for-LLaMa/tree/cuda), which itself is based on [gptq](https://github.com/IST-DASLab/gptq)

import ctypes
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Union

import torch
import torch.nn as nn

from gptqmodel_torch.scale_storage import scale_storage_floor

from ..utils.logger import setup_logger
from .config import (
    FORMAT,
    GPTQ_EXPORT_FORMATS,
    BaseQuantizeConfig,
    MSEConfig,
    _normalize_quant_bits,
    mse_search_exponent,
    mse_uses_input_energy,
    resolve_quant_format,
)


log = setup_logger()

HF_OPTIMUM = "hf_optimum"

# GPTQ checkpoints store group scales as FP16. Bound scales before computing
# codes so near-dead groups survive packing. This bounds the scale, not the
# weight range: a low-bit group can span several of these steps.
SCALE_STORAGE_FLOOR = scale_storage_floor(torch.float16)

# Defaults of ``Quantizer.configure``.  The OSTQuant training fake quantizer
# imports these so its shrink-grid candidates match the GPTQ solve exactly.
MSE_SHRINK_GRID = 100
MSE_SHRINK_MAXSHRINK = 0.8


def _positive(value, name: str, *, finite: bool) -> None:
    """Reject a limit that cannot bound anything.

    A magnitude cap may overflow to ``inf`` when a very small restoring factor
    divides the dtype maximum; that is the old behaviour too (an infinite cap
    does not clamp), so ``inf`` is allowed for ``max_abs_value``. The storage
    floor must stay finite: an infinite floor would replace every scale.
    """

    if isinstance(value, torch.Tensor):
        bad = bool(torch.isnan(value).any()) or bool((value <= 0).any())
        if bad or (finite and not bool(torch.isfinite(value).all())):
            what = "finite and positive" if finite else "positive"
            raise ValueError(f"FitLimits.{name} must be {what}.")
    else:
        number = float(value) if isinstance(value, (int, float)) else float("nan")
        if not (number > 0) or (finite and number == float("inf")):
            what = "finite and positive" if finite else "positive"
            raise ValueError(f"FitLimits.{name} must be {what}, got {value!r}.")


@dataclass(frozen=True)
class FitLimits:
    """What one weight fit may select: a magnitude cap and a scale floor (#6020).

    A weight grid is fitted on an FP32 working copy and narrowed back to the
    dtype the module replays in. The negative end of a symmetric grid
    reconstructs ``2**bits * amax / (2**bits - 1)``, strictly wider than
    ``amax``; at the dtype maximum that becomes ``inf`` and the replay weight
    loses both the value and the codes the packers recover from it. Both
    numbers are derived here, once, in the working domain:

    - ``max_abs_value`` - the finite magnitude the reconstruction may reach, or
      ``None`` when the dtype imposes none (FP32 as a working dtype, and integer
      weights, whose range is a count);
    - ``scale_floor`` - the storage floor for the fitted scale.

    A ``restore_factor`` for smoothed rows divides both: the fit runs on
    ``weight / factor`` and the caller multiplies the scale and the
    reconstruction back afterwards. Keeping that division here is what stops
    the two halves from drifting apart, and per-row factors are normalized to
    the fitted lane axis so they cannot broadcast into a ``[rows, rows]`` floor.

    RTN scores codes directly rather than through ``find_params`` and bounds
    FP32 by its own finite maximum; ``bound_fp32`` keeps that solver rule
    explicit instead of hiding it in a per-solver helper.
    """

    dtype: torch.dtype
    max_abs_value: Optional[Union[float, torch.Tensor]]
    scale_floor: Union[float, torch.Tensor]

    def __post_init__(self):
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError(
                "FitLimits.dtype must be a torch.dtype, got "
                f"`{type(self.dtype).__name__}`."
            )
        _positive(self.scale_floor, "scale_floor", finite=True)
        if self.max_abs_value is not None:
            _positive(self.max_abs_value, "max_abs_value", finite=False)

    @classmethod
    def for_dtype(
        cls,
        dtype: torch.dtype,
        *,
        storage_floor: Union[float, torch.Tensor] = SCALE_STORAGE_FLOOR,
        restore_factor: Optional[Union[float, torch.Tensor]] = None,
        bound_fp32: bool = False,
    ) -> "FitLimits":
        """Derive the limits for a replay dtype and an optional smoothing factor."""

        if not isinstance(dtype, torch.dtype):
            raise TypeError(
                "FitLimits.for_dtype expects a torch.dtype, got "
                f"`{type(dtype).__name__}`."
            )
        if restore_factor is not None:
            _positive(restore_factor, "restore_factor", finite=True)
        max_abs = None
        if dtype.is_floating_point and (dtype != torch.float32 or bound_fp32):
            max_abs = float(torch.finfo(dtype).max)
        floor: Union[float, torch.Tensor] = storage_floor
        if restore_factor is not None:
            if max_abs is not None:
                max_abs = max_abs / restore_factor
            floor = storage_floor / restore_factor
        return cls(dtype=dtype, max_abs_value=max_abs, scale_floor=floor)

    @classmethod
    def for_module(
        cls,
        module: torch.nn.Module,
        *,
        storage_floor: Union[float, torch.Tensor] = SCALE_STORAGE_FLOOR,
        restore_factor: Optional[Union[float, torch.Tensor]] = None,
        bound_fp32: bool = False,
    ) -> "FitLimits":
        """Derive the limits from a module's weight dtype."""

        weight = getattr(module, "weight", None)
        dtype = getattr(weight, "dtype", None)
        if not isinstance(dtype, torch.dtype):
            raise TypeError(
                "FitLimits.for_module needs a module weight with a dtype, got "
                f"`{type(module).__name__}`; use FitLimits.for_dtype(dtype) instead."
            )
        return cls.for_dtype(
            dtype,
            storage_floor=storage_floor,
            restore_factor=restore_factor,
            bound_fp32=bound_fp32,
        )


def _lane_aligned(value):
    """Flatten a per-row limit onto the fitted lane axis.

    A smoother returns ``[rows, 1]``; ``find_params`` fits ``[rows]`` and
    broadcasts the floor against it, so an unflattened limit becomes
    ``[rows, rows]``. The old call sites flattened explicitly.
    """

    if isinstance(value, torch.Tensor) and value.dim() > 1:
        return value.flatten()
    return value


#: Smallest weight group whose grid fit is worth one Metal dispatch.
_MLX_GRID_FIT_MIN_ELEMENTS = 256 * 1024


def _floor_scale_for_storage(
    scale: torch.Tensor,
    minimum: float | torch.Tensor = SCALE_STORAGE_FLOOR,
) -> torch.Tensor:
    """Bound nonnegative scales, including zeros from arithmetic underflow.

    ``minimum`` may be expressed in a normalized weight domain when the caller
    restores a smoothing factor after quantization. Nonfinite/negative scales
    remain visible to validation.
    """

    return torch.where((scale >= 0) & (scale < minimum), minimum, scale)


def _affine_scale(
    xmin: torch.Tensor,
    xmax: torch.Tensor,
    maxq: int | torch.Tensor,
) -> torch.Tensor:
    """Fit the affine grid step without overflowing the endpoint subtraction.

    ``(xmax - xmin) / maxq`` is the shortest form and stays bitwise-identical
    for every ordinary group. A finite group whose endpoints straddle the
    dtype's maximum (BF16 ``+/-2**127`` is the canonical case) overflows that
    subtraction to ``inf`` even though the fitted step is representable.
    Dividing each endpoint first keeps only those lanes finite; the true span
    is at most twice the dtype maximum, so the two half-steps cannot overflow.
    Non-finite endpoints keep the unmodified result so validation still sees
    them.
    """

    span = xmax - xmin
    # An overflowing subtraction can only be ``inf`` when at least one endpoint
    # is finite or infinite in the opposite direction; in every such case the
    # divided form produces the same ``+/-inf`` as ``span / maxq``. Keeping the
    # test to one ``isinf`` removes three per-group kernels from the fit.
    return torch.where(torch.isinf(span), xmax / maxq - xmin / maxq, span / maxq)


def _replace_zero_scale(
    scale: torch.Tensor,
    zero: torch.Tensor | None = None,
    *,
    zero_mask: torch.Tensor | None = None,
):
    """Replace exact zero scales with a representable positive value.

    ``1e-8`` is not representable as a normal ``float16`` value and would
    underflow to zero there.  Use the dtype's smallest normal instead so the
    division below remains finite for every supported weight dtype.
    """

    if zero_mask is None:
        zero_mask = scale == 0
    safe_scale = torch.where(
        zero_mask,
        torch.finfo(scale.dtype).tiny,
        scale,
    )
    if zero is None:
        return safe_scale

    # A zero scale can also make the affine zero point non-finite.  Preserve
    # valid zero points, but pin undefined lanes to zero so the result stays
    # finite.
    undefined_zero = zero_mask & ~torch.isfinite(zero)
    safe_zero = torch.where(undefined_zero, 0.0, zero)
    return safe_scale, safe_zero


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """Return ``tensor``'s mutation counter, or ``None`` when it has none.

    Tensors created under ``torch.inference_mode()`` do not track a version
    counter and raise when it is read. Their mutations cannot be detected, so
    callers must not cache state derived from them.
    """

    try:
        return int(tensor._version)
    except RuntimeError:
        return None


_MSE_NORMALIZER_MIN_SCRATCH_BYTES = 256 << 10
_MSE_NORMALIZER_MAX_SCRATCH_BYTES = 8 << 20


def _mse_normalizer_scratch_bytes(grid_budget: int) -> int:
    """Bound normalizer scratch while keeping the search workspace usable.

    A normalizer chunk is temporary and released before the shrink-grid
    candidate plane is allocated.  Reserving up to a quarter of the search
    budget for it avoids the tiny-chunk launch storm on wide rows while
    keeping the scratch bounded for very large explicit budgets.
    """

    return max(
        _MSE_NORMALIZER_MIN_SCRATCH_BYTES,
        min(_MSE_NORMALIZER_MAX_SCRATCH_BYTES, grid_budget // 4),
    )


def _mse_normalizer(
    scales: torch.Tensor,
    *,
    max_scratch_bytes: int = _MSE_NORMALIZER_MIN_SCRATCH_BYTES,
) -> torch.Tensor:
    """Return one power-of-two residual normalizer per row for the shrink grid.

    The grid scores ``sum_j |deq_j - x_j| ** norm``.  Raising a residual to a
    high ``norm`` underflows to zero long before the comparison consumes it:
    in float32 every residual below ``1e-45 ** (1 / norm)`` ties at ``0``,
    which is ``~1.6e-3`` steps at ``norm = 16``.  All candidates then tie, the
    first-minimum rule keeps the unshrunk incumbent, and the selection stops
    being invariant under a uniform rescale of the row.

    Dividing every residual by one row constant preserves the winner: the
    constant is the same positive factor for every candidate and
    ``(r/2**k) ** norm = r ** norm / 2 ** (k * norm)`` is strictly increasing
    in ``r``.  The factor is a power of two, so the division is exact and
    neither zero errors nor equal candidates change their order or their
    first-minimum tie break.

    The reference is the row's largest positive candidate step, rounded up to
    the next power of two.  A fitted candidate's residual is a fraction of its
    own step, so dividing by a step of the same row keeps every residual of
    order one instead of following the row's absolute magnitude into the
    subnormal range.  The factor is never below the step, so the normalized
    residual stays within ``maxq`` code steps and the power cannot overflow
    where the unnormalized score did not.

    For an extreme ``norm`` a visibly bad candidate can still overflow to
    ``+inf``.  That only removes it from the comparison, which the caller's
    strict ``<`` and NaN-to-``+inf`` handling already express; a finite
    candidate always outranks it.
    """

    rows = scales.shape[-1]
    candidates = scales.shape[0]
    if candidates == 0:
        # Preserve the reduction's empty-input error instead of inventing a
        # normalizer for a grid that cannot exist.
        largest = torch.where(
            torch.isfinite(scales) & (scales > 0),
            scales,
            torch.full_like(scales, float("inf")),
        ).amax(dim=0)
    else:
        # Fold the candidate axis in bounded row chunks so the masked
        # candidate grid never materializes beside the candidate scales
        # themselves. The reduction is pure max over the same masked values,
        # so it is bitwise identical to a single ``amax`` over the full grid.
        chunk = max(
            1,
            min(
                candidates,
                max_scratch_bytes // max(1, rows * scales.element_size()),
            ),
        )
        largest = None
        for start in range(0, candidates, chunk):
            block = scales[start:start + chunk]
            # ``amax`` over a masked block keeps the reduction on the device;
            # rows with no usable step fall back to a unit normalizer
            # (all-zero groups, NaN/inf candidates). Their objectives stay
            # non-finite or exactly zero, which the caller's NaN handling
            # already covers.
            work = block.clone()
            work.masked_fill_(~torch.isfinite(work), float("inf"))
            work.masked_fill_(work <= 0, float("inf"))
            block_largest = work.amax(dim=0)
            largest = (
                block_largest
                if largest is None
                else torch.maximum(largest, block_largest)
            )
    usable = torch.isfinite(largest) & (largest > 0)
    largest = torch.where(usable, largest, torch.ones_like(largest))
    # ``frexp`` splits a finite positive value into a mantissa in ``[0.5, 1)``
    # and an integer exponent, so ``2 ** exponent`` is an exact power of two
    # not below the reference.  ``exp2`` builds it with one plain elementwise
    # kernel, so the path runs unchanged on every supported backend and device
    # instead of depending on ``ldexp``'s per-backend coverage.
    _, exponent = torch.frexp(largest)
    factor = torch.exp2(exponent.to(largest.dtype))
    # ``exp2`` overflows to ``inf`` for an extreme exponent; the reference step
    # itself is then the exact fallback.
    return torch.where(torch.isfinite(factor) & (factor > 0), factor, largest)


def _value_limit_like(
    value_limit: float | torch.Tensor | None,
    scale: torch.Tensor,
) -> float | torch.Tensor | None:
    """Broadcast a finite-magnitude bound to ``scale``'s shape.

    Callers pass the bound in the domain the reconstruction is computed in:
    the source weight dtype's finite maximum, divided by any smoothing factor
    that is restored afterwards. A scalar bounds every lane; a per-row vector
    carries one entry per fitted lane and is aligned with that lane's axis:
    the trailing axis for a fitted ``[rows]`` grid and for the ``[candidates,
    rows]`` MSE candidate axis, the leading axis for the ``[rows, candidates,
    1]`` shrink-search workspace. Aligning on the lane axis (instead of letting
    a ``[rows, 1]`` vector broadcast blindly) keeps a square group from
    producing a ``[rows, rows]`` bound that would silently clamp with the wrong
    shape.
    """

    if value_limit is None:
        return None
    limit = torch.as_tensor(value_limit, dtype=scale.dtype, device=scale.device)
    if limit.numel() == 1:
        return limit.reshape(())
    lanes = limit.reshape(-1)
    if scale.dim() == 0:
        raise ValueError(
            f"value_limit with {lanes.numel()} entries cannot bound a scalar grid"
        )
    # Candidate grids carry lanes on the trailing axis or the leading axis
    # of the ``[rows, n, 1]`` shrink workspace.
    for axis in (scale.dim() - 1, 0):
        if scale.shape[axis] == lanes.numel():
            shape = [1] * scale.dim()
            shape[axis] = lanes.numel()
            return lanes.reshape(shape)
    # A reshaped fitted grid may carry its only lane axis in the middle,
    # as in the ``[1, channels, 1, 1]`` layout used for 4-D activations.
    if scale.numel() == lanes.numel() and lanes.numel() in scale.shape:
        return lanes.reshape(scale.shape)
    raise ValueError(
        f"value_limit with {lanes.numel()} entries cannot bound a grid of "
        f"shape {tuple(scale.shape)}"
    )


def finite_grid_steps(
    scale: torch.Tensor,
    value_limit: float | torch.Tensor,
) -> torch.Tensor:
    """Largest whole step count whose product on ``scale`` fits ``value_limit``.

    Expects positive finite ``scale`` and finite nonnegative ``value_limit``
    broadcastable to ``scale``. ``value_limit / scale`` can round up by one
    ULP, admitting a step whose multiply-back reconstruction exceeds the limit;
    step down whenever ``scale * steps > limit``.
    """
    if isinstance(value_limit, torch.Tensor):
        limit = value_limit.to(dtype=scale.dtype, device=scale.device)
    else:
        limit = _scalar_limit_tensor(value_limit, scale)
    steps = torch.floor(limit / scale)
    return torch.where(scale * steps > limit, steps - 1, steps).clamp_min(0)


def _scales_for_storage(scales: torch.Tensor, *, name: str) -> torch.Tensor:
    """Reject scales that become nonfinite or zero in the GPTQ FP16 layout.

    Check the cast result rather than comparing the source to ``finfo.max``:
    a finite FP32 value at the FP16 overflow midpoint also rounds to infinity.
    A nonzero scale that rounds to zero would erase the corresponding weights.
    Ordinary finite FP16 rounding remains part of this checkpoint layout.
    """
    stored = scales.to(dtype=torch.float16)
    finite = torch.isfinite(scales)
    nonfinite = ~finite
    overflow = finite & ~torch.isfinite(stored)
    underflow = finite & (scales != 0) & (stored == 0)
    bad = nonfinite | overflow | underflow
    if bool(bad.any()):
        count = int(bad.sum())
        finite_bad = bad & finite
        worst = float(scales[finite_bad].abs().max()) if bool(finite_bad.any()) else None
        magnitude = f"; largest finite source magnitude is {worst:.3e}" if worst is not None else ""
        raise ValueError(
            f"{name}: {count} scale value(s) cannot be stored as fp16 "
            f"(max {torch.finfo(torch.float16).max:.0f}; source nonfinite={int(nonfinite.sum())}, "
            f"cast overflow={int(overflow.sum())}, cast underflow={int(underflow.sum())})"
            f"{magnitude}."
        )
    return stored


def gptq_storage_scales(
    scales: torch.Tensor,
    zeros: torch.Tensor,
    *,
    maxq: int,
    sym: bool,
    format_code: FORMAT | None,
    weight_dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    """Cast GPTQ scales and repair FP16 overflow introduced by that cast.

    For FP16 replay, preserve every code magnitude that rounded to finite on
    the supplied asymmetric grid. Wider replay can use legitimately wide
    codes, so only repair it when the whole grid originally fit FP16.
    """

    stored = _scales_for_storage(scales, name=name)
    if (
        sym
        or scales.dtype == torch.float16
        or (format_code or FORMAT.GPTQ) not in GPTQ_EXPORT_FORMATS
    ):
        return stored
    factor = torch.maximum(zeros, maxq - zeros)
    if weight_dtype == torch.float16:
        first_limit = finite_grid_steps(scales, torch.finfo(torch.float16).max)
        factor = torch.minimum(factor, first_limit)
    fits_before_rounding = torch.isfinite((scales * factor).to(torch.float16))
    overflows_after_rounding = ~torch.isfinite(stored * factor.to(torch.float16))
    # Step to the previous normal FP16 number when rounding crossed the bound.
    previous = stored - stored * (torch.finfo(torch.float16).eps / 2)
    return torch.where(
        fits_before_rounding & overflows_after_rounding, previous, stored
    )


def _rounded_scalar(value: float | int, dtype: torch.dtype) -> float:
    """Round a Python scalar to ``dtype`` on the host."""

    if dtype is torch.float32:
        return ctypes.c_float(float(value)).value
    # ``torch.full`` rejects an out-of-range Python float, while a host
    # conversion saturates to ``inf`` exactly like the original device scalar.
    return torch.as_tensor(value, dtype=dtype).item()


def _scalar_limit_tensor(value_limit: float | int, scale: torch.Tensor) -> torch.Tensor:
    """Return a scalar limit on ``scale``'s device without a synchronous copy.

    ``torch.as_tensor(python_scalar, device="cuda")`` performs a blocking
    host-to-device copy, which drains the stream when it runs once per group.
    Filling a 0-dim tensor from the host-rounded scalar keeps the same operand
    dtype and tensor/tensor arithmetic while enqueueing asynchronously.
    """

    rounded = _rounded_scalar(value_limit, scale.dtype)
    return torch.full((), rounded, dtype=scale.dtype, device=scale.device)


def _finite_code_bounds(
    scale: torch.Tensor,
    zero: torch.Tensor,
    maxq_value: int,
    requires_groupwise_processing: bool,
    value_limit: float | torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Integer code range whose affine reconstruction stays finite.

    A code grid fitted on the FP32 copy of a weight can reconstruct a value
    outside the finite range of the source dtype (FP16 ``2 * amax / 15`` at
    ``amax = 61440`` gives ``-16 * amax / 15 = -65536``).  Narrowing that
    reconstruction then stores ``-inf`` in the replay weight.  The grid itself
    is valid; the missing constraint is that the *selected codes* must be
    representable in the dtype the reconstruction is narrowed back to.

    ``value_limit`` is that finite magnitude, already divided by any smoothing
    factor the caller restores after quantization, and broadcastable to
    ``scale``.  The returned inclusive bounds are intersected with the grid's
    own ``[0, maxq]`` (or ``[-maxq, maxq]`` for a signed/groupsize-only grid).
    ``None`` bounds mean the caller asked for no constraint.
    """

    if value_limit is None or maxq_value < 0:
        return None, None

    if isinstance(value_limit, torch.Tensor):
        limit = _value_limit_like(value_limit, scale)
        usable = (
            torch.isfinite(scale) & (scale > 0)
            & torch.isfinite(limit) & (limit >= 0)
        )
        steps = torch.floor(limit / scale)
        steps = torch.where(scale * steps > limit, steps - 1, steps)
        steps = torch.where(usable, steps, float(maxq_value))
    else:
        # Weight fits pass the replay dtype's maximum as a Python float. A
        # device scalar would synchronize the stream on every group, so keep
        # the host-rounded value and fill a 0-dim operand asynchronously.
        rounded = _rounded_scalar(value_limit, scale.dtype)
        if math.isfinite(rounded) and rounded >= 0.0:
            limit = torch.full((), rounded, dtype=scale.dtype, device=scale.device)
            usable = torch.isfinite(scale) & (scale > 0)
            steps = torch.floor(limit / scale)
            steps = torch.where(scale * steps > limit, steps - 1, steps)
            steps = torch.where(usable, steps, float(maxq_value))
        else:
            steps = torch.full_like(scale, float(maxq_value))

    if requires_groupwise_processing:
        lo = torch.clamp(-steps, min=-maxq_value)
        hi = torch.clamp(steps, max=maxq_value)
    else:
        lo = torch.clamp(zero - steps, 0, maxq_value)
        hi = torch.clamp(zero + steps, 0, maxq_value)
    # A zero point outside ``[0, maxq]`` is a broken grid, not a finite-range
    # case; keep the range non-empty so the clamp cannot invert its bounds.
    return torch.minimum(lo, hi), hi


def narrowing_loses_codes(weight_dtype: torch.dtype, bits: int, sym: bool) -> bool:
    """Whether narrowing a reconstruction to ``weight_dtype`` can move a code.

    Packing does not receive the quantizer's integer codes: it recovers them
    from ``Q = (q - zero) * scale`` with ``round(Q / scale) + zero``. Casting
    ``Q`` to ``weight_dtype`` moves it by at most half an ULP, which is at
    most ``max_code * 2**-mantissa_bits`` code steps for the largest code.
    Once that exceeds half a step the recovered code can land on its
    neighbour. BF16's 8-bit mantissa is too narrow for 8-bit asymmetric codes
    (``max_code = 255``), while 8-bit symmetric (``128``) and every narrower
    bit width still round-trip (#5721).
    """

    if not weight_dtype.is_floating_point or weight_dtype == torch.float32:
        return False
    # ``eps`` is ``2**-(mantissa_bits - 1)`` for every IEEE-like float.
    mantissa_bits = 1 - int(round(math.log2(torch.finfo(weight_dtype).eps)))
    max_code = (1 << bits) - 1 if not sym else (1 << (bits - 1))
    return max_code > (1 << (mantissa_bits - 1))


def _neutralize_dead_columns(
    hessian: torch.Tensor,
    weight: torch.Tensor,
    *column_tensors: torch.Tensor,
) -> torch.Tensor:
    """Neutralize calibration-dead input channels in place.

    A channel with a zero Hessian diagonal carries no calibration signal. Its
    diagonal entry is replaced with the mean of the live diagonal entries so
    the Cholesky inverse stays well-defined without changing the damping mean
    the caller derives from ``mean(diag(H))`` (#5727). The matching weight
    (and optional auxiliary) columns are zeroed. Returns the boolean
    dead-column mask so a caller can rebuild the neutralized weight from its
    source without keeping a copy.

    Boolean-mask assignment (``H[dead, dead] = <mean>`` / ``W[:, dead] = 0``)
    performs a ``nonzero`` scan and a device-to-host synchronization per
    module. The ``masked_fill_`` forms below are equivalent and stay on the
    device.
    """

    diag = torch.diagonal(hessian)
    dead = diag == 0
    live = ~dead
    live_count = live.sum()
    live_mean = (diag * live).sum() / live_count.clamp_min(1)
    # An all-dead module is routed to the RTN fallback before this point; keep
    # a finite, positive placeholder for direct callers anyway.
    placeholder = torch.where(live_count > 0, live_mean, torch.ones_like(live_mean))
    diag.masked_fill_(dead, placeholder)
    weight.masked_fill_(dead.unsqueeze(0), 0.0)
    for tensor in column_tensors:
        tensor.masked_fill_(dead.unsqueeze(0), 0.0)
    return dead


def quantize(
    x,
    scale,
    zero,
    maxq,
    requires_groupwise_processing: bool,
    *,
    code_lo: torch.Tensor | None = None,
    code_hi: torch.Tensor | None = None,
):
    if maxq < 0:
        return (x > scale / 2).float() * scale + (x < zero / 2).float() * zero

    scale, zero = _replace_zero_scale(scale, zero)
    return quantize_prepared(
        x, scale, zero, maxq, requires_groupwise_processing, code_lo=code_lo, code_hi=code_hi,
    )


def _promotes_dtype(tensor: torch.Tensor, value) -> bool:
    """Whether an out-of-place op with ``value`` would widen ``tensor``."""
    return (
        isinstance(value, torch.Tensor)
        and torch.result_type(tensor, value) != tensor.dtype
    )


def quantize_prepared(
    x,
    scale,
    zero,
    maxq,
    requires_groupwise_processing: bool,
    *,
    code_lo: torch.Tensor | None = None,
    code_hi: torch.Tensor | None = None,
):
    """Round ``x`` onto an already sanitized ``(scale, zero)`` grid.

    :func:`quantize` calls :func:`_replace_zero_scale` first; a caller that
    quantizes many columns against one fitted group can pay that once and use
    this entry point instead.
    """
    grad_inputs = (
        x,
        scale,
        zero,
        maxq,
        code_lo,
        code_hi,
    )
    if torch.is_grad_enabled() and any(
        isinstance(value, torch.Tensor) and value.requires_grad
        for value in grad_inputs
    ):
        # Keep the differentiable out-of-place path for callers that train
        # through the grid; the in-place path is for quantization execution.
        if requires_groupwise_processing:
            q = torch.clamp(
                torch.round(x / scale),
                -maxq if code_lo is None else code_lo,
                maxq if code_hi is None else code_hi,
            )
            return scale * q
        q = torch.clamp(
            torch.round(x / scale) + zero,
            0 if code_lo is None else code_lo,
            maxq if code_hi is None else code_hi,
        )
        return scale * (q - zero)

    if requires_groupwise_processing:
        q = x / scale
        q.round_()
        lo = -maxq if code_lo is None else code_lo
        hi = maxq if code_hi is None else code_hi
        if _promotes_dtype(q, lo) or _promotes_dtype(q, hi):
            # A higher-precision bound would promote the out-of-place clamp;
            # keep that dtype instead of truncating it to q's dtype.
            q = torch.clamp(q, lo, hi)
        else:
            q.clamp_(lo, hi)
        if isinstance(scale, torch.Tensor):
            return torch.mul(scale, q, out=q)
        return q.mul_(scale)
    else:
        q = x / scale
        q.round_()
        if _promotes_dtype(q, zero):
            q = q + zero
        else:
            q.add_(zero)
        lo = 0 if code_lo is None else code_lo
        hi = maxq if code_hi is None else code_hi
        if _promotes_dtype(q, lo) or _promotes_dtype(q, hi):
            q = torch.clamp(q, lo, hi)
        else:
            q.clamp_(lo, hi)
        q.sub_(zero)
        if isinstance(scale, torch.Tensor):
            return torch.mul(scale, q, out=q)
        return q.mul_(scale)


def _mse_shrink_grid(
    x: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    mse: float,
    *,
    maxq_value: int,
    groupwise: bool,
    guard_zero_scale: bool,
    scale: torch.Tensor,
    zero: torch.Tensor,
    value_limit: float | torch.Tensor | None = None,
    grid_budget: int | None = None,
    column_weights: torch.Tensor | None = None,
    iterative: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick each channel's best ``(scale, zero)`` candidate by ``|deq(x)-x|^mse``.

    ``scales``/``zeros`` list every ``(n_candidates, rows)`` candidate in
    priority order.  The per-step loop previously launched a dozen small
    kernels per candidate; batching the grid collapses that into a few large
    ops per chunk.  Candidate order and the first-minimum tie break are
    identical to evaluating candidates one at a time, so the returned
    ``scale``/``zero`` are the sequential loop's winner.  ``scale``/``zero``
    are the current winners the candidates must beat.

    The objective is scored on a per-row power-of-two normalizer derived from
    the candidate grid (see ``_mse_normalizer``).  It is one positive constant
    per row for every candidate, so the selected candidate is the same one the
    unnormalized objective picks, but ``|deq - x| ** mse`` no longer underflows
    to zero for high ``mse`` or a uniformly rescaled row.  The stored objective
    is therefore the true score divided by ``normalizer ** mse``; only its
    ordering is consumed.

    ``value_limit`` (when given) bounds each lane's integer codes to the
    reconstruction magnitudes the source dtype can hold, so a candidate grid
    is scored on the codes that will actually be narrowed and packed rather
    than on an endpoint that overflows on the way out.

    ``column_weights`` (when given) holds one non-negative factor per column of
    ``x`` and multiplies that column's term in the sum. It is shared by every
    candidate, so ``None`` and an all-ones vector select the same grid.
    """
    dev = x.device
    rows, cols = x.shape
    n_candidates = scales.shape[0]

    # The elementwise chain promotes exactly like the per-candidate
    # ``quantize()`` call did; a single up-front cast keeps it that way.
    work_dtype = torch.result_type(x, scales)
    scales = scales.to(work_dtype)
    zeros = zeros.to(work_dtype)
    # Normalize every candidate's residuals by one per-row power of two before
    # the power.  The factor is selected from the candidate grid, never from
    # ``x`` alone: a fitted residual is a fraction of the row's step, so the
    # powered value stays representable instead of following the row's
    # absolute magnitude to zero for a high ``mse`` or a rescaled row.  The
    # division is exact in every supported dtype, so a zero error stays zero
    # and equal candidates stay equal.
    budget = MSEConfig.resolve_grid_budget_bytes(grid_budget, dev)
    normalizer = _mse_normalizer(
        scales,
        max_scratch_bytes=_mse_normalizer_scratch_bytes(budget),
    ).unsqueeze(-1)
    # The affine path needs only the ``q`` workspace; trits additionally
    # hold two f32 dequant masks while forming the output.
    elem_size = torch.empty((), dtype=work_dtype).element_size()
    bytes_per_elem = (
        elem_size
        if maxq_value >= 0
        else 2 * torch.tensor(0.0).element_size() + max(elem_size, 4)
    )

    # Per-chunk workspace cap in bytes. On GPU a large chunk amortizes the
    # per-candidate launch storm and feeds the wide memory bus; on CPU the same
    # footprint only evicts the L3-resident working set the sequential loop
    # enjoyed, so ``None`` resolves to a small CPU default.
    chunk = max(
        1, min(n_candidates, budget // max(bytes_per_elem * rows * cols, 1))
    )

    # ``x`` can be a transposed view (activation find_params reshapes 2-D/3-D
    # inputs with ``.t()``).  The sequential code's ``quantize`` output then
    # inherited that column-major physical order, and its ``torch.sum(q, 1)``
    # accumulated in that order.  Keep the workspace in the same physical
    # order so the reduction walks memory identically: a 1-ULP different sum
    # would flip strict-``<`` ties and change candidate selection.
    col_major = 0 < x.stride(0) < x.stride(1)
    scorer = None
    if (
        iterative and dev.type == "cuda" and torch.version.hip is None
        and rows > 0 and cols == 128 and x.stride(1) == 1 and x.stride(0) >= cols
        and mse == 2 and not groupwise and maxq_value in (7, 15)
        and x.dtype == work_dtype == torch.float32
        and (column_weights is None or (
            column_weights.shape == (cols,) and column_weights.dtype == work_dtype
        ))
    ):
        from .gptq_cuda import iterative_residuals_op

        scorer = iterative_residuals_op()
    if scorer is not None:
        # Bound transient storage while keeping the eager sum and tie order.
        chunk = min(chunk, max(1, (16 << 20) // (rows * cols * elem_size)))
        if column_weights is not None:
            column_weights = column_weights.contiguous()
    elif col_major:
        q_phys = torch.empty((chunk, cols, rows), dtype=work_dtype, device=dev)
        q_buf = q_phys.transpose(1, 2)  # logical (n, rows, cols)
    else:
        q_phys = torch.empty((chunk, rows, cols), dtype=work_dtype, device=dev)
        q_buf = q_phys
    best = torch.full([rows], float("inf"), device=dev)
    xr = x.unsqueeze(0)
    for start in range(0, n_candidates, chunk):
        n = min(chunk, n_candidates - start)
        sc = scales[start:start + n]
        zc = zeros[start:start + n]
        q = q_buf[:n] if scorer is None else None

        if maxq_value < 0:
            # ``quantize`` bypasses the zero-scale guard for ``maxq < 0``;
            # keep the same mask -> dequant -> error order for trits.
            s3, z3 = sc.unsqueeze(-1), zc.unsqueeze(-1)
            q.copy_((xr > s3 / 2).float() * s3 + (xr < z3 / 2).float() * z3)
        else:
            if guard_zero_scale:
                # Selection must store the raw candidates, so keep ``sc``/``zc``
                # untouched and only guard the tensors the division reads.
                safe_scale, safe_zero = _replace_zero_scale(sc, zc)
            else:
                safe_scale, safe_zero = sc, zc
            s3, z3 = safe_scale.unsqueeze(-1), safe_zero.unsqueeze(-1)
            lo, hi = _finite_code_bounds(
                safe_scale, safe_zero, maxq_value, groupwise, value_limit
            )
            if scorer is not None:
                q = scorer(
                    x, safe_scale.contiguous(), safe_zero.contiguous(), normalizer.contiguous(),
                    column_weights, lo, hi, maxq_value,
                )
            else:
                torch.div(xr, s3, out=q)
                q.round_()
                if groupwise:
                    lo = -maxq_value if lo is None else lo.unsqueeze(-1)
                    hi = maxq_value if hi is None else hi.unsqueeze(-1)
                    q.clamp_(lo, hi)
                    q.mul_(s3)
                else:
                    # Same op order as ``quantize``: +zero, clamp, -zero, *scale.
                    lo = 0 if lo is None else lo.unsqueeze(-1)
                    hi = maxq_value if hi is None else hi.unsqueeze(-1)
                    q.add_(z3).clamp_(lo, hi).sub_(z3).mul_(s3)
        if scorer is None:
            q.sub_(xr)
            q.abs_()
            q.div_(normalizer)
            q.pow_(mse)
            if column_weights is not None:
                q.mul_(column_weights)
        err = (
            q_phys[:n].sum(dim=1)
            if col_major
            else q.reshape(n * rows, cols).sum(dim=1).reshape(n, rows)
        )

        # NaN objectives could never satisfy the sequential ``err < best``;
        # pin them to +inf so ``argmin`` cannot select them either.
        err = torch.where(
            torch.isnan(err), torch.full_like(err, float("inf")), err
        )
        idx = err.argmin(dim=0)  # first minimum == sequential tie order
        chunk_best = err.gather(0, idx.unsqueeze(0)).squeeze(0)
        better = chunk_best < best  # strict across chunks
        scale = torch.where(
            better, sc.gather(0, idx.unsqueeze(0)).squeeze(0), scale
        )
        zero = torch.where(
            better, zc.gather(0, idx.unsqueeze(0)).squeeze(0), zero
        )
        best = torch.where(better, chunk_best, best)

    return scale, zero


def _adjacent_zero_point(
    xmin: torch.Tensor,
    scale: torch.Tensor,
    primary: torch.Tensor,
    *,
    maxq: int,
) -> torch.Tensor:
    """Return the other integer neighboring the ideal affine zero point."""

    ideal = -xmin / scale
    lower = torch.floor(ideal).clamp_(0, maxq)
    upper = torch.ceil(ideal).clamp_(0, maxq)
    return torch.where(primary == lower, upper, lower)


@lru_cache(maxsize=64)
def _shrink_grid_factors(
    steps: int,
    grid: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Return the cached ``1 - i / grid`` shrink factors on ``device``.

    The factors depend only on the candidate count, grid and dtype, so building
    them from a Python list on every fit repeated a synchronous host-to-device
    copy for every group. The returned tensor is read-only for callers.
    """

    with torch.inference_mode(False):
        return torch.tensor(
            [1 - i / grid for i in range(steps)],
            dtype=dtype,
            device=device,
        ).unsqueeze(1)


def _mse_shrink_candidates(
    xmin: torch.Tensor,
    xmax: torch.Tensor,
    *,
    maxq,
    maxq_value: int,
    grid: int,
    maxshrink: float,
    groupwise: bool,
    sym: bool,
    zero: torch.Tensor,
    scale_min: float | torch.Tensor | None = None,
    search_adjacent: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Build the ``(scale, zero)`` candidates of the shrink-grid search.

    Shared by ``Quantizer._mse_shrink_grid`` and the OSTQuant training fake
    quantizer, so the grid the transformations are trained against is the one
    the GPTQ solve later fits.  ``xmin``/``xmax`` are the fitted lane ranges,
    ``zero`` the current symmetric zero point, and ``maxq`` the affine divisor
    (a tensor in ``Quantizer`` to preserve its exact arithmetic).
    """

    rows = xmin.shape[0]
    steps = int(maxshrink * grid)
    if steps <= 0:
        return None

    dev = xmin.device
    # ``1 - i/grid`` in host float, rounded to ``xmin``'s dtype, reproduces
    # the values the per-step loop got from ``p * xmin``.
    p = _shrink_grid_factors(steps, grid, xmin.dtype, dev)
    xmin1 = p * xmin.unsqueeze(0)
    xmax1 = p * xmax.unsqueeze(0)
    if maxq_value < 0:
        # ``configure(trits=True)`` stores the two ternary levels in
        # ``scale``/``zero`` and uses ``maxq == -1`` as a sentinel, not an
        # affine divisor: the ``(xmax - xmin) / maxq`` grid would be negative
        # and meaningless. The candidate endpoints are the shrunk extrema, and
        # the unshrunk ``(xmax, xmin)`` stay the incumbent (#5601).
        scale1 = xmax1
        zero1 = xmin1
    else:
        scale1 = xmax1 / maxq if groupwise else _affine_scale(xmin1, xmax1, maxq)
        # Evaluate the same representable scales that will be packed. Flooring
        # only the initial/final winner would select against a different grid,
        # and asymmetric zero points must be computed from the bounded scale.
        if scale_min is not None:
            scale1 = _floor_scale_for_storage(scale1, scale_min)
        if sym:
            zero1 = zero.unsqueeze(0).expand(steps, rows)
        else:
            zero1 = torch.round(-xmin1 / scale1)

    # Step-major order -- (i=0,z0), (i=0,z1), (i=1,z0), ... -- preserves the
    # sequential candidate order, so the first-minimum ``argmin`` picks the
    # same winner the sequential strict ``<`` updates did.
    if search_adjacent:
        alternate_zero = _adjacent_zero_point(
            xmin1,
            scale1,
            zero1,
            maxq=maxq_value,
        )
        scales = scale1.repeat_interleave(2, dim=0)
        zeros = torch.stack((zero1, alternate_zero), dim=1).reshape(2 * steps, rows)
    else:
        scales, zeros = scale1, zero1
    return scales, zeros


@dataclass(frozen=True)
class WeightGrid:
    """One group's fitted grid: scale, zero and the inclusive code range.

    A fit owns all four together. Consumers of the codes - the fused kernel
    through ``_fused_code_bounds`` and the packers through the replay weight -
    must use the range selected with *this* scale and zero, not one recomputed
    from a quantizer that may have advanced since.
    """

    scale: torch.Tensor
    zero: torch.Tensor
    code_lo: Optional[torch.Tensor]
    code_hi: Optional[torch.Tensor]

    @property
    def bounded(self) -> bool:
        return self.code_lo is not None and self.code_hi is not None


@dataclass(slots=True)
class _PreparedGrid:
    scale: torch.Tensor
    zero: torch.Tensor
    scale_version: int
    zero_version: int
    sanitized: tuple[torch.Tensor, torch.Tensor] | None = None


class Quantizer(nn.Module):
    def __init__(self, qcfg: BaseQuantizeConfig, shape=1, name: str=None):
        super(Quantizer, self).__init__()

        self.qcfg = qcfg
        self.register_buffer("maxq", torch.tensor(0))
        # Host mirror of the ``maxq`` buffer.  ``configure()`` is the only writer
        # of ``maxq``, so the mirror cannot drift, and reading the bound as a
        # Python int keeps the block loop free of device-to-host synchronizes.
        self._maxq_value = 0
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))
        # Inclusive integer code range of the grid last fitted by
        # ``find_params``, derived from the fitted ``scale``/``zero``. ``None``
        # means the grid's natural range. Non-persistent buffers so they follow
        # ``scale``/``zero`` through ``.to()``/``.cuda()`` while staying out of
        # the checkpoint: they mirror the fitted grid, they are not new state.
        self.register_buffer("code_lo", None, persistent=False)
        self.register_buffer("code_hi", None, persistent=False)
        # Bound from the most recent fit, used to refresh the grid's code range.
        self._value_limit = None
        self._prepared_grid_cache: _PreparedGrid | None = None

        self.name=name

    def requires_groupwise_processing(self) -> bool:
        return False

    def _search_adjacent_zero_points(self) -> bool:
        """Return whether range search should optimize the 2-bit affine orientation."""

        return (
            self._maxq_value == 3
            and not self.qcfg.sym
            and not self.requires_groupwise_processing()
        )

    # FIXME, optimum shouldn't call this directly, it should call hf_configure
    def configure(
        self,
        perchannel=False,
        grid=MSE_SHRINK_GRID,
        maxshrink=MSE_SHRINK_MAXSHRINK,
        trits=False,
        bits: int | str | None = None, # for hf compat
        sym: bool | None = None, # for hf compat
    ):
        if self.name == HF_OPTIMUM:
            if bits is not None:
                self.qcfg.bits = _normalize_quant_bits(bits, format_value=resolve_quant_format(self.qcfg.format, self.qcfg.method))
            if sym is not None:
                self.qcfg.sym = sym

        if self.requires_groupwise_processing():
            self.maxq = torch.tensor(2 ** (self.qcfg.bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2 ** self.qcfg.bits - 1)

        self.perchannel = perchannel
        self.grid = grid
        self.maxshrink = maxshrink
        if trits:
            self.maxq = torch.tensor(-1)
        self._maxq_value = int(self.maxq)

    def fit_weight(
        self,
        x: torch.Tensor,
        limits: "FitLimits",
        energy: Optional[torch.Tensor] = None,
    ) -> "WeightGrid":
        """Fit a weight grid inside ``limits``; the only weight-fit entry.

        A caller that cannot name the dtype its reconstruction narrows to
        cannot know the admissible code range, and the unconstrained grid can
        narrow to ``inf`` (#6001, #6012, #6020). Activation fits keep using
        ``find_params(weight=False)``.

        ``scale_floor`` and ``max_abs_value`` are normalized to the fitted lane
        axis here, so a per-row smoothing factor cannot broadcast the floor
        against every row.

        ``energy`` is the calibration input energy (the Hessian diagonal) of
        each column of ``x``, in the same column order. A solver that has it
        passes it so the scale search minimizes the error of the layer's
        output instead of the error of the weight; see
        ``MSEConfig.search_exponent``.
        """

        if not isinstance(limits, FitLimits):
            raise TypeError(
                "Quantizer.fit_weight() requires FitLimits, got "
                f"`{type(limits).__name__}`; use FitLimits.for_module(module) or "
                "FitLimits.for_dtype(dtype) so the grid cannot exceed the replay dtype."
            )
        self.find_params(
            x,
            weight=True,
            scale_min=_lane_aligned(limits.scale_floor),
            value_limit=_lane_aligned(limits.max_abs_value),
            energy=energy,
        )
        grid = WeightGrid(
            scale=self.scale,
            zero=self.zero,
            code_lo=self.code_lo,
            code_hi=self.code_hi,
        )
        # The fused consumer reads the bounds of the group it just fitted; keep
        # them with the quantizer that produced them instead of re-deriving them.
        self._last_grid = grid
        return grid

    def _mse_strength(self, has_energy: bool = False) -> float:
        """The shrink-search exponent for this fit, or ``0.0`` when it is off."""

        return mse_search_exponent(self.qcfg, has_energy)

    def _search_column_weights(
        self, energy: Optional[torch.Tensor], x: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Return ``energy`` as search weights, or ``None`` for a plain search.

        Dividing by the group's largest value keeps the products inside the
        range the objective was normalized to, whatever the calibration scale.
        It is one constant for every candidate, so it cannot change the winner.
        A group with no energy at all scores every candidate as zero and keeps
        the first one, which is the full range.
        """

        if energy is None:
            return None
        energy = energy.to(device=x.device, dtype=torch.float32)
        return energy / energy.amax().clamp_min(torch.finfo(torch.float32).tiny)

    def _mlx_grid_fit_supported(
        self, x: torch.Tensor, weight: bool, has_energy: bool = False
    ) -> bool:
        """Whether the fused Metal grid fit reproduces the torch sequence.

        Only the weight path is fused: activation fits transpose the input and
        reshape the result differently, and they are not the dispatch-bound
        case this exists for.
        """

        if not weight or not self.perchannel or self._maxq_value <= 0:
            return False
        # The kernel reproduces the plain grid; the MSE shrink is a separate
        # search over candidate scales that ``find_params`` would skip on the
        # early return below, silently ignoring an ``mse`` config.
        if self._mse_strength(has_energy) > 0.0:
            return False
        if x.dim() != 2 or x.dtype is not torch.float32 or x.device.type != "mps":
            return False
        if x.numel() < _MLX_GRID_FIT_MIN_ELEMENTS or x.shape[1] > 1024:
            return False
        from .mlx_grid_fit import grid_fit_available

        return grid_fit_available()

    def _fit_grid_mlx(self, x: torch.Tensor, scale_min, value_limit) -> None:
        """Fit ``scale``/``zero``/``code_lo``/``code_hi`` with the Metal kernel."""

        from .mlx_grid_fit import fit_grid_mlx

        scale, zero, code_lo, code_hi = fit_grid_mlx(
            x,
            scale_min=scale_min,
            value_limit=value_limit,
            maxq=self._maxq_value,
            sym=bool(self.qcfg.sym),
            groupwise=self.requires_groupwise_processing(),
        )
        self.scale = scale
        self.zero = zero
        self.code_lo = code_lo
        self.code_hi = code_hi

    def find_params(
        self,
        x,
        weight=False,
        *,
        scale_min: float | torch.Tensor = SCALE_STORAGE_FLOOR,
        value_limit: float | torch.Tensor | None = None,
        energy: Optional[torch.Tensor] = None,
    ):
        """Fit ranges; ``scale_min`` is a weight bound in the input's domain.

        A smoother that later restores a per-row factor must divide the FP16
        storage floor by that factor and pass the resulting row vector here.
        Activation ranges and ternary endpoints do not use this weight bound.

        ``value_limit`` is the finite magnitude the caller narrows the
        reconstruction to, also in the post-restore domain. It bounds the
        fitted grid's codes so no reconstruction leaves the source dtype's
        finite range; leave it ``None`` for callers that keep the FP32
        reconstruction.

        ``energy`` weights the shrink search by input column; see
        :meth:`fit_weight`. A per-tensor grid flattens its columns away and an
        activation has none, so only per-channel weight fits accept it.
        """
        if energy is not None and not (weight and self.perchannel):
            raise ValueError(
                "Quantizer.find_params(): `energy` needs a per-channel weight fit."
            )
        self._value_limit = value_limit
        # A refit rewrites ``scale``/``zero``, and the shrink paths do it in
        # place, so drop the prepared grid here instead of relying on the
        # buffer ids or version counters changing.
        self._prepared_grid_cache = None

        dev = x.device
        if self.maxq.device != dev:
            self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel:
            if weight:
                x = x.flatten(1)
            else:
                if len(shape) == 4:
                    x = x.permute([1, 0, 2, 3])
                    x = x.flatten(1)
                if len(shape) == 3:
                    x = x.reshape((-1, shape[-1])).t()
                if len(shape) == 2:
                    x = x.t()
        else:
            x = x.flatten().unsqueeze(0)

        if not mse_uses_input_energy(self.qcfg):
            energy = None
        if energy is not None and energy.shape != (x.shape[1],):
            raise ValueError(
                "Quantizer.find_params(): `energy` must hold one value per fitted "
                f"column, got {tuple(energy.shape)} for {x.shape[1]} columns."
            )

        if self._mlx_grid_fit_supported(x, weight, energy is not None):
            self._fit_grid_mlx(x, scale_min, value_limit)
            shape = [-1] + [1] * (len(shape) - 1)
            self.scale = self.scale.reshape(shape)
            self.zero = self.zero.reshape(shape)
            if self.code_lo is not None:
                self.code_lo = self.code_lo.reshape(shape)
                self.code_hi = self.code_hi.reshape(shape)
            self._finish_grid_fit()
            return

        # ``aminmax`` returns both extremes from a single reduction pass; the
        # separate ``min(dim=1)``/``max(dim=1)`` pair also materializes the
        # arg-min/arg-max indices that the range search never consumes.
        xmin_raw, xmax_raw = torch.aminmax(x, dim=1)
        # A float32 zero template widens half-precision reductions before the
        # clamp, matching the promotion the range math has always used.
        if xmin_raw.dtype not in (torch.float32, torch.float64):
            xmin_raw = xmin_raw.to(torch.float32)
            xmax_raw = xmax_raw.to(torch.float32)
        xmin_raw.clamp_(max=0)
        xmax_raw.clamp_(min=0)
        xmin = xmin_raw
        xmax = xmax_raw

        if self.qcfg.sym:
            # A symmetric grid stores the fixed zero point ``(maxq + 1) // 2``,
            # so the fitted range has to be centered on zero as well.  Mirroring
            # only the ``xmin < 0`` lanes left every non-negative group fitted
            # as ``[0, max]`` against that midpoint, which saturates the positive
            # half of the grid at ``(maxq - zero) / maxq`` of the true maximum
            # (7/15 for INT4).  ``xmax >= |xmin|`` already holds, so negating it
            # unconditionally is the zero-centered range for every group.
            xmax = torch.maximum(torch.abs(xmin), xmax)
            xmin = -xmax
        # Empty groups (all-zero ranges) get the +-1 sentinel so the scale below
        # stays finite.  ``both_zero`` selects the same lanes as the previous
        # pair of masked writes without a device-to-host synchronization.
        # In the symmetric path ``xmax >= |xmin|``, so a zero ``xmax`` already
        # proves the whole range is zero.  The non-symmetric path needs both
        # comparisons because an all-negative group has ``xmax == 0``.
        both_zero = xmax == 0 if self.qcfg.sym else (xmin == 0) & (xmax == 0)
        xmin = torch.where(both_zero, -1.0, xmin)
        xmax = torch.where(both_zero, 1.0, xmax)

        if self._maxq_value < 0:
            self.scale = xmax
            self.zero = xmin
        else:
            if self.requires_groupwise_processing():
                self.scale = xmax / self.maxq
                # Only weight scales are persisted in the FP16 checkpoint
                # layout; activation scales keep their natural magnitude.
                if weight:
                    self.scale = _floor_scale_for_storage(self.scale, scale_min)
                self.zero = torch.zeros_like(self.scale)
            else:
                self.scale = _affine_scale(xmin, xmax, self.maxq)
                if weight:
                    self.scale = _floor_scale_for_storage(self.scale, scale_min)
                if self.qcfg.sym:
                    # ``maxq`` is odd here, so the host-side half is exact.
                    self.zero = torch.full_like(self.scale, (self._maxq_value + 1) / 2)
                else:
                    self.zero = torch.round(-xmin / self.scale)

        mse = self._mse_strength(energy is not None)
        if mse > 0.0:
            self._mse_shrink_grid(
                x, xmin, xmax, mse,
                column_weights=self._search_column_weights(energy, x),
                scale_min=scale_min if weight and self._maxq_value >= 0 else None,
                value_limit=value_limit,
            )
        self.code_lo, self.code_hi = _finite_code_bounds(
            self.scale,
            self.zero,
            self._maxq_value,
            self.requires_groupwise_processing(),
            value_limit,
        )
        if not self.perchannel:
            if weight:
                tmp = shape[0]
            else:
                tmp = shape[1] if len(shape) != 3 else shape[2]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)
            if self.code_lo is not None:
                self.code_lo = self.code_lo.repeat(tmp)
                self.code_hi = self.code_hi.repeat(tmp)

        if weight:
            shape = [-1] + [1] * (len(shape) - 1)
            self.scale = self.scale.reshape(shape)
            self.zero = self.zero.reshape(shape)
            if self.code_lo is not None:
                self.code_lo = self.code_lo.reshape(shape)
                self.code_hi = self.code_hi.reshape(shape)
            self._finish_grid_fit()
            return
        if len(shape) == 4:
            self.scale = self.scale.reshape((1, -1, 1, 1))
            self.zero = self.zero.reshape((1, -1, 1, 1))
            if self.code_lo is not None:
                self.code_lo = self.code_lo.reshape((1, -1, 1, 1))
                self.code_hi = self.code_hi.reshape((1, -1, 1, 1))
        if len(shape) == 3:
            self.scale = self.scale.reshape((1, 1, -1))
            self.zero = self.zero.reshape((1, 1, -1))
            if self.code_lo is not None:
                self.code_lo = self.code_lo.reshape((1, 1, -1))
                self.code_hi = self.code_hi.reshape((1, 1, -1))
        if len(shape) == 2:
            self.scale = self.scale.unsqueeze(0)
            self.zero = self.zero.unsqueeze(0)
            if self.code_lo is not None:
                self.code_lo = self.code_lo.unsqueeze(0)
                self.code_hi = self.code_hi.unsqueeze(0)
        self._finish_grid_fit()

    def _mse_shrink_grid(
        self,
        x: torch.Tensor,
        xmin: torch.Tensor,
        xmax: torch.Tensor,
        mse: float,
        *,
        scale_min: float | torch.Tensor | None,
        value_limit: float | torch.Tensor | None = None,
        column_weights: torch.Tensor | None = None,
    ) -> None:
        """Evaluate every shrink-grid candidate's scale/zero and keep the winners.

        The per-step loop previously launched a dozen small kernels for each of
        the ``maxshrink * grid`` candidates (times two when the 2-bit adjacent
        zero point is searched).  Batching the grid collapses that into a few
        large ops per chunk.  Candidate order, objective values, and the
        first-minimum tie break are identical to evaluating the candidates one
        at a time, so the selected ``scale``/``zero`` are bitwise-equal to the
        sequential loop's result.
        """
        groupwise = self.requires_groupwise_processing()
        search_adjacent = self._search_adjacent_zero_points()
        candidates = _mse_shrink_candidates(
            xmin,
            xmax,
            maxq=self.maxq,
            maxq_value=self._maxq_value,
            grid=self.grid,
            maxshrink=self.maxshrink,
            groupwise=groupwise,
            sym=self.qcfg.sym,
            zero=self.zero,
            scale_min=scale_min,
            search_adjacent=search_adjacent,
        )
        if candidates is None:
            return
        scales, zeros = candidates

        mse_cfg = getattr(self.qcfg, "mse", None)
        self.scale, self.zero = _mse_shrink_grid(
            x,
            scales,
            zeros,
            mse,
            maxq_value=self._maxq_value,
            groupwise=groupwise,
            guard_zero_scale=True,
            scale=self.scale,
            zero=self.zero,
            value_limit=value_limit,
            grid_budget=mse_cfg.grid_budget if isinstance(mse_cfg, MSEConfig) else None,
            column_weights=column_weights,
            iterative=getattr(self.qcfg, "iterative", None) is not None,
        )

    def quantize(self, x):
        # ``maxq`` is a device tensor, so passing it into the elementwise helper
        # would make its ``maxq < 0`` branch and clamp bounds read the scalar back
        # to the host on every block.  ``_maxq_value`` mirrors it exactly.
        if self._maxq_value < 0:
            return quantize(
                x,
                self.scale,
                self.zero,
                self._maxq_value,
                self.requires_groupwise_processing(),
                code_lo=self.code_lo,
                code_hi=self.code_hi,
            )
        scale, zero = self._prepared_grid()
        return quantize_prepared(
            x,
            scale,
            zero,
            self._maxq_value,
            self.requires_groupwise_processing(),
            code_lo=self.code_lo,
            code_hi=self.code_hi,
        )

    def _prepared_grid(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reuse the sanitized grid while both fitted buffers are current."""

        scale, zero = self.scale, self.zero
        scale_version = _tensor_version(scale)
        zero_version = _tensor_version(zero)
        cached = self._prepared_grid_cache
        if (
            cached is not None
            and cached.scale is scale
            and cached.zero is zero
            and cached.scale_version == scale_version
            and cached.zero_version == zero_version
        ):
            if cached.sanitized is None:
                cached.sanitized = _replace_zero_scale(scale, zero)
            return cached.sanitized

        sanitized = _replace_zero_scale(scale, zero)
        # Finite code bounds are derived from the same grid. Keeping the old
        # bounds after an edit can admit values that overflow the replay dtype.
        if self._value_limit is not None:
            self._refresh_code_bounds(*sanitized)
        self._prepared_grid_cache = (
            _PreparedGrid(scale, zero, scale_version, zero_version, sanitized)
            if scale_version is not None and zero_version is not None
            else None
        )
        return sanitized

    def _finish_grid_fit(self) -> None:
        """Keep the per-column cache usable for grids fitted in inference mode."""

        if self._maxq_value < 0:
            return
        inference_scale = self.scale.is_inference()
        inference_zero = self.zero.is_inference()
        if inference_scale or inference_zero:
            with torch.inference_mode(False):
                if inference_scale:
                    self.scale = self.scale.clone()
                if inference_zero:
                    self.zero = self.zero.clone()
        self._remember_fitted_grid()

    def _remember_fitted_grid(self) -> None:
        # The fitted bounds already match these buffers. Delay sanitization
        # until the eager path actually needs it.
        if self._value_limit is not None:
            scale_version = _tensor_version(self.scale)
            zero_version = _tensor_version(self.zero)
            if scale_version is not None and zero_version is not None:
                self._prepared_grid_cache = _PreparedGrid(
                    self.scale, self.zero, scale_version, zero_version
                )

    def _refresh_code_bounds(self, scale: torch.Tensor, zero: torch.Tensor) -> None:
        self.code_lo, self.code_hi = _finite_code_bounds(
            scale,
            zero,
            self._maxq_value,
            self.requires_groupwise_processing(),
            self._value_limit,
        )
        if getattr(self, "_last_grid", None) is not None:
            self._last_grid = WeightGrid(self.scale, self.zero, self.code_lo, self.code_hi)

    def __getstate__(self):
        # A deep copy can reset the copied tensors' versions to those of a
        # stale cache entry. Prepared grids are transient, including on copy.
        state = super().__getstate__()
        state["_prepared_grid_cache"] = None
        return state

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Loading publishes a new grid, including its derived code range.
        self._prepared_grid_cache = None
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        # The bounds mirror the loaded grid; re-derive them instead of keeping
        # the destination's bounds from its previous weights.
        self._maxq_value = int(self.maxq)
        if self._value_limit is not None and self._maxq_value >= 0:
            # Derive bounds from the same repaired lanes used for rounding.
            # Keep assigned buffers intact, including versionless tensors.
            self._prepared_grid()
        else:
            self._refresh_code_bounds(self.scale, self.zero)

    # def enabled(self):
    #     return self.maxq > 0

    # def ready(self):
    # return torch.all(self.scale != 0)

class QQQQuantizer(Quantizer):
    def requires_groupwise_processing(self) -> bool:
        return self.qcfg.group_size == -1 and self.qcfg.sym

__all__ = ["Quantizer"]
