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

import math
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral
from typing import TYPE_CHECKING, Optional

import torch

from gptqmodel_torch.conv1d import is_conv1d
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..utils.logger import setup_logger
from ..utils.torch_linalg import cholesky_upper
from ._gram import GramCapture


if TYPE_CHECKING:
    from .gptq import SharedHessianFactorCache


log = setup_logger()


NVFP4_BLOCK = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
# The paper's tensor-wide scale is gamma = 448 * 6 / amax. NVFP4 stores
# its inverse, amax / 2688.
NVFP4_GLOBAL_DIVISOR = E4M3_MAX * E2M1_MAX
# Smallest multiplier whose minimum E4M3 scale (2**-9) is still nonzero
# in FP32 (2**-149).
_MIN_GLOBAL_SCALE = 2.0**-140

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Midpoints between adjacent E2M1 magnitudes.
_E2M1_MIDPOINT_VALUES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Exact-midpoint ties select the even encoded mantissa (codes 0, 2, 4, 6).
_E2M1_TIE_CODES = (0, 2, 2, 4, 4, 6, 6)
_DEFAULT_HALF_WINDOW = 4
# The E4M3 positive grid has 126 points.  A half-window of 32 expands a group
# to at most ``2 * 32 + 2 = 66`` candidates (the incoming scale plus a
# 65-point window), which caps the transient ``rows x candidates x 16`` replay
# tensor.  ``NVFP4Config`` enforces the same bound for configured runs; the
# public solver entry points validate it too because they can be called
# directly.
NVFP4_MAX_HALF_WINDOW = 32
_DEFAULT_ITERATIONS = 3
_DEFAULT_DAMP_PERCENT = 0.01
_SCORE_FLOOR = 1e-30
_RTN_MIN_TILE_ROWS = 256
_RTN_TARGET_TILE_ELEMENTS = 256 * 4096
# Bounded transient planes for the GPTQ solver's scale initialization and
# packed-code pass.  The weight/output plane is reused in place; these two
# budgets bound the extra scratch that scales with the projection size.
_SCALE_TILE_ELEMENTS = 4 * 1024 * 1024
_SCALE_CODE_TILE_ELEMENTS = 256 * 1024
_CODE_TILE_ELEMENTS = 1024 * 1024
_FEEDBACK_TILE_ELEMENTS = 8 * 1024 * 1024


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
class NVFP4PackedWeights:
    """The tensors required to pack an NVFP4 kernel."""

    packed: torch.Tensor
    scale_codes: torch.Tensor
    global_scale: torch.Tensor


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


@lru_cache(maxsize=None)
def _e2m1_levels(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Read-only E2M1 level table, cached per device and dtype.

    ``x.new_tensor(_E2M1_LEVELS)`` issues a synchronous host-to-device copy.
    The GPTQ column loop and the Schur candidate replay call it thousands of
    times per layer, so that copy dominated their runtime.  The table is a
    format codebook: it is constant and never written.
    """

    return torch.tensor(_E2M1_LEVELS, dtype=dtype, device=device)


@lru_cache(maxsize=None)
def _e2m1_thresholds(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Read-only E2M1 bucket lower bounds, cached per device and dtype.

    A tie that rounds down keeps the midpoint in the lower bucket, so the
    upper bucket starts at the next representable value.  A tie that rounds
    up starts the upper bucket at the midpoint itself.  ``searchsorted(...,
    right=True)`` then selects the E2M1 magnitude index directly without a
    midpoint gather, comparison, and tie-code gather.
    """

    midpoints = torch.tensor(_E2M1_MIDPOINT_VALUES, dtype=dtype)
    round_down = torch.tensor(
        [tie == index for index, tie in enumerate(_E2M1_TIE_CODES)],
        dtype=torch.bool,
    )
    thresholds = torch.where(
        round_down,
        torch.nextafter(midpoints, torch.full_like(midpoints, float("inf"))),
        midpoints,
    )
    return thresholds.to(device=device)


@lru_cache(maxsize=None)
def _e4m3_grid(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Read-only E4M3 scale grid, cached per device and dtype."""

    return torch.tensor(_e4m3_positive_values_cpu(), dtype=dtype, device=device)


def e4m3_positive_values(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the sorted 126-point E4M3 scale grid (read-only)."""

    target = torch.device("cpu") if device is None else torch.device(device)
    return _e4m3_grid(target, dtype)


def _e2m1_index_finite(
    x: torch.Tensor, *, out_int32: bool = False, magnitude_out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """E2M1 magnitude index for finite inputs.

    ``_e2m1_thresholds`` encodes the round-to-nearest-even ties, so one
    bucket lookup replaces the midpoint gather, comparison, and tie-code
    gather.  Saturating magnitudes beyond six map to the last bucket without
    a separate clamp.  The public wrapper replaces a NaN index with code zero.
    """

    thresholds = _e2m1_thresholds(x.device, x.dtype)
    magnitude = torch.abs(x, out=magnitude_out)
    return torch.searchsorted(thresholds, magnitude, right=True, out_int32=out_int32)


def _e2m1_index(x: torch.Tensor, *, out_int32: bool = False) -> torch.Tensor:
    """E2M1 magnitude index in ``[0, 7]`` with round-to-nearest-even."""

    index = _e2m1_index_finite(x, out_int32=out_int32)
    # Preserve the legacy interval formulation: NaN selects code zero.
    index.masked_fill_(torch.isnan(x), 0)
    return index


def round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round ``x`` to the E2M1 value set with round-to-nearest-even.

    E2M1 has the magnitudes ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}``.  Values above
    six saturate; the sign is preserved.  The midpoint rule is the standard
    round-to-nearest-even rule on the encoded mantissa, which this interval
    formulation reproduces without native float4 support.
    """

    levels = _e2m1_levels(x.device, x.dtype)
    return torch.copysign(levels[_e2m1_index(x)], x)


def _e2m1_values_finite(x: torch.Tensor) -> torch.Tensor:
    """Round finite ``x`` to its signed E2M1 value without NaN handling."""

    levels = _e2m1_levels(x.device, x.dtype)
    return torch.copysign(levels[_e2m1_index_finite(x)], x)


def _validate_peak(peak: float) -> None:
    if not math.isfinite(peak):
        raise ValueError("NVFP4 global scale requires a finite weight maximum")
    if peak < 0.0:
        raise ValueError("NVFP4 global scale requires a non-negative weight maximum")


def nvfp4_global_scale(amax: torch.Tensor | float) -> torch.Tensor:
    """Return the per-tensor multiplier applied to E4M3 block scales.

    ``amax`` is the largest absolute weight in the tensor and must be finite
    and non-negative.  The returned value is ``amax / (448 * 6)``, floored so
    the smallest block scale stays positive in FP32. A zero tensor uses one.
    """

    if not torch.is_tensor(amax):
        amax = torch.tensor(float(amax), dtype=torch.float32)
    amax = amax.to(torch.float32)
    peak = float(amax)
    _validate_peak(peak)
    if peak == 0.0:
        return torch.ones((), dtype=torch.float32, device=amax.device)
    return (amax / NVFP4_GLOBAL_DIVISOR).clamp_min(_MIN_GLOBAL_SCALE)


@lru_cache(maxsize=1)
def _e4m3_decode_values_cpu() -> tuple[float, ...]:
    """128-entry E4M3 code table indexed by the raw scale code byte.

    Codes 1..126 are the positive finite values and code 0 is the format's
    zero, which a stored block scale clamps to the smallest positive value so
    the block is not erased. Code 127 is the format's NaN and stays NaN. This
    is a positive-scale table, so the sign-bit codes 128..255 also decode to
    NaN instead of clamping onto the largest finite scale.
    """

    positive = _e4m3_positive_values_cpu()
    return (positive[0],) + positive + (float("nan"),)


@lru_cache(maxsize=None)
def _e4m3_decode_table(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Read-only 128-entry E4M3 decode table, cached per device and dtype."""

    return torch.tensor(_e4m3_decode_values_cpu(), dtype=dtype, device=device)


def decode_e4m3_codes(codes: torch.Tensor) -> torch.Tensor:
    """Map E4M3 scale code bytes to their positive finite value.

    Codes 1..126 decode to the positive finite grid. Code 0 is the format's
    zero and is clamped to the smallest positive scale: a stored zero block
    scale would erase the block. Code 127 is the format's NaN and decodes to
    NaN; the sign-bit codes above it are not positive block scales and also
    decode to NaN instead of clamping onto 448.
    """

    table = _e4m3_decode_table(codes.device, torch.float32)
    index = codes.to(torch.int64).clamp(0, table.numel() - 1)
    return table[index]


def _finite_e4m3_scale_inputs(
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    operation: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast E4M3 scale inputs to float32 and reject values without a code."""

    scale = scale.to(torch.float32)
    if not bool(torch.isfinite(scale).all()):
        raise ValueError(f"NVFP4 E4M3 {operation} requires finite scales")
    if bool((scale < 0).any()):
        raise ValueError(f"NVFP4 E4M3 {operation} requires non-negative scales")
    global_scale = global_scale.to(device=scale.device, dtype=torch.float32)
    if not bool(torch.isfinite(global_scale).all()):
        raise ValueError(f"NVFP4 E4M3 {operation} requires a finite global scale")
    if not bool((global_scale > 0).all()):
        raise ValueError(f"NVFP4 E4M3 {operation} requires a positive global scale")
    # A subnormal global scale can round the first grid entries to zero.
    # Adjacent E4M3 values differ by at most a factor of two, so the first
    # nonzero entry is then the smallest FP32 subnormal. Start the search
    # there for zero requests to keep the selected block scale positive.
    return scale.clamp_min(2.0**-149), global_scale


def encode_e4m3_codes(scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Map effective scales to the nearest E4M3 code with a positive scale.

    Scales must be finite and non-negative, and ``global_scale`` must be
    finite and positive. Zero maps to the smallest positive effective scale.
    """

    scale, global_scale = _finite_e4m3_scale_inputs(scale, global_scale, "encoding")
    grid = e4m3_positive_values(device=scale.device) * global_scale
    return _scale_codes_on_grid(scale, grid)


def _e2m1_codes_from_index(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    sign = torch.signbit(values).to(torch.uint8) << 3
    return index.to(torch.uint8) | sign


def e2m1_codes(values: torch.Tensor) -> torch.Tensor:
    """E2M1 encoding of ``values`` already divided by their block scale."""

    return _e2m1_codes_from_index(values, _e2m1_index(values, out_int32=True))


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


@lru_cache(maxsize=None)
def _e2m1_pairs(device: torch.device) -> torch.Tensor:
    """Map each packed byte to its low and high levels, both exact in FP32."""
    levels = _e2m1_levels(device, torch.float32)
    signed = torch.cat((levels, -levels))
    return torch.stack((signed.repeat(16), signed.repeat_interleave(16)), dim=1)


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
    compute_dtype = torch.float64 if target_dtype == torch.float64 else torch.float32
    pairs = _e2m1_pairs(packed.device)
    indices = packed.to(torch.uint8).flatten().to(torch.int32)
    values = pairs.index_select(0, indices)
    del indices
    scale = decode_e4m3_codes(scale_codes).to(compute_dtype) * global_scale.to(compute_dtype)
    blocks = values.to(compute_dtype).view(rows, columns // block_size, block_size)
    del values
    return blocks.mul_(scale.unsqueeze(-1)).reshape(rows, columns).to(target_dtype)


def _nearest_grid_index(
    values: torch.Tensor, grid: torch.Tensor, *, out_int32: bool = False
) -> torch.Tensor:
    """Nearest index in ``grid`` for every element of ``values``."""

    max_index = grid.numel() - 1
    # Flat scale-code tiles can use index_select directly with INT32
    # indices. The positive E4M3 grid contains just 126 entries.
    flat = out_int32 and values.ndim == 1 and values.dtype == grid.dtype
    upper = torch.searchsorted(grid, values.contiguous(), out_int32=out_int32)
    # Derive the predecessor before clamping insertions past the grid.
    # Both endpoints own their storage, so clamp each in place.
    lower = (upper - 1).clamp_(0, max_index)
    upper.clamp_(0, max_index)
    if flat:
        lower_distance = grid.index_select(0, lower).sub_(values).abs_()
        upper_distance = grid.index_select(0, upper).sub_(values).abs_()
    else:
        lower_distance = (values - grid[lower]).abs()
        upper_distance = (grid[upper] - values).abs()
    # Deterministic: ties select the lower (smaller) scale.
    prefer_upper = upper_distance < lower_distance
    del upper_distance, lower_distance
    return torch.where(prefer_upper, upper, lower)


def _scale_codes_on_grid(scales: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return (_nearest_grid_index(scales, grid, out_int32=True) + 1).to(torch.uint8)


def project_e4m3_scale(scale: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    """Project effective scales onto the exportable E4M3 grid.

    Scales must be finite and non-negative, and ``global_scale`` must be
    finite and positive. Zero maps to the smallest positive effective scale.
    """

    scale, global_scale = _finite_e4m3_scale_inputs(scale, global_scale, "projection")
    grid = e4m3_positive_values(device=scale.device) * global_scale
    return grid[_nearest_grid_index(scale, grid)]


def _block_absolute_max(blocks: torch.Tensor) -> torch.Tensor:
    """Per-block absolute maxima with one reduction pass over the weight.

    ``abs().amax(-1)`` is the fastest form on the CPU allocator, while a fused
    ``aminmax`` wins on Metal; both return the same values and neither
    materializes a second full-size absolute copy (#8665).
    """

    if blocks.device.type == "cpu":
        return blocks.abs().amax(-1)
    low, high = blocks.aminmax(dim=-1)
    return torch.maximum(low.abs(), high.abs())


def max_scale_per_block(
    weight: torch.Tensor,
    global_scale: torch.Tensor,
    block_size: int = NVFP4_BLOCK,
    *,
    block_amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """Max-scaled NVFP4 initialization, one scale per output row and block.

    ``block_amax`` optionally carries the per-block absolute maxima when the
    caller already reduced them for the global scale, so the live weight is not
    scanned and materialized as an absolute copy twice (#8665).
    """

    if weight.shape[-1] % block_size:
        raise ValueError(
            f"NVFP4 requires the input width to be divisible by {block_size}, "
            f"got {weight.shape[-1]}."
        )
    rows = weight.shape[0]
    blocks = weight.shape[-1] // block_size
    if block_amax is None:
        amax = weight.detach().to(torch.float32).reshape(rows, blocks, block_size).abs().amax(-1)
    else:
        amax = block_amax.to(torch.float32)
    scale = amax / E2M1_MAX
    return project_e4m3_scale(scale, global_scale)


def _scale_grid_from_peak(
    peak: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the global multiplier and E4M3 grid from a device-side peak."""

    global_scale = torch.where(
        peak == 0,
        1.0,
        (peak / NVFP4_GLOBAL_DIVISOR).clamp_min(_MIN_GLOBAL_SCALE),
    )
    grid = e4m3_positive_values(device=device) * global_scale
    return global_scale, grid


def _initialize_scale_grid(block_amax: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Keep the peak on the device so scale initialization does not synchronize
    # the host. Callers validate the peak alongside their final scalar reads.
    peak = block_amax.amax()
    global_scale, grid = _scale_grid_from_peak(peak, block_amax.device)
    scales = grid[_nearest_grid_index(block_amax / E2M1_MAX, grid)]
    return global_scale, grid, scales, peak


def _tiled_scale_grid(work: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale initialization over bounded row tiles of the FP32 weight.

    ``work`` is already in FP32 and masked.  The peak is reduced over row
    tiles so the per-block maxima plane never covers the whole projection;
    the second pass maps each tile's maxima onto the finished grid.  The
    arithmetic and results are identical to ``_initialize_scale_grid`` on a
    whole-matrix ``block_amax``.
    """

    rows, columns = work.shape
    groups = columns // NVFP4_BLOCK
    tile_rows = max(1, _SCALE_TILE_ELEMENTS // max(1, columns))
    peak = work.new_zeros(())
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile = work[start:stop].reshape(stop - start, groups, NVFP4_BLOCK)
        tile_peak = _block_absolute_max(tile).amax()
        peak = torch.maximum(peak, tile_peak)
    global_scale, grid = _scale_grid_from_peak(peak, work.device)
    scales = torch.empty((rows, groups), dtype=torch.float32, device=work.device)
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile = work[start:stop].reshape(stop - start, groups, NVFP4_BLOCK)
        block_amax = _block_absolute_max(tile)
        scales[start:stop].copy_(grid[_nearest_grid_index(block_amax / E2M1_MAX, grid)])
    return global_scale, grid, scales, peak


def _pack_e2m1_codes_tiled(units: torch.Tensor) -> torch.Tensor:
    """Pack E2M1 codes over bounded row tiles.

    ``e2m1_codes`` builds an int32 ``searchsorted`` result the size of its
    input.  Applying it to row tiles keeps that transient bounded while the
    packed destination is preallocated at the full output size.
    """

    rows, columns = units.shape
    packed = torch.empty((rows, columns // 2), dtype=torch.uint8, device=units.device)
    tile_rows = max(1, _CODE_TILE_ELEMENTS // max(1, columns))
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        packed[start:stop].copy_(pack_e2m1_codes(e2m1_codes(units[start:stop])))
    return packed


def _scale_codes_on_grid_tiled(
    scales: torch.Tensor, grid: torch.Tensor
) -> torch.Tensor:
    """Map block scales to E4M3 codes over bounded flat tiles.

    ``_nearest_grid_index`` materializes two INT32 endpoint planes the
    size of its input.  A tiled pass bounds those planes while writing the
    same ``[rows, groups]`` code bytes.
    """

    flat = scales.reshape(-1)
    codes = torch.empty(flat.numel(), dtype=torch.uint8, device=scales.device)
    for start in range(0, flat.numel(), _SCALE_CODE_TILE_ELEMENTS):
        stop = min(start + _SCALE_CODE_TILE_ELEMENTS, flat.numel())
        codes[start:stop].copy_(_scale_codes_on_grid(flat[start:stop], grid))
    return codes.view(scales.shape)


def _candidate_indices(
    scale: torch.Tensor,
    old_scale: torch.Tensor,
    grid: torch.Tensor,
    half_window: int,
) -> torch.Tensor:
    """The paper's proposal-centered window plus the projected old scale.

    Candidate order is old scale first, then the window in ascending scale
    order.  ``argmin``'s first-minimum rule therefore implements the paper's
    "prefer the old scale, then the smaller scale" tie break.
    """

    center = torch.searchsorted(grid, scale).clamp(0, grid.numel() - 1)
    old_index = _nearest_grid_index(old_scale, grid)
    offsets = torch.arange(-half_window, half_window + 1, device=scale.device)
    window = (center[..., None] + offsets).clamp_(0, grid.numel() - 1)
    return torch.cat((old_index[..., None], window), dim=-1)


def _validate_half_window(half_window: int) -> int:
    """Return ``half_window`` after checking the candidate-window bound.

    The replay tensor and the 16 sequential column steps both scale with
    ``2 * half_window + 2`` candidates, so the bound keeps a direct caller
    from allocating an arbitrarily large transient.  A negative value used to
    fail inside ``torch.arange`` with an unrelated error instead of naming the
    invalid argument.
    """

    if (
        isinstance(half_window, bool)
        or not isinstance(half_window, Integral)
        or not 0 <= half_window <= NVFP4_MAX_HALF_WINDOW
    ):
        raise ValueError(
            f"NVFP4: `half_window` must be an integer between 0 and {NVFP4_MAX_HALF_WINDOW}."
        )
    return int(half_window)


def _pow2_divisor(peak: torch.Tensor) -> torch.Tensor:
    """Return an exact power-of-two divisor at or above each finite peak.

    ``peak`` holds non-negative magnitudes.  A zero, non-finite, or
    unrepresentable peak keeps the unit divisor so callers can still rank the
    candidates they actually produced.
    """

    usable = torch.isfinite(peak) & (peak > 0)
    safe = torch.where(usable, peak, torch.ones_like(peak))
    _, exponent = torch.frexp(safe)
    divisor = torch.exp2(exponent.to(safe.dtype))
    # ``exp2`` overflows for a peak at the dtype's finite maximum; the finite
    # peak itself is then an equally valid divisor.
    divisor = torch.where(torch.isfinite(divisor) & (divisor > 0), divisor, safe)
    return torch.where(usable, divisor, torch.ones_like(divisor))


def schur_replay_group(
    w0: torch.Tensor,
    u_gg: torch.Tensor,
    old_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    s_g: Optional[torch.Tensor] = None,
    grid: Optional[torch.Tensor] = None,
    finite: bool = False,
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
    half_window = _validate_half_window(half_window)

    device = w0.device
    w0 = w0.to(torch.float32)
    round_fn = _e2m1_values_finite if finite else round_e2m1
    u_gg = u_gg.to(device=device, dtype=torch.float32).contiguous()
    old_scale = old_scale.to(device=device, dtype=torch.float32)
    global_scale = global_scale.to(device=device, dtype=torch.float32)

    # S_G = (U_GG^T U_GG)^-1, the conditional curvature after the future is
    # eliminated. U_GG is upper triangular.
    if s_g is None:
        s_g = linalg_dispatch("cholesky_inverse", u_gg, upper=True)
        s_g = (s_g + s_g.transpose(-1, -2)) * 0.5
    else:
        s_g = s_g.to(device=device, dtype=torch.float32)

    # Express the positive-curvature check in normalized units. A purely
    # dimensional scale change must not disable otherwise valid proposals.
    curvature_divisor = _pow2_divisor(s_g.abs().amax())
    normalized_curvature = s_g / curvature_divisor

    # Fixed-code proposal: J iterations from the incoming scale.
    scale = old_scale.clone()
    # Scale each row before its numerator reduction, then restore its units
    # after division. A finite proposed scale can have an FP32-overflowing
    # numerator even when the curvature is already normalized.
    # Keep the divisor an exact power of two even when the next power exceeds FP32.
    proposal_divisor = _pow2_divisor(w0.abs().amax(dim=1)).clamp_max_(2.0**127)
    proposal_target = w0 / proposal_divisor[:, None]
    # Autocast can narrow the FP32 matmul that sets the candidate window.
    with torch.autocast(device.type, enabled=False):
        for _ in range(max(1, int(iterations))):
            codes = round_fn(w0 / scale[:, None])
            weighted = codes @ normalized_curvature
            numerator = (weighted * proposal_target).sum(-1)
            denominator = (weighted * codes).sum(-1)
            updated = (numerator / denominator.clamp_min(_SCORE_FLOOR)) * proposal_divisor
            usable = (
                (denominator > 1e-12)
                & torch.isfinite(updated)
                & (updated > 0.0)
            )
            scale = torch.where(usable, updated, scale)

    if grid is None:
        grid = e4m3_positive_values(device=device) * global_scale
    else:
        grid = grid.to(device=device, dtype=torch.float32)
    indices = _candidate_indices(scale, old_scale, grid, half_window)
    candidate_scales = grid[indices]

    rows, candidates = candidate_scales.shape
    replay = w0[:, None, :].expand(rows, candidates, NVFP4_BLOCK).clone()
    quantized_columns = []
    diagonal = u_gg.diagonal().clamp_min(_SCORE_FLOOR)
    for column in range(NVFP4_BLOCK):
        q = round_fn(replay[:, :, column] / candidate_scales) * candidate_scales
        quantized_columns.append(q)
        error = (replay[:, :, column] - q).div_(diagonal[column])
        if column + 1 < NVFP4_BLOCK:
            replay[:, :, column + 1 :] -= (
                error[:, :, None] * u_gg[column, column + 1 :][None, None, :]
            )

    quantized = torch.stack(quantized_columns, dim=2)
    residual = quantized - w0[:, None, :]
    # Squaring an unnormalized residual overflows the work dtype once a row's
    # weights approach its finite range (~1e19 in FP32).  Every candidate then
    # scores ``+inf``/``NaN`` and the selector silently keeps the incoming max
    # scale.  Divide each row by one exact power of two at or above its peak,
    # and the curvature by one global power of two, before the quadratic form.
    # Each divisor is positive and shared by every candidate of a row, so the
    # candidate order and exact ties are unchanged; a power-of-two division is
    # exact for normal values.  The physical scores are restored in float64.
    row_divisor = _pow2_divisor(residual.abs().amax(dim=(1, 2)))
    normalized = residual / row_divisor[:, None, None]
    # Rank all candidates in FP32 even under the caller's autocast context.
    with torch.autocast(device.type, enabled=False):
        scores = torch.einsum(
            "mkb,bc,mkc->mk", normalized, normalized_curvature, normalized
        )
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
    score_factor = row_divisor.double().square() * curvature_divisor.double()
    old_scores = old_scores.double() * score_factor
    selected_scores = (
        scores[torch.arange(rows, device=device), best].double() * score_factor
    )
    return selected, old_scores, selected_scores


def _read_diagonal_stats(
    diagonal: torch.Tensor,
    mean: torch.Tensor,
    peak: Optional[torch.Tensor] = None,
) -> list[float]:
    """Read the diagonal guard values with one device-to-host transfer."""

    values = [torch.isfinite(diagonal).all(), mean]
    if peak is not None:
        values.append(peak)
    return torch.stack(values).tolist()


def _invert_damped_hessian(
    hessian: torch.Tensor, mean: torch.Tensor, damp_percent: float
) -> torch.Tensor:
    """Factor the damped inverse, rebuilding the symmetric plane per attempt.

    ``hessian`` is the caller-owned source covariance and is never mutated.
    Each attempt owns a single symmetric FP32 working plane, releases it
    before the inverse, and releases the Cholesky factor before the upper
    transform, so at most two factor-sized planes exist beyond the source.
    """

    damping = float(damp_percent)
    attempts = (damping, max(damping * 10.0, 0.1), max(damping * 100.0, 1.0))
    last_error: Optional[BaseException] = None
    for value in attempts:
        source = hessian.to(torch.float32)
        work = torch.empty_like(source, memory_format=torch.contiguous_format)
        torch.add(source, source.transpose(-1, -2), out=work)
        work.mul_(0.5)
        del source
        work.diagonal().add_(value * mean)
        cholesky: Optional[torch.Tensor] = None
        inverse: Optional[torch.Tensor] = None
        try:
            from ..utils import mlx_linalg

            if mlx_linalg.metal_factor_supported(work):
                return mlx_linalg.inverse_cholesky_factor(work)
            cholesky = linalg_dispatch("cholesky", work)
            work = None
            inverse = linalg_dispatch("cholesky_inverse", cholesky)
            cholesky = None
            return cholesky_upper(inverse)
        except (torch._C._LinAlgError, RuntimeError) as exc:
            work = cholesky = inverse = None
            last_error = exc
    raise RuntimeError("NVFP4 Hessian inverse failed after increasing damping") from last_error


def _damped_inverse_factor(hessian: torch.Tensor, damp_percent: float) -> torch.Tensor:
    """Return ``U = chol((H + damping)^-1, upper=True)``."""

    source = hessian.to(torch.float32)
    diagonal = source.diagonal()
    mean = diagonal.mean()
    finite, mean_value = _read_diagonal_stats(diagonal, mean)
    if not finite or mean_value <= 0.0:
        raise ValueError("NVFP4 Hessian must be finite and have a positive diagonal mean")
    return _invert_damped_hessian(source, mean, damp_percent)


def _solve_factor(hessian: torch.Tensor, damp_percent: float) -> tuple[torch.Tensor, float]:
    # A covariance's off-diagonal magnitude is bounded by its largest
    # diagonal. Leave ordinary solves bit-identical. Extreme covariances
    # need headroom for symmetrization, damping, inversion and Schur products.
    source = hessian.to(torch.float32)
    diagonal = source.diagonal()
    mean = diagonal.mean()
    finite, mean_value, peak = _read_diagonal_stats(
        diagonal, mean, hessian.diagonal().amax()
    )
    if math.isfinite(peak) and peak > 0 and not 2.0**-120 <= peak <= 2.0**120:
        factor = math.ldexp(1.0, math.frexp(peak)[1] - 1)
        # Release every owner of the unscaled workspace before the wide cast.
        del diagonal, source
        # Only a widening cast owns private storage. Keep FP64 inputs intact
        # and release the wide plane before factorization starts.
        if hessian.dtype == torch.float64:
            scaled = (hessian / factor).float()
        else:
            scaled = hessian.double().div_(factor).float()
        return _damped_inverse_factor(scaled, damp_percent), factor
    if not finite or mean_value <= 0.0:
        raise ValueError("NVFP4 Hessian must be finite and have a positive diagonal mean")
    return _invert_damped_hessian(source, mean, damp_percent), 1.0


@torch.no_grad()
def gptq_nvfp4_quantize(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    selector: str = "schur_replay",
    half_window: int = _DEFAULT_HALF_WINDOW,
    iterations: int = _DEFAULT_ITERATIONS,
    damp_percent: float = _DEFAULT_DAMP_PERCENT,
    _factor_cache: SharedHessianFactorCache | None = None,
) -> NVFP4QuantResult:
    """Quantize one weight matrix with GPTQ and NVFP4 block scales.

    ``weight`` is ``[out_features, in_features]`` and ``hessian`` is the
    input covariance ``[in_features, in_features]``.  ``selector`` is
    ``"schur_replay"`` or ``"max"`` (the max-scaled GPTQ baseline).
    """

    if selector not in {"schur_replay", "max"}:
        raise ValueError(f"Unknown NVFP4 scale selector {selector!r}.")
    half_window = _validate_half_window(half_window)
    if weight.ndim != 2:
        raise ValueError("NVFP4 quantization expects a 2-D weight matrix.")
    if hessian.shape != (weight.shape[1], weight.shape[1]):
        raise ValueError(
            f"NVFP4 Hessian shape {tuple(hessian.shape)} does not match "
            f"weight input width {weight.shape[1]}."
        )
    if weight.shape[1] % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 requires input width divisible by {NVFP4_BLOCK}.")

    # The solver mutates a contiguous FP32 projection. Convert Conv1D
    # transposes directly into that layout and isolate even FP32 sources.
    work = weight.detach().to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
    rows, columns = work.shape
    groups = columns // NVFP4_BLOCK

    # A calibration-null column cannot contribute to the output, but can
    # consume the shared E4M3 grid before Schur replay can select a scale.
    work.masked_fill_((hessian.diagonal() == 0).to(work.device).unsqueeze(0), 0)
    # Tile the block reduction so the per-block maxima plane never covers the
    # whole projection; the returned grid and scales are identical.
    global_scale, grid, scales, peak = _tiled_scale_grid(work)
    large_peak = torch.isfinite(peak) & (peak > 2.0**16)
    _, replay_exponent = torch.frexp(torch.where(large_peak, peak, 1.0))
    # The inverse-factor diagonal division can amplify column errors by up
    # to 1 / _SCORE_FLOOR. Keep substantial FP32 headroom for the following
    # feedback multiply and subtract when the weights are unusually large.
    # The branch stays on the device so ordinary weights (divisor exactly one)
    # do not synchronize the host during scale-grid initialization.
    replay_divisor = torch.where(
        large_peak,
        torch.exp2((replay_exponent - 2).to(peak.dtype)),
        1.0,
    )
    work.div_(replay_divisor)
    grid.div_(replay_divisor)
    scales.div_(replay_divisor)
    replay_global_scale = global_scale / replay_divisor
    hessian = hessian.to(work.device)
    try:
        if _factor_cache is None:
            u, hessian_scale = _solve_factor(hessian, damp_percent)
        else:
            # The capture cohort fixes the Hessian values. Device and damping
            # still vary with each projection's effective configuration.
            u, hessian_scale = _factor_cache.get_or_compute(
                (work.device, damp_percent),
                lambda: _solve_factor(hessian, damp_percent),
            )
    except (ValueError, RuntimeError):
        # Factorization can fail before finalization reads the peak. Preserve
        # the weight error for this projection outside the shared factor cache.
        _validate_peak(float(peak))
        raise

    # ``work`` is overwritten in place: a committed column's FP32 feedback
    # state is dead once its rounded unit has been computed, so the same
    # plane holds the unit values and becomes the returned reconstruction.
    # This removes a second full FP32 projection plane from the solver.
    changed = torch.zeros((), dtype=torch.int64, device=work.device)
    old_score_total = torch.zeros((), dtype=torch.float64, device=work.device)
    new_score_total = torch.zeros((), dtype=torch.float64, device=work.device)
    # The clamped diagonal is fixed for the whole commit pass.
    u_diagonal = u.diagonal().clamp_min(_SCORE_FLOOR)
    # Bound the rank-1 feedback product plane.  The update is elementwise, so
    # tiling its columns keeps the arithmetic bitwise identical.
    feedback_columns = max(1, min(columns - 1, _FEEDBACK_TILE_ELEMENTS // max(1, rows)))

    for group in range(groups):
        start = group * NVFP4_BLOCK
        stop = start + NVFP4_BLOCK
        group_state = work[:, start:stop]
        old_scale = scales[:, group]
        if selector == "schur_replay":
            selected, old_scores, new_scores = schur_replay_group(
                group_state,
                u[start:stop, start:stop],
                old_scale,
                replay_global_scale,
                grid=grid,
                finite=True,
                half_window=half_window,
                iterations=iterations,
            )
            changed += (selected != old_scale).sum()
            old_score_total += old_scores.sum()
            new_score_total += new_scores.sum()
            # The comparison above is the final read of the incoming scales.
            # Commit into this group alone, leaving future groups untouched.
            old_scale.copy_(selected)
        else:
            selected = old_scale

        for offset in range(NVFP4_BLOCK):
            column = start + offset
            current = work[:, column]
            unit = _e2m1_values_finite(current / selected)
            q = unit * selected
            error = (current - q).div_(u_diagonal[column])
            # The current column is never read again; update only the suffix.
            if column + 1 < columns:
                row = u[column, column + 1:]
                for tile_start in range(column + 1, columns, feedback_columns):
                    tile_stop = min(tile_start + feedback_columns, columns)
                    work[:, tile_start:tile_stop] -= (
                        error[:, None]
                        * row[tile_start - (column + 1) : tile_stop - (column + 1)][
                            None, :
                        ]
                    )
            # The column is dead after its feedback update; reuse it for the
            # rounded unit value instead of a second full projection plane.
            current.copy_(unit)

    packed = _pack_e2m1_codes_tiled(work)
    scale_codes = _scale_codes_on_grid_tiled(scales, grid)
    scales.mul_(replay_divisor)
    # The codes already own their storage. Broadcast scales in place over the
    # 16-column groups of the reused replay buffer.
    work.view(rows, groups, NVFP4_BLOCK).mul_(scales.unsqueeze(-1))

    stats = None
    if selector == "schur_replay":
        replay_square = replay_divisor.double().square()
        weight_peak, changed_groups, old_score, new_score = torch.stack((
            peak.double(),
            changed.to(torch.float64),
            old_score_total * replay_square,
            new_score_total * replay_square,
        )).tolist()
        _validate_peak(weight_peak)
        stats = SchurReplayStats(
            groups=groups * rows,
            changed_groups=int(changed_groups),
            old_score=old_score * hessian_scale,
            new_score=new_score * hessian_scale,
        )
    else:
        _validate_peak(float(peak))
    return NVFP4QuantResult(
        weight=work,
        packed=packed,
        scale_codes=scale_codes,
        global_scale=global_scale.detach(),
        stats=stats,
    )



def _rtn_tile_rows(columns: int) -> int:
    # Amortize per-tile operations on narrow projections while keeping the
    # existing row granularity for projections at least 4096 columns wide.
    return max(_RTN_MIN_TILE_ROWS, _RTN_TARGET_TILE_ELEMENTS // max(columns, 1))


def _quantize_rtn(weight: torch.Tensor) -> NVFP4QuantResult:
    """Max-scaled independent rounding for a projection without calibration.

    The global peak and E4M3 scale grid are computed once over the whole
    projection, then rows are encoded in bounded tiles into preallocated
    outputs so transient memory does not scale with the projection size.
    """
    rows, columns = weight.shape
    groups = columns // NVFP4_BLOCK
    tile_rows = _rtn_tile_rows(columns)
    peak = weight.new_zeros((), dtype=torch.float32)
    for source_rows in weight.split(tile_rows):
        low, high = source_rows.aminmax()
        tile_peak = torch.maximum(-low, high).float()
        peak = torch.maximum(peak, tile_peak)
    global_scale = nvfp4_global_scale(peak)
    grid = e4m3_positive_values(device=weight.device) * global_scale
    levels = _e2m1_levels(weight.device, torch.float32)
    out_weight = torch.empty((rows, columns), dtype=torch.float32, device=weight.device)
    packed = torch.empty((rows, columns // 2), dtype=torch.uint8, device=weight.device)
    scale_codes = torch.empty((rows, groups), dtype=torch.uint8, device=weight.device)
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        tile = weight[start:stop].float()
        blocks = tile.reshape(stop - start, groups, NVFP4_BLOCK)
        block_amax = _block_absolute_max(blocks)
        scale_indices = _nearest_grid_index(block_amax / E2M1_MAX, grid)
        scales = grid[scale_indices].unsqueeze(-1)
        scale_codes[start:stop].copy_(scale_indices + 1)
        del block_amax, scale_indices
        normalized = blocks / scales
        del blocks, tile
        # Eight magnitude bins fit in int32. Gather into the result tile
        # directly so the replay never needs a separate FP32 units tensor.
        units = out_weight[start:stop].view_as(normalized)
        # The gather overwrites the magnitude scratch after bucket lookup.
        indices = _e2m1_index_finite(normalized, out_int32=True, magnitude_out=units)
        torch.index_select(levels, 0, indices.flatten(), out=units.detach().view(-1))
        units.copysign_(normalized)
        # copysign preserves the sign even for values rounded to zero.
        del normalized
        codes = _e2m1_codes_from_index(units, indices)
        del indices
        units.mul_(scales)
        packed[start:stop].copy_(pack_e2m1_codes(codes.reshape(stop - start, columns)))
        del scales, units, codes
    return NVFP4QuantResult(
        weight=out_weight,
        packed=packed,
        scale_codes=scale_codes,
        global_scale=global_scale.detach(),
        stats=None,
    )


def _calibrated_loss_terms(
    weight: torch.Tensor, replay: torch.Tensor, hessian: torch.Tensor
) -> tuple[float, float]:
    """Return the FP64 error and energy with one quadratic form live at a time."""
    metric = hessian.double()
    error_sum = metric.new_zeros(())
    energy_sum = metric.new_zeros(())
    for source_rows, replay_rows in zip(weight.split(256), replay.split(256), strict=True):
        # Only the fresh matrix product is overwritten. The source may
        # already be FP64 and alias the live layer weight.
        delta = (replay_rows - source_rows).double()
        error_sum += (delta @ metric).mul_(delta).sum()
        del delta
        source = source_rows.double()
        energy_sum += (source @ metric).mul_(source).sum()
        del source
    return float(error_sum.item()), float(energy_sum.item())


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

        if not (isinstance(self.layer, torch.nn.Linear) or is_conv1d(self.layer)):
            raise ValueError(
                "NVFP4 supports only `nn.Linear` and `transformers.Conv1D` layers, "
                f"got `{self.layer.__class__.__name__}`."
            )

        weight = self.layer.weight
        if is_conv1d(self.layer):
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
        self._gram = GramCapture()
        self.hessian: Optional[torch.Tensor] = None
        self._device_partials: dict = {}
        self._shared_hessian_cache: SharedHessianFactorCache | None = None
        self._captured_hessian: tuple[torch.Tensor, SharedHessianFactorCache] | None = None

    def free(self) -> None:
        self._shared_hessian_cache = None
        self._captured_hessian = None
        self.hessian = None
        self._device_partials.clear()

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
            self._gram.check()
            self._shared_hessian_cache = None
            self._captured_hessian = None
            self.fwd_counter += 1
            partial = self._device_partials.get(device)
            if partial is None:
                partial = torch.zeros(
                    (self.columns, self.columns), dtype=torch.float32, device=device
                )
                self._device_partials[device] = partial
            partial.addmm_(flat, flat.t(), beta=1.0, alpha=1.0)
            self.nsamples += tokens

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Merge per-device partials into the summed Hessian on ``target_device``."""

        with self.lock:
            return self._materialize_hessian_locked(target_device)

    def _materialize_hessian_locked(self, target_device: Optional[torch.device]) -> torch.Tensor:
        target_device = torch.device(self.dev if target_device is None else target_device)
        if self._captured_hessian is not None:
            source, copies = self._captured_hessian
            (snapshot,) = copies.get_or_compute((target_device,), lambda: (source.to(target_device),))
            return snapshot
        self.hessian = self._gram.merge(
            self.hessian, self._device_partials, self.columns, target_device
        )
        return self.hessian

    def adopt_hessian_from(self, leader: "NVFP4Task") -> None:
        """Share the completed cohort covariance, with one copy per device."""

        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"NVFP4: cannot share Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )
        from .gptq import SharedHessianFactorCache

        with leader.lock:
            captured = leader._captured_hessian
            if captured is None:
                source = leader._materialize_hessian_locked(leader.dev)
                captured = source, SharedHessianFactorCache(0, leader.name)
                leader._captured_hessian = captured
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
        with self.lock:
            self._shared_hessian_cache = None
            self._captured_hessian = captured
            self._gram = GramCapture()
            self._device_partials.clear()
            self.hessian = self._materialize_hessian_locked(self.dev)
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter

    def _layer_weight(self) -> torch.Tensor:
        """Return the live source weight; the solver owns the FP32 work copy."""

        weight = self.layer.weight.data
        if is_conv1d(self.layer):
            weight = weight.t()
        return weight

    @torch.no_grad()
    def quantize(self) -> tuple[NVFP4QuantResult, float, float]:
        """Solve one layer and return ``(result, duration_seconds, loss)``."""

        from ..utils.fallback import resolve_fallback_strategy, should_use_fallback

        started = time.time()
        with self.lock:
            self._gram.check()
        weight = self._layer_weight().to(self.dev)
        fallback_requested = should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )
        if fallback_requested:
            strategy = resolve_fallback_strategy(self.fallback)
            log.warning(
                "NVFP4: Module `%s` -> using `%s` fallback quantization "
                "(observed %s calibration tokens); max-scaled RTN.",
                self.name,
                strategy.value,
                self.nsamples,
            )
            # RTN promotes each row tile to FP32; keep the live source and
            # reduce the reconstruction error and energy per tile as well.
            result = _quantize_rtn(weight)
            error_sum = torch.zeros((), dtype=torch.float64, device=weight.device)
            energy_sum = torch.zeros((), dtype=torch.float64, device=weight.device)
            tile_rows = _rtn_tile_rows(weight.shape[1])
            for source_rows, replay_rows in zip(
                weight.split(tile_rows),
                result.weight.split(tile_rows),
                strict=True,
            ):
                delta = (replay_rows - source_rows).double()
                delta.square_()
                error_sum += delta.sum()
                # Release the FP64 residual before allocating the energy tile.
                del delta
                # The source can already be FP64, so widening alone may alias it.
                source = source_rows.to(dtype=torch.float64, copy=True)
                source.square_()
                energy_sum += source.sum()
                del source
            error = float(error_sum.item())
            energy = float(energy_sum.item())
        else:
            hessian = self.materialize_hessian(self.dev)
            if not bool(torch.isfinite(hessian).all()) or not bool(hessian.diagonal().abs().sum() != 0):
                raise ValueError(
                    f"NVFP4: Hessian for `{self.name}` has no usable calibration signal; "
                    "increase calibration data or set a `fallback` threshold."
                )

            result = gptq_nvfp4_quantize(
                weight,
                hessian,
                selector=str(self.qcfg.scale_selector),
                half_window=self.qcfg.half_window,
                iterations=int(self.qcfg.iterations),
                damp_percent=float(self.qcfg.damp_percent),
                _factor_cache=self._shared_hessian_cache,
            )
            error, energy = _calibrated_loss_terms(weight, result.weight, hessian)
        loss = error / energy if energy > 0.0 else error
        duration = time.time() - started
        return result, duration, loss


__all__ = [
    "NVFP4_BLOCK",
    "NVFP4_MAX_HALF_WINDOW",
    "NVFP4PackedWeights",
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
