# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-FileCopyrightText: 2026 the MACAQ authors
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# MACaQ (Model Agnostic Calibrated Quantization) weight quantizer.
#
# This module is a clean-room Torch port of the MACaQ MXFP4 quantization recipe
# published by Huawei CSL:
#
#   https://github.com/huawei-csl/MACaQ        (Apache License 2.0)
#   "MACaQ: Fast, Model Agnostic Calibrated Quantization for Low-Precision
#    Weights and Activations", Muller et al., arXiv:2611.10649
#
# The reference implementation files this port was derived from are
# `quantize/macaq_mxfp4.py`, `quantize/macaq_balance.py` and
# `quantize/mxfp4_helper.py` in the upstream repository.  The numerical
# recipe is preserved:
#
#   1. activation-aware diagonal pre-scale D1
#        p_j = w_std_j^alpha / act_rms_j^(1 - alpha)
#   2. block-Hadamard rotation (32-wide blocks, the MXFP4 group)
#   3. OCP MXFP4 round-to-nearest (E2M1 values, one E8M0 scale per 32 values;
#      reference tie behavior by default, `rounding="rne"` for OCP RNE)
#   4. Hessian-weighted per-(row, block) E8M0 exponent screen
#   5. greedy single-level "flip" refinement in the fixed Hessian metric
#
# It intentionally does NOT subclass `gptqmodel.quantization.gptq.GPTQ`: MACaQ
# is not GPTQ.  It shares Hessian capture and the per-Linear calibration
# lifecycle, but replaces GPTQ's sequential inverse-Hessian error propagation
# and affine INT4 grid with a rotation + MXFP4 block scale + local-search
# refinement, and it stores nibble-packed E2M1 codes instead of int32-packed
# affine weights.  Subclassing GPTQ would carry Cholesky/group-search/desc_act
# machinery that MACaQ never executes.  See `docs/macaq.md` for the comparison.

from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.awq_search import wide_float64
from gptqmodel_torch.conv1d import is_conv1d

from ..looper.named_module import NamedModule
from ..utils.arch import rocm_arch
from ..utils.logger import setup_logger
from ..utils.macaq_hadamard import make_hadamard as make_hadamard
from ..utils.p2p import safe_move_to
from ..utils.python import is_free_threading_build
from ..utils.quant_metrics import relative_error_from_energies
from ..utils.rocm import IS_ROCM
from ._gram import GramCapture


log = setup_logger()

MXFP4_BLOCK = 32
_HESSIAN_DTYPE = torch.float32

# E8M0 has no zero and no subnormals: byte 0 is the smallest positive scale,
# 2**-127, byte 254 is 2**127, and byte 255 is the format's NaN.  The smallest
# nonzero MXFP4 value is therefore 0.5 * 2**-127 = 2**-128, not 1e-12.
E8M0_MIN_EXPONENT = -127
E8M0_MAX_EXPONENT = 127

# Signed E2M1 grid: 15 distinct levels (0 is shared by both signs), matching
# the OCP MXFP4 element set.  Index 7 is the zero level.
E2M1_GRID_VALUES = (-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# E2M1 magnitude for the 8 unsigned codes.
E2M1_MAGNITUDE_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Import-time range consumers need Python scalars.  Deriving them from the
# lookup tensors below is data-dependent and raises on the meta device (#5776).
E2M1_MIN_NONZERO_MAGNITUDE = min(value for value in E2M1_MAGNITUDE_VALUES if value > 0.0)
E2M1_MAX_MAGNITUDE = max(E2M1_MAGNITUDE_VALUES)

# These are process-wide static codebooks, not module state: build them on CPU
# explicitly so importing this module inside `torch.device("meta")` leaves the
# tables real instead of meta tensors (#5776).
E2M1_VALUES = torch.tensor(E2M1_GRID_VALUES, dtype=torch.float32, device="cpu")
# Index into the unsigned magnitude code (0..7) for each signed-grid index.
E2M1_MAGNITUDE_INDEX = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.uint8, device="cpu")
# Sign bit for each signed-grid index.
E2M1_SIGN_BIT = torch.tensor([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.uint8, device="cpu")
E2M1_MAGNITUDES = torch.tensor(E2M1_MAGNITUDE_VALUES, dtype=torch.float32, device="cpu")


def _build_e2m1_pair_table() -> torch.Tensor:
    """Signed E2M1 values for both nibbles of every packed byte.

    Row ``byte`` is ``[low_nibble, high_nibble]`` in FP32, matching the
    ``sign * magnitude`` products of the old int64 unpack.  The negative zero
    entry is kept so decoding preserves the sign bit of a zero code.
    """

    nibble_values = []
    for nibble in range(16):
        sign = -1.0 if nibble & 8 else 1.0
        magnitude = E2M1_MAGNITUDE_VALUES[nibble & 7]
        nibble_values.append(sign * magnitude)
    rows = [(nibble_values[byte & 0x0F], nibble_values[byte >> 4]) for byte in range(256)]
    return torch.tensor(rows, dtype=torch.float32, device="cpu")


#: Decode a packed MXFP4 byte through one table lookup instead of materializing
#: separate int64 low/high codes, a magnitude gather, and a sign plane.
E2M1_PAIR_TABLE = _build_e2m1_pair_table()

#: Element budgets for row-tiled activation transforms and weight decodes.  A
#: 4096-wide layer previously materialized several full FP32 planes at once;
#: processing bounded row tiles keeps the transient small without changing any
#: elementwise value or a matmul reduction.
_MACAQ_TILE_ELEMENTS = 1 << 22
#: Smaller row-tile budgets for the exponent screen and greedy flip sweep,
#: whose per-row planes are wider than one block.  Two million elements keep
#: the working planes at 8 MiB while amortizing the extra launch count.
_MACAQ_SCREEN_TILE_ELEMENTS = 1 << 21
_MACAQ_SWEEP_TILE_ELEMENTS = 1 << 21
_MACAQ_LOSS_CHUNK_BYTES = 8 * 1024 * 1024
#: ``torch.std(dim=0)`` reserves an O(numel) reduction workspace on CUDA.  A
#: wide weight is measured in 512-column chunks so that workspace stays
#: bounded while avoiding the extra launches of narrower chunks; the
#: per-column reduction is unchanged and the stored BF16 pre-scale is
#: preserved (only last-bit FP32 std noise differs above 2048 rows).
_MACAQ_STD_CHUNK_COLUMNS = 512
_MACAQ_STD_CHUNK_MIN_ELEMENTS = 1 << 20
#: The second block-Hadamard pass on the Hessian is separable by column.  A
#: 512-column chunk bounds the contiguous transpose to 8 MiB for a 4096-wide
#: layer while reproducing the full-width matmul bitwise on CPU and CUDA.
_MACAQ_HESSIAN_TILE_COLUMNS = 512

#: Nibble code for every signed-grid index: ``(sign << 3) | magnitude``.
E2M1_NIBBLE_TABLE = torch.tensor(
    [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7, 0],
    dtype=torch.uint8,
    device="cpu",
)


def _device_const(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor if tensor.device == device else tensor.to(device)


# ---------------------------------------------------------------------------
# Hadamard rotation
# ---------------------------------------------------------------------------
def rotate_blocks(x: torch.Tensor, bh: torch.Tensor) -> torch.Tensor:
    """Right-multiply ``x`` by the block-diagonal Hadamard matrix on the last axis."""

    block = bh.shape[0]
    if x.shape[-1] % block:
        raise ValueError(f"MACaQ: last dimension {x.shape[-1]} is not divisible by the Hadamard block {block}.")
    lead = x.shape[:-1]
    return (x.reshape(*lead, x.shape[-1] // block, block) @ bh.to(x.dtype)).reshape(*lead, x.shape[-1])


def _rotate_hessian_columns(rotated_inner: torch.Tensor, bh: torch.Tensor) -> torch.Tensor:
    """Second Hessian rotation, tiled by columns of ``rotated_inner``.

    The original sequence is ``rotate_blocks(rotate_blocks(H, bh).T, bh).T``.
    Its second pass transforms each column of ``rotate_blocks(H, bh)``
    independently.  For wide Hessians the full-width transposed copy and the
    full-width output are both O(C^2) planes; processing column chunks keeps
    only one chunk of each, while writing into the same transposed layout the
    full call produced.  The 512-column chunk matches the full-width matmul
    bitwise on CPU and on the validated CUDA GPUs.
    """

    columns = rotated_inner.shape[-1]
    if rotated_inner.shape[0] != columns:
        raise ValueError(f"MACaQ: Hessian rotation expects a square matrix, got {tuple(rotated_inner.shape)}.")
    if columns <= _MACAQ_HESSIAN_TILE_COLUMNS:
        return rotate_blocks(rotated_inner.T, bh).T
    rotated = torch.empty_like(rotated_inner)
    for start in range(0, columns, _MACAQ_HESSIAN_TILE_COLUMNS):
        stop = min(start + _MACAQ_HESSIAN_TILE_COLUMNS, columns)
        chunk = rotate_blocks(rotated_inner[:, start:stop].T, bh)
        rotated[start:stop].copy_(chunk)
        del chunk
    return rotated.T


def restore_weight_frame(
    dequantized: torch.Tensor,
    bh: Optional[torch.Tensor],
    pre_scale: Optional[torch.Tensor],
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Undo the stored MACaQ weight transform for replay, loss, or export."""
    restored = dequantized.to(dtype)
    if bh is not None:
        with torch.autocast(device_type=restored.device.type, enabled=False):
            restored = rotate_blocks(restored, bh.to(dtype).T)
    if pre_scale is not None:
        restored = restored * pre_scale.to(dtype).unsqueeze(0)
    return restored


# ---------------------------------------------------------------------------
# D1 activation-aware diagonal pre-scale
# ---------------------------------------------------------------------------
def balance_pre_scale_from_diag(
    weight: torch.Tensor,
    sum_x2: torch.Tensor,
    n_tokens: float,
    alpha: float = 0.5,
) -> torch.Tensor:
    """MACaQ D1 pre-scale from the activation diagonal ``diag(H) = sum x^2``.

    ``p_j = w_std_j^alpha / act_rms_j^(1 - alpha)`` with
    ``act_rms_j = sqrt(sum_x2_j / T)``.  Folding ``p`` into the input and
    ``1/p`` into the weight cancels in the GEMM.

    ``w_std_j`` is the unbiased per-input-channel weight standard deviation.
    That estimate is undefined for a single output row, so the degenerate
    one-row case uses the population standard deviation, which is exactly
    zero, and then the documented positive floor.  Zero-variance columns take
    the same floor.  Non-finite statistics are rejected here rather than
    clamped into a plausible-looking scale.
    """

    if weight.ndim != 2:
        raise ValueError(f"MACaQ: balance pre-scale expects a 2-D weight, got shape {tuple(weight.shape)}.")
    weight_rows, weight_columns = weight.shape
    if weight_rows == 0:
        raise ValueError("MACaQ: balance pre-scale needs at least one output row.")
    # ``torch.std`` defaults to the unbiased estimate (correction=1), which is
    # 0/0 for one sample.  The population standard deviation is well defined
    # there and is exactly zero; the floor below keeps the result finite.
    correction = int(weight_rows > 1)
    if weight_columns > _MACAQ_STD_CHUNK_COLUMNS and weight.numel() > _MACAQ_STD_CHUNK_MIN_ELEMENTS:
        # A single ``torch.std(dim=0)`` call reserves an O(numel) CUDA
        # reduction workspace.  Each column reduces independently, so a
        # column chunk bounds that workspace while keeping the same values.
        std_parts = []
        for start in range(0, weight_columns, _MACAQ_STD_CHUNK_COLUMNS):
            stop = min(start + _MACAQ_STD_CHUNK_COLUMNS, weight_columns)
            std_parts.append(weight[:, start:stop].float().std(dim=0, correction=correction))
        w_std = torch.cat(std_parts)
        del std_parts
        columns_source = weight
    else:
        columns_source = weight.float()
        w_std = columns_source.std(dim=0, correction=correction)
    invalid = ~torch.isfinite(w_std)
    if bool(invalid.any()):
        # The CUDA FP32 variance can overflow before taking its square root.
        # Recompute only those columns and keep the recovered range through
        # the balance formula and clamp.
        columns = columns_source[:, invalid].float()
        if columns.device.type in ("cpu", "cuda"):
            recovered = columns.double().std(dim=0, correction=correction)
            w_std = w_std.double()
        else:
            peak = columns.abs().amax(dim=0).clamp_min(torch.finfo(columns.dtype).tiny)
            recovered = (columns / peak).std(dim=0, correction=correction) * peak
        if not torch.isfinite(recovered).all():
            raise ValueError("MACaQ: weight standard deviation is non-finite; D1 balance pre-scale is undefined.")
        w_std[invalid] = recovered
    w_std = w_std.clamp_min(1e-8)
    act_rms = (sum_x2.float() / max(float(n_tokens), 1.0)).clamp_min(1e-12).sqrt()
    if not torch.isfinite(act_rms).all():
        raise ValueError("MACaQ: activation RMS is non-finite; D1 balance pre-scale is undefined.")
    pre_scale = (w_std.pow(alpha) / act_rms.pow(1.0 - alpha)).clamp(1e-4, 1e4)
    if not torch.isfinite(pre_scale).all():
        raise ValueError("MACaQ: D1 balance pre-scale is non-finite; refusing to emit NaN artifacts.")
    return pre_scale.float()


def balance_pre_scale(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    n_tokens: float,
    alpha: float = 0.5,
) -> torch.Tensor:
    return balance_pre_scale_from_diag(weight, hessian.diagonal(), n_tokens, alpha)


# ---------------------------------------------------------------------------
# OCP MXFP4 round-to-nearest (E2M1 + E8M0)
# ---------------------------------------------------------------------------
_E2M1_CODE_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
MACAQ_ROUNDING_MODES = ("reference", "rne")


def _e2m1_code_from_scaled(
    abs_scaled: torch.Tensor,
    *,
    tie_high: bool = False,
    rounding: str = "reference",
) -> torch.Tensor:
    """Nearest E2M1 magnitude code (0..7) for values already divided by the scale.

    ``rounding="reference"`` preserves the MACaQ reference tie behavior:
    ``tie_high=False`` uses strict ``>`` comparisons for weights, while the
    activation kernels compare with ``>=`` and pass ``tie_high=True``.
    ``rounding="rne"`` uses the OCP MXFP4 round-to-nearest-even rule at exact
    midpoints (the even encoded magnitude code wins) for both weights and
    activations.

    The codes fit in four bits, so they accumulate in ``uint8``.  A nested
    ``torch.where`` tree ending in ``.long()`` materialized an int64 plane per
    weight; on an 8B ``down_proj`` that was 448 MiB per plane, and the exponent
    screen builds three (#4820).  ``uint8`` is only ever used as data here, not
    as an index.
    """

    if rounding not in MACAQ_ROUNDING_MODES:
        raise ValueError(f"MACaQ: `rounding` must be one of {MACAQ_ROUNDING_MODES}, got {rounding!r}.")
    code = torch.zeros(abs_scaled.shape, dtype=torch.uint8, device=abs_scaled.device)
    if rounding == "rne":
        # Exact midpoints select the even encoded magnitude code. The thresholds
        # are indexed by the upper code (1..7), so an odd upper code rounds down
        # at a tie and an even upper code rounds up.
        for level, threshold in enumerate(_E2M1_CODE_THRESHOLDS, start=1):
            above = abs_scaled >= threshold if level % 2 == 0 else abs_scaled > threshold
            code += above.to(torch.uint8)
        return code
    for threshold in _E2M1_CODE_THRESHOLDS:
        above = abs_scaled >= threshold if tie_high else abs_scaled > threshold
        code += above.to(torch.uint8)
    return code


def _mxfp4_rtn_signed_index_tile(
    weight: torch.Tensor,
    block_size: int,
    exp_offset: int,
    *,
    tie_high: bool,
    rounding: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RTN one row tile, returning ``(index, log2_scale, scale_block)``."""

    rows, in_features = weight.shape
    groups = in_features // block_size
    grouped = weight.float().view(rows, groups, block_size)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    # An exact-zero block keeps the historical zero-preserving floor so its
    # packed scale byte does not move.  A nonzero peak must not take that
    # floor: `floor(log2(amax)) - 2` is a valid E8M0 exponent down to the
    # format's smallest scale 2**-127, and the old `clamp(min=1e-12)` flushed
    # blocks like a constant 2**-50 that are exactly representable as
    # 4 * 2**-52 (#5627).
    amax = torch.where(amax == 0, torch.full_like(amax, 1e-12), amax)
    if rounding == "rne":
        # A rounded log2 can promote the float immediately below a power of two.
        _, exponent = torch.frexp(amax)
        peak_exponent = torch.where(torch.isfinite(amax), exponent.to(amax.dtype) - 1.0, amax)
    else:
        peak_exponent = torch.floor(torch.log2(amax))
    log2_scale = peak_exponent - 2.0 + float(exp_offset)
    # Clamp the finite exponent to E8M0's actual range *before* the codes are
    # computed.  Inf/NaN are left alone so the packer can still emit 0xFF.
    log2_scale = torch.where(
        torch.isfinite(log2_scale),
        log2_scale.clamp(float(E8M0_MIN_EXPONENT), float(E8M0_MAX_EXPONENT)),
        log2_scale,
    )
    # `2 ** exponent` is bit-exact over the whole E8M0 range; `exp2` rounds
    # 2**-127 one ulp low on CUDA (the same reason `decode_e8m0_scale` uses
    # `torch.pow`).  A one-ulp-low scale would change the codes of a block at
    # the bottom of the range.
    scale = torch.pow(2.0, log2_scale)

    abs_scaled = grouped / scale
    abs_scaled.abs_()
    code = _e2m1_code_from_scaled(abs_scaled, tie_high=tie_high, rounding=rounding)
    del abs_scaled
    negative = grouped < 0
    # Build the signed grid in uint8 (values 0..14) and widen once.  int32 is
    # the narrowest dtype PyTorch accepts as a gather index; int64 doubled
    # every plane for no benefit, and the exponent screen holds one per offset
    # (#4820).
    signed = torch.where(
        code == 0,
        torch.full_like(code, 7),
        torch.where(negative, 7 - code, 7 + code),
    )
    del code
    del negative
    signed_index = signed.to(torch.int32).view(rows, in_features)
    del signed
    return signed_index, log2_scale.squeeze(-1), scale


@torch.no_grad()
def mxfp4_rtn_signed_index(
    weight: torch.Tensor,
    block_size: int = MXFP4_BLOCK,
    exp_offset: int = 0,
    *,
    tie_high: bool = False,
    rounding: str = "reference",
    return_scale_element: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """RTN a ``[out, in]`` matrix to OCP MXFP4 signed-grid indices.

    Returns ``(signed_index, log2_scale, scale_element)`` where
    ``signed_index`` indexes :data:`E2M1_VALUES`, ``log2_scale`` is
    ``[out, in // block]`` and ``scale_element`` is the broadcast
    ``[out, in]`` power-of-two scale.  The E8M0 exponent is
    ``floor(log2(amax)) - 2 + exp_offset`` (``-2`` is the exponent of the
    largest E2M1 magnitude, ``6 = 1.5 * 2^2``). ``rounding`` selects the
    MACaQ reference tie behavior (default) or OCP round-to-nearest-even.
    Callers that only pack the result can pass ``return_scale_element=False``
    to skip materializing the full ``[out, in]`` FP32 scale plane.
    """

    out_features, in_features = weight.shape
    if in_features % block_size:
        raise ValueError(f"MACaQ: in_features {in_features} must be divisible by the MXFP4 block {block_size}.")
    groups = in_features // block_size
    tile_rows = max(1, _MACAQ_TILE_ELEMENTS // max(1, in_features))
    if out_features <= tile_rows:
        signed_index, log2_scale, scale = _mxfp4_rtn_signed_index_tile(
            weight,
            block_size,
            exp_offset,
            tie_high=tie_high,
            rounding=rounding,
        )
        scale_element = (
            scale.expand(out_features, groups, block_size).reshape(out_features, in_features).contiguous()
            if return_scale_element
            else None
        )
        return signed_index, log2_scale, scale_element

    signed_index = torch.empty((out_features, in_features), dtype=torch.int32, device=weight.device)
    log2_scale = torch.empty((out_features, groups), dtype=torch.float32, device=weight.device)
    scale_element = (
        torch.empty((out_features, in_features), dtype=torch.float32, device=weight.device)
        if return_scale_element
        else None
    )
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        rows = stop - start
        index_tile, log2_tile, scale = _mxfp4_rtn_signed_index_tile(
            weight[start:stop],
            block_size,
            exp_offset,
            tie_high=tie_high,
            rounding=rounding,
        )
        signed_index[start:stop].copy_(index_tile)
        log2_scale[start:stop].copy_(log2_tile)
        if scale_element is not None:
            scale_element[start:stop].view(rows, groups, block_size).copy_(scale)
        del index_tile, log2_tile, scale
    return signed_index, log2_scale, scale_element


@torch.no_grad()
def _finite_frexp_exponent(value: torch.Tensor) -> torch.Tensor:
    """Return ``e`` from ``value = mantissa * 2**e`` with ``mantissa`` in ``[0.5, 1)``.

    The exponent is the per-block power-of-two scale used to score a candidate
    grid in a normalized domain.  A non-finite input (the packer still has to
    emit ``0xFF``/NaN bytes for it) keeps a zero shift so the non-finite value
    survives unchanged instead of becoming an exponent-driven overflow.
    """

    _, exponent = torch.frexp(value)
    return torch.where(torch.isfinite(value), exponent, torch.zeros_like(exponent))


@torch.no_grad()
def screen_block_exponents(
    weight: torch.Tensor,
    hessian_diagonal: torch.Tensor,
    block_size: int = MXFP4_BLOCK,
    offsets: Tuple[int, ...] = (1, 0, -1),
    *,
    rounding: str = "reference",
    return_scale_element: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Pick the H-weighted best E8M0 exponent per ``(row, block)``.

    Each candidate offset is a different power-of-two base for the block.  The
    objective is the diagonal-Hessian-weighted squared error
    ``sum_{j in block} H_jj (w_j - deq_j)^2``; because the metric is
    diagonal, the screen is separable per block.  Off-diagonal coupling is
    handled afterwards by :func:`flip_refine_levels`, with the chosen
    exponents frozen.

    Candidates are scored after dividing the residual by one power of two
    chosen per ``(row, block)``.  It is the same positive constant for every
    candidate, so the argmin and the first-minimum tie order are unchanged,
    but the score no longer follows the block's absolute magnitude.  Squaring
    an unnormalized FP32 residual underflows to ``0`` once the block is small
    enough (every candidate ties, so the first offset wins) and overflows to
    ``+inf`` once it is large enough (same first-offset winner).  The residual
    shift also cancels the ``E8M0`` clamp mismatch, so the screen stays a
    genuine comparison for every finite block whose candidates are
    representable.

    A block with a large Hessian diagonal can still overflow its FP32
    weighted sum. Such a layer scores in FP64 with the same diagonal entries.
    Dividing the diagonal by its maximum in FP32 can discard a tiny entry
    that decides the winner when the dominant column has zero residual.
    ``rounding`` is forwarded to every candidate's E2M1 RTN step.
    """

    out_features, in_features = weight.shape
    groups = in_features // block_size
    device = weight.device
    grid = _device_const(E2M1_VALUES, device)

    hdiag = hessian_diagonal.float().view(1, groups, block_size)
    # A normalized residual is bounded by the block peak, below eight. Allow
    # another factor of two for FP32 rounding when bounding its squared sum.
    curvature_limit = torch.finfo(torch.float32).max / (128 * block_size)
    if bool(hdiag.abs().amax() > curvature_limit):
        hdiag = hdiag.double()

    # ``torch.ldexp`` launches on the *current* CUDA device, so a weight on
    # ``cuda:1`` while ``cuda:0`` stays current faults with an illegal memory
    # access (#5263). Imported lazily: the kernel package pulls in the quant
    # linear registry, which must not load while this module is imported.
    from ..nn_modules.qlinear._numerics import tensor_device_context

    best_index = torch.empty((out_features, in_features), dtype=torch.int32, device=device)
    best_log2 = torch.empty((out_features, groups), dtype=torch.float32, device=device)
    tile_rows = max(1, _MACAQ_SCREEN_TILE_ELEMENTS // max(1, in_features))
    with tensor_device_context(weight):
        for start in range(0, out_features, tile_rows):
            stop = min(start + tile_rows, out_features)
            rows = stop - start
            tile = weight[start:stop]
            work = tile.float().view(rows, groups, block_size)
            # ``amax = mantissa * 2**exponent`` with ``mantissa`` in ``[0.5, 1)``, and
            # the offset-0 scale is ``2**(exponent - 3)``, which maps ``amax`` into
            # ``[4, 8)``.  Dividing the residual by that power of two keeps both
            # operands of the subtraction at the block's own magnitude: the residual
            # is at most a few multiples of the scale, so its square can neither
            # underflow nor overflow while the unnormalized one could.
            residual_exp = _finite_frexp_exponent(work.abs().amax(dim=-1, keepdim=True)) - 3

            best_error = best_index_tile = best_log2_tile = None
            for offset in offsets:
                signed_index, log2_scale, _ = mxfp4_rtn_signed_index(
                    tile,
                    block_size,
                    offset,
                    rounding=rounding,
                    return_scale_element=False,
                )
                scale = torch.pow(2.0, log2_scale).unsqueeze(-1)
                residual = grid[signed_index].view(rows, groups, block_size)
                residual.mul_(scale)
                torch.sub(work, residual, out=residual)
                torch.ldexp(residual, -residual_exp, out=residual)
                if residual.dtype != hdiag.dtype:
                    residual = residual.to(hdiag.dtype)
                residual.square_()
                residual.mul_(hdiag)
                error = residual.sum(-1)
                if best_error is None:
                    best_error = error
                    best_index_tile = signed_index
                    best_log2_tile = log2_scale
                    continue
                better = error < best_error
                expand = better.unsqueeze(-1)
                best_error = torch.where(better, error, best_error)
                best_log2_tile = torch.where(better, log2_scale, best_log2_tile)
                best_index_tile = torch.where(
                    expand,
                    signed_index.view(rows, groups, block_size),
                    best_index_tile.view(rows, groups, block_size),
                ).view(rows, in_features)
            best_index[start:stop].copy_(best_index_tile)
            best_log2[start:stop].copy_(best_log2_tile)
            del work, residual, error, best_error, best_index_tile, best_log2_tile

    if not return_scale_element:
        # The selected scale is a broadcast of the winning exponent.  Callers
        # that only need the exponent (the full quantizer expands it per row
        # tile) skip this full ``[out, in]`` FP32 plane.
        return best_index, best_log2, None

    # Materialize the selected scale from the winning exponent once, instead of
    # carrying one full FP32 scale plane per candidate offset.
    best_scale = torch.empty((out_features, in_features), dtype=torch.float32, device=device)
    selected_scale = torch.pow(2.0, best_log2).unsqueeze(-1)
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        rows = stop - start
        best_scale[start:stop].view(rows, groups, block_size).copy_(selected_scale[start:stop])
    return best_index, best_log2, best_scale


@torch.no_grad()
def pack_mxfp4_from_signed_index(
    signed_index: torch.Tensor,
    log2_scale: torch.Tensor,
    block_size: int = MXFP4_BLOCK,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack signed-grid indices and frozen exponents into MXFP4 storage.

    Returns ``(packed, scales)`` where ``packed`` is ``uint8 [out, in // 2]``
    (low nibble = even column, high nibble = odd column) and ``scales`` is an
    ``E8M0`` view of ``uint8 [out, in // block]``.  The scale exponent is
    ``log2_scale + 127`` and the value convention is
    ``value = code * 2 ** (e8m0 - 127)``.
    """

    out_features, in_features = signed_index.shape
    groups = in_features // block_size
    device = signed_index.device
    table = _device_const(E2M1_NIBBLE_TABLE, device)
    packed = torch.empty((out_features, in_features // 2), dtype=torch.uint8, device=device)
    tile_rows = max(1, _MACAQ_TILE_ELEMENTS // max(1, in_features))
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        nibbles = table[signed_index[start:stop]]
        packed[start:stop].copy_((nibbles[:, 1::2] << 4) | nibbles[:, 0::2])
        del nibbles
    biased = (log2_scale + 127).clamp(0, 254)
    # A block holding a NaN/Inf value has no finite E8M0 exponent. Casting the
    # non-finite exponent to int folds it into a plausible one (0 on CUDA), so
    # write the format's NaN code (0xFF) instead and let it reach the output.
    # Weight quantization rejects non-finite source weights before this point
    # (#6822); this branch remains for activation blocks, which intentionally
    # propagate a NaN/Inf block through the MXFP4 round trip (#4344).
    biased = torch.where(torch.isfinite(log2_scale), biased, torch.full_like(biased, 255.0))
    scales = biased.to(torch.int32).to(torch.uint8).contiguous().view(torch.float8_e8m0fnu)
    if scales.shape != (out_features, groups):
        raise AssertionError("MACaQ: packed scale shape mismatch")
    return packed, scales


def decode_mxfp4_scales(scales: torch.Tensor, out_features: int, groups: int) -> torch.Tensor:
    """Decode E8M0 scale bytes to FP32 powers of two.

    ``scales`` may be an ``E8M0`` tensor or its ``uint8`` view and may carry
    kernel padding; only the first ``out_features`` rows and ``groups`` columns
    are read. E8M0 ``0xFF`` is the format's NaN, not ``2**128``:
    :func:`pack_mxfp4_from_signed_index` writes it for a block that held a
    NaN/Inf value.
    """

    scale_bytes = scales.view(torch.uint8)[:out_features, :groups].to(torch.float32)
    # `2 ** exponent` rather than `exp2`: `exp2(0 - 127)` rounds 2**-127 one ulp
    # low on CUDA, which would decode a representable block incorrectly.
    return torch.where(
        scale_bytes == 255.0,
        torch.full_like(scale_bytes, float("nan")),
        torch.pow(2.0, scale_bytes - 127.0),
    )


@torch.no_grad()
def dequantize_mxfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode packed MXFP4 storage back to a dense ``[out, in_features]`` tensor.

    ``scales`` may be an ``E8M0`` tensor or its ``uint8`` view, and may carry
    kernel padding; only the first ``in_features // 32`` columns are read.
    """

    if packed.dtype != torch.uint8 or packed.ndim != 2:
        raise ValueError("MACaQ: `packed` must be a 2-D uint8 tensor.")
    out_features = packed.shape[0]
    groups = in_features // MXFP4_BLOCK
    if packed.shape[1] * 2 < in_features:
        raise ValueError("MACaQ: `packed` holds fewer than `in_features` values.")
    scale = decode_mxfp4_scales(scales, out_features, groups)
    result = torch.empty((out_features, in_features), dtype=dtype, device=packed.device)
    if out_features == 0 or in_features == 0:
        return result
    table = _device_const(E2M1_PAIR_TABLE, packed.device)
    # Bound the int32 code plane and FP32 products while keeping the output
    # allocation itself. Each row tile is independent and retains the exact
    # per-element arithmetic and final dtype cast.
    tile_rows = max(1, _MACAQ_TILE_ELEMENTS // in_features)
    for start in range(0, out_features, tile_rows):
        stop = min(out_features, start + tile_rows)
        rows = stop - start
        # One int32 lookup per packed byte replaces the int64 low/high planes,
        # the int64 code plane, the magnitude gather and the sign plane.
        codes = packed[start:stop].to(torch.int32)
        values = table[codes].reshape(rows, packed.shape[1] * 2)
        del codes
        if values.shape[1] != in_features:
            values = values[:, :in_features]
        values = values.reshape(rows, groups, MXFP4_BLOCK)
        # The FP64 exporter folds the activation transform after decoding. A
        # large code times its E8M0 scale may overflow FP32 before that fold.
        if dtype == torch.float64:
            values = values.to(dtype)
        values.mul_(scale[start:stop].unsqueeze(-1))
        values = values.reshape(rows, in_features)
        # `copy_` narrows directly into the destination dtype, avoiding a
        # second full-tile cast allocation beside the FP32 product.
        result[start:stop].copy_(values)
        del values
    return result


def _quantize_activation_tile(
    x: torch.Tensor,
    pre_scale: Optional[torch.Tensor],
    bh: Optional[torch.Tensor],
    block_size: int,
    rounding: str,
) -> torch.Tensor:
    """Quantize one owned row tile and return the dequantized activation."""

    k = x.shape[-1]
    if pre_scale is None:
        work = x.float()
    elif x.dtype == torch.float32:
        work = x * pre_scale
    else:
        work = x.float()
        work.mul_(pre_scale)
    # The Triton kernel stores the scaled activation as bfloat16 before the
    # block rotation and rounds the rotated value back through bfloat16.
    # Split the round-trips so the previous plane is released before the next
    # one is allocated.
    work = work.to(torch.bfloat16)
    work = work.float()
    if bh is not None:
        rotated = rotate_blocks(work, bh)
        del work
        work = rotated.to(torch.bfloat16)
        del rotated
        work = work.float()
    signed_index, log2_scale, _ = mxfp4_rtn_signed_index(
        work,
        block_size,
        tie_high=(rounding == "reference"),
        rounding=rounding,
        return_scale_element=False,
    )
    del work
    packed, scales = pack_mxfp4_from_signed_index(signed_index, log2_scale, block_size)
    del signed_index
    del log2_scale
    return dequantize_mxfp4(packed, scales, k, dtype=x.dtype)


# ---------------------------------------------------------------------------
# Greedy flip refinement
# ---------------------------------------------------------------------------
def _flip_sweep(
    signed_index: torch.Tensor,
    scale_element: torch.Tensor,
    hessian_weight_target: torch.Tensor,
    hessian_weight_current: torch.Tensor,
    rows: torch.Tensor,
    grid: torch.Tensor,
    inf: torch.Tensor,
    hessian_diagonal: torch.Tensor,
    hessian: torch.Tensor,
    *,
    active: bool,
) -> torch.Tensor:
    """One greedy sweep; mutates ``signed_index`` / ``hessian_weight_current``."""

    if active:
        selected_index = signed_index[rows]
        selected_scale = scale_element[rows]
        gradient = hessian_weight_target[:, rows]
        gradient.sub_(hessian_weight_current[:, rows])
        gradient = gradient.T
    else:
        selected_index = signed_index
        selected_scale = scale_element
        gradient = (hessian_weight_target - hessian_weight_current).T

    up_ok = selected_index < 14
    down_ok = selected_index > 0
    base = grid[selected_index]
    next_index = selected_index + up_ok
    c_up = grid[next_index]
    c_up.sub_(base)
    c_up.mul_(selected_scale)
    del next_index
    delta_up = c_up * c_up
    delta_up.mul_(hessian_diagonal)
    term = c_up * 2.0
    term.mul_(gradient)
    delta_up.sub_(term)
    del term, c_up
    delta_up.masked_fill_(~up_ok, float("inf"))

    next_index = torch.where(down_ok, selected_index - 1, selected_index)
    c_down = grid[next_index]
    c_down.sub_(base)
    c_down.mul_(selected_scale)
    del next_index, base
    delta_down = c_down * c_down
    delta_down.mul_(hessian_diagonal)
    term = c_down * 2.0
    term.mul_(gradient)
    delta_down.sub_(term)
    del term, c_down, gradient
    delta_down.masked_fill_(~down_ok, float("inf"))

    up_better = delta_up <= delta_down
    delta = torch.where(up_better, delta_up, delta_down)
    del delta_up, delta_down
    best_delta, best_column = delta.min(dim=1)
    improving = best_delta < -1e-12
    # No data-dependent early return here: ``if not improving.any(): return``
    # is a Dynamo graph break, and the resume frames of a broken graph keep
    # this sweep's whole working set (the masks, ``best_column`` and the
    # Hessian operands) in an unreachable reference cycle that only a cyclic
    # GC pass reclaims (issue #4801). A converged iteration instead runs one
    # wasted update whose empty masks make every index_put a no-op, so the
    # refined codes are bit-identical.
    local_rows = torch.arange(rows.shape[0], device=signed_index.device)
    up_selected = up_better[local_rows, best_column]
    base_index = selected_index[local_rows, best_column]
    selected_scale_column = selected_scale[local_rows, best_column]
    base_value = grid[base_index]
    up_index = torch.where(base_index < 14, base_index + 1, base_index)
    down_index = torch.where(base_index > 0, base_index - 1, base_index)
    c_up_selected = (grid[up_index] - base_value) * selected_scale_column
    c_down_selected = (grid[down_index] - base_value) * selected_scale_column
    delta_selected = torch.where(up_selected, c_up_selected, c_down_selected)

    if active:
        # Compact the active set with the shared ``improving`` predicate
        # instead of one boolean index per direction and per field. On CUDA
        # each boolean index performs an ``aten::nonzero`` plus a
        # device-to-host synchronization (issue #9787). Packing the row and
        # column compacts both in one index. The selected level change also
        # carries the direction: the grid is increasing and the scale is
        # positive, so an up move has ``c > 0`` and a down move ``c < 0``.
        # The greedy update order and the refined codes stay bit-identical.
        packed = torch.stack((rows, best_column.to(rows.dtype)), dim=1)
        improved = packed[improving]
        improved_rows = improved[:, 0]
        improved_columns = improved[:, 1].to(signed_index.dtype)
        improved_delta = delta_selected[improving]
        sign = torch.where(improved_delta > 0, 1, -1).to(signed_index.dtype)
        signed_index[improved_rows, improved_columns] += sign
        hessian_weight_current[:, improved_rows] = hessian_weight_current[:, improved_rows] + hessian.index_select(
            1, improved_columns
        ) * improved_delta.unsqueeze(0)
        return improved_rows

    up_mask = up_selected & improving
    down_mask = (~up_selected) & improving
    signed_index[rows[up_mask], best_column[up_mask]] += 1
    signed_index[rows[down_mask], best_column[down_mask]] -= 1
    delta_selected = torch.where(improving, delta_selected, torch.zeros_like(delta_selected))
    hessian_weight_current.add_(hessian.index_select(1, best_column) * delta_selected.unsqueeze(0))
    return improving


_COMPILED_FLIP_LOCK = threading.RLock()
_COMPILED_FLIP_SWEEP = None
_COMPILED_FLIP_WARMED = None


def _compiled_flip_sweep(*args, **kwargs):
    """Compile the flip sweep once and serialize only its first call.

    ``torch.compile`` returns a lazy wrapper; Dynamo tracing and Inductor
    autotuning run on the first invocation. The first invocation runs under
    ``_COMPILED_FLIP_LOCK`` so quantization workers do not race there. Warm
    calls run directly. Free-threaded builds keep the lock around every call,
    which is the qualification boundary for the ROCm gfx1201 path.
    """

    global _COMPILED_FLIP_SWEEP, _COMPILED_FLIP_WARMED
    compiled = _COMPILED_FLIP_SWEEP
    if compiled is not None and _COMPILED_FLIP_WARMED is compiled and not is_free_threading_build():
        return compiled(*args, **kwargs)

    with _COMPILED_FLIP_LOCK:
        compiled = _COMPILED_FLIP_SWEEP
        if compiled is None:
            _COMPILED_FLIP_WARMED = None
            # ``fullgraph=True`` is load-bearing, not a debugging aid: a graph
            # break leaves the sweep's working set in Dynamo resume frames
            # that only a cyclic GC pass reclaims (issue #4801). The sweep is
            # written without data-dependent control flow so the whole call
            # traces into one graph, and a future break fails loudly here
            # instead of silently pinning the Hessian until ``gc.collect()``.
            compiled = torch.compile(_flip_sweep, dynamic=True, fullgraph=True)
            _COMPILED_FLIP_SWEEP = compiled
        if _COMPILED_FLIP_WARMED is not compiled:
            result = compiled(*args, **kwargs)
            _COMPILED_FLIP_WARMED = compiled
            return result
        return compiled(*args, **kwargs)


def _compiled_flip_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if IS_ROCM:
        # Qualified on R9700 with free-threaded Python and serialized calls.
        return rocm_arch(device) == "gfx1201"
    if is_free_threading_build():
        # Dynamo's eval-frame wrapper is not qualified on free-threaded Python
        # builds even when importing a native extension re-enables the GIL at
        # runtime. ``sys._is_gil_enabled()`` alone therefore cannot gate this.
        return False
    return getattr(sys, "_is_gil_enabled", lambda: True)()


@torch.no_grad()
def flip_refine_levels(
    signed_index: torch.Tensor,
    scale_element: Optional[torch.Tensor],
    weight_target: torch.Tensor,
    hessian: torch.Tensor,
    n_iters: int,
    *,
    fast: bool = True,
    compile_flip: bool = True,
    scale_log2: Optional[torch.Tensor] = None,
) -> None:
    """Greedy fixed-Hessian refinement of the E2M1 level codes, in place.

    For a single code change ``c`` the Hessian-weighted objective changes by
    ``delta = c^2 H_jj - 2 c g_j`` with ``g = H (w_target - w_current)``.  Each
    row takes its best improving single-level move per sweep.  ``fast=True``
    keeps an active set and drops rows that have converged; rows are decoupled
    here, so this is bit-identical to the dense sweep.

    ``compile_flip`` fuses each repeated sweep through ``torch.compile`` on
    NVIDIA CUDA with a GIL-enabled build and on ROCm gfx1201. Other devices
    and free-threaded NVIDIA Python use the eager sweep. The first compiled
    call is serialized because concurrent Inductor autotuning is not qualified.
    ``scale_log2`` may supply the ``[out, in // block]`` exponent plane instead
    of a pre-expanded full ``scale_element``; each row tile expands its own
    broadcast scale, so the full ``[out, in]`` plane is never required.
    """

    out_features, in_features = signed_index.shape
    if scale_element is None and scale_log2 is None:
        raise ValueError("MACaQ: flip_refine_levels needs scale_element or scale_log2.")
    if scale_element is None:
        groups = scale_log2.shape[1]
        if groups == 0 and in_features != 0:
            raise ValueError(
                f"MACaQ: scale_log2 shape {tuple(scale_log2.shape)} does not match in_features {in_features}."
            )
        if groups > 0 and in_features % groups:
            raise ValueError(
                f"MACaQ: scale_log2 shape {tuple(scale_log2.shape)} does not match in_features {in_features}."
            )
        block_size = in_features // groups if groups else 1
        if scale_log2.shape[0] != out_features:
            raise ValueError(f"MACaQ: scale_log2 rows {scale_log2.shape[0]} do not match out_features {out_features}.")
    device = signed_index.device
    grid = _device_const(E2M1_VALUES, device)
    hessian_diagonal = hessian.diagonal()
    inf = torch.tensor(float("inf"), device=device)
    sweep = _compiled_flip_sweep if compile_flip and _compiled_flip_supported(device) else _flip_sweep

    # Rows are independent in the greedy flip metric, so process bounded row
    # tiles.  Each tile owns only its own Hessian products and sweep planes;
    # the order within a row is unchanged, so the refined codes match the
    # full-matrix sweep for every row.
    tile_rows = max(1, _MACAQ_SWEEP_TILE_ELEMENTS // max(1, in_features))
    for start in range(0, out_features, tile_rows):
        stop = min(start + tile_rows, out_features)
        rows = stop - start
        signed_tile = signed_index[start:stop]
        if scale_element is not None:
            scale_tile = scale_element[start:stop]
        else:
            scale_tile = torch.pow(2.0, scale_log2[start:stop]).unsqueeze(-1)
            scale_tile = scale_tile.expand(rows, groups, block_size).reshape(rows, in_features)
        weight_current = grid[signed_tile] * scale_tile
        hessian_weight_target = hessian @ weight_target[start:stop].T
        hessian_weight_current = hessian @ weight_current.T
        del weight_current
        if not fast:
            local_rows = torch.arange(rows, device=device)
            for _ in range(n_iters):
                improving = sweep(
                    signed_tile,
                    scale_tile,
                    hessian_weight_target,
                    hessian_weight_current,
                    local_rows,
                    grid,
                    inf,
                    hessian_diagonal,
                    hessian,
                    active=False,
                )
                if not improving.any():
                    break
        else:
            active_rows = torch.arange(rows, device=device)
            for _ in range(n_iters):
                active_rows = sweep(
                    signed_tile,
                    scale_tile,
                    hessian_weight_target,
                    hessian_weight_current,
                    active_rows,
                    grid,
                    inf,
                    hessian_diagonal,
                    hessian,
                    active=True,
                )
                if active_rows.numel() == 0:
                    break
        del hessian_weight_target, hessian_weight_current


# ---------------------------------------------------------------------------
# Full per-Linear quantization
# ---------------------------------------------------------------------------
@dataclass
class MacaqQuantResult:
    """Packed artifacts for one MACaQ-quantized Linear."""

    W_packed: torch.Tensor
    W_scales: torch.Tensor
    BH: torch.Tensor
    in_features: int
    out_features: int
    block_size: int = MXFP4_BLOCK
    pre_scale: Optional[torch.Tensor] = None
    dequantized_weight: Optional[torch.Tensor] = None
    stats: Dict[str, Any] = field(default_factory=dict)


@torch.no_grad()
def macaq_quantize_weight(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    n_tokens: float,
    *,
    block_size: int = MXFP4_BLOCK,
    had_block: int = MXFP4_BLOCK,
    rotation: str = "hadamard",
    n_flip_iters: int = 256,
    ridge: float = 1.0,
    do_flip: bool = True,
    pre_mode: str = "balance",
    pre_alpha: float = 0.75,
    exp_screen: bool = True,
    exp_offsets: Tuple[int, ...] = (1, 0, -1),
    rounding: str = "reference",
    fast_flip: bool = True,
    compile_flip: bool = True,
    return_dequantized: bool = False,
) -> MacaqQuantResult:
    """Quantize one ``[out, in]`` weight matrix with the MACaQ recipe.

    ``rotation="none"`` skips the block Hadamard and quantizes in the
    original (optionally D1-scaled) frame and returns an identity ``BH``; a
    layer built with the same ``rotation`` stores no ``BH`` at all. This
    trades accuracy for faster inference: no online activation rotation is
    needed, but quantization error is higher than with ``rotation="hadamard"``
    (the default).
    ``rounding="rne"`` uses OCP MXFP4 round-to-nearest-even at E2M1 midpoints;
    the default ``"reference"`` preserves the upstream MACaQ tie behavior.
    """

    # The D1 pre-scale rejects non-finite statistics, but ``pre_mode="none"``
    # and the no-calibration fallback bypass it. Reject the source weight here
    # so a NaN/Inf value can never be persisted as an E8M0 0xFF checkpoint that
    # ``MacaqLinear._validate_loaded_state`` then refuses to load (#6822).
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("MACaQ: source weight contains non-finite values")
    if rounding not in MACAQ_ROUNDING_MODES:
        raise ValueError(f"MACaQ: `rounding` must be one of {MACAQ_ROUNDING_MODES}, got {rounding!r}.")

    device = weight.device
    weight_cast = weight.dtype != torch.float32
    hessian_cast = hessian.dtype != torch.float32
    if hessian_cast:
        hessian = hessian.float()
    out_features, in_features = weight.shape
    if in_features % block_size or in_features % had_block:
        raise ValueError(
            f"MACaQ: in_features {in_features} must be divisible by block_size={block_size} and had_block={had_block}."
        )

    if rotation not in ("hadamard", "none"):
        raise ValueError(f"MACaQ: `rotation` must be `hadamard` or `none`, got `{rotation}`.")

    pre_scale = None
    hessian_mutable = hessian_cast
    if pre_mode != "none":
        # Round once to the stored BF16 pre-scale before building the
        # transformed weight and Hessian. Inference applies the stored BF16
        # value, so quantizing against a different FP32 value changes the codes
        # (and the reported loss) relative to the transform the layer ships
        # with (#5840).
        pre_scale = balance_pre_scale(weight, hessian, n_tokens, alpha=pre_alpha).to(torch.bfloat16)
        pre_scale_work = pre_scale.float()
        if hessian_cast:
            hessian.mul_(pre_scale_work.unsqueeze(0))
            hessian.mul_(pre_scale_work.unsqueeze(1))
        else:
            hessian = hessian * pre_scale_work.unsqueeze(0)
            hessian.mul_(pre_scale_work.unsqueeze(1))
        hessian_mutable = True

    if rotation == "hadamard":
        bh_bf16 = make_hadamard(had_block, device=device, dtype=torch.float32).to(torch.bfloat16)
        with torch.autocast(device_type=device.type, enabled=False):
            # Rotate the Hessian before widening the weight: the weight plane
            # is not live while the two Hessian rotation passes run.
            rotated_inner = rotate_blocks(hessian, bh_bf16)
            del hessian
            rotated_hessian = _rotate_hessian_columns(rotated_inner, bh_bf16)
            del rotated_inner
            if weight_cast:
                weight = weight.float()
            if pre_mode != "none":
                if weight_cast:
                    weight.div_(pre_scale_work.unsqueeze(0))
                else:
                    weight = weight / pre_scale_work.unsqueeze(0)
            rotated_weight = rotate_blocks(weight, bh_bf16)
            del weight
        hessian_mutable = True
    else:
        bh_bf16 = torch.eye(had_block, device=device, dtype=torch.bfloat16)
        if weight_cast:
            weight = weight.float()
        if pre_mode != "none":
            if weight_cast:
                weight.div_(pre_scale_work.unsqueeze(0))
            else:
                weight = weight / pre_scale_work.unsqueeze(0)
        rotated_weight = weight
        rotated_hessian = hessian
        del weight, hessian

    # A finite source can still overflow to Inf through the D1 pre-scale divide
    # or the Hadamard sums near the float max. Reject it here too, so no
    # non-finite block reaches the packer and becomes an E8M0 0xFF scale.
    if not bool(torch.isfinite(rotated_weight).all()):
        raise ValueError("MACaQ: transformed weight contains non-finite values (pre-scale or rotation overflow)")

    flip_hessian = None
    if do_flip or exp_screen:
        # The rotated Hessian is already a private copy unless the caller's
        # FP32 Hessian was used in place (pre_mode="none", rotation="none").
        flip_hessian = rotated_hessian if hessian_mutable else rotated_hessian.clone()
        if ridge > 0:
            diagonal = flip_hessian.diagonal()
            damping = ridge * diagonal.mean()
            if diagonal.device.type in ("cpu", "cuda"):
                # The sum inside a FP32 mean can overflow even when the
                # mean and the final ridge are representable.
                recovered = (ridge * diagonal.mean(dtype=torch.float64)).to(diagonal.dtype)
            else:
                peak = diagonal.abs().amax()
                divisor = torch.where(torch.isfinite(peak) & (peak > 0), peak, 1.0)
                recovered = (diagonal / divisor).mean() * ridge * divisor
            diagonal.add_(torch.where(torch.isfinite(damping), damping, recovered))
    del rotated_hessian

    if exp_screen and flip_hessian is not None and len(exp_offsets) > 1:
        signed_index, log2_scale, _ = screen_block_exponents(
            rotated_weight,
            flip_hessian.diagonal(),
            block_size,
            exp_offsets,
            rounding=rounding,
            return_scale_element=False,
        )
    else:
        # A single configured offset is still an exponent choice; passing the
        # one-element tuple through here silently used offset 0 instead.
        single_offset = exp_offsets[0] if len(exp_offsets) == 1 else 0
        signed_index, log2_scale, _ = mxfp4_rtn_signed_index(
            rotated_weight,
            block_size,
            single_offset,
            rounding=rounding,
            return_scale_element=False,
        )

    if do_flip:
        flip_refine_levels(
            signed_index,
            None,
            rotated_weight,
            flip_hessian,
            n_flip_iters,
            fast=fast_flip,
            compile_flip=compile_flip,
            scale_log2=log2_scale,
        )
    packed, scales = pack_mxfp4_from_signed_index(signed_index, log2_scale, block_size)
    # The sweep and pack are done with the transformed weight and Hessian;
    # release them before the optional dequantized reference plane is built.
    del rotated_weight
    del flip_hessian
    result = MacaqQuantResult(
        W_packed=packed,
        W_scales=scales,
        BH=bh_bf16,
        in_features=in_features,
        out_features=out_features,
        block_size=block_size,
        pre_scale=pre_scale,
    )
    if return_dequantized:
        dequantized = torch.empty((out_features, in_features), dtype=torch.float32, device=device)
        if out_features and in_features:
            grid = _device_const(E2M1_VALUES, device)
            groups = in_features // block_size
            tile_rows = max(1, _MACAQ_TILE_ELEMENTS // max(1, in_features))
            for start in range(0, out_features, tile_rows):
                stop = min(start + tile_rows, out_features)
                rows = stop - start
                values = grid[signed_index[start:stop]].view(rows, groups, block_size)
                scale = torch.pow(2.0, log2_scale[start:stop]).unsqueeze(-1)
                values.mul_(scale)
                dequantized[start:stop].copy_(values.view(rows, in_features))
                del values, scale
        result.dequantized_weight = dequantized
    return result


@torch.no_grad()
def macaq_quantize_activations(
    x: torch.Tensor,
    pre_scale: Optional[torch.Tensor] = None,
    bh: Optional[torch.Tensor] = None,
    block_size: int = MXFP4_BLOCK,
    *,
    rounding: str = "reference",
) -> torch.Tensor:
    """Torch reference W4A4 activation path: ``MXFP4((x * p) @ blkdiag(BH))``.

    Returns the dequantized activation, matching the Triton fused kernel's
    numerical contract closely enough for parity tests (the kernel rounds the
    rotated value through bfloat16). ``rounding`` selects the reference
    activation tie rule (default) or OCP round-to-nearest-even.
    """

    if rounding not in MACAQ_ROUNDING_MODES:
        raise ValueError(f"MACaQ: `rounding` must be one of {MACAQ_ROUNDING_MODES}, got {rounding!r}.")
    lead = x.shape[:-1]
    k = x.shape[-1]
    flat = x.reshape(-1, k)
    rows = flat.shape[0]
    result = torch.empty((rows, k), dtype=x.dtype, device=x.device)
    if rows == 0 or k == 0:
        return result.reshape(*lead, k)
    scale = None if pre_scale is None else pre_scale.float()
    rotation = None if bh is None else bh.float()
    # The quantizer is row-independent, so a bounded row tile caps the FP32
    # work planes and int32 index plane while preserving every element value.
    tile_rows = max(1, _MACAQ_TILE_ELEMENTS // k)
    for start in range(0, rows, tile_rows):
        stop = min(rows, start + tile_rows)
        result[start:stop] = _quantize_activation_tile(flat[start:stop], scale, rotation, block_size, rounding)
    return result.reshape(*lead, k)


class Macaq:
    """Torch MACaQ quantizer for one ``nn.Linear`` / ``Conv1D`` module."""

    def __init__(self, module: nn.Module, qcfg=None):
        from .config import MacaqConfig

        self.qcfg = qcfg if qcfg is not None else MacaqConfig()

        if isinstance(module, NamedModule):
            self._named_module = module
            self.layer = module.module
            self.name = module.name
        else:
            self._named_module = None
            self.layer = module
            self.name = getattr(module, "name", module.__class__.__name__)

        if not (isinstance(self.layer, nn.Linear) or is_conv1d(self.layer)):
            raise ValueError(
                f"MACaQ supports only `nn.Linear` and `transformers.Conv1D` layers, got "
                f"`{self.layer.__class__.__name__}`."
            )

        weight = self.layer.weight
        if is_conv1d(self.layer):
            rows, columns = weight.shape[1], weight.shape[0]
        else:
            rows, columns = weight.shape[0], weight.shape[1]
        self.rows = int(rows)
        self.columns = int(columns)

        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        # The looper overwrites both from the resolved module rule; keep direct
        # `Macaq(...)` use on the config's default fallback threshold.
        self.fallback = getattr(self.qcfg, "fallback", None)
        self.expected_nsamples: Optional[float] = None
        self.lock = threading.Lock()
        self._gram = GramCapture()
        self.H2: Optional[torch.Tensor] = None
        self._device_hessian_partials: Dict[torch.device, torch.Tensor] = {}
        self._device_sample_counts: Dict[torch.device, int] = {}
        self._materialized_samples = 0
        self.quant_result: Optional[MacaqQuantResult] = None

    def free(self) -> None:
        with self.lock:
            self.H2 = None
            self.nsamples = 0
            self._materialized_samples = 0
            self._gram = GramCapture()
            self._device_hessian_partials.clear()
            self._device_sample_counts.clear()

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> None:
        """Accumulate ``H = sum(x^T x)`` for one calibration batch."""

        del out
        if inp.dim() == 0:
            raise ValueError("Macaq.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(f"Macaq.add_batch expected {self.columns} input features, got {inp.shape[-1]}.")
        inp = inp.reshape(-1, self.columns).t()
        device = inp.device
        tokens = inp.shape[1]
        inp = inp.to(dtype=_HESSIAN_DTYPE)

        with self.lock:
            self._gram.check()
            self.fwd_counter += 1
            partial = self._device_hessian_partials.get(device)
            if partial is None:
                partial = torch.zeros((self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=device)
                self._device_hessian_partials[device] = partial
            partial.addmm_(inp, inp.t(), beta=1.0, alpha=1.0)
            self._device_sample_counts[device] = self._device_sample_counts.get(device, 0) + tokens
            self.nsamples += tokens

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Merge per-device partials into the summed Hessian on ``target_device``."""

        with self.lock:
            return self._materialize_hessian_locked(target_device)

    def _materialize_hessian_locked(self, target_device: Optional[torch.device]) -> torch.Tensor:
        target = torch.device(self.dev if target_device is None else target_device)
        total = self._materialized_samples + sum(self._device_sample_counts.values())
        merged = self._gram.merge(self.H2, self._device_hessian_partials, self.columns, target)
        self.H2 = merged
        self._materialized_samples = total
        self.nsamples = total
        self._device_sample_counts.clear()
        return merged

    def adopt_hessian_from(self, leader: "Macaq") -> None:
        """Replace this task's Hessian with a private copy of ``leader``'s.

        Accumulation, materialization and the adopted copy use FP32
        (``_HESSIAN_DTYPE``).  Sibling projections of one ``:in=<tag>`` group
        see the same activation tensor, so their FP32 sums are bitwise
        identical when captured on the same device in the same batch order.
        ``materialize_hessian`` merges per-device partials in deterministic
        device order, so arrival order does not change the sum; across devices
        FP32 accumulation agrees only within normal rounding, not bitwise.
        The leader's partials are folded into ``H2`` first; the follower's
        copy is independent because the quantizer consumes the metric in
        place.
        """

        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"MACaQ: cannot share Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )

        with leader.lock:
            source = leader._materialize_hessian_locked(leader.dev)
            nsamples = leader.nsamples
            materialized_samples = leader._materialized_samples
            fwd_counter = leader.fwd_counter
            copy = safe_move_to(
                source.detach(),
                self.dev,
                dtype=_HESSIAN_DTYPE,
                copy=True,
            )

        with self.lock:
            self.H2 = copy
            self.nsamples = nsamples
            self._materialized_samples = materialized_samples
            self.fwd_counter = fwd_counter
            self._gram = GramCapture()
            self._device_hessian_partials.clear()
            self._device_sample_counts.clear()

    def _layer_weight(self) -> torch.Tensor:
        weight = self.layer.weight.data
        if is_conv1d(self.layer):
            weight = weight.t()
        # Hand over the live dtype instead of materializing a second FP32
        # projection; ``macaq_quantize_weight`` casts once into its own owned
        # working plane and the FP64 metric widens each row chunk.
        return weight

    @torch.no_grad()
    def quantize(self) -> Tuple[MacaqQuantResult, float, float]:
        """Run MACaQ and return ``(result, duration_seconds, hessian_weighted_loss)``."""

        from ..utils.fallback import resolve_fallback_strategy, should_use_fallback

        start = time.time()
        hessian = self.materialize_hessian(self.dev)
        weight = self._layer_weight().to(self.dev)
        # Checked before the Hessian/fallback handling so a NaN/Inf weight gets
        # this error rather than an unrelated "no usable calibration" one;
        # macaq_quantize_weight repeats it for direct callers.
        if not bool(torch.isfinite(weight).all()):
            raise ValueError("MACaQ: source weight contains non-finite values")
        if hessian.shape != (self.columns, self.columns):
            raise ValueError(
                f"MACaQ: Hessian shape {tuple(hessian.shape)} does not match {self.columns} input features."
            )
        hessian_usable = bool(torch.isfinite(hessian).all()) and bool(hessian.diagonal().abs().sum() != 0)
        fallback_requested = should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples)
        if not hessian_usable and not fallback_requested:
            raise ValueError(
                f"MACaQ: Hessian for `{self.name}` has no usable calibration signal; "
                "increase calibration data or set a `fallback` threshold."
            )
        fallback_used = fallback_requested or not hessian_usable
        if fallback_used:
            # An expert that received no calibration tokens has no Hessian to
            # invert or screen. Mirror GPTQ/GPTAQ: fall back to data-independent
            # MXFP4 RTN (identity metric, no D1) instead of failing the run.
            # The exponent screen still runs under the identity metric: the
            # OCP exponent `floor(log2(amax)) - 2` clips blocks whose amax
            # mantissa exceeds 1.5, and picking the per-block exponent with the
            # lower plain squared error never does worse than that rule.
            strategy = resolve_fallback_strategy(self.fallback)
            log.warn(
                f"MACaQ: Module `{self.name}` -> using `{strategy.value}` fallback "
                f"quantization (observed {self.nsamples} calibration tokens); "
                "MXFP4 RTN with an identity metric and no D1 pre-scale."
            )
            hessian = torch.eye(self.columns, dtype=_HESSIAN_DTYPE, device=self.dev)

        result = macaq_quantize_weight(
            weight,
            hessian,
            n_tokens=max(self.nsamples, 1),
            block_size=int(self.qcfg.block_size),
            had_block=int(self.qcfg.had_block),
            rotation=str(self.qcfg.rotation),
            n_flip_iters=int(self.qcfg.n_flip_iters),
            ridge=float(self.qcfg.ridge),
            do_flip=False if fallback_used else bool(self.qcfg.do_flip),
            pre_mode="none" if fallback_used else str(self.qcfg.pre_mode),
            pre_alpha=float(self.qcfg.pre_alpha),
            exp_screen=bool(self.qcfg.exp_screen),
            exp_offsets=tuple(self.qcfg.exp_offsets),
            rounding=str(getattr(self.qcfg, "rounding", "reference")),
            fast_flip=bool(self.qcfg.fast_flip),
            compile_flip=bool(self.qcfg.compile_flip),
            return_dequantized=True,
        )

        loss = self.hessian_weighted_error(
            weight_original=weight,
            dequantized=result.dequantized_weight,
            hessian=hessian,
            pre_scale=result.pre_scale,
            bh=result.BH,
        )
        duration = time.time() - start
        result.stats.update(
            loss=loss,
            loss_status="ok" if math.isfinite(loss) else "unreliable_energy",
            nsamples=self.nsamples,
            duration=duration,
            fallback=fallback_used,
        )
        self.quant_result = result
        return result, duration, loss

    @staticmethod
    @torch.no_grad()
    def hessian_weighted_error(
        *,
        weight_original: torch.Tensor,
        dequantized: torch.Tensor,
        hessian: torch.Tensor,
        pre_scale: Optional[torch.Tensor] = None,
        bh: Optional[torch.Tensor] = None,
    ) -> float:
        """H-weighted reconstruction error in the original weight frame."""

        # Compare in the original weight frame so the metric is the original
        # calibration Hessian. `dequantized` is stored in the (D1, Hadamard)
        # frame, so undo that transform first.
        # MPS has no float64, so wide_float64 evaluates the metric on the host
        # there; CPU and CUDA keep the device float64 path.
        metric = wide_float64(hessian)
        out_features, in_features = weight_original.shape
        chunk_rows = max(1, _MACAQ_LOSS_CHUNK_BYTES // max(1, in_features * 8))
        error_energy = torch.zeros((), dtype=torch.float64, device=metric.device)
        reference_energy = torch.zeros((), dtype=torch.float64, device=metric.device)
        for start in range(0, out_features, chunk_rows):
            stop = min(start + chunk_rows, out_features)
            weight_chunk = wide_float64(weight_original[start:stop].float())
            restored_chunk = restore_weight_frame(dequantized[start:stop], bh, pre_scale)
            delta_chunk = wide_float64(restored_chunk) - weight_chunk
            error_energy.add_((delta_chunk @ metric * delta_chunk).sum())
            reference_energy.add_((weight_chunk @ metric * weight_chunk).sum())
            del weight_chunk, restored_chunk, delta_chunk
        # Divide by the reference energy itself: an absolute floor turned
        # total signal loss on a small reference into a near-zero error (#5635).
        numerator, reference = float(error_energy), float(reference_energy)
        if not all(math.isfinite(value) and value >= 0 for value in (numerator, reference)):
            return math.inf
        return relative_error_from_energies(numerator, reference)
