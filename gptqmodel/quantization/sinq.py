# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SINQ weight quantization.

SINQ normalizes each input-channel tile with a Sinkhorn-Knopp style
row/column standard-deviation pass before fitting the ordinary affine RTN
grid.  The input-side column scale is kept separate: the native checkpoint
stores it as ``sinq_scale`` and folds it into the decoded weight for
the wide reduction.

The default path is calibration-free.  ``SINQConfig.awq`` enables A-SINQ:
an activation-aware per-input-channel scale is searched with the project's
AWQ objective and folded into the weight before the affine fit, where it
replaces the Sinkhorn column estimate.  The inverse scale is folded into
``sinq_scale`` so inference stays a single decode plus the existing column
multiply.

This module is a clean-room implementation from the published algorithm.  It
does not import or copy the reference package.
"""

from __future__ import annotations

import math
import time
from typing import NamedTuple

import torch

from gptqmodel_torch.conv1d import is_conv1d

from .config import SINQConfig
from .quantizer import SCALE_STORAGE_FLOOR, FitLimits, narrowing_loses_codes
from .rtn import RTN


#: Bound one Sinkhorn chunk by the number of tile elements it materializes.
#: The tile axis is independent, so chunking changes no result.
_SINKHORN_CHUNK_ELEMENTS = 4 << 20

#: Bound the temporary NormalFloat distance matrix, including its codebook axis.
_CODEBOOK_CHUNK_ELEMENTS = 4 << 20

#: Bound the per-call input of CUDA's ``torch.std`` reduction. PyTorch reserves
#: a reduction workspace proportional to the reduced tensor; chunking an
#: independent axis bounds it without changing any lane's arithmetic.
_STD_CHUNK_ELEMENTS = 2 << 20


class SinqTiles(NamedTuple):
    """One quantized weight tensor and its packing metadata."""

    replay: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    g_idx: torch.Tensor
    sinq_scale: torch.Tensor
    kurtosis: float
    apply_sinkhorn: bool
    num_groups: int
    group_size: int
    applied_tiles: int
    total_tiles: int


def apply_sinq_scale(
    replay: torch.Tensor,
    sinq_scale: torch.Tensor,
    tile_rows: int,
) -> torch.Tensor:
    """Fold SINQ's input-column scale into an ``[out, in]`` replay weight.

    One-dimensional tiling stores one scale per input channel, broadcast over
    every output row.  Two-dimensional tiling stores one row per output tile,
    so each tile's scale multiplies only its own rows; the final tile may be
    shorter than ``tile_rows``.
    """

    if sinq_scale.ndim == 1:
        return replay * sinq_scale
    out_features = replay.shape[0]
    expected_rows = math.ceil(out_features / tile_rows)
    if sinq_scale.shape[0] != expected_rows:
        raise ValueError(
            "SINQ 2D column scale must have one row per output tile: expected "
            f"{expected_rows} rows for {out_features} output channels in tiles "
            f"of {tile_rows}, got {sinq_scale.shape[0]}."
        )
    full_rows = out_features // tile_rows * tile_rows
    columns = replay.shape[1]
    if full_rows == out_features:
        effective = (
            replay.reshape(-1, tile_rows, columns)
            * sinq_scale.unsqueeze(1)
        ).reshape(replay.shape)
        return effective.to(replay.dtype)

    full_tiles = full_rows // tile_rows
    full_replay = replay[:full_rows].reshape(full_tiles, tile_rows, columns)
    full_scale = sinq_scale[:full_tiles].unsqueeze(1)
    tail_replay = replay[full_rows:]
    tail_scale = sinq_scale[full_tiles]
    if not full_tiles:
        return (tail_replay * tail_scale).to(replay.dtype)

    if torch.is_grad_enabled() and (replay.requires_grad or sinq_scale.requires_grad):
        full = (full_replay * full_scale).reshape(full_rows, columns)
        return torch.cat((full, tail_replay * tail_scale)).to(replay.dtype)

    # Multiply each broadcast directly into the replay dtype to avoid
    # allocating either expanded scale rows or a full promoted product.
    effective = torch.empty_like(replay, memory_format=torch.contiguous_format)
    torch.mul(full_replay, full_scale, out=effective[:full_rows].view_as(full_replay))
    torch.mul(tail_replay, tail_scale, out=effective[full_rows:])
    return effective


#: NormalFloat codebooks used by the SINQ paper's NF4/NF3 variants.  The
#: values are the published quantile tables (NF4: QLoRA's NormalFloat4; NF3:
#: the 3-bit asymmetric floating-point codebook).  They are data, not an
#: implementation of the reference repository.
NF4_CODEBOOK = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

NF3_CODEBOOK = (
    -1.0,
    -0.5350227355957031,
    -0.2469314038753510,
    0.0,
    0.1833375245332718,
    0.3819939494132996,
    0.6229856610298157,
    1.0,
)

_CODEBOOKS = {
    "uniform": None,
    "nf4": NF4_CODEBOOK,
    "nf3": NF3_CODEBOOK,
}


def normalize_sinq_codebook(value) -> str:
    """Return the canonical SINQ codebook name, rejecting unknown values."""

    if not isinstance(value, str):
        raise TypeError(
            "SINQ codebook must be one of 'uniform', 'nf4' or 'nf3', "
            f"got {type(value).__name__}."
        )
    codebook = value.strip().lower()
    if codebook not in _CODEBOOKS:
        raise ValueError(
            "SINQ codebook must be one of 'uniform', 'nf4' or 'nf3', "
            f"got {value!r}."
        )
    return codebook


def codebook_tensor(
    codebook: str,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the fixed codebook levels for one SINQ codebook name."""

    codebook = normalize_sinq_codebook(codebook)
    values = _CODEBOOKS[codebook]
    if values is None:
        raise ValueError("The uniform SINQ grid has no codebook tensor.")
    return torch.tensor(values, device=device, dtype=dtype)


def _std_or_zero(value: torch.Tensor, dim: int) -> torch.Tensor:
    """Sample standard deviation (``torch.std``) with finite degenerate lanes.

    ``torch.std`` uses the unbiased estimator by default.  A lane with fewer
    than two elements (or a non-finite input) has no usable spread; treating
    it as zero lets the caller's clamp choose the neutral scale.
    """

    if value.shape[dim] < 2:
        return value.new_zeros(value.shape[:dim] + value.shape[dim + 1:])
    if (
        value.device.type == "cuda"
        and value.ndim > 1
        and dim != value.ndim - 1
        and value.numel() > _STD_CHUNK_ELEMENTS
    ):
        # PyTorch's CUDA reduction workspace scales with the reduced tensor
        # even though each output lane is independent. Split an independent
        # axis so every lane still sees the identical reduction order and the
        # bounded slices produce bitwise-equal values.
        axes = [
            axis
            for axis in range(value.ndim)
            if axis != dim and value.shape[axis] > 1
        ]
        for axis in axes:
            axis_size = value.shape[axis]
            elements_per_slice = value.numel() // axis_size
            output_per_slice = (
                value.numel()
                // (value.shape[dim] * axis_size)
            )
            # PyTorch's CUDA reduction selects a vectorized schedule once the
            # slice has at least 128 output lanes; smaller slices can round
            # differently. Keep every piece at or above that floor so the
            # bounded path is bitwise equal to the full reduction.
            minimum_chunk = max(
                1, (128 + max(output_per_slice, 1) - 1) // max(output_per_slice, 1)
            )
            chunk = max(1, _STD_CHUNK_ELEMENTS // max(elements_per_slice, 1))
            if chunk >= axis_size or chunk < minimum_chunk:
                continue
            count = (axis_size + chunk - 1) // chunk
            base, extra = divmod(axis_size, count)
            if base < minimum_chunk:
                continue
            pieces = []
            start = 0
            for index in range(count):
                size = base + (1 if index < extra else 0)
                pieces.append(
                    torch.std(value.narrow(axis, start, size), dim=dim)
                )
                start += size
            cat_dim = axis if axis < dim else axis - 1
            std = torch.cat(pieces, dim=cat_dim)
            break
        else:
            std = torch.std(value, dim=dim)
    else:
        std = torch.std(value, dim=dim)
    return torch.nan_to_num(std, nan=0.0, posinf=1e3, neginf=0.0)


def _imbalance(row_std: torch.Tensor, col_std: torch.Tensor) -> torch.Tensor:
    """Per-tile max/min standard-deviation ratio used by the Sinkhorn search."""

    smallest = torch.minimum(row_std.amin(dim=1), col_std.amin(dim=1)).clamp_min(1e-12)
    largest = torch.maximum(row_std.amax(dim=1), col_std.amax(dim=1))
    return largest / smallest


def _sinkhorn_scales(
    blocks: torch.Tensor,
    iters: int,
    *,
    clip_min: float = 1e-3,
    clip_max: float = 1e3,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize ``[tiles, out, in]`` blocks with Sinkhorn row/column scales.

    Each iteration nudges the row and column multipliers toward equal
    standard deviation.  The best imbalance seen during the walk is kept, and
    an early gate freezes a tile once an update makes it worse.  The return
    values are ``(normalized, row_scale, col_scale)`` with row scale shaped
    ``[tiles, out, 1]`` and column scale shaped ``[tiles, 1, in]``.
    """

    m = blocks.to(dtype=torch.float32)
    tiles, rows, columns = m.shape
    dtype = m.dtype
    device = m.device

    row_std = _std_or_zero(m, dim=2)
    col_std = _std_or_zero(m, dim=1)
    target = torch.minimum(
        row_std.amin(dim=1),
        col_std.amin(dim=1),
    ).clamp(clip_min, clip_max) + eps

    # Compare every candidate with the same objective, including the
    # unscaled tile. The clamp only bounds the target and update steps.
    best = _imbalance(row_std, col_std)
    best_mu_col = torch.ones((tiles, columns), dtype=dtype, device=device)
    best_mu_row = torch.ones((tiles, rows, 1), dtype=dtype, device=device)
    gate = torch.zeros((tiles,), dtype=dtype, device=device)

    log_mu_col = torch.zeros((tiles, columns), dtype=dtype, device=device)
    log_mu_row = torch.zeros((tiles, rows, 1), dtype=dtype, device=device)
    current = torch.empty_like(m)

    for _ in range(max(int(iters), 0)):
        # Propose a new pair of multipliers from the current tile.
        running = 1.0 - gate
        std_row = row_std.clamp(clip_min, clip_max)
        std_col = col_std.clamp(clip_min, clip_max)
        sal_col = (std_col / target.unsqueeze(1)).clamp(0.7, 2.0).log()
        sal_row = (std_row.unsqueeze(2) / target.unsqueeze(1).unsqueeze(2)).clamp(0.7, 2.0).log()
        log_mu_col = (log_mu_col + sal_col * running.unsqueeze(1)).clamp(-0.3, 10.0)
        log_mu_row = (log_mu_row + sal_row * running.unsqueeze(1).unsqueeze(2)).clamp(-0.3, 10.0)

        # Score this update, including the last one in the iteration budget.
        mu_col = log_mu_col.exp()
        mu_row = log_mu_row.exp()
        torch.div(m, mu_col.unsqueeze(1), out=current)
        current.div_(mu_row)
        row_std = _std_or_zero(current, dim=2)
        col_std = _std_or_zero(current, dim=1)
        imbalance = _imbalance(row_std, col_std)
        better = imbalance <= best

        best = torch.minimum(best, imbalance)
        best_mu_col = torch.where(better.unsqueeze(1), mu_col, best_mu_col)
        best_mu_row = torch.where(better.unsqueeze(1).unsqueeze(2), mu_row, best_mu_row)
        gate = torch.clamp(gate + (~better).to(dtype), max=1.0)

    torch.div(m, best_mu_col.unsqueeze(1), out=current)
    current.div_(best_mu_row)
    return current, best_mu_row, best_mu_col.unsqueeze(1)


def _kurtosis_tensor(weight: torch.Tensor) -> torch.Tensor:
    """Standard (non-Fisher) kurtosis of every weight element as a scalar tensor."""

    flat = weight.detach().to(dtype=torch.float32).reshape(-1)
    if flat.numel() == 0:
        return weight.new_zeros((), dtype=torch.float32)
    # Kurtosis is scale-invariant. Work in units of the largest magnitude
    # so both moments are representable even for very small or large weights.
    tiny = torch.finfo(flat.dtype).tiny
    scaled = flat / flat.abs().amax().clamp_min(tiny)
    scaled.sub_(scaled.mean())
    squared = scaled.pow_(2)
    variance = squared.mean()
    fourth = squared.pow_(2).mean()
    return fourth / variance.pow(2).clamp_min(tiny)


def _kurtosis(weight: torch.Tensor) -> float:
    """Standard (non-Fisher) kurtosis of every weight element."""

    return float(_kurtosis_tensor(weight).item())


def _kurtosis_tiles(blocks: torch.Tensor) -> torch.Tensor:
    """Standard (non-Fisher) kurtosis of every tile in ``[tiles, ...]`` blocks."""

    tiles = blocks.shape[0]
    flat = blocks.reshape(tiles, -1).to(dtype=torch.float32)
    if flat.numel() == 0:
        return flat.new_zeros(tiles)
    tiny = torch.finfo(flat.dtype).tiny
    scaled = flat / flat.abs().amax(dim=1, keepdim=True).clamp_min(tiny)
    # Reuse the private normalized tile for both moments during quantization.
    # Autograd needs the bases of both powers intact for backward.
    scaled.sub_(scaled.mean(dim=1, keepdim=True))
    squared = scaled.pow(2) if scaled.requires_grad else scaled.pow_(2)
    variance = squared.mean(dim=1)
    fourth = (squared.pow(2) if squared.requires_grad else squared.pow_(2)).mean(dim=1)
    return fourth / variance.pow(2).clamp_min(tiny)


class SINQ(RTN):
    """Weight-only SINQ quantizer.

    The class reuses RTN's module normalization, device handling and
    ``narrowing_loses_codes`` recovery, but replaces the per-block fit with a
    Sinkhorn-normalized affine fit.  The returned tensors use the GPTQ packing
    convention: ``scales``/``zeros`` are ``[out_features, num_groups]`` and
    ``g_idx`` is the input-channel group index.

    ``awq_scale`` is the optional A-SINQ per-input-channel scale.  It is
    folded into the weight before the affine fit and replaces the Sinkhorn
    column estimate; its inverse is folded into the returned ``sinq_scale``.
    """

    def __init__(
        self,
        module,
        qcfg: SINQConfig,
        awq_scale: torch.Tensor | None = None,
        *,
        replay_stored_codebook_scale: bool = False,
    ):
        super().__init__(module=module, qcfg=qcfg)
        self._replay_stored_codebook_scale = replay_stored_codebook_scale
        self.sinkhorn_stats: dict[str, object] | None = None
        self.sinq_scale: torch.Tensor | None = None
        if awq_scale is not None:
            awq_scale = torch.as_tensor(awq_scale, dtype=torch.float32)
            if awq_scale.ndim != 1 or awq_scale.numel() != self._original_columns:
                raise ValueError(
                    "SINQ awq_scale must be a one-dimensional tensor with one "
                    f"value per input channel ({self._original_columns}), got "
                    f"shape {tuple(awq_scale.shape)}."
                )
            if not bool(torch.isfinite(awq_scale).all()) or bool((awq_scale <= 0).any()):
                raise ValueError("SINQ awq_scale values must be finite and positive.")
        self.awq_scale = awq_scale

    def _sinkhorn_or_identity(
        self,
        blocks: torch.Tensor,
        *,
        apply: bool,
        iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not apply:
            tiles, rows, columns = blocks.shape
            row_scale = torch.ones((tiles, rows, 1), dtype=torch.float32, device=blocks.device)
            col_scale = torch.ones((tiles, 1, columns), dtype=torch.float32, device=blocks.device)
            return blocks, row_scale, col_scale
        return _sinkhorn_scales(blocks, iters)

    @staticmethod
    def _tile_gate(blocks: torch.Tensor, threshold: float | None) -> torch.Tensor:
        """Return the per-tile Sinkhorn mask for the configured threshold."""

        if threshold is None:
            return torch.ones((blocks.shape[0],), dtype=torch.bool, device=blocks.device)
        kurtosis = _kurtosis_tiles(blocks)
        return torch.isfinite(kurtosis) & (kurtosis <= float(threshold))

    def _fit_tiles(
        self,
        blocks: torch.Tensor,
        *,
        apply: bool | torch.Tensor,
        iters: int,
        weight_dtype: torch.dtype,
        awq_scale: torch.Tensor | None = None,
        codes_out: torch.Tensor | None = None,
        selected_tiles: int | None = None,
        validate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit one batch of equal-width tiles.

        Returns replay weights without the column scale, stored row scales,
        zero points, and the per-tile column scales. A tensor mask fits the
        gated and normalized tiles separately, so a gated tile keeps the exact
        identity/RTN grid instead of a float32 round trip through Sinkhorn.

        A-SINQ folds the activation-aware scale into the tile before the fit.
        The calibrated column scale replaces Sinkhorn's estimate, and the
        inverse scale is divided out of the stored column scale.
        """

        scale_view = None
        if awq_scale is not None:
            if awq_scale.ndim == 1:
                awq_scale = awq_scale.reshape(1, 1, blocks.shape[2])
            scale_view = awq_scale.to(device=blocks.device, dtype=torch.float32)
            blocks = blocks.to(dtype=torch.float32) * scale_view
            # The calibrated column scale replaces the Sinkhorn estimate.
            apply = False

        if isinstance(apply, torch.Tensor):
            mask = apply.to(device=blocks.device, dtype=torch.bool).reshape(-1)
            if mask.numel() != blocks.shape[0]:
                raise ValueError(
                    "SINQ tile gate must have one entry per tile, got "
                    f"{mask.numel()} entries for {blocks.shape[0]} tiles."
                )
            if selected_tiles is None:
                selected_tiles = int(mask.sum())
            if selected_tiles == mask.numel():
                return self._fit_tiles(
                    blocks,
                    apply=True,
                    iters=iters,
                    weight_dtype=weight_dtype,
                    codes_out=codes_out,
                    validate=validate,
                )
            if selected_tiles == 0:
                return self._fit_tiles(
                    blocks,
                    apply=False,
                    iters=iters,
                    weight_dtype=weight_dtype,
                    codes_out=codes_out,
                    validate=validate,
                )
            tiles, rows, width = blocks.shape
            dequant = torch.empty(
                (tiles, rows, width), dtype=torch.float32, device=blocks.device
            )
            stored_scale = torch.empty(
                (tiles, rows, 1), dtype=torch.float32, device=blocks.device
            )
            zero = torch.empty(
                (tiles, rows, 1), dtype=torch.float32, device=blocks.device
            )
            col_scale = torch.empty(
                (tiles, 1, width), dtype=torch.float32, device=blocks.device
            )
            for flag, selected in ((True, mask), (False, ~mask)):
                part_blocks = blocks[selected]
                part_codes = torch.empty_like(part_blocks, dtype=torch.uint8) if codes_out is not None else None
                part_dequant, part_scale, part_zero, part_col = self._fit_tiles(
                    part_blocks,
                    apply=flag,
                    iters=iters,
                    weight_dtype=weight_dtype,
                    codes_out=part_codes,
                    validate=validate,
                )
                if part_codes is not None:
                    codes_out[selected] = part_codes
                dequant[selected] = part_dequant.to(torch.float32)
                stored_scale[selected] = part_scale.to(torch.float32)
                zero[selected] = part_zero.to(torch.float32)
                col_scale[selected] = part_col.to(torch.float32)
            if scale_view is not None:
                col_scale = col_scale / scale_view
            if validate:
                self._require_representable_fit(
                    blocks=blocks,
                    dequant=dequant,
                    stored_scale=stored_scale,
                    zero=zero,
                    col_scale=col_scale,
                    awq=scale_view is not None,
                )
            return dequant, stored_scale, zero, col_scale

        tiles, rows, width = blocks.shape
        normalized, row_scale, col_scale = self._sinkhorn_or_identity(
            blocks, apply=apply, iters=iters
        )

        if self.qcfg.codebook != "uniform":
            dequant, stored_scale, zero = self._fit_codebook_tiles(
                normalized,
                row_scale,
                self.qcfg.codebook,
                codes_out=codes_out,
                replay_stored_scale=self._replay_stored_codebook_scale,
                validate=validate,
            )
            if scale_view is not None:
                col_scale = col_scale / scale_view
            if validate:
                self._require_representable_fit(
                    blocks=blocks,
                    dequant=dequant,
                    stored_scale=stored_scale,
                    zero=zero,
                    col_scale=col_scale,
                    awq=scale_view is not None,
                )
            return dequant, stored_scale, zero, col_scale

        flat = normalized.reshape(tiles * rows, width)
        if apply:
            limits = FitLimits.for_dtype(
                weight_dtype,
                restore_factor=row_scale.reshape(tiles * rows),
                bound_fp32=True,
            )
        else:
            # The identity normalization returns unit row scales. A scalar
            # limit avoids validating a full unit tensor on the host for
            # every fit.
            limits = FitLimits.for_dtype(weight_dtype, bound_fp32=True)
        self.quantizer.fit_weight(flat, limits)
        dequant = self.quantizer.quantize(flat).reshape(tiles, rows, width)
        stored_scale = self.quantizer.scale.reshape(tiles, rows, 1)
        if apply:
            dequant.mul_(row_scale)
            stored_scale = stored_scale * row_scale
        zero = self.quantizer.zero.reshape(tiles, rows, 1)
        if scale_view is not None:
            col_scale = col_scale / scale_view
        if validate:
            self._require_representable_fit(
                blocks=blocks,
                dequant=dequant,
                stored_scale=stored_scale,
                zero=zero,
                col_scale=col_scale,
                awq=scale_view is not None,
            )
        return dequant, stored_scale, zero, col_scale

    @staticmethod
    def _require_representable_fit(
        *,
        blocks: torch.Tensor,
        dequant: torch.Tensor,
        stored_scale: torch.Tensor,
        zero: torch.Tensor,
        col_scale: torch.Tensor,
        awq: bool,
    ) -> None:
        """Reject a fit whose folded or persisted tensors are not representable."""

        finite = (
            torch.isfinite(blocks).all()
            & torch.isfinite(dequant).all()
            & torch.isfinite(stored_scale).all()
            & torch.isfinite(zero).all()
            & torch.isfinite(col_scale).all()
            & (col_scale > 0).all()
        )
        if bool(finite):
            return
        if awq:
            raise ValueError(
                "SINQ A-SINQ scale fold produced non-finite values or a "
                "non-positive column scale; awq_scale is outside the "
                "representable range."
            )
        raise ValueError(
            "SINQ fit produced non-finite values or a non-positive column scale."
        )

    def _fit_codebook_tiles(
        self,
        normalized: torch.Tensor,
        row_scale: torch.Tensor,
        codebook: str,
        *,
        codes_out: torch.Tensor | None = None,
        replay_stored_scale: bool = False,
        validate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit the NF4/NF3 grid on a Sinkhorn-normalized tile.

        The published NF path centers each row by its mean, divides by the
        largest centered magnitude, and selects the nearest codebook level.
        The stored zero is the continuous ``-mean / step`` shift; the
        inference kernel subtracts it before applying the stored step.

        The step floor follows the tile magnitude and the checkpoint's FP16
        scale storage instead of an absolute value, so a small tile keeps its
        own resolution. A constant row still receives a positive step and a
        finite zero point.

        A tile whose magnitude can overflow the FP32 centering step is first
        divided by its largest magnitude. The nearest-code search is
        scale-invariant, so the division keeps the mean, centered spread, and
        zero point finite for extreme or damaged checkpoints. The stored scale
        is multiplied back afterwards; a tile whose reconstructed scale still
        overflows FP32 is rejected instead of emitting NaN weights.
        """

        levels = codebook_tensor(
            codebook,
            device=normalized.device,
            dtype=torch.float32,
        )
        width = normalized.shape[2]
        absmax = normalized.abs().amax(dim=2, keepdim=True)
        # Only scale when the row maximum can overflow the mean sum below.
        max_float = torch.finfo(torch.float32).max
        safe_limit = max_float / (4.0 * max(width, 1))
        unit = torch.where(absmax > safe_limit, absmax, torch.ones_like(absmax))
        scaled = normalized / unit
        mean = scaled.mean(dim=2, keepdim=True)
        scaled.sub_(mean)
        # The floor is relative to the tile magnitude and to the FP16 scale
        # the checkpoint can store. An absolute floor would coarsen every
        # small-magnitude tile, including A-SINQ tiles shrunk by the fold.
        step_floor = torch.maximum(
            (absmax / unit) * torch.finfo(scaled.dtype).eps,
            SCALE_STORAGE_FLOOR / (unit * row_scale),
        )
        step = torch.maximum(
            scaled.abs().amax(dim=2, keepdim=True), step_floor
        )
        zero = -mean / step
        if validate and not bool(torch.isfinite(step).all() and torch.isfinite(zero).all()):
            raise ValueError(
                f"SINQ {codebook.upper()} codebook fit produced a non-finite "
                "step or zero point; the weight tile is not finite."
            )
        coordinates = scaled.div_(step)
        width = coordinates.shape[2]
        rows = coordinates.shape[0] * coordinates.shape[1]
        coordinate_rows = coordinates.reshape(rows, width)
        weights_per_chunk = max(1, _CODEBOOK_CHUNK_ELEMENTS // levels.numel())
        rows_per_chunk = max(1, weights_per_chunk // width)

        codes_direct = None
        codes_full = None
        if codes_out is not None:
            if codes_out.is_contiguous() and codes_out.shape == coordinates.shape:
                codes_direct = codes_out.view(-1)
            else:
                codes_full = torch.empty_like(coordinates, dtype=torch.uint8)
        codes_full_rows = (
            codes_full.reshape(rows, width) if codes_full is not None else None
        )

        # The codebook fit needs one code per weight only to gather levels and
        # copy into ``codes_out``. Keep that plane in the destination dtype and
        # fill it one distance chunk at a time instead of materializing a
        # full INT64 index plane beside the gathered FP32 values.
        values = torch.empty_like(
            coordinates, memory_format=torch.contiguous_format
        )
        value_rows = values.reshape(rows, width)
        value_flat = values.reshape(-1)
        zero_rows = zero.reshape(rows, 1)
        # Reuse one bounded INT64 index scratch across distance chunks; the
        # destination code plane stays in its uint8 storage dtype.
        code_buffer = torch.empty(
            (min(rows_per_chunk, rows), width),
            dtype=torch.int64,
            device=coordinates.device,
        )
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            code_chunk = code_buffer[: stop - start]
            distances = (coordinate_rows[start:stop, :, None] - levels).abs_()
            # Each weight still sees all levels in order. argmin keeps the
            # first level when two computed distances are equal.
            torch.argmin(distances, dim=-1, out=code_chunk)
            del distances
            if codes_direct is not None:
                codes_direct[start * width : stop * width].copy_(
                    code_chunk.reshape(-1)
                )
            elif codes_full_rows is not None:
                codes_full_rows[start:stop].copy_(code_chunk)
            torch.index_select(
                levels,
                0,
                code_chunk.reshape(-1),
                out=value_flat[start * width : stop * width],
            )
            value_rows[start:stop].sub_(zero_rows[start:stop])
        if codes_full is not None:
            codes_out.copy_(codes_full)

        stored_scale = step * unit * row_scale
        if replay_stored_scale:
            # A-SINQ scores the same step that its fitted codes will use
            # after packing. The scorer rejects unrepresentable scales.
            decoded_scale = stored_scale.to(torch.float16).float()
            usable = torch.isfinite(decoded_scale) & (decoded_scale > 0.0)
            values.mul_(torch.where(usable, decoded_scale, 1.0))
        else:
            values.mul_(step).mul_(unit).mul_(row_scale)
        dequant = values
        if validate and not bool(
            torch.isfinite(dequant).all() and torch.isfinite(stored_scale).all()
        ):
            raise ValueError(
                f"SINQ {codebook.upper()} codebook fit exceeds the FP32 "
                "storage range; the weight tile cannot be represented."
            )
        return dequant, stored_scale, zero
    def _tile_gate_for(
        self,
        blocks: torch.Tensor,
        *,
        apply_sinkhorn: bool,
        threshold: float | None,
        gate_scope: str,
    ) -> bool | torch.Tensor:
        """Resolve the Sinkhorn mask for one batch of equal-shaped tiles."""

        if gate_scope == "group" and not apply_sinkhorn:
            return self._tile_gate(blocks, threshold)
        return apply_sinkhorn

    def _fit_tile_batch(
        self,
        blocks: torch.Tensor,
        *,
        apply_sinkhorn: bool,
        threshold: float | None,
        gate_scope: str,
        weight_dtype: torch.dtype,
        awq_scale: torch.Tensor | None = None,
        codes_out: torch.Tensor | None = None,
        validate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Fit a tile batch and return its number of selected Sinkhorn tiles."""

        if awq_scale is not None:
            # A-SINQ's calibrated scale replaces the Sinkhorn column
            # estimate, so no tile is normalized in this pass.
            gate: bool | torch.Tensor = False
        else:
            gate = self._tile_gate_for(
                blocks,
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
            )
        selected_tiles = int(gate.sum()) if isinstance(gate, torch.Tensor) else int(gate) * blocks.shape[0]
        dequant, stored_scale, zero, col_scale = self._fit_tiles(
            blocks,
            apply=gate,
            iters=self.qcfg.sinkhorn_iters,
            weight_dtype=weight_dtype,
            awq_scale=awq_scale,
            codes_out=codes_out,
            selected_tiles=selected_tiles,
            validate=validate,
        )
        return dequant, stored_scale, zero, col_scale, selected_tiles

    def _quantize_1d(
        self,
        weights: torch.Tensor,
        *,
        group_size: int,
        apply_sinkhorn: bool,
        threshold: float | None,
        gate_scope: str,
        awq_scale: torch.Tensor | None = None,
        codes_out: torch.Tensor | None = None,
        validate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        """Fit one full-width tile per input group (the original layout)."""

        out_features, valid_cols = weights.shape
        full_groups, remainder = divmod(valid_cols, group_size)
        num_groups = full_groups + (1 if remainder else 0)
        quantized = torch.empty(
            (out_features, valid_cols), dtype=torch.float32, device=weights.device
        )
        scale_chunks: list[torch.Tensor] = []
        zero_chunks: list[torch.Tensor] = []
        col_chunks: list[torch.Tensor] = []
        applied_tiles = 0
        total_tiles = 0

        tiles_per_chunk = max(
            1,
            _SINKHORN_CHUNK_ELEMENTS // max(out_features * group_size, 1),
        )
        for group_start in range(0, full_groups, tiles_per_chunk):
            group_stop = min(group_start + tiles_per_chunk, full_groups)
            tiles = group_stop - group_start
            col_start = group_start * group_size
            col_stop = group_stop * group_size
            blocks = (
                weights[:, col_start:col_stop]
                .reshape(out_features, tiles, group_size)
                .permute(1, 0, 2)
                .contiguous()
            )
            block_codes = torch.empty_like(blocks, dtype=torch.uint8) if codes_out is not None else None
            block_awq_scale = (
                awq_scale[col_start:col_stop].reshape(tiles, 1, group_size)
                if awq_scale is not None
                else None
            )
            dequant, stored_scale, zero, col_scale, selected_tiles = self._fit_tile_batch(
                blocks,
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
                weight_dtype=self.module.weight.dtype,
                awq_scale=block_awq_scale,
                codes_out=block_codes,
                validate=validate,
            )
            if block_codes is not None:
                codes_out[:, col_start:col_stop].view(out_features, tiles, group_size).copy_(
                    block_codes.transpose(0, 1)
                )
            total_tiles += blocks.shape[0]
            applied_tiles += selected_tiles
            quantized[:, col_start:col_stop].view(
                out_features, tiles, group_size
            ).copy_(
                dequant.permute(1, 0, 2)
            )
            scale_chunks.append(stored_scale.squeeze(-1).transpose(0, 1))
            zero_chunks.append(zero.squeeze(-1).transpose(0, 1))
            col_chunks.append(col_scale.reshape(-1))

        if remainder:
            col_start = full_groups * group_size
            block = weights[:, col_start:col_start + remainder]
            block_awq_scale = (
                awq_scale[col_start:col_start + remainder].reshape(1, 1, remainder)
                if awq_scale is not None
                else None
            )
            dequant, stored_scale, zero, col_scale, selected_tiles = self._fit_tile_batch(
                block.unsqueeze(0),
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
                weight_dtype=self.module.weight.dtype,
                awq_scale=block_awq_scale,
                codes_out=codes_out[:, col_start:].unsqueeze(0) if codes_out is not None else None,
                validate=validate,
            )
            total_tiles += 1
            applied_tiles += selected_tiles
            quantized[:, col_start:col_start + remainder] = dequant.squeeze(0)
            scale_chunks.append(stored_scale.squeeze(0))
            zero_chunks.append(zero.squeeze(0))
            col_chunks.append(col_scale.reshape(-1))

        scale = torch.cat(scale_chunks, dim=1)
        zero = torch.cat(zero_chunks, dim=1)
        sinq_scale = torch.cat(col_chunks, dim=0).reshape(-1)
        return quantized, scale, zero, sinq_scale, applied_tiles, total_tiles, num_groups

    def _quantize_2d(
        self,
        weights: torch.Tensor,
        *,
        group_size: int,
        apply_sinkhorn: bool,
        threshold: float | None,
        gate_scope: str,
        awq_scale: torch.Tensor | None = None,
        codes_out: torch.Tensor | None = None,
        validate: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        """Fit square ``group_size`` tiles along both matrix axes.

        A row-block scale is folded into the GPTQ-shaped ``scales`` tensor and
        the per-tile input-column scale is stored as a ``[row_tiles,
        in_features]`` ``sinq_scale``. Partial final row and column blocks are
        fitted as their own tiles.
        """

        out_features, valid_cols = weights.shape
        tile = group_size
        n_row_tiles = math.ceil(out_features / tile)
        n_col_tiles = math.ceil(valid_cols / tile)
        quantized = torch.empty(
            (out_features, valid_cols), dtype=torch.float32, device=weights.device
        )
        scale = torch.empty(
            (n_col_tiles, out_features), dtype=torch.float32, device=weights.device
        )
        zero = torch.empty_like(scale)
        sinq_scale = torch.empty(
            (n_row_tiles, valid_cols), dtype=torch.float32, device=weights.device
        )
        applied_tiles = 0
        total_tiles = 0
        weight_dtype = self.module.weight.dtype

        def fit(
            blocks: torch.Tensor,
            block_awq_scale: torch.Tensor | None = None,
            block_codes: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            nonlocal applied_tiles, total_tiles
            dequant, stored_scale, zeros, col_scale, selected_tiles = self._fit_tile_batch(
                blocks,
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
                weight_dtype=weight_dtype,
                awq_scale=block_awq_scale,
                codes_out=block_codes,
                validate=validate,
            )
            total_tiles += blocks.shape[0]
            applied_tiles += selected_tiles
            return dequant, stored_scale, zeros, col_scale

        full_rows = (out_features // tile) * tile
        full_cols = (valid_cols // tile) * tile
        full_row_tiles = full_rows // tile
        full_col_tiles = full_cols // tile
        tiles_per_chunk = max(1, _SINKHORN_CHUNK_ELEMENTS // max(tile * tile, 1))

        # Full square tiles, batched across output-row tiles so one call fills
        # the temporary budget instead of launching once per row block. Each
        # chunk is a tile rectangle. Copy each fitted batch directly into
        # the destination views after restoring the row/column order.
        # Every tile is fitted independently.
        col_tiles_per_chunk = (
            min(full_col_tiles, tiles_per_chunk) if full_col_tiles else 1
        )
        row_tiles_per_chunk = max(1, tiles_per_chunk // col_tiles_per_chunk)
        for row_start_tile in range(0, full_row_tiles, row_tiles_per_chunk):
            row_stop_tile = min(row_start_tile + row_tiles_per_chunk, full_row_tiles)
            n_row = row_stop_tile - row_start_tile
            row_start = row_start_tile * tile
            row_stop = row_stop_tile * tile
            for col_start_tile in range(0, full_col_tiles, col_tiles_per_chunk):
                col_stop_tile = min(
                    col_start_tile + col_tiles_per_chunk, full_col_tiles
                )
                n_col = col_stop_tile - col_start_tile
                col_start = col_start_tile * tile
                col_stop = col_stop_tile * tile
                blocks = (
                    weights[row_start:row_stop, col_start:col_stop]
                    .reshape(n_row, tile, n_col, tile)
                    .permute(0, 2, 1, 3)
                    .reshape(n_row * n_col, tile, tile)
                    .contiguous()
                )
                block_codes = torch.empty_like(blocks, dtype=torch.uint8) if codes_out is not None else None
                dequant, stored_scale, zeros, col_scale = fit(
                    blocks,
                    (
                        awq_scale[col_start:col_stop]
                        .reshape(n_col, 1, tile)
                        .repeat(n_row, 1, 1)
                        if awq_scale is not None
                        else None
                    ),
                    block_codes,
                )
                if block_codes is not None:
                    codes_out[row_start:row_stop, col_start:col_stop].view(n_row, tile, n_col, tile).copy_(
                        block_codes.view(n_row, n_col, tile, tile).transpose(1, 2)
                    )
                quantized[row_start:row_stop, col_start:col_stop].view(
                    n_row, tile, n_col, tile
                ).copy_(dequant.view(n_row, n_col, tile, tile).transpose(1, 2))
                scale[col_start_tile:col_stop_tile, row_start:row_stop].view(
                    n_col, n_row, tile
                ).copy_(stored_scale.view(n_row, n_col, tile).transpose(0, 1))
                zero[col_start_tile:col_stop_tile, row_start:row_stop].view(
                    n_col, n_row, tile
                ).copy_(zeros.view(n_row, n_col, tile).transpose(0, 1))
                sinq_scale[row_start_tile:row_stop_tile, col_start:col_stop] = (
                    col_scale.reshape(n_row, n_col * tile)
                )
                # Drop the fitted scratch before materializing the next batch.
                del blocks, block_codes, dequant, stored_scale, zeros, col_scale

        row_remainder = out_features - full_rows
        col_remainder = valid_cols - full_cols

        # Partial output-row block against the full input columns.
        if row_remainder and full_col_tiles:
            edge_chunk = max(1, _SINKHORN_CHUNK_ELEMENTS // (row_remainder * tile))
            for col_start_tile in range(0, full_col_tiles, edge_chunk):
                col_stop_tile = min(col_start_tile + edge_chunk, full_col_tiles)
                n_col = col_stop_tile - col_start_tile
                col_start = col_start_tile * tile
                col_stop = col_stop_tile * tile
                blocks = (
                    weights[full_rows:, col_start:col_stop]
                    .reshape(row_remainder, n_col, tile)
                    .transpose(0, 1)
                    .contiguous()
                )
                block_codes = torch.empty_like(blocks, dtype=torch.uint8) if codes_out is not None else None
                dequant, stored_scale, zeros, col_scale = fit(
                    blocks,
                    awq_scale[col_start:col_stop].reshape(n_col, 1, tile)
                    if awq_scale is not None
                    else None,
                    block_codes,
                )
                if block_codes is not None:
                    codes_out[full_rows:, col_start:col_stop].view(row_remainder, n_col, tile).copy_(
                        block_codes.transpose(0, 1)
                    )
                quantized[full_rows:, col_start:col_stop].view(
                    row_remainder, n_col, tile
                ).copy_(dequant.transpose(0, 1))
                scale[col_start_tile:col_stop_tile, full_rows:] = stored_scale.squeeze(-1)
                zero[col_start_tile:col_stop_tile, full_rows:] = zeros.squeeze(-1)
                sinq_scale[full_row_tiles, col_start:col_stop] = col_scale.reshape(-1)
                del blocks, block_codes, dequant, stored_scale, zeros, col_scale

        # Partial input-column block against the full output rows.
        if col_remainder and full_row_tiles:
            edge_chunk = max(1, _SINKHORN_CHUNK_ELEMENTS // (tile * col_remainder))
            edge_awq_scale = awq_scale[full_cols:] if awq_scale is not None else None
            for row_start_tile in range(0, full_row_tiles, edge_chunk):
                row_stop_tile = min(row_start_tile + edge_chunk, full_row_tiles)
                row_start = row_start_tile * tile
                row_stop = row_stop_tile * tile
                blocks = weights[row_start:row_stop, full_cols:].reshape(
                    row_stop_tile - row_start_tile, tile, col_remainder
                )
                block_codes = torch.empty_like(blocks, dtype=torch.uint8) if codes_out is not None else None
                dequant, stored_scale, zeros, col_scale = fit(blocks, edge_awq_scale, block_codes)
                if block_codes is not None:
                    codes_out[row_start:row_stop, full_cols:].copy_(
                        block_codes.reshape(row_stop - row_start, col_remainder)
                    )
                quantized[row_start:row_stop, full_cols:] = dequant.reshape(
                    row_stop - row_start, col_remainder
                )
                scale[full_col_tiles, row_start:row_stop] = stored_scale.reshape(-1)
                zero[full_col_tiles, row_start:row_stop] = zeros.reshape(-1)
                sinq_scale[row_start_tile:row_stop_tile, full_cols:] = col_scale.squeeze(1)
                del blocks, block_codes, dequant, stored_scale, zeros, col_scale

        # Bottom-right partial corner.
        if row_remainder and col_remainder:
            dequant, stored_scale, zeros, col_scale = fit(
                weights[full_rows:, full_cols:].unsqueeze(0),
                awq_scale[full_cols:] if awq_scale is not None else None,
                codes_out[full_rows:, full_cols:].unsqueeze(0) if codes_out is not None else None,
            )
            quantized[full_rows:, full_cols:] = dequant.squeeze(0)
            scale[full_col_tiles, full_rows:] = stored_scale.squeeze(0).squeeze(-1)
            zero[full_col_tiles, full_rows:] = zeros.squeeze(0).squeeze(-1)
            sinq_scale[full_row_tiles, full_cols:] = col_scale.reshape(-1)

        # The quantizer contract and the GPTQ packers use ``[out_features,
        # num_groups]``; the 2D placement above indexes ``[group, out]``.
        return (
            quantized,
            scale.t().contiguous(),
            zero.t().contiguous(),
            sinq_scale,
            applied_tiles,
            total_tiles,
            n_col_tiles,
        )

    def _quantize_tensor(
        self,
        weights: torch.Tensor,
        weight_dtype: torch.dtype,
        *,
        awq_scale: torch.Tensor | None = None,
        codes_out: torch.Tensor | None = None,
        kurtosis: float | None = None,
        apply_sinkhorn: bool | None = None,
        group_size: int | None = None,
        validate: bool = True,
    ) -> SinqTiles:
        """Quantize one ``[out, in]`` FP32 weight tensor.

        The weight tensor and all returned tensors stay in ``[out, in]`` order;
        ``Conv1D`` transposition is the caller's job.  The candidate-scoring
        path reads only ``replay`` and ``sinq_scale``.
        """

        valid_cols = weights.shape[1]
        if valid_cols <= 0:
            raise ValueError("SINQ requires at least one input channel.")
        if group_size is None:
            group_size = self.qcfg.group_size
            if group_size == -1:
                group_size = valid_cols
        if group_size <= 0:
            raise ValueError(f"SINQ group_size must be positive or -1, got {group_size}.")

        if kurtosis is None:
            kurtosis = _kurtosis(weights)
        threshold = self.qcfg.kurtosis_threshold
        if apply_sinkhorn is None:
            apply_sinkhorn = threshold is None or (
                math.isfinite(kurtosis) and kurtosis <= float(threshold)
            )
        if awq_scale is not None:
            # A-SINQ supplies the calibrated input-column scale. Sinkhorn's
            # column estimate is proportional to the column magnitude of the
            # folded tile, so it would divide the calibration back out
            # (measured in docs/sinq.md); its row axis is redundant with the
            # per-group affine scale. The calibrated scale therefore replaces
            # the Sinkhorn walk instead of stacking on top of it.
            apply_sinkhorn = False
        gate_scope = self.qcfg.gate_scope
        tiling_mode = self.qcfg.tiling_mode

        if tiling_mode == "2d":
            (
                quantized,
                scale,
                zero,
                sinq_scale,
                applied_tiles,
                total_tiles,
                num_groups,
            ) = self._quantize_2d(
                weights,
                group_size=group_size,
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
                awq_scale=awq_scale,
                codes_out=codes_out,
                validate=validate,
            )
        else:
            (
                quantized,
                scale,
                zero,
                sinq_scale,
                applied_tiles,
                total_tiles,
                num_groups,
            ) = self._quantize_1d(
                weights,
                group_size=group_size,
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
                awq_scale=awq_scale,
                codes_out=codes_out,
                validate=validate,
            )

        g_idx = (
            torch.arange(valid_cols, device=quantized.device, dtype=torch.int32)
            // group_size
        )
        return SinqTiles(
            replay=quantized,
            scale=scale,
            zero=zero,
            g_idx=g_idx,
            sinq_scale=sinq_scale,
            kurtosis=kurtosis,
            apply_sinkhorn=bool(apply_sinkhorn),
            num_groups=int(num_groups),
            group_size=int(group_size),
            applied_tiles=int(applied_tiles),
            total_tiles=int(total_tiles),
        )

    @torch.inference_mode()
    def quantize(self):
        start_time = time.time()
        target_device = self.module.weight.device
        weights = self.clone_module(device=target_device)
        valid_cols = self._original_columns
        if valid_cols <= 0:
            raise ValueError("SINQ requires at least one input channel.")
        weights = weights[:, :valid_cols]
        self.validate_source_weight(weights)
        out_features = weights.shape[0]

        awq_scale = self.awq_scale
        if awq_scale is not None:
            awq_scale = awq_scale.to(device=weights.device, dtype=torch.float32)

        self.pack_codes = (
            torch.empty_like(weights, dtype=torch.uint8)
            if self.qcfg.codebook != "uniform"
            else None
        )
        tiles = self._quantize_tensor(
            weights,
            self.module.weight.dtype,
            awq_scale=awq_scale,
            codes_out=self.pack_codes,
        )
        quantized = tiles.replay
        scale = tiles.scale
        zero = tiles.zero
        g_idx = tiles.g_idx
        sinq_scale = tiles.sinq_scale
        kurtosis = tiles.kurtosis
        num_groups = tiles.num_groups
        group_size = tiles.group_size
        applied_tiles = tiles.applied_tiles
        total_tiles = tiles.total_tiles
        tiling_mode = self.qcfg.tiling_mode

        self.sinq_scale = sinq_scale
        self.sinkhorn_stats = {
            "kurtosis": kurtosis,
            "applied": bool(total_tiles and applied_tiles == total_tiles),
            "applied_tiles": int(applied_tiles),
            "tiles": int(total_tiles),
            "gate_scope": self.qcfg.gate_scope,
            "iters": int(self.qcfg.sinkhorn_iters),
            "groups": int(num_groups),
            "group_size": int(group_size),
            "codebook": self.qcfg.codebook,
            "tiling_mode": tiling_mode,
            "row_tiles": (
                1 if tiling_mode == "1d" else math.ceil(out_features / group_size)
            ),
            "awq": awq_scale is not None,
        }

        weight_dtype = self.module.weight.dtype
        replay = quantized.to(weight_dtype)
        # Both operands are in [out, in] order here. The column transform is
        # part of the reconstructed weight but stays separate during packing.
        panel_rows = 256
        if sinq_scale.ndim == 2 and group_size <= panel_rows:
            panel_rows = panel_rows // group_size * group_size
        start = 0
        while start < out_features:
            stop = min(start + panel_rows, out_features)
            panel_scale = sinq_scale
            if sinq_scale.ndim == 2:
                first_tile = start // group_size
                if group_size > panel_rows:
                    stop = min(stop, (first_tile + 1) * group_size)
                last_tile = (stop - 1) // group_size
                panel_scale = sinq_scale[first_tile : last_tile + 1]
            effective = apply_sinq_scale(replay[start:stop], panel_scale, group_size)
            weights[start:stop].sub_(effective)
            del effective
            start = stop
        mean_abs_err = weights.abs_().mean().item()

        if is_conv1d(self.module):
            quantized = quantized.t()
            replay = replay.t()

        if self.qcfg.codebook != "uniform" or narrowing_loses_codes(
            weight_dtype, self.qcfg.bits, self.qcfg.sym
        ):
            self.pack_weight = quantized.reshape(self.module.weight.shape).detach()

        quantized = replay.reshape(self.module.weight.shape)
        duration = time.time() - start_time
        avg_loss = f"sinq: {mean_abs_err:.7f}"
        return quantized, scale, zero, g_idx, duration, avg_loss, 0.0, self.nsamples


__all__ = [
    "NF3_CODEBOOK",
    "NF4_CODEBOOK",
    "SINQ",
    "_kurtosis",
    "_kurtosis_tensor",
    "_kurtosis_tiles",
    "_sinkhorn_scales",
    "apply_sinq_scale",
    "codebook_tensor",
    "normalize_sinq_codebook",
]
