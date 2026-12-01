# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Calibration-free SINQ weight quantization.

SINQ normalizes each input-channel tile with a Sinkhorn-Knopp style
row/column standard-deviation pass before fitting the ordinary affine RTN
grid.  The input-side column scale is kept separate: the native checkpoint
stores it as ``sinq_scale`` and folds it into the decoded weight for
the wide reduction.

This module is a clean-room implementation from the published algorithm.  It
does not import or copy the reference package.
"""

from __future__ import annotations

import math
import time

import torch
import transformers

from .config import SINQConfig
from .quantizer import FitLimits, narrowing_loses_codes
from .rtn import RTN


#: Bound one Sinkhorn chunk by the number of tile elements it materializes.
#: The tile axis is independent, so chunking changes no result.
_SINKHORN_CHUNK_ELEMENTS = 4 << 20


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

    for _ in range(max(int(iters), 0)):
        mu_col = log_mu_col.exp()
        mu_row = log_mu_row.exp()
        current = m / mu_col.unsqueeze(1) / mu_row

        cur_row_std = _std_or_zero(current, dim=2)
        cur_col_std = _std_or_zero(current, dim=1)
        imbalance = _imbalance(cur_row_std, cur_col_std)
        better = imbalance <= best

        best = torch.minimum(best, imbalance)
        best_mu_col = torch.where(better.unsqueeze(1), mu_col, best_mu_col)
        best_mu_row = torch.where(better.unsqueeze(1).unsqueeze(2), mu_row, best_mu_row)

        # A tile stops updating once its imbalance exceeds the best seen.
        gate = torch.clamp(gate + (~better).to(dtype), max=1.0)
        running = 1.0 - gate

        std_row = cur_row_std.clamp(clip_min, clip_max)
        std_col = cur_col_std.clamp(clip_min, clip_max)
        sal_col = (std_col / target.unsqueeze(1)).clamp(0.7, 2.0).log()
        sal_row = (std_row.unsqueeze(2) / target.unsqueeze(1).unsqueeze(2)).clamp(0.7, 2.0).log()

        log_mu_col = (log_mu_col + sal_col * running.unsqueeze(1)).clamp(-0.3, 10.0)
        log_mu_row = (log_mu_row + sal_row * running.unsqueeze(1).unsqueeze(2)).clamp(-0.3, 10.0)

    normalized = m / best_mu_col.unsqueeze(1) / best_mu_row
    return normalized, best_mu_row, best_mu_col.unsqueeze(1)


def _kurtosis(weight: torch.Tensor) -> float:
    """Standard (non-Fisher) kurtosis of every weight element."""

    flat = weight.detach().to(dtype=torch.float32).reshape(-1)
    if flat.numel() == 0:
        return 0.0
    # Kurtosis is scale-invariant. Work in units of the largest magnitude
    # so both moments are representable even for very small or large weights.
    tiny = torch.finfo(flat.dtype).tiny
    scaled = flat / flat.abs().amax().clamp_min(tiny)
    scaled.sub_(scaled.mean())
    squared = scaled.pow_(2)
    variance = squared.mean()
    fourth = squared.pow_(2).mean()
    return float((fourth / variance.pow(2).clamp_min(tiny)).item())


def _kurtosis_tiles(blocks: torch.Tensor) -> torch.Tensor:
    """Standard (non-Fisher) kurtosis of every tile in ``[tiles, ...]`` blocks."""

    tiles = blocks.shape[0]
    flat = blocks.reshape(tiles, -1).to(dtype=torch.float32)
    if flat.numel() == 0:
        return flat.new_zeros(tiles)
    tiny = torch.finfo(flat.dtype).tiny
    scaled = flat / flat.abs().amax(dim=1, keepdim=True).clamp_min(tiny)
    scaled = scaled - scaled.mean(dim=1, keepdim=True)
    squared = scaled.pow(2)
    variance = squared.mean(dim=1)
    fourth = squared.pow(2).mean(dim=1)
    return fourth / variance.pow(2).clamp_min(tiny)


class SINQ(RTN):
    """Weight-only SINQ quantizer.

    The class reuses RTN's module normalization, device handling and
    ``narrowing_loses_codes`` recovery, but replaces the per-block fit with a
    Sinkhorn-normalized affine fit.  The returned tensors use the GPTQ packing
    convention: ``scales``/``zeros`` are ``[out_features, num_groups]`` and
    ``g_idx`` is the input-channel group index.
    """

    def __init__(self, module, qcfg: SINQConfig):
        super().__init__(module=module, qcfg=qcfg)
        self.sinkhorn_stats: dict[str, object] | None = None
        self.sinq_scale: torch.Tensor | None = None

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit one batch of equal-width tiles.

        Returns replay weights without the column scale, stored row scales,
        zero points, and the per-tile column scales. A tensor mask fits the
        gated and normalized tiles separately, so a gated tile keeps the exact
        identity/RTN grid instead of a float32 round trip through Sinkhorn.
        """

        if isinstance(apply, torch.Tensor):
            mask = apply.to(device=blocks.device, dtype=torch.bool).reshape(-1)
            if mask.numel() != blocks.shape[0]:
                raise ValueError(
                    "SINQ tile gate must have one entry per tile, got "
                    f"{mask.numel()} entries for {blocks.shape[0]} tiles."
                )
            if bool(mask.all()):
                return self._fit_tiles(
                    blocks, apply=True, iters=iters, weight_dtype=weight_dtype
                )
            if not bool(mask.any()):
                return self._fit_tiles(
                    blocks, apply=False, iters=iters, weight_dtype=weight_dtype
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
                if not bool(selected.any()):
                    continue
                part_dequant, part_scale, part_zero, part_col = self._fit_tiles(
                    blocks[selected],
                    apply=flag,
                    iters=iters,
                    weight_dtype=weight_dtype,
                )
                dequant[selected] = part_dequant.to(torch.float32)
                stored_scale[selected] = part_scale.to(torch.float32)
                zero[selected] = part_zero.to(torch.float32)
                col_scale[selected] = part_col.to(torch.float32)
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
            )
            return dequant, stored_scale, zero, col_scale

        flat = normalized.reshape(tiles * rows, width)
        limits = FitLimits.for_dtype(
            weight_dtype,
            restore_factor=row_scale.reshape(tiles * rows),
            bound_fp32=True,
        )
        self.quantizer.fit_weight(flat, limits)
        dequant = self.quantizer.quantize(flat).reshape(tiles, rows, width) * row_scale
        stored_scale = self.quantizer.scale.reshape(tiles, rows, 1) * row_scale
        zero = self.quantizer.zero.reshape(tiles, rows, 1)
        return dequant, stored_scale, zero, col_scale

    def _fit_codebook_tiles(
        self,
        normalized: torch.Tensor,
        row_scale: torch.Tensor,
        codebook: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fit the NF4/NF3 grid on a Sinkhorn-normalized tile.

        The published NF path centers each row by its mean, divides by the
        largest centered magnitude, and selects the nearest codebook level.
        The stored zero is the continuous ``-mean / step`` shift; the
        inference kernel subtracts it before applying the stored step.
        """

        levels = codebook_tensor(
            codebook,
            device=normalized.device,
            dtype=torch.float32,
        )
        mean = normalized.mean(dim=2, keepdim=True)
        centered = normalized - mean
        step = centered.abs().amax(dim=2, keepdim=True).clamp_min(1e-4)
        zero = -mean / step
        codes = (centered / step).unsqueeze(-1).sub(levels).abs().argmin(dim=-1)
        dequant = (levels[codes] - zero) * step * row_scale
        stored_scale = step * row_scale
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

    @staticmethod
    def _applied_tiles(gate: bool | torch.Tensor, tiles: int) -> int:
        if isinstance(gate, torch.Tensor):
            return int(gate.sum())
        return int(tiles) if gate else 0

    def _fit_tile_batch(
        self,
        blocks: torch.Tensor,
        *,
        apply_sinkhorn: bool,
        threshold: float | None,
        gate_scope: str,
        weight_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool | torch.Tensor]:
        """Fit one batch of 2D tiles and return its per-tile Sinkhorn mask."""

        gate = self._tile_gate_for(
            blocks,
            apply_sinkhorn=apply_sinkhorn,
            threshold=threshold,
            gate_scope=gate_scope,
        )
        dequant, stored_scale, zero, col_scale = self._fit_tiles(
            blocks,
            apply=gate,
            iters=self.qcfg.sinkhorn_iters,
            weight_dtype=weight_dtype,
        )
        return dequant, stored_scale, zero, col_scale, gate

    def _quantize_1d(
        self,
        weights: torch.Tensor,
        *,
        group_size: int,
        apply_sinkhorn: bool,
        threshold: float | None,
        gate_scope: str,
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
            # The module gate is the first decision. Only a layer that fails
            # it is refined per tile, so low-kurtosis layers keep the original
            # all-tile Sinkhorn behavior.
            gate = self._tile_gate_for(
                blocks,
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
            )
            dequant, stored_scale, zero, col_scale = self._fit_tiles(
                blocks,
                apply=gate,
                iters=self.qcfg.sinkhorn_iters,
                weight_dtype=self.module.weight.dtype,
            )
            total_tiles += blocks.shape[0]
            applied_tiles += self._applied_tiles(gate, blocks.shape[0])
            quantized[:, col_start:col_stop] = (
                dequant.permute(1, 0, 2).reshape(out_features, tiles * group_size)
            )
            scale_chunks.append(stored_scale.squeeze(-1).transpose(0, 1))
            zero_chunks.append(zero.squeeze(-1).transpose(0, 1))
            col_chunks.append(col_scale.reshape(-1))

        if remainder:
            col_start = full_groups * group_size
            block = weights[:, col_start:col_start + remainder]
            gate = self._tile_gate_for(
                block.unsqueeze(0),
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
            )
            dequant, stored_scale, zero, col_scale = self._fit_tiles(
                block.unsqueeze(0),
                apply=gate,
                iters=self.qcfg.sinkhorn_iters,
                weight_dtype=self.module.weight.dtype,
            )
            total_tiles += 1
            applied_tiles += self._applied_tiles(gate, 1)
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
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool | torch.Tensor]:
            nonlocal applied_tiles, total_tiles
            dequant, stored_scale, zeros, col_scale, gate = self._fit_tile_batch(
                blocks,
                apply_sinkhorn=apply_sinkhorn,
                threshold=threshold,
                gate_scope=gate_scope,
                weight_dtype=weight_dtype,
            )
            total_tiles += blocks.shape[0]
            applied_tiles += self._applied_tiles(gate, blocks.shape[0])
            return dequant, stored_scale, zeros, col_scale

        full_rows = (out_features // tile) * tile
        full_cols = (valid_cols // tile) * tile
        full_row_tiles = full_rows // tile
        full_col_tiles = full_cols // tile
        tiles_per_chunk = max(1, _SINKHORN_CHUNK_ELEMENTS // max(tile * tile, 1))

        # Full square tiles, one output-row block at a time so placement stays
        # a contiguous slice even when the input axis is chunked.
        for row_tile in range(full_row_tiles):
            row_start = row_tile * tile
            blocks = (
                weights[row_start:row_start + tile, :full_cols]
                .reshape(tile, full_col_tiles, tile)
                .permute(1, 0, 2)
                .contiguous()
            )
            for col_start_tile in range(0, full_col_tiles, tiles_per_chunk):
                col_stop_tile = min(col_start_tile + tiles_per_chunk, full_col_tiles)
                dequant, stored_scale, zeros, col_scale = fit(
                    blocks[col_start_tile:col_stop_tile]
                )
                quantized[
                    row_start:row_start + tile,
                    col_start_tile * tile:col_stop_tile * tile,
                ] = dequant.permute(1, 0, 2).reshape(
                    tile, (col_stop_tile - col_start_tile) * tile
                )
                scale[
                    col_start_tile:col_stop_tile, row_start:row_start + tile
                ] = stored_scale.squeeze(-1)
                zero[
                    col_start_tile:col_stop_tile, row_start:row_start + tile
                ] = zeros.squeeze(-1)
                sinq_scale[
                    row_tile, col_start_tile * tile:col_stop_tile * tile
                ] = col_scale.reshape(-1)

        row_remainder = out_features - full_rows
        col_remainder = valid_cols - full_cols

        # Partial output-row block against the full input columns.
        if row_remainder and full_col_tiles:
            row_tile = full_row_tiles
            blocks = (
                weights[full_rows:, :full_cols]
                .reshape(row_remainder, full_col_tiles, tile)
                .permute(1, 0, 2)
                .contiguous()
            )
            for col_start_tile in range(0, full_col_tiles, tiles_per_chunk):
                col_stop_tile = min(col_start_tile + tiles_per_chunk, full_col_tiles)
                dequant, stored_scale, zeros, col_scale = fit(
                    blocks[col_start_tile:col_stop_tile]
                )
                quantized[
                    full_rows:,
                    col_start_tile * tile:col_stop_tile * tile,
                ] = dequant.permute(1, 0, 2).reshape(
                    row_remainder, (col_stop_tile - col_start_tile) * tile
                )
                scale[col_start_tile:col_stop_tile, full_rows:] = stored_scale.squeeze(-1)
                zero[col_start_tile:col_stop_tile, full_rows:] = zeros.squeeze(-1)
                sinq_scale[
                    row_tile, col_start_tile * tile:col_stop_tile * tile
                ] = col_scale.reshape(-1)

        # Partial input-column block against the full output rows.
        if col_remainder and full_row_tiles:
            col_tile = full_col_tiles
            blocks = weights[:full_rows, full_cols:].reshape(
                full_row_tiles, tile, col_remainder
            )
            dequant, stored_scale, zeros, col_scale = fit(blocks)
            quantized[:full_rows, full_cols:] = dequant.reshape(
                full_rows, col_remainder
            )
            scale[col_tile, :full_rows] = stored_scale.squeeze(-1).reshape(full_rows)
            zero[col_tile, :full_rows] = zeros.squeeze(-1).reshape(full_rows)
            sinq_scale[:full_row_tiles, full_cols:] = col_scale.squeeze(1)

        # Bottom-right partial corner.
        if row_remainder and col_remainder:
            dequant, stored_scale, zeros, col_scale = fit(
                weights[full_rows:, full_cols:].unsqueeze(0)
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
    @torch.inference_mode()
    def quantize(self):
        start_time = time.time()
        target_device = self.module.weight.device
        weights = self.clone_module(device=target_device)
        valid_cols = self._original_columns
        if valid_cols <= 0:
            raise ValueError("SINQ requires at least one input channel.")
        weights = weights[:, :valid_cols]
        out_features = weights.shape[0]

        group_size = self.qcfg.group_size
        if group_size == -1:
            group_size = valid_cols
        if group_size <= 0:
            raise ValueError(f"SINQ group_size must be positive or -1, got {group_size}.")

        threshold = self.qcfg.kurtosis_threshold
        kurtosis = _kurtosis(weights)
        apply_sinkhorn = threshold is None or (
            math.isfinite(kurtosis) and kurtosis <= float(threshold)
        )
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
            )

        g_idx = (
            torch.arange(valid_cols, device=quantized.device, dtype=torch.int32)
            // group_size
        )

        self.sinq_scale = sinq_scale
        self.sinkhorn_stats = {
            "kurtosis": kurtosis,
            "applied": bool(total_tiles and applied_tiles == total_tiles),
            "applied_tiles": int(applied_tiles),
            "tiles": int(total_tiles),
            "gate_scope": gate_scope,
            "iters": int(self.qcfg.sinkhorn_iters),
            "groups": int(num_groups),
            "group_size": int(group_size),
            "codebook": self.qcfg.codebook,
            "tiling_mode": tiling_mode,
            "row_tiles": (
                1 if tiling_mode == "1d" else math.ceil(out_features / group_size)
            ),
        }

        weight_dtype = self.module.weight.dtype
        replay = quantized.to(weight_dtype)
        # Both operands are in [out, in] order here. The column transform is
        # part of the reconstructed weight but stays separate during packing.
        if sinq_scale.ndim == 1:
            effective = replay * sinq_scale
        else:
            effective = torch.empty_like(replay)
            for row_tile in range(sinq_scale.shape[0]):
                start = row_tile * group_size
                stop = min(start + group_size, out_features)
                effective[start:stop] = replay[start:stop] * sinq_scale[row_tile]
        mean_abs_err = weights.sub_(effective).abs_().mean().item()

        if isinstance(self.module, transformers.Conv1D):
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
    "_kurtosis_tiles",
    "_sinkhorn_scales",
    "codebook_tensor",
    "normalize_sinq_codebook",
]
