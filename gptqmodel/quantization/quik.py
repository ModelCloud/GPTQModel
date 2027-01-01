# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""QUIK (arXiv:2310.09259v2) clean-room Torch quantizer.

QUIK keeps the input columns with the largest calibration activation magnitude
in full precision and applies GPTQ error feedback only to the remaining low-bit
columns.  The full-precision columns absorb the residual error from the
low-bit columns.  Activations may additionally be quantized per token to four
bits and corrected with a static per-output row sum.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

from gptqmodel_torch.layout import is_transformers_conv1d

from ..utils.fallback import should_use_fallback
from ..utils.p2p import safe_move_to
from .config import QuikConfig
from .device_order import ordered_partial_devices
from .gptq import GPTQ, conv_patch_matrix
from .quik_codec import (
    LAYOUT_ID,
    compute_row_scales,
    payload_bytes,
    quantize_codes,
    resolve_quik_kept_columns,
    stored_bpw,
)


_STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BLOCK_SIZE = 128
# Bound quantization working planes to 4M values (16 MiB FP32 / 32 MiB FP64).
_QUANT_CHUNK_VALUES = 1 << 22


def _chunk_rows(columns: int, budget: int | None = None) -> int:
    if budget is None:
        budget = _QUANT_CHUNK_VALUES
    return max(1, budget // max(int(columns), 1))


def _column_abs_max(flat: torch.Tensor) -> torch.Tensor:
    """Per-column max of ``abs(flat)`` without a full-size abs plane."""

    rows, columns = flat.shape
    if rows == 0:
        # Preserve the previous empty-reduction error for a zero-row capture.
        return flat.detach().abs().amax(dim=0).float()
    chunk_rows = _chunk_rows(columns)
    result = None
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk = flat[start:stop].detach().abs().amax(dim=0).float()
        result = chunk if result is None else torch.maximum(result, chunk)
    return result


def _permuted_float32(
    source: torch.Tensor,
    perm_long: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Gather ``source[:, perm_long]`` into one FP32 plane in bounded chunks."""

    rows, columns = int(source.shape[0]), int(source.shape[1])
    out = torch.empty((rows, columns), dtype=torch.float32, device=device)
    chunk_rows = _chunk_rows(columns)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        block = source[start:stop].to(device=device, dtype=torch.float32)
        torch.index_select(block, 1, perm_long, out=out[start:stop])
    return out


def _permuted_hessian(
    hessian: torch.Tensor,
    perm_long: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Gather ``hessian[perm][:, perm]`` into one FP32 plane in bounded chunks."""

    columns = int(hessian.shape[0])
    out = torch.empty((columns, columns), dtype=torch.float32, device=device)
    chunk_rows = _chunk_rows(columns)
    for start in range(0, columns, chunk_rows):
        stop = min(start + chunk_rows, columns)
        rows_block = hessian.index_select(0, perm_long[start:stop])
        if rows_block.dtype != torch.float32 or rows_block.device != device:
            rows_block = rows_block.to(device=device, dtype=torch.float32)
        torch.index_select(rows_block, 1, perm_long, out=out[start:stop])
    return out


@dataclass
class QUIKQuantResult:
    """Packed payload produced by :class:`QUIK`."""

    codes: torch.Tensor
    scales: torch.Tensor
    kept_weight: torch.Tensor
    perm: torch.Tensor
    inv_perm: torch.Tensor
    rows_sum: torch.Tensor
    quantized_weight: Optional[torch.Tensor]
    in_features: int
    out_features: int
    bits: int
    kept_columns: int
    activation_bits: int
    layout_version: str = LAYOUT_ID
    stats: Dict[str, Any] = field(default_factory=dict)


def resolve_kept_columns(qcfg: QuikConfig, in_features: int) -> int:
    """Resolve the number of full-precision columns for one projection."""

    return resolve_quik_kept_columns(in_features, qcfg.kept_columns, qcfg.keep_ratio)


def quik_permutation(act_scales: torch.Tensor, kept_columns: int) -> torch.Tensor:
    """Stable ascending activation order with the largest columns moved last."""

    if not isinstance(act_scales, torch.Tensor) or act_scales.ndim != 1:
        raise ValueError("QUIK act_scales must be a one-dimensional tensor.")
    in_features = int(act_scales.numel())
    if isinstance(kept_columns, bool) or not isinstance(kept_columns, int):
        raise ValueError("QUIK kept_columns must be an integer.")
    if kept_columns < 0 or kept_columns > in_features:
        raise ValueError(f"QUIK kept_columns={kept_columns} must lie in [0, {in_features}].")
    # Pure low-bit or pure high-precision cases keep the original order.
    if kept_columns in (0, in_features):
        return torch.arange(in_features, dtype=torch.int32, device=act_scales.device)
    if not bool(torch.isfinite(act_scales).all()):
        raise ValueError("QUIK act_scales must be finite.")
    order = torch.argsort(act_scales, descending=False, stable=True)
    return order.to(torch.int32).contiguous()


def quik_compensate_column(
    working: torch.Tensor,
    factor: torch.Tensor,
    column: int,
    decoded: torch.Tensor,
) -> torch.Tensor:
    """Quantize one column and propagate its residual into later columns.

    ``factor`` is the upper-triangular ``U`` with ``U^T U = (H + lambda I)^-1``.
    ``working`` is mutated in place; ``decoded`` is the reconstructed column.
    """

    if working.ndim != 2 or factor.ndim != 2:
        raise ValueError("QUIK compensation requires two-dimensional matrices.")
    if factor.shape[0] != factor.shape[1] or working.shape[1] != factor.shape[0]:
        raise ValueError("QUIK factor shape does not match the working weight.")
    if isinstance(column, bool) or not isinstance(column, int):
        raise ValueError("QUIK column must be an integer.")
    if column < 0 or column >= working.shape[1]:
        raise ValueError(f"QUIK column {column} is out of range.")
    values = working[:, column]
    if not torch.is_tensor(decoded) or decoded.numel() != working.shape[0]:
        raise ValueError("QUIK decoded column must have one entry per output row.")
    decoded = decoded.to(device=values.device, dtype=values.dtype).reshape(-1)
    pivot = factor[column, column]
    if not bool(torch.isfinite(pivot).all()) or bool((pivot == 0).any()):
        raise ValueError("QUIK Hessian factor has a non-finite or zero pivot.")
    error = (values - decoded) / pivot
    working[:, column] = decoded
    if column + 1 < working.shape[1]:
        working[:, column + 1 :] -= error.unsqueeze(1) * factor[column, column + 1 :].unsqueeze(0)
    return working


class QUIK(GPTQ):
    """QUIK mixed-precision quantizer built on GPTQ Hessian capture."""

    def __init__(self, module, qcfg=None, region_timer=None):
        super().__init__(module=module, qcfg=qcfg, region_timer=region_timer)
        self._quik_activation_partials = {}

    def process_batch(self, inp, batch_index=None, out=None, row_weights=None):
        result = super().process_batch(
            inp,
            batch_index=batch_index,
            out=out,
            row_weights=row_weights,
        )
        if result[0] and not isinstance(self.module, torch.nn.Embedding):
            if isinstance(self.module, torch.nn.modules.conv._ConvNd):
                flat = conv_patch_matrix(self.module, inp)
            else:
                flat = inp.reshape(-1, inp.shape[-1])
            col_max = _column_abs_max(flat)
            if self._tp_pad_cols:
                col_max = torch.nn.functional.pad(col_max, (0, self._tp_pad_cols))
            device = col_max.device
            with self.lock:
                partial = self._quik_activation_partials.get(device)
                if partial is not None:
                    previous, ready = partial
                    if ready is not None:
                        stream = torch.cuda.current_stream(device)
                        stream.wait_event(ready)
                        previous.record_stream(stream)
                    col_max = torch.maximum(previous, col_max)
                ready = self._cuda_event_for(device)
                if ready is not None:
                    ready.record(torch.cuda.current_stream(device))
                self._quik_activation_partials[device] = (col_max, ready)
        return result

    def _activation_scales(self, weight: torch.Tensor) -> torch.Tensor:
        device = weight.device
        scales = None
        for source in ordered_partial_devices(self._quik_activation_partials):
            partial, ready = self._quik_activation_partials[source]
            if ready is not None:
                stream = torch.cuda.current_stream(source)
                stream.wait_event(ready)
                partial.record_stream(stream)
            partial = safe_move_to(partial, device)
            scales = partial if scales is None else torch.maximum(scales, partial)
        if scales is None:
            return _column_abs_max(weight)
        return scales

    def free(self):
        self._quik_activation_partials.clear()
        super().free()

    def quantize(self, blocksize: int = _BLOCK_SIZE):
        del blocksize
        start = time.time()
        source_dtype = self.module.weight.dtype
        if source_dtype not in _STORAGE_DTYPES:
            raise ValueError(f"QUIK requires float16, bfloat16, or float32 weights, got {source_dtype}.")
        target_device = getattr(self.module, "target_device", None)
        if target_device is None:
            target_device = self.module.weight.device
        target_device = torch.device(target_device)

        bits = int(self.qcfg.bits)
        activation_bits = int(self.qcfg.activation_bits)
        kept_count = resolve_kept_columns(self.qcfg, self.columns)

        fallback = self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )
        hessian = None
        if not fallback:
            hessian = self.finalize_hessian(target_device=target_device)
            self._release_deferred_hessian_sources()
            diagonal = hessian.diagonal()
            if not bool(torch.isfinite(diagonal).all()):
                raise ValueError("QUIK requires finite calibration Hessian values.")
            fallback = not bool((diagonal > 0).any())
        weight = self._clone_source_weight(source_dtype, target_device)

        perm = inv_perm = hessian_perm = None
        if not fallback:
            perm = quik_permutation(self._activation_scales(weight), kept_count)
            inv_perm = self._inverse_permutation(perm, target_device)
            hessian_perm = _permuted_hessian(hessian, perm.to(torch.long), device=target_device)
            # The original Hessian is no longer needed once its permuted copy
            # exists; release it before the factor and working weight allocate.
            hessian = None
            self.H = None

        payload = None
        if not fallback:
            # Hand the permuted Hessian through a mutable slot so the caller
            # drops its last reference before the payload allocates its
            # working and loss chunks.
            hessian_slot = [hessian_perm]
            hessian_perm = None
            payload = self._calibrated_payload(
                weight,
                hessian_slot,
                perm,
                inv_perm,
                kept_count,
                source_dtype,
                bits,
                activation_bits,
            )
            hessian_slot = None
            if payload is None:
                fallback = True
        hessian = None
        self.H = None

        if fallback:
            payload = self._rtn_payload(weight, kept_count, source_dtype, bits, activation_bits)
            damp = 0.0
        else:
            damp = float(getattr(self, "_quik_used_damp", self.qcfg.damp_percent))

        (
            codes,
            scales,
            kept_weight,
            perm,
            inv_perm,
            rows_sum,
            quantized_weight,
            avg_loss,
        ) = payload

        bias = getattr(self.module, "bias", None)
        storage_bytes = torch.empty(1, dtype=source_dtype).element_size()
        stats = {
            "damp": float(damp),
            "fallback": fallback,
            "stored_bpw": stored_bpw(
                self.columns,
                self.rows,
                bits,
                kept_count,
                storage_bytes,
                activation_bits=activation_bits,
                bias_bytes=0 if bias is None else bias.numel() * bias.element_size(),
            ),
            "payload_bytes": payload_bytes(
                self.columns,
                self.rows,
                bits,
                kept_count,
                storage_bytes,
                activation_bits=activation_bits,
                bias_bytes=0 if bias is None else bias.numel() * bias.element_size(),
            ),
        }
        result = QUIKQuantResult(
            codes=codes.contiguous(),
            scales=scales.contiguous(),
            kept_weight=kept_weight.contiguous(),
            perm=perm.contiguous(),
            inv_perm=inv_perm.contiguous(),
            rows_sum=rows_sum.contiguous(),
            quantized_weight=quantized_weight,
            in_features=self.columns,
            out_features=self.rows,
            bits=bits,
            kept_columns=kept_count,
            activation_bits=activation_bits,
            layout_version=LAYOUT_ID,
            stats=stats,
        )
        self.H = None
        self._quik_activation_partials.clear()
        self._quik_used_damp = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        return result, time.time() - start, avg_loss

    def _clone_source_weight(self, source_dtype: torch.dtype, target_device: torch.device) -> torch.Tensor:
        """Clone the module weight at its storage dtype for QUIK's source plane."""

        weight = safe_move_to(
            self.module.weight.data,
            target_device,
            dtype=source_dtype,
            copy=True,
        )
        if isinstance(self.module, torch.nn.Embedding):
            weight = weight.t()
        if isinstance(self.module, torch.nn.modules.conv._ConvNd):
            weight = weight.flatten(1)
        if is_transformers_conv1d(self.module):
            weight = weight.t()
        if self._tp_pad_cols:
            pad = torch.zeros(
                (weight.shape[0], self._tp_pad_cols),
                dtype=weight.dtype,
                device=weight.device,
            )
            weight = torch.cat((weight, pad), dim=1)
        return weight.contiguous()

    @staticmethod
    def _quantized_weight_and_loss(
        codes: torch.Tensor,
        scales: torch.Tensor,
        kept_weight: torch.Tensor,
        perm: torch.Tensor,
        weight: torch.Tensor,
        source_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, float]:
        rows = int(weight.shape[0])
        in_features = int(perm.numel())
        low_columns = int(codes.shape[1])
        kept_columns = int(kept_weight.shape[1])
        device = weight.device
        perm_long = perm.to(device=device, dtype=torch.int64)
        low_index = perm_long[:low_columns].unsqueeze(0)
        kept_index = perm_long[low_columns:].unsqueeze(0)
        chunk_rows = _chunk_rows(in_features)
        total_sq = torch.zeros((), dtype=torch.float64, device=device)
        for start in range(0, rows, chunk_rows):
            stop = min(start + chunk_rows, rows)
            count = stop - start
            dest = torch.empty((count, in_features), dtype=source_dtype, device=device)
            if low_columns:
                low = codes[start:stop].to(torch.float32)
                low.mul_(scales[start:stop].to(torch.float32).unsqueeze(1))
                dest.scatter_(
                    1,
                    low_index.expand(count, -1),
                    low.to(source_dtype),
                )
                del low
            if kept_columns:
                dest.scatter_(
                    1,
                    kept_index.expand(count, -1),
                    kept_weight[start:stop],
                )
            if not bool(torch.isfinite(dest).all()):
                raise ValueError("QUIK quantized weights overflow the storage dtype.")
            # Reuse the source-dtype plane as the decoded replay weight after
            # this chunk's loss is taken, so the decoded and source planes do
            # not overlap.  ``sub_`` converts the narrow source directly into
            # the FP64 difference instead of allocating a second operand plane.
            diff = dest.to(torch.float64)
            diff.sub_(weight[start:stop])
            diff.pow_(2)
            total_sq.add_(diff.sum())
            del diff
            weight[start:stop].copy_(dest)
            del dest
        elements = rows * in_features
        avg_loss = float(total_sq.item()) / float(elements) if elements else float("nan")
        return weight, avg_loss

    def _make_payload(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        kept_weight: torch.Tensor,
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        source_dtype: torch.dtype,
        weight: torch.Tensor,
        activation_bits: int,
    ):
        rows_sum = codes.sum(dim=1, dtype=torch.int64).float() * scales.float()
        if not bool(torch.isfinite(rows_sum).all()):
            raise ValueError("QUIK row sums overflow the storage dtype.")
        quantized, avg_loss = self._quantized_weight_and_loss(codes, scales, kept_weight, perm, weight, source_dtype)
        return (
            codes,
            scales,
            kept_weight,
            perm,
            inv_perm,
            rows_sum,
            quantized,
            avg_loss,
        )

    def _rtn_payload(
        self,
        weight: torch.Tensor,
        kept_columns: int,
        source_dtype: torch.dtype,
        bits: int,
        activation_bits: int,
    ):
        target_device = weight.device
        proxy = _column_abs_max(weight)
        perm = quik_permutation(proxy, kept_columns).to(target_device)
        del proxy
        inv_perm = self._inverse_permutation(perm, target_device)
        low_columns = self.columns - kept_columns
        if low_columns:
            low_indices = perm[:low_columns].to(torch.long)
            low_weight = weight.index_select(1, low_indices)
            scales = compute_row_scales(low_weight, bits, source_dtype)
            codes = quantize_codes(low_weight, scales, bits)
            del low_weight, low_indices
        else:
            scales = torch.ones((self.rows,), dtype=source_dtype, device=target_device)
            codes = torch.empty((self.rows, 0), dtype=torch.int8, device=target_device)
        if kept_columns:
            kept_indices = perm[low_columns:].to(torch.long)
            kept_weight = weight.index_select(1, kept_indices).to(source_dtype)
        else:
            kept_weight = torch.empty((self.rows, 0), dtype=source_dtype, device=target_device)
        return self._make_payload(
            codes,
            scales,
            kept_weight,
            perm,
            inv_perm,
            source_dtype,
            weight,
            activation_bits,
        )

    def _calibrated_payload(
        self,
        weight: torch.Tensor,
        hessian_holder: list[torch.Tensor | None],
        perm: torch.Tensor,
        inv_perm: torch.Tensor,
        kept_columns: int,
        source_dtype: torch.dtype,
        bits: int,
        activation_bits: int,
    ):
        target_device = weight.device
        hessian_perm = hessian_holder[0]
        hessian_holder[0] = None
        del hessian_holder
        perm_long = perm.to(torch.long)
        low_columns = self.columns - kept_columns

        diagonal = hessian_perm.diagonal()
        dead = diagonal == 0
        has_dead = bool(dead.any())
        if has_dead:
            diagonal.masked_fill_(dead, 1.0)
        del diagonal

        factor = None
        tail = values = None
        if low_columns:
            factor, used_damp = self.hessian_inverse(hessian_perm)
            if factor is None:
                return None
            factor = factor.to(torch.float32)
            self._quik_used_damp = float(used_damp)
            del hessian_perm
            working = _permuted_float32(weight, perm_long, device=target_device)
            if has_dead:
                working.masked_fill_(dead.unsqueeze(0), 0.0)
            del dead
            low_weight = working[:, :low_columns]
            scales = compute_row_scales(low_weight, bits, source_dtype)
            del low_weight
            scale32 = scales.to(torch.float32).unsqueeze(1)
            half = 1 << (bits - 1)
            max_code = half - 1
            codes = torch.empty((self.rows, low_columns), dtype=torch.int8, device=target_device)
            for block_start in range(0, low_columns, _BLOCK_SIZE):
                block_stop = min(block_start + _BLOCK_SIZE, low_columns)
                block_length = block_stop - block_start
                errors = torch.empty(
                    (self.rows, block_length),
                    dtype=torch.float32,
                    device=target_device,
                )
                for offset, column in enumerate(range(block_start, block_stop)):
                    values = working[:, column]
                    code = torch.round(values / scale32[:, 0]).clamp(-half, max_code)
                    decoded = code * scale32[:, 0]
                    codes[:, column] = code.to(torch.int8)
                    error = (values - decoded) / factor[column, column]
                    errors[:, offset] = error
                    working[:, column] = decoded
                    if column + 1 < block_stop:
                        working[:, column + 1 : block_stop] -= error.unsqueeze(1) * factor[
                            column, column + 1 : block_stop
                        ].unsqueeze(0)
                if block_stop < self.columns:
                    tail = working[:, block_stop:]
                    torch.addmm(
                        tail,
                        errors,
                        factor[block_start:block_stop, block_stop:],
                        beta=1.0,
                        alpha=-1.0,
                        out=tail,
                    )
            del factor, errors, tail, values
        else:
            del hessian_perm
            working = _permuted_float32(weight, perm_long, device=target_device)
            if has_dead:
                working.masked_fill_(dead.unsqueeze(0), 0.0)
            del dead
            scales = torch.ones((self.rows,), dtype=source_dtype, device=target_device)
            codes = torch.empty((self.rows, 0), dtype=torch.int8, device=target_device)

        if kept_columns:
            kept_weight = working[:, low_columns:].to(source_dtype)
        else:
            kept_weight = torch.empty((self.rows, 0), dtype=source_dtype, device=target_device)
        del working
        return self._make_payload(
            codes,
            scales,
            kept_weight,
            perm,
            inv_perm,
            source_dtype,
            weight,
            activation_bits,
        )

    @staticmethod
    def _inverse_permutation(perm: torch.Tensor, device) -> torch.Tensor:
        inv = torch.empty_like(perm)
        inv[perm.to(torch.long)] = torch.arange(perm.numel(), dtype=perm.dtype, device=device)
        return inv


__all__ = [
    "QUIK",
    "QUIKQuantResult",
    "quik_compensate_column",
    "quik_permutation",
    "resolve_kept_columns",
]
