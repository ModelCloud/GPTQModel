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

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

from ..utils.fallback import should_use_fallback
from .config import QuikConfig
from .gptq import GPTQ
from .quik_codec import (
    LAYOUT_ID,
    compute_row_scales,
    payload_bytes,
    quantize_codes,
    stored_bpw,
)


_STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BLOCK_SIZE = 128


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

    if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features <= 0:
        raise ValueError(f"QUIK in_features must be positive, got {in_features!r}.")
    explicit = getattr(qcfg, "kept_columns", None)
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int):
            raise ValueError("QUIK kept_columns must be an integer or None.")
        if explicit < 0 or explicit > in_features:
            raise ValueError(
                f"QUIK kept_columns={explicit} must lie in [0, {in_features}]."
            )
        return explicit
    ratio = getattr(qcfg, "keep_ratio", 0.0)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
        raise ValueError("QUIK keep_ratio must be a finite number in [0, 1].")
    ratio = float(ratio)
    if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
        raise ValueError("QUIK keep_ratio must be a finite number in [0, 1].")
    if ratio == 0.0:
        return 0
    if ratio == 1.0:
        return in_features
    count = int(math.floor(ratio * in_features + 0.5))
    return max(0, min(in_features, count))


def quik_permutation(act_scales: torch.Tensor, kept_columns: int) -> torch.Tensor:
    """Stable ascending activation order with the largest columns moved last."""

    if not isinstance(act_scales, torch.Tensor) or act_scales.ndim != 1:
        raise ValueError("QUIK act_scales must be a one-dimensional tensor.")
    in_features = int(act_scales.numel())
    if isinstance(kept_columns, bool) or not isinstance(kept_columns, int):
        raise ValueError("QUIK kept_columns must be an integer.")
    if kept_columns < 0 or kept_columns > in_features:
        raise ValueError(
            f"QUIK kept_columns={kept_columns} must lie in [0, {in_features}]."
        )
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
        working[:, column + 1 :] -= (
            error.unsqueeze(1) * factor[column, column + 1 :].unsqueeze(0)
        )
    return working


def _scatter_permuted(
    permuted: torch.Tensor,
    perm: torch.Tensor,
    in_features: int,
    source_dtype: torch.dtype,
) -> torch.Tensor:
    rows = permuted.shape[0]
    out = torch.zeros(
        (rows, in_features), dtype=permuted.dtype, device=permuted.device
    )
    index = perm.to(device=permuted.device, dtype=torch.int64).unsqueeze(0).expand(
        rows, -1
    )
    out.scatter_(1, index, permuted)
    return out.to(source_dtype)


class QUIK(GPTQ):
    """QUIK mixed-precision quantizer built on GPTQ Hessian capture."""

    def __init__(self, module, qcfg=None, region_timer=None):
        super().__init__(module=module, qcfg=qcfg, region_timer=region_timer)
        self._quik_act_scales: Optional[torch.Tensor] = None

    def process_batch(self, inp, batch_index=None, out=None, row_weights=None):
        result = super().process_batch(
            inp,
            batch_index=batch_index,
            out=out,
            row_weights=row_weights,
        )
        if (
            not isinstance(self.module, torch.nn.Embedding)
            and torch.is_tensor(inp)
            and inp.numel() > 0
        ):
            columns = int(self.columns)
            flat = inp.reshape(-1, inp.shape[-1])
            if flat.shape[-1] == columns:
                col_max = flat.detach().abs().amax(dim=0).to(torch.float32)
                if self._quik_act_scales is None:
                    # Keep the capture tensor on the activation device.  The
                    # module weight may still be a meta placeholder while
                    # calibration inputs are being captured.
                    self._quik_act_scales = col_max
                else:
                    if self._quik_act_scales.device != col_max.device:
                        self._quik_act_scales = self._quik_act_scales.to(col_max.device)
                    torch.maximum(self._quik_act_scales, col_max, out=self._quik_act_scales)
        return result

    def quantize(self, blocksize: int = _BLOCK_SIZE):
        del blocksize
        start = time.time()
        source_dtype = self.module.weight.dtype
        if source_dtype not in _STORAGE_DTYPES:
            raise ValueError(
                f"QUIK requires float16, bfloat16, or float32 weights, got {source_dtype}."
            )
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
        weight = self.clone_module(device=target_device)

        payload = None
        if not fallback:
            payload = self._calibrated_payload(
                weight, hessian, kept_count, source_dtype, bits, activation_bits
            )
            if payload is None:
                fallback = True
        if hessian is not None:
            hessian = None
            self.H = None

        if fallback:
            payload = self._rtn_payload(
                weight, kept_count, source_dtype, bits, activation_bits
            )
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
        self._quik_act_scales = None
        self._quik_used_damp = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        return result, time.time() - start, avg_loss

    @staticmethod
    def _quantized_weight_and_loss(
        codes: torch.Tensor,
        scales: torch.Tensor,
        kept_weight: torch.Tensor,
        perm: torch.Tensor,
        weight: torch.Tensor,
        source_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, float]:
        in_features = int(perm.numel())
        low = codes.to(torch.float32) * scales.to(torch.float32).unsqueeze(1)
        kept = kept_weight.to(torch.float32)
        permuted = torch.cat((low, kept), dim=1)
        quantized = _scatter_permuted(permuted, perm, in_features, source_dtype)
        diff = quantized.to(torch.float64) - weight.to(torch.float64)
        avg_loss = float(diff.pow(2).mean().item())
        return quantized, avg_loss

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
        rows_sum = (
            (codes.to(torch.float32) * scales.to(torch.float32).unsqueeze(1))
            .sum(dim=1)
            .to(source_dtype)
        )
        if not bool(torch.isfinite(rows_sum).all()):
            raise ValueError("QUIK row sums overflow the storage dtype.")
        quantized, avg_loss = self._quantized_weight_and_loss(
            codes, scales, kept_weight, perm, weight, source_dtype
        )
        if not bool(torch.isfinite(quantized).all()):
            raise ValueError("QUIK quantized weights overflow the storage dtype.")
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
        proxy = weight.to(torch.float32).abs().amax(dim=0)
        perm = quik_permutation(proxy, kept_columns).to(target_device)
        inv_perm = self._inverse_permutation(perm, target_device)
        low_columns = self.columns - kept_columns
        if low_columns:
            low_indices = perm[:low_columns].to(torch.long)
            low_weight = weight.index_select(1, low_indices)
            scales = compute_row_scales(low_weight, bits, source_dtype)
            codes = quantize_codes(low_weight, scales, bits)
        else:
            scales = torch.ones(
                (self.rows,), dtype=source_dtype, device=target_device
            )
            codes = torch.empty(
                (self.rows, 0), dtype=torch.int8, device=target_device
            )
        if kept_columns:
            kept_indices = perm[low_columns:].to(torch.long)
            kept_weight = weight.index_select(1, kept_indices).to(source_dtype)
        else:
            kept_weight = torch.empty(
                (self.rows, 0), dtype=source_dtype, device=target_device
            )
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
        hessian: torch.Tensor,
        kept_columns: int,
        source_dtype: torch.dtype,
        bits: int,
        activation_bits: int,
    ):
        target_device = weight.device
        if (
            self._quik_act_scales is not None
            and self._quik_act_scales.numel() == self.columns
        ):
            act_scales = self._quik_act_scales.to(weight.device)
        else:
            act_scales = weight.to(torch.float32).abs().amax(dim=0)
        perm = quik_permutation(act_scales, kept_columns).to(target_device)
        inv_perm = self._inverse_permutation(perm, target_device)
        perm_long = perm.to(torch.long)
        low_columns = self.columns - kept_columns

        working = weight.to(device=target_device, dtype=torch.float32)[
            :, perm_long
        ].clone()
        hessian_perm = hessian.to(device=target_device, dtype=torch.float32)[
            perm_long
        ][:, perm_long].clone()
        diagonal = hessian_perm.diagonal()
        dead = diagonal == 0
        if bool(dead.any()):
            diagonal.masked_fill_(dead, 1.0)
            working.masked_fill_(dead.unsqueeze(0), 0.0)

        factor = None
        if low_columns:
            factor, used_damp = self.hessian_inverse(hessian_perm)
            if factor is None:
                return None
            factor = factor.to(torch.float32)
            self._quik_used_damp = float(used_damp)
            low_weight = working[:, :low_columns]
            scales = compute_row_scales(low_weight, bits, source_dtype)
            scale32 = scales.to(torch.float32).unsqueeze(1)
            half = 1 << (bits - 1)
            max_code = half - 1
            codes = torch.empty(
                (self.rows, low_columns), dtype=torch.int8, device=target_device
            )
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
                    code = torch.round(values / scale32[:, 0]).clamp(
                        -half, max_code
                    )
                    decoded = code * scale32[:, 0]
                    codes[:, column] = code.to(torch.int8)
                    error = (values - decoded) / factor[column, column]
                    errors[:, offset] = error
                    working[:, column] = decoded
                    if column + 1 < block_stop:
                        working[:, column + 1 : block_stop] -= (
                            error.unsqueeze(1)
                            * factor[column, column + 1 : block_stop].unsqueeze(0)
                        )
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
        else:
            scales = torch.ones(
                (self.rows,), dtype=source_dtype, device=target_device
            )
            codes = torch.empty(
                (self.rows, 0), dtype=torch.int8, device=target_device
            )

        if kept_columns:
            kept_weight = working[:, low_columns:].to(source_dtype)
        else:
            kept_weight = torch.empty(
                (self.rows, 0), dtype=source_dtype, device=target_device
            )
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
        inv[perm.to(torch.long)] = torch.arange(
            perm.numel(), dtype=perm.dtype, device=device
        )
        return inv


__all__ = [
    "QUIK",
    "QUIKQuantResult",
    "quik_compensate_column",
    "quik_permutation",
    "resolve_kept_columns",
]
