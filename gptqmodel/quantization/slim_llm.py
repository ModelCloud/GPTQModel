# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room SliM-LLM salience-driven mixed-precision weight quantizer.

The solver implements the paper's three stages from first principles:

* group salience from the damped inverse-Hessian diagonal;
* Salience-Determined Bit Allocation (SBA), a double-pointer search over
  ``N - 1`` / ``N`` / ``N + 1`` group widths scored by output KL divergence;
* Salience-Weighted Quantizer Calibration (SQC), a row-wise scale/zero search
  with a 3-sigma salient-weight mask, followed by GPTQ error feedback.

The checkpoint layout is defined independently in :mod:`slim_llm_codec`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from gptqmodel_torch.layout import is_transformers_conv1d

from ..utils.kernel import resolve_kernel_config
from .gptq import GPTQ
from .slim_llm_codec import (
    SLIM_LLM_LAYOUT_VERSION,
    SLIM_LLM_SUPPORTED_BITS,
    decode_slim_llm_weight,
    pack_grouped_codes,
    slim_llm_group_lengths,
)


__all__ = [
    "SlimLLM",
    "SlimLLMQuantResult",
    "fit_slim_llm_weight",
    "quantize_slim_llm_group",
    "select_slim_llm_bits",
]


@dataclass
class SlimLLMQuantResult:
    """Packed SliM-LLM payload and its transient calibration replay weight."""

    codes: torch.Tensor
    group_bits: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    quantized_weight: torch.Tensor
    in_features: int
    out_features: int
    base_bits: int
    group_size: int
    layout_version: str
    stats: Dict[str, Any] = field(default_factory=dict)

    def decode(self, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        return decode_slim_llm_weight(
            self.codes,
            self.group_bits,
            self.scales,
            self.zeros,
            out_features=self.out_features,
            in_features=self.in_features,
            group_size=self.group_size,
            dtype=dtype,
            validate=False,
        )


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"SliM-LLM {name} must be a positive integer, got {value!r}.")
    return int(value)


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"SliM-LLM {name} must be numeric, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"SliM-LLM {name} must be finite, got {value!r}.")
    return number


def _subsample_rows(rows: torch.Tensor, limit: int) -> torch.Tensor:
    total = int(rows.shape[0])
    limit = int(limit)
    if total <= limit or limit <= 0:
        return rows[:limit] if limit > 0 else rows[:0]
    indices = torch.linspace(0, total - 1, limit, dtype=torch.float64).round().to(torch.int64)
    return rows.index_select(0, indices.to(rows.device))


def _inverse_hessian_factor(
    hessian: torch.Tensor, damp_percent: float
) -> Optional[torch.Tensor]:
    """Return upper ``U`` with ``U.T @ U = (H + damp I)^-1``."""

    if hessian is None:
        return None
    if not isinstance(hessian, torch.Tensor) or hessian.ndim != 2:
        raise ValueError("SliM-LLM hessian must be a two-dimensional tensor.")
    if hessian.shape[0] != hessian.shape[1]:
        raise ValueError("SliM-LLM hessian must be square.")
    if not bool(torch.isfinite(hessian).all()):
        raise ValueError("SliM-LLM hessian must contain finite values.")
    device = hessian.device
    h = hessian.detach().to(dtype=torch.float32).clone()
    if h.numel() == 0:
        return None
    diagonal = h.diagonal().clone()
    dead = diagonal == 0
    if bool(dead.any()):
        index = torch.nonzero(dead, as_tuple=False).flatten()
        h[index, index] = 1.0
    mean_diag = float(diagonal.mean().item())
    if not math.isfinite(mean_diag) or mean_diag <= 0.0:
        return torch.eye(h.shape[0], dtype=torch.float32, device=device)
    damp = float(damp_percent) * mean_diag
    if damp <= 0.0:
        damp = torch.finfo(torch.float32).eps * mean_diag
    for _ in range(8):
        candidate = h.clone()
        candidate.diagonal().add_(damp)
        try:
            chol = torch.linalg.cholesky(candidate)
            inverse = torch.cholesky_inverse(chol)
            return torch.linalg.cholesky(inverse, upper=True)
        except RuntimeError:
            damp *= 10.0
    raise ValueError("SliM-LLM Hessian factorization failed after increasing damping.")


def _group_salience(
    weight: torch.Tensor, factor_diagonal: torch.Tensor, group_size: int
) -> torch.Tensor:
    lengths = slim_llm_group_lengths(int(weight.shape[1]), int(group_size))
    if factor_diagonal is None:
        factor_diagonal = torch.ones_like(weight[0], dtype=torch.float32)
    if factor_diagonal.ndim != 1 or int(factor_diagonal.shape[0]) != int(weight.shape[1]):
        raise ValueError("SliM-LLM inverse-Hessian diagonal does not match input width.")
    if bool((factor_diagonal <= 0).any()) or not bool(torch.isfinite(factor_diagonal).all()):
        raise ValueError("SliM-LLM inverse-Hessian diagonal must be finite and positive.")
    importance = weight.to(torch.float32).square() / factor_diagonal.to(torch.float32).square().unsqueeze(0)
    scores = []
    start = 0
    for length in lengths:
        stop = start + int(length)
        scores.append(importance[:, start:stop].mean())
        start = stop
    return torch.stack(scores)


def _simple_group_quantize_bits(values: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 1:
        center = values.mean(dim=1, keepdim=True)
        scale = (values - center).abs().mean(dim=1, keepdim=True)
        codes = (values >= center).to(torch.float32)
        return center + (2.0 * codes - 1.0) * scale
    zeros = torch.zeros(1, 1, device=values.device, dtype=values.dtype)
    minimum = torch.minimum(values.amin(dim=1, keepdim=True), zeros)
    maximum = torch.maximum(values.amax(dim=1, keepdim=True), zeros)
    span = maximum - minimum
    zero_rows = span == 0
    safe_span = torch.where(zero_rows, torch.ones_like(span), span)
    max_code = (1 << bits) - 1
    scale = safe_span / float(max_code)
    zero = torch.round(-minimum / scale)
    codes = torch.clamp(torch.round(values / scale) + zero, 0, max_code)
    decoded = scale * (codes - zero)
    return torch.where(zero_rows, torch.zeros_like(decoded), decoded)

def _kl_divergence(reference_logits: torch.Tensor, candidate_logits: torch.Tensor) -> float:
    target_log_probs = torch.log_softmax(reference_logits, dim=-1)
    candidate_log_probs = torch.log_softmax(candidate_logits, dim=-1)
    target_probs = target_log_probs.exp()
    kl = (target_probs * (target_log_probs - candidate_log_probs)).sum(dim=-1)
    value = float(kl.mean().item())
    return value if math.isfinite(value) else float("inf")


def _quantized_weight_for_bits(
    weight: torch.Tensor,
    group_lengths: Sequence[int],
    group_widths: Sequence[int],
) -> torch.Tensor:
    out = torch.empty_like(weight, dtype=torch.float32)
    cursor = 0
    for length, bits in zip(group_lengths, group_widths):
        stop = cursor + int(length)
        out[:, cursor:stop] = _simple_group_quantize_bits(weight[:, cursor:stop], int(bits))
        cursor = stop
    return out


def _quantized_groups_for_widths(
    weight: torch.Tensor,
    group_lengths: Sequence[int],
    widths: Sequence[int],
) -> Dict[int, list[torch.Tensor]]:
    """Quantize each contiguous input group once per candidate width."""

    quantized: Dict[int, list[torch.Tensor]] = {width: [] for width in widths}
    cursor = 0
    for length in group_lengths:
        stop = cursor + int(length)
        group = weight[:, cursor:stop]
        for width in widths:
            quantized[width].append(_simple_group_quantize_bits(group, width))
        cursor = stop
    return quantized


def select_slim_llm_bits(
    weight: torch.Tensor,
    *,
    hessian: Optional[torch.Tensor] = None,
    activation: Optional[torch.Tensor] = None,
    bits: int = 3,
    group_size: int = 128,
    use_sba: bool = True,
    damp_percent: float = 0.01,
    tau_radius: float = 0.1,
    tau_steps: int = 50,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Choose one width per input group with the paper's SBA search."""

    bits = _positive_int(bits, "bits")
    if bits not in SLIM_LLM_SUPPORTED_BITS:
        raise ValueError(
            f"SliM-LLM base bits must be one of {SLIM_LLM_SUPPORTED_BITS}, got {bits}."
        )
    group_size = _positive_int(group_size, "group_size")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.numel() == 0:
        raise ValueError("SliM-LLM weight must be a non-empty 2-D tensor.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("SliM-LLM weight must contain finite values.")
    in_features = int(weight.shape[1])
    lengths = slim_llm_group_lengths(in_features, group_size)
    groups = len(lengths)
    base = torch.full((groups,), bits, dtype=torch.uint8, device=weight.device)
    if not use_sba or groups < 2 or activation is None:
        return base, {
            "selected_p": 0,
            "kl": float("nan"),
            "use_sba": bool(use_sba),
            "reason": "uniform" if not use_sba else "insufficient_groups_or_activation",
        }

    if not isinstance(activation, torch.Tensor) or activation.ndim != 2:
        raise ValueError("SliM-LLM activation must be a 2-D tensor.")
    if int(activation.shape[1]) != in_features:
        raise ValueError(
            f"SliM-LLM activation width {activation.shape[1]} != weight width {in_features}."
        )
    if not bool(torch.isfinite(activation).all()):
        raise ValueError("SliM-LLM activation must contain finite values.")

    factor = _inverse_hessian_factor(hessian, damp_percent) if hessian is not None else None
    if factor is None:
        factor_diag = None
    else:
        factor_diag = factor.diagonal()
    scores = _group_salience(weight, factor_diag, group_size)
    order = torch.argsort(scores, stable=True)

    x = activation.to(device=weight.device, dtype=torch.float32)
    w = weight.to(device=weight.device, dtype=torch.float32)
    reference = x @ w.t()
    max_pairs = groups // 2
    candidate_widths = (bits - 1, bits, bits + 1)
    quantized_groups = _quantized_groups_for_widths(w, lengths, candidate_widths)
    base_groups = quantized_groups[bits]
    best_p = 0
    baseline = torch.cat(base_groups, dim=1)
    best_kl = _kl_divergence(reference, x @ baseline.t())
    kl_values = [best_kl]
    for p in range(1, max_pairs + 1):
        low = set(order[:p].tolist())
        high = set(order[groups - p :].tolist())
        candidate_groups = []
        for index in range(groups):
            if index in low:
                candidate_groups.append(quantized_groups[bits - 1][index])
            elif index in high:
                candidate_groups.append(quantized_groups[bits + 1][index])
            else:
                candidate_groups.append(base_groups[index])
        candidate = torch.cat(candidate_groups, dim=1)
        kl = _kl_divergence(reference, x @ candidate.t())
        kl_values.append(kl)
        if kl < best_kl:
            best_kl = kl
            best_p = p
    selected = base.clone()
    if best_p > 0:
        for index in order[:best_p].tolist():
            selected[int(index)] = bits - 1
        for index in order[groups - best_p :].tolist():
            selected[int(index)] = bits + 1
    return selected, {
        "selected_p": int(best_p),
        "pair_count": int(max_pairs),
        "kl": float(best_kl),
        "kl_by_p": [float(value) for value in kl_values],
        "salience": [float(value) for value in scores.tolist()],
        "use_sba": True,
    }


def _fit_group_parameters(
    values: torch.Tensor,
    bits: int,
    *,
    use_sqc: bool,
    salience_weight: float,
    tau_radius: float,
    tau_steps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit one row-wise scale/zero pair for a fixed group bit width."""

    rows = int(values.shape[0])
    device = values.device
    if bits == 1:
        center = values.mean(dim=1)
        scale = (values - center.unsqueeze(1)).abs().mean(dim=1)
        return scale.to(torch.float32), center.to(torch.float32)
    minimum = torch.minimum(
        values.amin(dim=1), torch.zeros(rows, device=device, dtype=values.dtype)
    )
    maximum = torch.maximum(
        values.amax(dim=1), torch.zeros(rows, device=device, dtype=values.dtype)
    )
    span = maximum - minimum
    zero_rows = span == 0
    max_code = (1 << bits) - 1
    if not use_sqc:
        safe_span = torch.where(zero_rows, torch.ones_like(span), span)
        scale = safe_span / float(max_code)
        zero = torch.round(-minimum / scale)
        scale = torch.where(zero_rows, torch.ones_like(scale), scale)
        zero = torch.where(zero_rows, torch.zeros_like(zero), zero)
        return scale, zero

    mean = values.mean(dim=1, keepdim=False)
    centered = values - mean.unsqueeze(1)
    std = torch.sqrt(torch.mean(centered * centered, dim=1))
    salient = centered.abs() > (3.0 * std.unsqueeze(1))
    weights = torch.where(
        salient,
        torch.full_like(values, float(salience_weight)),
        torch.ones_like(values),
    )
    safe_span = torch.where(zero_rows, torch.ones_like(span), span)
    best_loss = torch.full((rows,), float("inf"), dtype=torch.float32, device=device)
    best_scale = torch.ones((rows,), dtype=torch.float32, device=device)
    best_zero = torch.zeros((rows,), dtype=torch.float32, device=device)
    taus = torch.linspace(
        1.0 - float(tau_radius),
        1.0 + float(tau_radius),
        2 * int(tau_steps) + 1,
        dtype=torch.float32,
        device=device,
    )
    # Evaluate a bounded block of tau candidates at once so the search runs in
    # a handful of vectorized kernels instead of one launch per candidate.
    tau_chunk = 16
    for start in range(0, int(taus.numel()), tau_chunk):
        tau_block = taus[start : start + tau_chunk]
        scale = (tau_block[:, None] * safe_span[None, :]) / float(max_code)
        zero = torch.round((-tau_block[:, None] * minimum[None, :]) / scale)
        codes = torch.clamp(
            torch.round(values[None, :, :] / scale[:, :, None])
            + zero[:, :, None],
            0,
            max_code,
        )
        decoded = scale[:, :, None] * (codes - zero[:, :, None])
        loss = ((values[None, :, :] - decoded).square() * weights[None, :, :]).sum(dim=2)
        local_best, local_index = loss.min(dim=0)
        better = local_best < best_loss
        if bool(better.any()):
            best_loss = torch.where(better, local_best, best_loss)
            local_scale = scale[local_index, torch.arange(rows, device=device)]
            local_zero = zero[local_index, torch.arange(rows, device=device)]
            best_scale = torch.where(better, local_scale, best_scale)
            best_zero = torch.where(better, local_zero, best_zero)
    best_scale = torch.where(zero_rows, 1.0, best_scale)
    best_zero = torch.where(zero_rows, 0.0, best_zero)
    return best_scale, best_zero


def quantize_slim_llm_group(
    values: torch.Tensor,
    bits: int,
    *,
    use_sqc: bool = True,
    salience_weight: float = 1.0,
    tau_radius: float = 0.1,
    tau_steps: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize one group and return ``codes``, ``scales`` and ``zeros``."""

    if not isinstance(values, torch.Tensor) or values.ndim != 2 or values.numel() == 0:
        raise ValueError("SliM-LLM group values must be a non-empty 2-D tensor.")
    bits = _positive_int(bits, "bits")
    if bits < 1 or bits > 8:
        raise ValueError(f"SliM-LLM group bit width must be in [1, 8], got {bits}.")
    salience_weight = _finite_number(salience_weight, "salience_weight")
    if salience_weight < 0.0:
        raise ValueError("SliM-LLM salience_weight must be non-negative.")
    tau_radius = _finite_number(tau_radius, "tau_radius")
    if not 0.0 <= tau_radius < 1.0:
        raise ValueError("SliM-LLM tau_radius must be in [0, 1).")
    tau_steps = _positive_int(tau_steps, "tau_steps")
    work = values.to(torch.float32)
    scale, zero = _fit_group_parameters(
        work,
        bits,
        use_sqc=use_sqc,
        salience_weight=salience_weight,
        tau_radius=tau_radius,
        tau_steps=tau_steps,
    )
    if bits == 1:
        codes = (work >= zero.unsqueeze(1)).to(torch.int64)
    else:
        max_code = (1 << bits) - 1
        codes = torch.clamp(
            torch.round(work / scale.unsqueeze(1)) + zero.unsqueeze(1), 0, max_code
        ).to(torch.int64)
    return codes, scale.to(torch.float32), zero.to(torch.float32)


def _encode_column(
    column: torch.Tensor, bits: int, scale: torch.Tensor, zero: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if bits == 1:
        codes = (column >= zero).to(torch.int64)
        decoded = zero + (2.0 * codes.to(torch.float32) - 1.0) * scale
        return codes, decoded
    max_code = (1 << bits) - 1
    codes = torch.clamp(
        torch.round(column / scale) + zero, 0, max_code
    ).to(torch.int64)
    decoded = scale * (codes.to(torch.float32) - zero)
    return codes, decoded


def fit_slim_llm_weight(
    weight: torch.Tensor,
    hessian: Optional[torch.Tensor] = None,
    activation: Optional[torch.Tensor] = None,
    *,
    bits: int = 3,
    group_size: int = 128,
    use_sba: bool = True,
    use_sqc: bool = True,
    salience_weight: float = 1.0,
    tau_radius: float = 0.1,
    tau_steps: int = 50,
    sba_tokens: int = 512,
    damp_percent: float = 0.01,
    layout_version: str = SLIM_LLM_LAYOUT_VERSION,
    use_fused_block: bool = True,
) -> SlimLLMQuantResult:
    """Quantize one ``[out_features, in_features]`` matrix with SliM-LLM."""

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("SliM-LLM weight must be a 2-D tensor.")
    if weight.numel() == 0:
        raise ValueError("SliM-LLM weight must be non-empty.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("SliM-LLM weight must contain finite values.")
    bits = _positive_int(bits, "bits")
    if bits not in SLIM_LLM_SUPPORTED_BITS:
        raise ValueError(
            f"SliM-LLM base bits must be one of {SLIM_LLM_SUPPORTED_BITS}, got {bits}."
        )
    group_size = _positive_int(group_size, "group_size")
    if layout_version != SLIM_LLM_LAYOUT_VERSION:
        raise ValueError(
            f"SliM-LLM layout_version must be {SLIM_LLM_LAYOUT_VERSION!r}, got {layout_version!r}."
        )
    sba_tokens = _positive_int(sba_tokens, "sba_tokens")
    damp_percent = _finite_number(damp_percent, "damp_percent")
    if damp_percent < 0.0:
        raise ValueError("SliM-LLM damp_percent must be non-negative.")
    if not isinstance(use_sba, bool) or not isinstance(use_sqc, bool):
        raise TypeError("SliM-LLM use_sba and use_sqc must be bool.")
    salience_weight = _finite_number(salience_weight, "salience_weight")
    if salience_weight < 0.0:
        raise ValueError("SliM-LLM salience_weight must be non-negative.")
    tau_radius = _finite_number(tau_radius, "tau_radius")
    if not 0.0 <= tau_radius < 1.0:
        raise ValueError("SliM-LLM tau_radius must be in [0, 1).")
    tau_steps = _positive_int(tau_steps, "tau_steps")

    device = weight.device
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if hessian is not None and tuple(hessian.shape) != (in_features, in_features):
        raise ValueError(
            f"SliM-LLM hessian must have shape {(in_features, in_features)}, got {tuple(hessian.shape)}."
        )
    if activation is not None:
        if activation.ndim != 2 or int(activation.shape[1]) != in_features:
            raise ValueError("SliM-LLM activation must be 2-D and match weight input width.")
        activation = _subsample_rows(activation, sba_tokens)
    lengths = slim_llm_group_lengths(in_features, group_size)
    groups = len(lengths)

    started = time.time()
    group_bits, selection_stats = select_slim_llm_bits(
        weight,
        hessian=hessian,
        activation=activation,
        bits=bits,
        group_size=group_size,
        use_sba=use_sba,
        damp_percent=damp_percent,
        tau_radius=tau_radius,
        tau_steps=tau_steps,
    )
    factor = _inverse_hessian_factor(hessian, damp_percent) if hessian is not None else None
    work = weight.detach().to(dtype=torch.float32, device=device, copy=True)
    quantized_weight = torch.empty_like(work)
    codes_per_group = []
    scales = torch.empty((out_features, groups), dtype=torch.float32, device=device)
    zeros = torch.empty((out_features, groups), dtype=torch.float32, device=device)
    fused_block = None
    widths = [int(value) for value in group_bits.tolist()]
    if (
        use_fused_block
        and factor is not None
        and device.type == "cuda"
        and any(length == 128 and width >= 2 for length, width in zip(lengths, widths))
    ):
        from .gptq_cuda import block_update_available, gptq_block_update

        if block_update_available():
            fused_block = gptq_block_update
    start = 0
    for group_index, length in enumerate(lengths):
        stop = start + int(length)
        width = int(group_bits[group_index].item())
        group = work[:, start:stop]
        scale, zero = _fit_group_parameters(
            group,
            width,
            use_sqc=use_sqc,
            salience_weight=salience_weight,
            tau_radius=tau_radius,
            tau_steps=tau_steps,
        )
        scale16 = scale.to(torch.float16)
        zero16 = zero.to(torch.float16)
        if not bool(torch.isfinite(scale16).all()) or not bool(torch.isfinite(zero16).all()):
            raise ValueError("SliM-LLM scale or zero overflowed float16.")
        if width > 1 and bool((scale16 <= 0).any()):
            raise ValueError("SliM-LLM non-binary group scale underflowed float16.")
        scale = scale16.to(torch.float32)
        zero = zero16.to(torch.float32)
        scales[:, group_index] = scale
        zeros[:, group_index] = zero
        if factor is None:
            group_codes, decoded = _encode_columns(group, width, scale, zero)
            quantized_weight[:, start:stop] = decoded
        else:
            group_codes = _encode_group_with_feedback(
                work,
                quantized_weight,
                factor,
                start,
                stop,
                width,
                scale,
                zero,
                fused_block=fused_block,
            )
        codes_per_group.append(group_codes)
        start = stop

    packed = pack_grouped_codes(codes_per_group, group_bits.tolist())
    scales16 = scales.to(torch.float16)
    zeros16 = zeros.to(torch.float16)
    if not bool(torch.isfinite(scales16).all()) or not bool(torch.isfinite(zeros16).all()):
        raise ValueError("SliMLLM scale or zero overflowed float16.")
    for group_index, width in enumerate(group_bits.tolist()):
        if int(width) > 1 and bool((scales16[:, group_index] <= 0).any()):
            raise ValueError("SliMLLM non-binary group scale underflowed float16.")
    stats = {
        "damp": float(damp_percent),
        "selection": selection_stats,
        "duration": time.time() - started,
        "selected_widths": [int(value) for value in group_bits.tolist()],
    }
    return SlimLLMQuantResult(
        codes=packed,
        group_bits=group_bits.to(torch.uint8),
        scales=scales16,
        zeros=zeros16,
        quantized_weight=quantized_weight,
        in_features=in_features,
        out_features=out_features,
        base_bits=bits,
        group_size=group_size,
        layout_version=layout_version,
        stats=stats,
    )


def _encode_columns(
    values: torch.Tensor, bits: int, scale: torch.Tensor, zero: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if bits == 1:
        codes = (values >= zero.unsqueeze(1)).to(torch.int64)
        decoded = zero.unsqueeze(1) + (2.0 * codes.to(torch.float32) - 1.0) * scale.unsqueeze(1)
        return codes, decoded
    max_code = (1 << bits) - 1
    codes = torch.clamp(
        torch.round(values / scale.unsqueeze(1)) + zero.unsqueeze(1), 0, max_code
    ).to(torch.int64)
    decoded = scale.unsqueeze(1) * (codes.to(torch.float32) - zero.unsqueeze(1))
    return codes, decoded


def _encode_group_with_feedback(
    work: torch.Tensor,
    quantized_weight: torch.Tensor,
    factor: torch.Tensor,
    start: int,
    stop: int,
    bits: int,
    scale: torch.Tensor,
    zero: torch.Tensor,
    *,
    fused_block: Optional[Any],
) -> torch.Tensor:
    """Encode one group with column-wise feedback and return its codes."""

    rows = int(work.shape[0])
    length = stop - start
    if fused_block is not None and bits >= 2 and length == 128:
        # The native block kernel performs the same sequential 128-column
        # update as the eager loop in one launch.  It is used only when the
        # group fills the fixed-width block; other groups keep the portable
        # path below.
        block_work = work[:, start:stop]
        block_quantized = torch.empty_like(block_work)
        block_errors = torch.empty_like(block_work)
        block_losses = torch.empty_like(block_work)
        column_group = torch.zeros(128, dtype=torch.int32, device=work.device)
        fused_block(
            block_work,
            factor[start:stop, start:stop],
            scale.unsqueeze(0),
            zero.unsqueeze(0),
            column_group,
            None,
            None,
            block_quantized,
            block_errors,
            block_losses,
            (1 << bits) - 1,
        )
        max_code = (1 << bits) - 1
        codes = torch.round(
            block_quantized / scale.unsqueeze(1) + zero.unsqueeze(1)
        ).clamp_(0, max_code).to(torch.int64)
        quantized_weight[:, start:stop] = block_quantized
        if stop < work.shape[1]:
            trailing = work[:, stop:]
            torch.addmm(
                trailing,
                block_errors,
                factor[start:stop, stop:],
                alpha=-1.0,
                beta=1.0,
                out=trailing,
            )
        return codes

    group_codes = torch.empty((rows, length), dtype=torch.int64, device=work.device)
    group_errors = torch.empty((rows, length), dtype=work.dtype, device=work.device)
    for offset in range(length):
        column = start + offset
        code, decoded = _encode_column(work[:, column], bits, scale, zero)
        group_codes[:, offset] = code
        quantized_weight[:, column] = decoded
        diagonal = factor[column, column]
        if diagonal <= 0 or not torch.isfinite(diagonal):
            raise ValueError(
                "SliM-LLM inverse-Hessian diagonal is not positive and finite."
            )
        error = (work[:, column] - decoded) / diagonal
        group_errors[:, offset] = error
        if column + 1 < stop:
            work[:, column + 1 : stop] -= (
                error.unsqueeze(1)
                * factor[column, column + 1 : stop].unsqueeze(0)
            )
    if stop < work.shape[1]:
        trailing = work[:, stop:]
        torch.addmm(
            trailing,
            group_errors,
            factor[start:stop, stop:],
            alpha=-1.0,
            beta=1.0,
            out=trailing,
        )
    return group_codes


class SlimLLM(GPTQ):
    """Calibration task that captures activations and solves one SliM-LLM layer."""

    def __init__(self, module, qcfg=None, region_timer=None):
        super().__init__(module=module, qcfg=qcfg, region_timer=region_timer)
        self._slim_batch_counter = 0
        self._slim_slots: list[torch.Tensor] = []
        self._slim_slot_capacity = max(1, min(8, int(getattr(self.qcfg, "sba_tokens", 512))))

    def _capture_slim_inputs(self, inp: torch.Tensor) -> None:
        if not isinstance(inp, torch.Tensor) or inp.ndim < 2 or not inp.numel():
            return
        token_budget = int(getattr(self.qcfg, "sba_tokens", 512))
        slots = max(1, min(self._slim_slot_capacity, token_budget))
        per_batch = max(1, token_budget // slots)
        flat = inp.detach().reshape(-1, inp.shape[-1])
        count = int(flat.shape[0])
        if count == 0:
            return
        take = min(count, per_batch)
        if take < count:
            indices = torch.linspace(0, count - 1, take, dtype=torch.float64).round().to(torch.int64)
            selected = flat.index_select(0, indices.to(flat.device))
        else:
            selected = flat
        selected = selected.to(device="cpu", dtype=torch.float32).clone()
        slot = self._slim_batch_counter % slots
        self._slim_batch_counter += 1
        while len(self._slim_slots) <= slot:
            self._slim_slots.append(selected)
        self._slim_slots[slot] = selected

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        super().add_batch(inp, out, batch_index=batch_index, row_weights=row_weights)
        self._capture_slim_inputs(inp)

    def slim_activation(self) -> Optional[torch.Tensor]:
        if not self._slim_slots:
            return None
        return torch.cat(self._slim_slots, dim=0)

    def quantize(self, blocksize=128):
        del blocksize
        weight = self.module.weight.detach()
        conv1d = is_transformers_conv1d(self.module)
        if conv1d:
            weight = weight.t()
        weight = weight.to(torch.float32)
        device = weight.device
        hessian = self.finalize_hessian(target_device=device)
        activation = self.slim_activation()
        if activation is not None:
            activation = activation.to(device=device, dtype=torch.float32)
        result = fit_slim_llm_weight(
            weight,
            hessian=hessian,
            activation=activation,
            bits=int(self.qcfg.bits),
            group_size=int(self.qcfg.group_size),
            use_sba=bool(self.qcfg.use_sba),
            use_sqc=bool(self.qcfg.use_sqc),
            salience_weight=float(self.qcfg.salience_weight),
            tau_radius=float(self.qcfg.tau_radius),
            tau_steps=int(self.qcfg.tau_steps),
            sba_tokens=int(self.qcfg.sba_tokens),
            damp_percent=float(self.qcfg.damp_percent),
            layout_version=self.qcfg.layout_version,
            use_fused_block=resolve_kernel_config(self.qcfg).gptq_fused_block_update,
        )
        if activation is not None:
            target = activation @ weight.t()
            fitted = activation @ result.quantized_weight.t()
            avg_loss = float(((target - fitted) ** 2).mean().item())
        else:
            avg_loss = float(((weight - result.quantized_weight) ** 2).mean().item())
        duration = float(result.stats.get("duration", 0.0))
        return result, duration, avg_loss

    def free(self):
        self._slim_slots.clear()
        super().free()
