# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Clean-room SignRound weight-only quantizer (arXiv:2309.05516v5).

SignRound learns a per-weight rounding offset ``V`` and per-group clipping
multipliers ``alpha``/``beta`` by descending the sign of the reconstruction
loss gradient.  The exported integer codes, per-group FP16 scales and logical
zero points use the ordinary GPTQ_V2 affine layout, so inference needs no
training state and no new kernel.

This implementation trains each linear layer against its captured calibration
inputs.  It is the single-linear-layer specialization of the paper's block
objective: the block output error reduces to ``X (Wq - W)^T`` when the block
input and all other weights stay fixed.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .config import FallbackStrategy, SignRoundConfig
from .gptq import GPTQ


log = setup_logger()


@dataclass
class SignRoundResult:
    """Parameters and reconstruction produced by :func:`signround_train`."""

    quantized_weight: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    v: torch.Tensor
    max_scale: torch.Tensor
    min_scale: torch.Tensor
    codes: torch.Tensor
    best_loss: float
    best_step: int
    steps: int
    g_idx: torch.Tensor


def _ste_round(value: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even with an identity backward."""

    rounded = value.round()
    return value + (rounded - value).detach()


def _group_count(columns: int, group_size: int) -> Tuple[int, int]:
    """Return ``(effective_group, group_count)`` for one input width."""

    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"SignRound group_size must be an integer, got {group_size!r}.")
    if group_size == -1:
        return max(columns, 1), 1
    if group_size <= 0:
        raise ValueError(f"SignRound group_size must be -1 or positive, got {group_size}.")
    effective = min(group_size, columns)
    return effective, (columns + effective - 1) // effective


def _pad_groups(tensor: torch.Tensor, group_size: int, columns: int) -> torch.Tensor:
    """Right-pad the input axis with zeros to a whole number of groups."""

    if columns == 0:
        return tensor
    padded_columns = ((columns + group_size - 1) // group_size) * group_size
    if padded_columns == columns:
        return tensor
    pad = torch.zeros(
        (tensor.shape[0], padded_columns - columns),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    return torch.cat((tensor, pad), dim=1)


def signround_qdq(
    weight: torch.Tensor,
    v: torch.Tensor,
    max_scale: torch.Tensor,
    min_scale: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    scale_dtype: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and dequantize a weight matrix with differentiable STE.

    ``max_scale`` and ``min_scale`` are the additive ``alpha - 1`` and
    ``beta - 1`` offsets used by the reference implementation; both live in
    ``[-1, 0]`` and are clamped before entering the forward.

    Returns ``(dequantized_weight, scale, zero, codes)`` where ``scale`` and
    ``zero`` have shape ``[out_features, groups]`` and ``codes`` has shape
    ``[out_features, in_features]`` in ``int32``.
    """

    if weight.dim() != 2:
        raise ValueError(f"SignRound expects a 2-D weight, got shape {tuple(weight.shape)}.")
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError(f"SignRound bits must be an integer in [2, 8], got {bits!r}.")
    rows, columns = weight.shape
    effective_group, groups = _group_count(columns, group_size)
    maxq = (1 << bits) - 1

    work_dtype = torch.float64 if weight.dtype is torch.float64 else torch.float32
    device = weight.device
    w = weight.to(dtype=work_dtype, device=device)
    v = v.to(dtype=work_dtype, device=device)
    if v.shape != w.shape:
        raise ValueError(
            f"SignRound rounding offset shape {tuple(v.shape)} must match weight {tuple(w.shape)}."
        )
    max_delta = max_scale.to(dtype=work_dtype, device=device)
    min_delta = min_scale.to(dtype=work_dtype, device=device)
    for name, delta in (("max_scale", max_delta), ("min_scale", min_delta)):
        if delta.shape != (rows, groups):
            raise ValueError(
                f"SignRound {name} shape {tuple(delta.shape)} must be {(rows, groups)}."
            )

    w_padded = _pad_groups(w, effective_group, columns)
    v_padded = _pad_groups(v, effective_group, columns)
    padded_columns = w_padded.shape[1]
    wg = w_padded.view(rows, groups, effective_group)

    # The reference clamps the increments to [-1, 0] before each forward.
    alpha = 1.0 + max_delta.clamp(-1.0, 0.0)
    beta = 1.0 + min_delta.clamp(-1.0, 0.0)

    zero = torch.zeros((), dtype=work_dtype, device=device)
    lower_bound = beta * torch.minimum(wg.amin(dim=-1), zero)
    upper_bound = alpha * torch.maximum(wg.amax(dim=-1), zero)
    empty_range = (lower_bound == 0) & (upper_bound == 0)
    lower_bound = torch.where(empty_range, torch.full_like(lower_bound, -1.0), lower_bound)
    upper_bound = torch.where(empty_range, torch.full_like(upper_bound, 1.0), upper_bound)

    max_code = float(maxq)
    scale_fp = ((upper_bound - lower_bound) / max_code).to(scale_dtype).to(work_dtype)
    if not bool(torch.isfinite(scale_fp).all()):
        raise ValueError("SignRound produced a non-finite scale.")
    if bool((scale_fp == 0).any()):
        raise ValueError("SignRound produced a zero scale.")

    zero_point = _ste_round(-lower_bound / scale_fp)
    if not bool(torch.isfinite(zero_point).all()):
        raise ValueError("SignRound produced a non-finite zero point.")
    if bool(((zero_point < 0) | (zero_point > max_code)).any()):
        raise ValueError("SignRound zero point falls outside the representable code range.")

    scale_cols = scale_fp.repeat_interleave(effective_group, dim=1)[:, :padded_columns]
    zero_cols = zero_point.repeat_interleave(effective_group, dim=1)[:, :padded_columns]
    rounded = _ste_round(w_padded / scale_cols + v_padded)
    codes_padded = (rounded + zero_cols).clamp(0.0, max_code)
    dequant_padded = scale_cols * (codes_padded - zero_cols)
    dequantized = dequant_padded[:, :columns]
    codes = codes_padded.detach()[:, :columns].to(torch.int32)
    return dequantized, scale_fp, zero_point, codes


def signround_parameter_step(
    parameter: torch.Tensor,
    gradient: torch.Tensor,
    learning_rate: torch.Tensor | float,
) -> None:
    """Apply one in-place SignSGD update: ``p -= lr * sign(grad)``.

    Zero gradients leave the parameter untouched, matching ``sign(0) = 0``.
    """

    if parameter.shape != gradient.shape:
        raise ValueError("SignRound parameter and gradient shapes must match.")
    direction = torch.sign(gradient)
    parameter.add_(direction, alpha=-float(learning_rate))


def _reservoir_update(
    buffer: Optional[torch.Tensor],
    seen: int,
    rows: torch.Tensor,
    capacity: int,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, int]:
    """Keep a deterministic uniform sample of rows up to ``capacity``."""

    rows = rows.detach().to(device="cpu", dtype=torch.float32).reshape(-1, rows.shape[-1])
    if rows.numel() == 0:
        if buffer is None:
            return torch.empty((0, rows.shape[1]), dtype=torch.float32), seen
        return buffer, seen
    if buffer is None or buffer.numel() == 0:
        buffer = torch.empty((0, rows.shape[1]), dtype=torch.float32)
    total = seen + rows.shape[0]
    if buffer.shape[0] < capacity:
        take = min(capacity - buffer.shape[0], rows.shape[0])
        buffer = torch.cat((buffer, rows[:take]), dim=0)
        remaining = rows[take:]
        if remaining.shape[0] == 0:
            return buffer, total
        rows = remaining
        seen_after_fill = seen + take
    else:
        seen_after_fill = seen
    if buffer.shape[0] >= capacity and rows.shape[0] > 0:
        # Reservoir sampling for the remaining rows.  Draw each row's slot in
        # [0, total) and replace only when it falls inside the buffer.
        base = seen_after_fill
        draws = torch.randint(
            0, base + rows.shape[0] + 1, (rows.shape[0],), generator=generator
        )
        for index, draw in enumerate(draws.tolist()):
            if draw < capacity:
                buffer[draw] = rows[index]
    return buffer, total


def signround_train(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    bits: int = 4,
    group_size: int = 128,
    iters: int = 200,
    batch_size: int = 8,
    learning_rate: float = 0.005,
    seed: int = 42,
    use_best_mse: bool = True,
    scale_dtype: torch.dtype = torch.float16,
) -> SignRoundResult:
    """Train SignRound rounding/clipping parameters against captured inputs.

    The teacher output ``activations @ weight.T`` is detached.  Each iteration
    samples a batch without replacement, computes MSE between the teacher and
    quantized linear outputs, snapshots the pre-update parameters when the loss
    strictly improves, then applies a linear-decayed SignSGD step.
    """

    if weight.dim() != 2 or activations.dim() != 2:
        raise ValueError("SignRound requires 2-D weight and activation tensors.")
    if weight.shape[1] != activations.shape[1]:
        raise ValueError(
            f"SignRound weight columns {weight.shape[1]} do not match activation width "
            f"{activations.shape[1]}."
        )
    if activations.shape[0] == 0:
        raise ValueError("SignRound requires at least one calibration row.")
    for name, value in (("iters", iters), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"SignRound {name} must be a positive integer, got {value!r}.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("SignRound learning_rate must be finite and positive.")

    rows, columns = weight.shape
    effective_group, groups = _group_count(columns, group_size)
    del effective_group
    work_dtype = torch.float64 if weight.dtype is torch.float64 else torch.float32
    device = weight.device
    w = weight.detach().to(dtype=work_dtype, device=device)
    x = activations.detach().to(dtype=work_dtype, device=device)

    v = torch.zeros_like(w, requires_grad=True)
    max_scale = torch.zeros((rows, groups), dtype=work_dtype, device=device, requires_grad=True)
    min_scale = torch.zeros((rows, groups), dtype=work_dtype, device=device, requires_grad=True)

    best_v = v.detach().clone()
    best_max = max_scale.detach().clone()
    best_min = min_scale.detach().clone()
    best_loss = float("inf")
    best_step = -1

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    sample_count = x.shape[0]

    def evaluate_loss(v_value, max_value, min_value):
        qdq, _, _, _ = signround_qdq(
            w, v_value, max_value, min_value, bits=bits, group_size=group_size, scale_dtype=scale_dtype
        )
        teacher = x @ w.T
        student = x @ qdq.T
        return F.mse_loss(student, teacher)

    with torch.no_grad():
        initial_loss = float(evaluate_loss(v, max_scale, min_scale).item())
    best_loss = initial_loss
    best_step = 0

    with contextlib.ExitStack() as stack:
        if device.type in ("cuda", "mps", "xpu"):
            if torch.amp.is_autocast_available(device.type):
                stack.enter_context(torch.autocast(device_type=device.type, enabled=False))
        for step in range(iters):
            if sample_count > batch_size:
                indices = torch.randperm(sample_count, generator=generator)[:batch_size].to(device)
            else:
                indices = torch.arange(sample_count, device=device)
            batch = x[indices]
            teacher = batch @ w.T
            qdq, _, _, _ = signround_qdq(
                w, v, max_scale, min_scale,
                bits=bits, group_size=group_size, scale_dtype=scale_dtype,
            )
            student = batch @ qdq.T
            loss = F.mse_loss(student, teacher)
            loss_value = float(loss.detach().item())
            if not math.isfinite(loss_value):
                break

            if loss_value < best_loss:
                best_loss = loss_value
                best_step = step
                best_v = v.detach().clone()
                best_max = max_scale.detach().clone()
                best_min = min_scale.detach().clone()

            for parameter in (v, max_scale, min_scale):
                parameter.grad = None
            loss.backward()
            lr_t = float(learning_rate) * (1.0 - step / float(iters))
            with torch.no_grad():
                for parameter in (v, max_scale, min_scale):
                    if parameter.grad is not None:
                        signround_parameter_step(parameter, parameter.grad, lr_t)
                max_scale.clamp_(-1.0, 0.0)
                min_scale.clamp_(-1.0, 0.0)

    if not use_best_mse:
        best_v = v.detach()
        best_max = max_scale.detach()
        best_min = min_scale.detach()
        with torch.no_grad():
            best_loss = float(evaluate_loss(best_v, best_max, best_min).item())

    with torch.no_grad():
        qdq, scale, zero, codes = signround_qdq(
            w, best_v, best_max, best_min,
            bits=bits, group_size=group_size, scale_dtype=scale_dtype,
        )
    g_idx = torch.arange(columns, dtype=torch.int32, device=device) // (columns if group_size == -1 else min(group_size, columns))
    if group_size == -1:
        g_idx = torch.zeros(columns, dtype=torch.int32, device=device)
    return SignRoundResult(
        quantized_weight=qdq,
        scales=scale,
        zeros=zero,
        v=best_v,
        max_scale=best_max,
        min_scale=best_min,
        codes=codes,
        best_loss=best_loss,
        best_step=best_step,
        steps=iters,
        g_idx=g_idx,
    )


class SignRound(GPTQ):
    """GPTQ-family layer solver using the SignRound training loop."""

    def __init__(self, module: nn.Module, qcfg: Optional[SignRoundConfig] = None, region_timer=None):
        if qcfg is None:
            qcfg = SignRoundConfig()
        if not isinstance(qcfg, SignRoundConfig):
            raise ValueError(
                "SignRound requires a SignRoundConfig; "
                f"got `{type(qcfg).__name__}`. Use `QuantizeConfig(method='signround', ...)`."
            )
        super().__init__(module, qcfg=qcfg, region_timer=region_timer)
        self._signround_rows: Optional[torch.Tensor] = None
        self._signround_seen = 0
        self._signround_generator = torch.Generator(device="cpu")
        self._signround_generator.manual_seed(int(qcfg.seed))
        self.signround_diagnostics = None

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        super().add_batch(inp, out, batch_index=batch_index, row_weights=row_weights)
        if isinstance(self.module, nn.Embedding):
            return
        rows = inp.reshape(-1, inp.shape[-1])
        if row_weights is not None:
            # MoE affinity weighting changes the Hessian objective; the plain
            # SignRound sample does not weight rows.
            return
        with torch.inference_mode(False), self.lock:
            self._signround_rows, self._signround_seen = _reservoir_update(
                self._signround_rows,
                self._signround_seen,
                rows,
                int(self.qcfg.calibration_rows),
                self._signround_generator,
            )

    def free(self):
        super().free()
        self._signround_rows = None
        self._signround_seen = 0

    def _quantize_impl(self, blocksize: int = 128):
        if isinstance(self.module, nn.Embedding):
            return super()._quantize_impl(blocksize=blocksize)
        if self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        ):
            return super()._quantize_impl(blocksize=blocksize)

        rows = self._signround_rows
        if rows is None or rows.shape[0] < 1:
            return super()._quantize_impl(blocksize=blocksize)

        start_time = time.time()
        target_device = getattr(self.module, "target_device", None)
        result_device = torch.device(self.module.weight.data.device)
        self.finalize_hessian(target_device=target_device)
        self._release_deferred_hessian_sources()

        module_copy = self.module_copy
        self.module_copy = None
        device = torch.device(result_device)
        if device.type == "meta":
            device = torch.device("cpu")

        def solve():
            # The surrounding looper runs under ``torch.inference_mode()``.
            # SignRound needs normal autograd tensors, so leave inference mode
            # for the training pass.
            with torch.inference_mode(False), torch.enable_grad():
                return _solve_train()

        def _solve_train():
            weight = (
                self.clone_module(device=device)
                if module_copy is None
                else safe_move_to(module_copy, device)
            )
            activations = rows.to(device=device, dtype=torch.float32, non_blocking=False)
            result = signround_train(
                weight,
                activations,
                bits=int(self.qcfg.bits),
                group_size=int(self.qcfg.group_size),
                iters=int(self.qcfg.iters),
                batch_size=int(self.qcfg.batch_size),
                learning_rate=float(self.qcfg.learning_rate),
                seed=int(self.qcfg.seed),
                use_best_mse=bool(self.qcfg.use_best_mse),
            )
            return result

        def prepare_cpu(cpu_device):
            del cpu_device

        try:
            result, _ = self._run_with_accelerator_oom_cpu_fallback(
                solve, source_device=device, stage="SignRound solve", prepare_cpu=prepare_cpu
            )
        except Exception:
            self._signround_rows = None
            raise

        quantized = result.quantized_weight
        scale = result.scales
        zero = result.zeros
        g_idx = result.g_idx

        if not bool(torch.isfinite(quantized).all()) or not bool(torch.isfinite(scale).all()):
            log.warn(
                "SignRound: module `%s` -> non-finite reconstruction; using GPTQ RTN fallback.",
                self.name,
            )
            self._signround_rows = None
            self.H = None
            result_tuple = self._fallback_quantize(FallbackStrategy.RTN, blocksize)
            if not bool(torch.isfinite(result_tuple[0]).all()):
                self.release_replay_pack()
                raise ValueError(f"SignRound: module `{self.name}` produced non-finite RTN weights.")
            return result_tuple

        if self._tp_pad_cols:
            valid_columns = self._original_columns
            quantized = quantized[:, :valid_columns]
            g_idx = g_idx[:valid_columns]
            effective_group = (
                valid_columns if int(self.qcfg.group_size) == -1 else min(int(self.qcfg.group_size), valid_columns)
            )
            valid_groups = max(1, (valid_columns + effective_group - 1) // effective_group)
            scale = scale[:, :valid_groups]
            zero = zero[:, :valid_groups]

        quantized = self._narrow_reconstruction(quantized)
        scale, zero = self._sanitize_scale_and_log(scale, zero)
        quantized = safe_move_to(quantized, result_device)
        self._signround_rows = None
        self.H = None

        duration = time.time() - start_time
        self.signround_diagnostics = {
            "best_loss": float(result.best_loss),
            "best_step": int(result.best_step),
            "steps": int(result.steps),
        }
        return (
            quantized,
            scale,
            zero,
            g_idx,
            duration,
            float(result.best_loss),
            0.0,
            self.nsamples,
        )


__all__ = [
    "SignRound",
    "SignRoundResult",
    "signround_parameter_step",
    "signround_qdq",
    "signround_train",
]
