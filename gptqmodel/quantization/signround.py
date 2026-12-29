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
import random
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.scale_storage import scale_storage_floor

from ..utils.fallback import should_use_fallback
from ..utils.p2p import safe_move_to
from ._ste import clamp_ste, round_ste
from .config import SignRoundConfig
from .gptq import GPTQ
from .quantizer import FitLimits, _finite_code_bounds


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


def _group_count(columns: int, group_size: int) -> Tuple[int, int]:
    """Return ``(effective_group, group_count)`` for one input width."""

    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"SignRound group_size must be an integer, got {group_size!r}.")
    if columns < 1:
        raise ValueError("SignRound requires at least one input column.")
    if group_size == -1:
        return columns, 1
    if group_size <= 0:
        raise ValueError(f"SignRound group_size must be -1 or positive, got {group_size}.")
    effective = min(group_size, columns)
    return effective, (columns + effective - 1) // effective


def _pad_groups(tensor: torch.Tensor, group_size: int, columns: int) -> torch.Tensor:
    """Right-pad the input axis with zeros to a whole number of groups."""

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
    max_abs_value: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize and dequantize a weight matrix with differentiable STE.

    ``max_scale`` and ``min_scale`` are the additive ``alpha - 1`` and
    ``beta - 1`` offsets used by the reference implementation; both live in
    ``[-1, 0]`` and are clamped before entering the forward.

    Returns ``(dequantized_weight, scale, zero, codes)`` where ``scale`` and
    ``zero`` have shape ``[out_features, groups]`` and ``codes`` has shape
    ``[out_features, in_features]`` in ``int32``.
    """

    dequantized, scale, zero, codes = _signround_qdq(
        weight, v, max_scale, min_scale, bits=bits, group_size=group_size,
        scale_dtype=scale_dtype, max_abs_value=max_abs_value,
    )
    return dequantized, scale, zero, codes.detach().to(torch.int32)


def _signround_qdq(
    weight: torch.Tensor,
    v: torch.Tensor,
    max_scale: torch.Tensor,
    min_scale: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    scale_dtype: torch.dtype,
    max_abs_value: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the differentiable group grid and floating-point codes."""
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

    wg = _pad_groups(w, effective_group, columns).reshape(rows, groups, effective_group)
    vg = _pad_groups(v, effective_group, columns).reshape(rows, groups, effective_group)

    # The reference projects the increments outside autograd. Keep the gradient
    # at both endpoints so a projected update can move the increment inward.
    alpha = 1.0 + clamp_ste(max_delta, -1.0, 0.0)
    beta = 1.0 + clamp_ste(min_delta, -1.0, 0.0)

    zero = torch.zeros((), dtype=work_dtype, device=device)
    lower_bound = beta * torch.minimum(wg.amin(dim=-1), zero)
    upper_bound = alpha * torch.maximum(wg.amax(dim=-1), zero)
    empty_range = (lower_bound == 0) & (upper_bound == 0)
    lower_bound = torch.where(empty_range, torch.full_like(lower_bound, -1.0), lower_bound)
    upper_bound = torch.where(empty_range, torch.full_like(upper_bound, 1.0), upper_bound)

    max_code = float(maxq)
    scale_fp = ((upper_bound - lower_bound) / max_code).clamp(
        min=scale_storage_floor(scale_dtype), max=torch.finfo(scale_dtype).max,
    ).to(scale_dtype).to(work_dtype)
    zero_point = round_ste(-lower_bound / scale_fp).clamp(0.0, max_code)

    scale_group = scale_fp.unsqueeze(-1)
    zero_group = zero_point.unsqueeze(-1)
    rounded = round_ste(wg / scale_group + vg)
    lo, hi = _finite_code_bounds(scale_fp, zero_point, maxq, False, max_abs_value)
    if lo is None:
        codes_group = (rounded + zero_group).clamp(0.0, max_code)
    else:
        codes_group = (rounded + zero_group).clamp(min=lo.unsqueeze(-1), max=hi.unsqueeze(-1))
    dequant_group = scale_group * (codes_group - zero_group)
    dequantized = dequant_group.flatten(1)[:, :columns]
    codes = codes_group.flatten(1)[:, :columns]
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
    generator: random.Random,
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
    # Algorithm R draws from all rows seen through the current row. Drawing
    # against the end of the batch biases the sample and changes it on rechunking.
    for position, row in enumerate(rows, start=seen_after_fill + 1):
        slot = generator.randrange(position)
        if slot < capacity:
            buffer[slot].copy_(row)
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
    replay_dtype: Optional[torch.dtype] = None,
    dead_columns: Optional[torch.Tensor] = None,
) -> SignRoundResult:
    """Train SignRound rounding/clipping parameters against captured inputs.

    The teacher output ``activations @ weight.T`` is detached.  Each iteration
    samples a batch without replacement, computes MSE between the teacher and
    quantized linear outputs, and applies a linear-decayed SignSGD step.
    Best-snapshot selection scores the initial grid, every pre-update state,
    and the final post-update state on fixed rows (up to ``iters + 1``
    candidates). The final state must also pass the full-reservoir guard before
    replacing the best pre-update snapshot.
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
    max_abs_value = FitLimits.for_dtype(replay_dtype or weight.dtype).max_abs_value
    work_dtype = torch.float64 if weight.dtype is torch.float64 else torch.float32
    device = weight.device
    w = weight.detach().to(dtype=work_dtype)
    x = activations.detach().to(device=device, dtype=work_dtype)
    if not bool(torch.isfinite(w).all() & torch.isfinite(x).all()):
        raise ValueError("SignRound requires finite weights and calibration rows.")
    if dead_columns is None:
        energy = x.square().sum(dim=0)
        dead = (energy <= 0) | ~torch.isfinite(energy)
    else:
        dead = dead_columns.to(device=device, dtype=torch.bool)
        if dead.shape != (columns,):
            raise ValueError(
                f"SignRound dead_columns shape {tuple(dead.shape)} must match "
                f"weight columns ({columns},)."
            )
    if bool(dead.all()):
        dead = torch.zeros_like(dead)
    if bool(dead.any()):
        # Calibration-dead columns carry no signal and must not set the
        # group's clipping bounds. The existing zero-anchored bounds make a
        # neutralized column equivalent to excluding it from the range.
        w = w.clone()
        w.masked_fill_(dead.unsqueeze(0), 0.0)

    v = torch.zeros_like(w, requires_grad=True)
    max_scale = torch.zeros((rows, groups), dtype=work_dtype, device=device, requires_grad=True)
    min_scale = torch.zeros_like(max_scale, requires_grad=True)
    parameters = (v, max_scale, min_scale)
    best = (
        tuple(torch.zeros_like(parameter) for parameter in parameters)
        if use_best_mse
        else tuple(parameter.detach() for parameter in parameters)
    )
    best_score = float("inf")
    best_step = 0
    completed_steps = 0

    generator = torch.Generator(device="cpu").manual_seed(seed)
    sample_count = x.shape[0]
    autocast = (
        torch.autocast(device_type=device.type, enabled=False)
        if torch.amp.is_autocast_available(device.type)
        else contextlib.nullcontext()
    )

    def decode(values):
        return _signround_qdq(
            w, *values, bits=bits, group_size=group_size, scale_dtype=scale_dtype,
            max_abs_value=max_abs_value,
        )

    with autocast:
        if sample_count > batch_size:
            score_rows = x[torch.randperm(sample_count, generator=generator)[:batch_size].to(device)]
        else:
            score_rows = x
        for step in range(iters):
            if sample_count > batch_size:
                indices = torch.randperm(sample_count, generator=generator)[:batch_size].to(device)
                batch = x[indices]
            else:
                batch = x

            error = decode(parameters)[0] - w
            loss = (batch @ error.T).square().mean()
            with torch.no_grad():
                if step == 0:
                    initial_loss = float((x @ error.T).square().mean().item())
                    if not math.isfinite(initial_loss):
                        raise ValueError("SignRound initial calibration loss is non-finite.")
                if not math.isfinite(float(loss.item())):
                    break
                if use_best_mse:
                    score = float((score_rows @ error.T).square().mean().item())
                    if score < best_score:
                        best_score = score
                        best_step = step
                        for saved, parameter in zip(best, parameters):
                            saved.copy_(parameter)

            del error
            loss.backward()
            del loss
            lr_t = float(learning_rate) * (1.0 - step / float(iters))
            with torch.no_grad():
                for parameter in parameters:
                    if parameter.grad is not None:
                        signround_parameter_step(parameter, parameter.grad, lr_t)
                        parameter.grad = None
                max_scale.clamp_(-1.0, 0.0)
                min_scale.clamp_(-1.0, 0.0)
            completed_steps += 1

        with torch.no_grad():
            selected = None
            if use_best_mse and completed_steps > 0:
                candidate = decode(parameters)
                error = candidate[0] - w
                score = float((score_rows @ error.T).square().mean().item())
                if score < best_score:
                    final_loss = score if score_rows is x else float((x @ error.T).square().mean().item())
                    # A final update that fails the guard must leave the earlier winner eligible.
                    if final_loss <= initial_loss:
                        selected = candidate
                        best = tuple(parameter.detach() for parameter in parameters)
                        best_step = completed_steps
                        best_loss = final_loss
                del candidate, error
            if selected is None:
                if not use_best_mse:
                    best_step = completed_steps
                selected = decode(best)
                best_loss = float((x @ (selected[0] - w).T).square().mean().item())
                if use_best_mse and (not math.isfinite(best_loss) or best_loss > initial_loss):
                    best = tuple(torch.zeros_like(parameter) for parameter in parameters)
                    best_step = 0
                    selected = decode(best)
                    best_loss = initial_loss
            if not math.isfinite(best_loss):
                raise ValueError("SignRound final calibration loss is non-finite.")

    qdq, scale, zero, codes = selected
    g_idx = torch.arange(columns, dtype=torch.int32, device=device) // effective_group
    return SignRoundResult(
        quantized_weight=qdq,
        scales=scale,
        zeros=zero,
        v=best[0],
        max_scale=best[1],
        min_scale=best[2],
        codes=codes.to(torch.int32),
        best_loss=best_loss,
        best_step=best_step,
        steps=completed_steps,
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
        self._signround_generator = random.Random(qcfg.seed)
        self.signround_diagnostics = None

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        super().add_batch(inp, out, batch_index=batch_index, row_weights=row_weights)
        if isinstance(self.module, (nn.Embedding, nn.Conv1d, nn.Conv2d)):
            return
        if row_weights is not None:
            # MoE affinity weighting changes the Hessian objective; the plain
            # SignRound sample does not weight rows.
            return
        rows = inp.reshape(-1, inp.shape[-1])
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
        if isinstance(self.module, (nn.Embedding, nn.Conv1d, nn.Conv2d)):
            return super()._quantize_impl(blocksize=blocksize)
        if self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        ):
            return super()._quantize_impl(blocksize=blocksize)

        rows = self._signround_rows
        if rows is None or rows.shape[0] < 1:
            return super()._quantize_impl(blocksize=blocksize)

        start_time = time.time()
        result_device = torch.device(self.module.weight.data.device)
        device = torch.device(result_device)
        if device.type == "meta":
            device = torch.device("cpu")

        # Retain only the Hessian diagonal needed to identify dead columns;
        # the SignRound solve itself only needs the reservoir.
        dead_columns = None
        try:
            hessian_diagonal = self.finalize_hessian(target_device=device).diagonal().clone()
            dead = (
                (hessian_diagonal <= 0) | ~torch.isfinite(hessian_diagonal)
            )[: self._original_columns]
            if bool(dead.any()) and not bool(dead.all()):
                dead_columns = dead
        finally:
            self.release_hessian_state()

        module_copy = self.module_copy
        self.module_copy = None

        def solve():
            # The looper runs in inference mode, while training needs autograd.
            with torch.inference_mode(False), torch.enable_grad():
                weight = (
                    self.clone_module(device=device)
                    if module_copy is None
                    else safe_move_to(module_copy, device)
                )
                return signround_train(
                    weight[:, :self._original_columns],
                    safe_move_to(rows, device),
                    bits=int(self.qcfg.bits),
                    group_size=int(self.qcfg.group_size),
                    iters=int(self.qcfg.iters),
                    batch_size=int(self.qcfg.batch_size),
                    learning_rate=float(self.qcfg.learning_rate),
                    seed=int(self.qcfg.seed),
                    use_best_mse=self.qcfg.use_best_mse,
                    replay_dtype=self.module.weight.dtype,
                    dead_columns=(
                        None
                        if dead_columns is None
                        else dead_columns.to(device=device)
                    ),
                )

        def prepare_cpu(cpu_device):
            nonlocal device, module_copy
            device = cpu_device
            if module_copy is not None:
                module_copy = safe_move_to(module_copy, cpu_device)

        try:
            result, _ = self._run_with_accelerator_oom_cpu_fallback(
                solve, source_device=device, stage="SignRound solve", prepare_cpu=prepare_cpu
            )
        except Exception:
            self._signround_rows = None
            raise

        self._signround_rows = None
        scale = result.scales
        zero = result.zeros
        g_idx = result.g_idx
        quantized = self._narrow_reconstruction(result.quantized_weight)
        if not bool(torch.isfinite(quantized).all()):
            self.release_replay_pack()
            raise ValueError(f"SignRound: module `{self.name}` produced non-finite replay weights.")
        quantized = safe_move_to(quantized, result_device)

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
