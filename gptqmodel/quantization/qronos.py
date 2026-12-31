# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Clean-room Qronos rounding solver (arXiv:2505.11695).

Qronos keeps the ordinary GPTQ packed layout and inference kernels. It only
changes the offline rounding trajectory: the first column selects its code
from the true cross-Gram objective, updates the remaining working weights with
a damped least-squares solve, and then reuses the GPTQ inverse-Cholesky error
diffusion for the remaining columns.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch

from .gptaq import GPTAQ
from .gptq import GPTQ


# Bound each temporary in the first-column update to about 4 MiB in FP32.
_TAIL_TILE_ELEMENTS = 1 << 20
# Bound validation masks and triangle probes to about 4 MiB in FP32.
_VALIDATION_TILE_ELEMENTS = 1 << 20


def _validate_spectral_iterations(iterations: int) -> int:
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("Qronos: `iterations` must be an integer >= 1.")
    return iterations


def _is_finite_tiled(tensor: torch.Tensor) -> bool:
    """Check finiteness in row tiles so no full-size boolean plane is allocated."""

    if tensor.numel() == 0:
        return True
    rows, columns = tensor.shape
    row_tile = max(1, _VALIDATION_TILE_ELEMENTS // max(1, columns))
    bad = torch.zeros((), dtype=torch.bool, device=tensor.device)
    for start in range(0, rows, row_tile):
        end = min(start + row_tile, rows)
        bad |= ~torch.isfinite(tensor[start:end]).all()
    return not bool(bad.item())


def _require_upper_triangular(factor: torch.Tensor) -> None:
    """Reject nonzero entries below the diagonal without a full tril copy."""

    n = factor.shape[0]
    if n == 0:
        return
    row_tile = max(1, _VALIDATION_TILE_ELEMENTS // n)
    bad = torch.zeros((), dtype=torch.bool, device=factor.device)
    for start in range(0, n, row_tile):
        end = min(start + row_tile, n)
        block = factor[start:end, :end]
        if block.numel():
            # Global row = start + local row. Entries strictly below the
            # diagonal satisfy local_col - local_row <= start - 1.
            lower = torch.tril(block, diagonal=start - 1)
            bad |= lower.ne(0).any()
    if bool(bad.item()):
        raise ValueError("Qronos inverse_factor must be upper triangular.")


def estimate_spectral_norm(hessian: torch.Tensor, iterations: int = 30) -> float:
    """Estimate the largest eigenvalue of a symmetric PSD matrix.

    The power iteration starts from a fixed, non-constant vector so repeated
    calls are deterministic and independent of global random state. A second
    start from the strongest diagonal channel guards against a seed confined
    to a lower eigenspace; the larger finite Rayleigh quotient is returned.
    """

    if not torch.is_tensor(hessian) or hessian.ndim != 2:
        raise ValueError("Qronos: `hessian` must be a 2-D tensor.")
    if hessian.shape[0] != hessian.shape[1]:
        raise ValueError("Qronos: `hessian` must be square.")
    if not hessian.is_floating_point():
        raise ValueError("Qronos: `hessian` must be a floating-point tensor.")
    if not _is_finite_tiled(hessian):
        raise ValueError("Qronos: `hessian` must be finite.")
    iterations = _validate_spectral_iterations(iterations)
    n = hessian.shape[0]
    if n == 0:
        return 0.0
    dtype = torch.float64 if hessian.dtype == torch.float64 else torch.float32
    matrix = hessian.to(dtype=dtype)
    index = torch.arange(1, n + 1, dtype=dtype, device=matrix.device)
    vector = torch.sin(index * 12.9898 + 78.233)
    norm = vector.norm()
    fallback = torch.ones_like(index)
    invalid_seed = ~torch.isfinite(norm) | (norm == 0)
    vector = torch.where(invalid_seed, fallback, vector)
    norm = torch.where(invalid_seed, fallback.norm(), norm)
    vector = vector / norm
    channel = matrix.diagonal().argmax()
    restart = matrix.index_select(1, channel.reshape(1)).squeeze(1)
    restart_magnitude = restart.abs().amax()
    product = matrix @ vector
    magnitude = product.abs().amax()
    zero_magnitude = magnitude == 0
    # The seed can lie in the null space of a nonzero Gram matrix, or entirely
    # in a lower eigenspace while its product remains nonzero. Start once from
    # the seed (restarting on a zero product) and once from H @ e_j for the
    # strongest observed channel, then keep the larger finite Rayleigh quotient.
    product = torch.where(zero_magnitude, restart, product)
    magnitude = torch.where(zero_magnitude, restart_magnitude, magnitude)

    def _rayleigh(product_tensor: torch.Tensor, magnitude_tensor: torch.Tensor):
        for step in range(iterations):
            # Scale before squaring so FP32 can normalize large or tiny products.
            safe_magnitude = torch.where(
                magnitude_tensor == 0,
                torch.ones_like(magnitude_tensor),
                magnitude_tensor,
            )
            product_tensor = product_tensor / safe_magnitude
            norm_tensor = product_tensor.norm()
            safe_norm = torch.where(
                norm_tensor == 0, torch.ones_like(norm_tensor), norm_tensor
            )
            vector_tensor = product_tensor / safe_norm
            if step + 1 < iterations:
                product_tensor = matrix @ vector_tensor
                magnitude_tensor = product_tensor.abs().amax()
        eigenvalue = vector_tensor @ (matrix @ vector_tensor)
        return torch.where(
            torch.isfinite(eigenvalue) & (eigenvalue >= 0),
            eigenvalue,
            torch.zeros_like(eigenvalue),
        )

    seed_estimate = _rayleigh(product, magnitude)
    restart_estimate = _rayleigh(restart, restart_magnitude)
    result = torch.maximum(seed_estimate, restart_estimate)
    return float(result.item())


def _validate_damping(damping) -> None:
    if isinstance(damping, bool):
        raise ValueError("Qronos: `damping` must be a finite non-negative number.")
    if isinstance(damping, torch.Tensor):
        if damping.numel() != 1:
            raise ValueError("Qronos: `damping` must be a scalar.")
        damping = damping.item()
    if not isinstance(damping, (int, float)):
        raise ValueError("Qronos: damping must be a finite non-negative number.")
    value = float(damping)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Qronos damping must be finite and non-negative.")


def _prepare_inputs(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    cross_delta: Optional[torch.Tensor],
    damping,
    inverse_factor: torch.Tensor,
    *,
    copy_weight: bool = True,
):
    for name, value in (
        ("weight", weight),
        ("hessian", hessian),
        ("inverse_factor", inverse_factor),
    ):
        if not torch.is_tensor(value):
            raise ValueError(f"Qronos: `{name}` must be a tensor.")
        if not value.is_floating_point():
            raise ValueError(f"Qronos: `{name}` must be a floating-point tensor.")
    if cross_delta is not None:
        if not torch.is_tensor(cross_delta) or not cross_delta.is_floating_point():
            raise ValueError("Qronos: cross_delta must be a floating-point tensor or None.")
    if weight.ndim != 2:
        raise ValueError("Qronos weight must be 2-D [rows, columns].")
    columns = weight.shape[1]
    if columns == 0:
        raise ValueError("Qronos weight must have at least one column.")
    if hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError("Qronos hessian must be a square 2-D tensor.")
    if hessian.shape[0] != columns:
        raise ValueError("Qronos hessian dimension must match the weight column count.")
    if cross_delta is not None and tuple(cross_delta.shape) != tuple(hessian.shape):
        raise ValueError("Qronos cross_delta must have the same shape as the hessian.")
    if tuple(inverse_factor.shape) != tuple(hessian.shape):
        raise ValueError("Qronos inverse_factor must have the same shape as the hessian.")
    device = weight.device
    if hessian.device != device or inverse_factor.device != device:
        raise ValueError("Qronos operands must share one device.")
    if cross_delta is not None and cross_delta.device != device:
        raise ValueError("Qronos operands must share one device.")

    _validate_damping(damping)
    tensors = (weight, hessian, inverse_factor)
    if cross_delta is not None:
        tensors = tensors + (cross_delta,)
    names = (
        ("weight", "hessian", "inverse_factor", "cross_delta")
        if cross_delta is not None
        else ("weight", "hessian", "inverse_factor")
    )
    for name, value in zip(names, tensors):
        if not _is_finite_tiled(value):
            raise ValueError(f"Qronos `{name}` contains non-finite values.")

    dtype = torch.float64 if any(value.dtype == torch.float64 for value in tensors) else torch.float32
    if weight.dtype != dtype:
        weight_work = weight.to(dtype=dtype)
    elif copy_weight:
        weight_work = weight.clone()
    else:
        weight_work = weight
    delta_work = None if cross_delta is None else cross_delta.to(dtype=dtype)
    factor_work = inverse_factor.to(dtype=dtype)

    # Calibration-dead columns carry no signal. The paper's implementation
    # zeroes the working weight and returns the nearest zero code for them.
    # The solver's working dtype is always an upcast of the source dtype, so
    # reading the diagonal and h00 from the source tensor preserves zero tests.
    dead = torch.diagonal(hessian) == 0
    if bool(dead.any().item()):
        if weight_work is weight:
            weight_work = weight.masked_fill(dead.unsqueeze(0), 0.0)
        else:
            weight_work.masked_fill_(dead.unsqueeze(0), 0.0)
    h00 = hessian[0, 0].to(dtype=dtype)

    diagonal = torch.diagonal(factor_work)
    if bool((diagonal == 0).any().item()):
        raise ValueError("Qronos inverse_factor has a zero diagonal entry.")
    _require_upper_triangular(factor_work)

    return weight_work, h00, delta_work, factor_work


def _quantize_column(
    quantize_column: Callable[[torch.Tensor], torch.Tensor],
    values: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    quantized = quantize_column(values)
    if not torch.is_tensor(quantized):
        raise ValueError("Qronos quantize_column must return a tensor.")
    if quantized.numel() != rows:
        raise ValueError("Qronos quantize_column must return one value per weight row.")
    return quantized.reshape(rows).to(device=values.device, dtype=values.dtype)


def _correct_tail(
    weight: torch.Tensor,
    error: torch.Tensor,
    delta: Optional[torch.Tensor],
    factor: torch.Tensor,
) -> torch.Tensor:
    # Solve for the update about the source weights. Applying the inverse to
    # (H_TT + damping * I) @ w_T would amplify rounding in near-null directions.
    # The first row of the inverse factor already encodes the response to q0.
    if torch.is_grad_enabled() and (
        weight.requires_grad
        or error.requires_grad
        or factor.requires_grad
        or (delta is not None and delta.requires_grad)
    ):
        # out= products do not support autograd; keep the differentiable path.
        tail = weight[:, 1:] - error.unsqueeze(1) * factor[0, 1:]
        if delta is not None:
            tail_factor = factor[1:, 1:]
            rhs = weight @ delta[1:, :].T
            tail.add_(rhs.matmul(tail_factor.T).matmul(tail_factor))
        return tail
    rows, columns = weight.shape
    width = columns - 1
    tail = torch.empty((rows, width), dtype=weight.dtype, device=weight.device)
    if rows == 0 or width == 0:
        return tail
    if delta is not None:
        tail_factor = factor[1:, 1:]
        # Reuse two distinct output buffers for the three products so the full
        # intermediate planes never coexist, while keeping each GEMM at the
        # caller's row width for bitwise-identical BLAS results.
        torch.matmul(weight, delta[1:, :].T, out=tail)
        tmp = torch.empty((rows, width), dtype=weight.dtype, device=weight.device)
        torch.matmul(tail, tail_factor.T, out=tmp)
        torch.matmul(tmp, tail_factor, out=tail)
        torch.mul(error.unsqueeze(1), factor[0, 1:], out=tmp)
        tmp.neg_()
        tmp.add_(weight[:, 1:])
        tail.add_(tmp)
    else:
        torch.mul(error.unsqueeze(1), factor[0, 1:], out=tail)
        tail.neg_()
        tail.add_(weight[:, 1:])
    return tail


def _solve_first_column(
    weight: torch.Tensor,
    h00: torch.Tensor,
    delta: Optional[torch.Tensor],
    factor: torch.Tensor,
    quantize_column: Callable[[torch.Tensor], torch.Tensor],
    *,
    update_weight: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, columns = weight.shape
    q_arg = weight[:, 0]
    if delta is not None and float(h00) != 0.0:
        q_arg = q_arg + (weight @ delta[0, :]) / h00
    q_col = _quantize_column(quantize_column, q_arg, rows)
    if columns == 1:
        return q_col, weight[:, :0].clone()

    error = (weight[:, 0] - q_col) / factor[0, 0]
    if not update_weight:
        return q_col, _correct_tail(weight, error, delta, factor)

    # Output rows are independent. Read each tile's original weights before
    # writing its corrected tail back to the block pass's working weight.
    tile_rows = max(1, _TAIL_TILE_ELEMENTS // (columns - 1))
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        tile = weight[start:end]
        tile[:, 1:].copy_(_correct_tail(tile, error[start:end], delta, factor))
    return q_col, weight[:, 1:]


def qronos_first_column(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    cross_delta: Optional[torch.Tensor],
    damping: float,
    inverse_factor: torch.Tensor,
    quantize_column: Callable[[torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select the first code and solve the tail using an already damped factor."""

    (
        weight_work,
        h00,
        delta_work,
        factor_work,
    ) = _prepare_inputs(weight, hessian, cross_delta, damping, inverse_factor, copy_weight=False)
    return _solve_first_column(
        weight_work,
        h00,
        delta_work,
        factor_work,
        quantize_column,
    )


def qronos_solve(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    cross_delta: Optional[torch.Tensor],
    damping: float,
    inverse_factor: torch.Tensor,
    quantize_column: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Run the Qronos solver for a block of output rows."""

    (
        weight_work,
        h00,
        delta_work,
        factor_work,
    ) = _prepare_inputs(weight, hessian, cross_delta, damping, inverse_factor)
    rows, columns = weight_work.shape
    q_col, tail = _solve_first_column(
        weight_work,
        h00,
        delta_work,
        factor_work,
        quantize_column,
    )
    weight_work[:, 1:] = tail
    del tail
    quantized = torch.empty_like(weight_work)
    quantized[:, 0] = q_col
    for column in range(1, columns):
        q_col = _quantize_column(quantize_column, weight_work[:, column], rows)
        quantized[:, column] = q_col
        if column + 1 < columns:
            error = weight_work[:, column] - q_col
            diagonal = factor_work[column, column]
            scale = error / diagonal
            width = columns - column - 1
            tile_rows = max(1, _TAIL_TILE_ELEMENTS // width)
            for start in range(0, rows, tile_rows):
                end = min(start + tile_rows, rows)
                weight_work[start:end, column + 1 :].sub_(
                    scale[start:end].unsqueeze(1) * factor_work[column, column + 1 :].unsqueeze(0)
                )
    return quantized


class Qronos(GPTAQ):
    """GPTQ-family task that captures the native input pair and runs Qronos."""

    def __init__(self, module, qcfg=None, region_timer=None):
        from ..looper.native_processor import NATIVE_INPUTS_STATE_KEY

        state = getattr(module, "state", None)
        if isinstance(state, dict) and NATIVE_INPUTS_STATE_KEY not in state:
            state[NATIVE_INPUTS_STATE_KEY] = []
        super().__init__(module, qcfg, region_timer=region_timer)
        self._qronos_active = True
        if not self.native_inps:
            self._use_native_delta = False
            self.dXXT = None

    def hessian_inverse(self, H: torch.Tensor):
        config = getattr(self.qcfg, "qronos", None)
        if config is not None and config.damp_alpha is not None:
            spectral = estimate_spectral_norm(H, iterations=config.power_iterations)
            self._qronos_spectral_norm = spectral
            mean_diag = float(H.diagonal().mean().item()) if H.numel() else 0.0
            if math.isfinite(mean_diag) and mean_diag > 0.0:
                ratio = float(config.damp_alpha) * spectral / mean_diag
                factor, used_damp = GPTQ.hessian_inverse(self, H, damp_percent_override=ratio)
                self._qronos_damping_lambda = (
                    used_damp * float(H.diagonal().mean().item()) if factor is not None else 0.0
                )
                return factor, used_damp
        factor, used_damp = GPTQ.hessian_inverse(self, H)
        self._qronos_damping_lambda = used_damp * float(H.diagonal().mean().item()) if factor is not None else 0.0
        self._qronos_spectral_norm = None
        return factor, used_damp

    def _quantize_calibrated(self, blocksize: int):
        return GPTQ._quantize_impl(self, blocksize=blocksize)

    def _normalize_avg_loss(self, loss_sum: float) -> float:
        # Qronos inherits GPTAQ's batch-normalized Hessian, so its block loss
        # must use the same token conversion before reporting avg_loss.
        return self._token_normalized_avg_loss(
            loss_sum,
            self._gptaq_batch_request_count,
            self.nsamples,
        )


__all__ = [
    "Qronos",
    "estimate_spectral_norm",
    "qronos_first_column",
    "qronos_solve",
]
