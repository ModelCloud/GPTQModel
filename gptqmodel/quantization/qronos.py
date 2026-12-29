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


def _validate_spectral_iterations(iterations: int) -> int:
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("Qronos: `iterations` must be an integer >= 1.")
    return iterations


def estimate_spectral_norm(hessian: torch.Tensor, iterations: int = 30) -> float:
    """Estimate the largest eigenvalue of a symmetric PSD matrix.

    The power iteration starts from a fixed, non-constant vector so repeated
    calls are deterministic and independent of global random state.
    """

    if not torch.is_tensor(hessian) or hessian.ndim != 2:
        raise ValueError("Qronos: `hessian` must be a 2-D tensor.")
    if hessian.shape[0] != hessian.shape[1]:
        raise ValueError("Qronos: `hessian` must be square.")
    if not hessian.is_floating_point():
        raise ValueError("Qronos: `hessian` must be a floating-point tensor.")
    if not bool(torch.isfinite(hessian).all().item()):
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
    # The seed can lie in the null space of a nonzero Gram matrix. Restart
    # with H @ e_j for the strongest observed channel. Once in the range of
    # the symmetric PSD matrix, later power iterations remain in its range.
    product = torch.where(zero_magnitude, restart, product)
    magnitude = torch.where(zero_magnitude, restart_magnitude, magnitude)
    for _ in range(iterations):
        # Scale before squaring so FP32 can normalize large or tiny products.
        product = product / magnitude
        vector = product / product.norm()
        if _ + 1 < iterations:
            product = matrix @ vector
            magnitude = product.abs().amax()
    eigenvalue = vector @ (matrix @ vector)
    result = torch.where(
        torch.isfinite(eigenvalue) & (eigenvalue >= 0),
        eigenvalue,
        torch.zeros_like(eigenvalue),
    )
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
        raise ValueError(
            "Qronos hessian dimension must match the weight column count."
        )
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
    for name, value in zip(
        ("weight", "hessian", "inverse_factor", "cross_delta"), tensors
    ):
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"Qronos `{name}` contains non-finite values.")

    dtype = torch.float64 if any(value.dtype == torch.float64 for value in tensors) else torch.float32
    weight_work = weight.to(dtype=dtype).clone()
    hessian_work = hessian.to(dtype=dtype)
    delta_work = None if cross_delta is None else cross_delta.to(dtype=dtype)
    factor_work = inverse_factor.to(dtype=dtype)

    # Calibration-dead columns carry no signal. The paper's implementation
    # zeroes the working weight and returns the nearest zero code for them.
    dead = torch.diagonal(hessian_work) == 0
    if bool(dead.any().item()):
        weight_work = weight_work.masked_fill(dead.unsqueeze(0), 0.0)

    diagonal = torch.diagonal(factor_work)
    if bool((diagonal == 0).any().item()):
        raise ValueError("Qronos inverse_factor has a zero diagonal entry.")
    lower = torch.tril(factor_work, diagonal=-1)
    if bool(lower.ne(0).any().item()):
        raise ValueError("Qronos inverse_factor must be upper triangular.")

    return weight_work, hessian_work[0, 0], delta_work, factor_work


def _quantize_column(
    quantize_column: Callable[[torch.Tensor], torch.Tensor],
    values: torch.Tensor,
    rows: int,
) -> torch.Tensor:
    quantized = quantize_column(values)
    if not torch.is_tensor(quantized):
        raise ValueError("Qronos quantize_column must return a tensor.")
    if quantized.numel() != rows:
        raise ValueError(
            "Qronos quantize_column must return one value per weight row."
        )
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
    tail = weight[:, 1:] - error.unsqueeze(1) * factor[0, 1:]
    if delta is not None:
        tail_factor = factor[1:, 1:]
        rhs = weight @ delta[1:, :].T
        tail.add_(rhs.matmul(tail_factor.T).matmul(tail_factor))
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
    ) = _prepare_inputs(weight, hessian, cross_delta, damping, inverse_factor)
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
    quantized = torch.zeros_like(weight_work)
    q_col, tail = _solve_first_column(
        weight_work,
        h00,
        delta_work,
        factor_work,
        quantize_column,
    )
    quantized[:, 0] = q_col
    weight_work[:, 1:] = tail
    for column in range(1, columns):
        q_col = _quantize_column(quantize_column, weight_work[:, column], rows)
        quantized[:, column] = q_col
        if column + 1 < columns:
            error = weight_work[:, column] - q_col
            diagonal = factor_work[column, column]
            weight_work[:, column + 1 :] -= (
                (error / diagonal).unsqueeze(1)
                * factor_work[column, column + 1 :].unsqueeze(0)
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
                factor, used_damp = GPTQ.hessian_inverse(
                    self, H, damp_percent_override=ratio
                )
                self._qronos_damping_lambda = (
                    used_damp * float(H.diagonal().mean().item())
                    if factor is not None
                    else 0.0
                )
                return factor, used_damp
        factor, used_damp = GPTQ.hessian_inverse(self, H)
        self._qronos_damping_lambda = (
            used_damp * float(H.diagonal().mean().item())
            if factor is not None
            else 0.0
        )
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
