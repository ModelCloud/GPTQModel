# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""OSAQ: Outlier Self-Absorption for weight-only quantization.

Clean-room implementation of the additive correction described in
``OSAQ: Outlier Self-Absorption for Accurate Low-bit LLM Quantization``
(arXiv:2605.04738v2).  The correction lives in the lowest-curvature eigenspace
of the calibration Hessian and minimizes a row-wise softmax-weighted quadratic
objective.  It changes weights only; the downstream GPTQ/AWQ/RTN quantizer and
checkpoint layout stay untouched.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from functools import wraps
from typing import Optional, Union

import torch

from ..utils.p2p import safe_move_to


_WORK_BYTES = 16 * 1024 * 1024
_FINITE_CHECK_BYTES = 4 * 1024 * 1024


def _solver_precision(func):
    """Run the solver with ambient autocast disabled on every active device."""

    @wraps(func)
    def wrapped(*args, **kwargs):
        devices = []
        if args:
            if torch.is_tensor(args[0]):
                devices.append(args[0].device)
            if len(args) > 1 and torch.is_tensor(args[1]):
                devices.append(args[1].device)
        for key in ("weight", "hessian", "device"):
            value = kwargs.get(key)
            if torch.is_tensor(value):
                devices.append(value.device)
            elif isinstance(value, torch.device):
                devices.append(value)
            elif isinstance(value, str) and value.strip().lower() != "auto":
                try:
                    devices.append(torch.device(value))
                except (RuntimeError, ValueError):
                    pass

        device_types = []
        for device in devices:
            if device.type and device.type not in device_types:
                device_types.append(device.type)
        if "cpu" not in device_types:
            device_types.append("cpu")

        with contextlib.ExitStack() as stack:
            for device_type in device_types:
                if (
                    torch.amp.is_autocast_available(device_type)
                    and torch.is_autocast_enabled(device_type)
                ):
                    stack.enter_context(
                        torch.autocast(device_type=device_type, enabled=False)
                    )
            return func(*args, **kwargs)

    return wrapped


@dataclass
class OSAQResult:
    """Corrected weight copy and diagnostics for one linear module."""

    weight: torch.Tensor
    k: int
    total_energy: float
    selected_energy: float
    energy_fraction: float
    max_residual: float = 0.0
    max_condition: Optional[float] = None
    skipped: bool = False
    coefficients: Optional[torch.Tensor] = None
    basis: Optional[torch.Tensor] = None


def _all_finite(tensor: torch.Tensor) -> bool:
    """Check finiteness without allocating a full-size boolean plane."""

    if tensor.numel() == 0:
        return True
    if tensor.ndim != 2:
        return bool(torch.isfinite(tensor).all())
    rows, columns = tensor.shape
    step = max(1, _FINITE_CHECK_BYTES // max(1, columns))
    for start in range(0, rows, step):
        if not bool(torch.isfinite(tensor[start : start + step]).all()):
            return False
    return True


def _symmetrize_lower_inplace(matrix: torch.Tensor) -> None:
    """Write ``(A + A.T) / 2`` into ``matrix`` with bounded scratch.

    ``eigh`` reads only the lower triangle, so the row blocks update every
    lower entry while reusing one bounded scratch buffer.  The original upper
    entries needed by a block have not been overwritten yet.
    """

    size = int(matrix.shape[0])
    if size == 0:
        return
    element_size = int(matrix.element_size())
    block_rows = max(1, _WORK_BYTES // max(1, size * element_size))
    block_rows = min(block_rows, max(1, size // 4))
    scratch = torch.empty(
        block_rows * size, dtype=matrix.dtype, device=matrix.device
    )
    try:
        for start in range(0, size, block_rows):
            stop = min(size, start + block_rows)
            rows = stop - start
            lower = matrix[start:stop, :stop]
            upper = matrix[:stop, start:stop].transpose(0, 1)
            work = scratch[: rows * stop].view(rows, stop)
            torch.add(lower, upper, out=work)
            work.mul_(0.5)
            lower.copy_(work)
    finally:
        del scratch


def _validate_parameters(
    *,
    gamma: float,
    temperature: float,
    mu1: float,
    mu2: float,
    hessian_scale: float,
    work_dtype: torch.dtype,
) -> None:
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise ValueError(f"OSAQ: `gamma` must be a number, got {gamma!r}.")
    if not math.isfinite(float(gamma)) or not 0.0 < float(gamma) < 1.0:
        raise ValueError(f"OSAQ: `gamma` must be finite and in (0, 1), got {gamma!r}.")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise ValueError(f"OSAQ: `temperature` must be a number, got {temperature!r}.")
    if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise ValueError(
            f"OSAQ: `temperature` must be finite and positive, got {temperature!r}."
        )
    if isinstance(mu1, bool) or not isinstance(mu1, (int, float)):
        raise ValueError(f"OSAQ: `mu1` must be a number, got {mu1!r}.")
    if not math.isfinite(float(mu1)) or float(mu1) <= 0.0:
        raise ValueError(f"OSAQ: `mu1` must be finite and positive, got {mu1!r}.")
    if isinstance(mu2, bool) or not isinstance(mu2, (int, float)):
        raise ValueError(f"OSAQ: `mu2` must be a number, got {mu2!r}.")
    if not math.isfinite(float(mu2)) or float(mu2) < 0.0:
        raise ValueError(f"OSAQ: `mu2` must be finite and non-negative, got {mu2!r}.")
    if isinstance(hessian_scale, bool) or not isinstance(hessian_scale, (int, float)):
        raise ValueError(
            f"OSAQ: `hessian_scale` must be a number, got {hessian_scale!r}."
        )
    if not math.isfinite(float(hessian_scale)) or float(hessian_scale) <= 0.0:
        raise ValueError(
            f"OSAQ: `hessian_scale` must be finite and positive, got {hessian_scale!r}."
        )
    if work_dtype not in (torch.float32, torch.float64):
        raise ValueError("OSAQ: `work_dtype` must be float32 or float64.")


def _condition_number(matrix: torch.Tensor) -> Optional[float]:
    try:
        value = float(torch.linalg.cond(matrix).detach().to(device="cpu", dtype=torch.float64))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _solve_cholesky_batch(
    matrices: torch.Tensor,
    rhs: torch.Tensor,
    *,
    row_start: int,
) -> torch.Tensor:
    """Solve batched ``matrix @ x = -rhs`` systems by Cholesky.

    Factorization status is checked on the whole batch before any factor is
    consumed. A failing batch reports its first failing output row and the
    condition number of that row's system.
    """

    factor, info = torch.linalg.cholesky_ex(matrices)
    failed = info != 0
    if bool(failed.any()):
        failed_index = int(torch.nonzero(failed, as_tuple=False)[0, 0].item())
        row_index = row_start + failed_index
        condition = _condition_number(matrices[failed_index])
        condition_text = "unavailable" if condition is None else f"{condition:.6g}"
        raise ValueError(
            "OSAQ: Cholesky factorization failed at output row "
            f"{row_index} (condition number {condition_text}; residual "
            "unavailable before factorization); refusing to "
            "silently increase regularization."
        )
    return torch.cholesky_solve((-rhs).unsqueeze(-1), factor).squeeze(-1)


def _select_basis(
    hessian: torch.Tensor,
    *,
    gamma: float,
    hessian_scale: float,
    compute_device: torch.device,
    hessian_is_owned: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, float, float, float]:
    """Symmetrize, eigendecompose in FP64, and select the low-curvature basis."""

    if hessian.device.type == "mps":
        hessian = hessian.cpu()
    hessian_requires_grad = torch.is_grad_enabled() and hessian.requires_grad
    if (
        hessian_is_owned
        and not hessian_requires_grad
        and hessian.is_contiguous()
        and hessian.device == compute_device
        and hessian.dtype == torch.float64
    ):
        h = hessian
    else:
        h = safe_move_to(hessian, compute_device, dtype=torch.float64, copy=True)
    if not _all_finite(h):
        raise ValueError("OSAQ received non-finite Hessian values.")
    if torch.is_grad_enabled() and h.requires_grad:
        # Keep the differentiable path out-of-place for callers that train
        # through the solver; quantization hands disposable tensors instead.
        h_sym = h + h.T
        h_sym.mul_(0.5)
        del h
        h = h_sym
    else:
        _symmetrize_lower_inplace(h)

    if h.shape[0] == 0:
        del h
        return (
            torch.zeros((0, 0), dtype=torch.float64, device=compute_device),
            torch.empty(0, dtype=torch.long, device=compute_device),
            0,
            0.0,
            0.0,
            0.0,
        )

    eigenvalues, eigenvectors = torch.linalg.eigh(h)
    del h
    if not _all_finite(eigenvalues) or not _all_finite(eigenvectors):
        raise ValueError("OSAQ eigendecomposition produced non-finite values.")

    scaled = eigenvalues * float(hessian_scale)
    if not bool(torch.isfinite(scaled).all()):
        raise ValueError("OSAQ: scaled Hessian eigenvalues are non-finite.")
    min_value = float(scaled[0].detach().to(device="cpu", dtype=torch.float64))
    max_abs = float(
        torch.maximum(scaled[0].abs(), scaled[-1].abs())
        .detach()
        .to(device="cpu", dtype=torch.float64)
    )
    negative_tolerance = 1e-6 * max(1e-12, max_abs)
    if min_value < -negative_tolerance:
        raise ValueError(
            "OSAQ: Hessian has a negative eigenvalue "
            f"({min_value:.6g}); the calibration Gram must be positive semidefinite."
        )

    absolute = scaled.abs()
    sorted_abs, order = torch.sort(absolute, stable=True)
    sorted_cpu = [
        float(value)
        for value in sorted_abs.detach().to(device="cpu", dtype=torch.float64).tolist()
    ]
    total_energy = math.fsum(sorted_cpu)
    if not math.isfinite(total_energy):
        raise ValueError("OSAQ: Hessian spectral energy is non-finite.")
    if total_energy == 0.0:
        empty = torch.zeros(
            (0, eigenvectors.shape[0]), dtype=torch.float64, device=compute_device
        )
        del eigenvectors
        return empty, torch.empty(0, dtype=torch.long, device=compute_device), 0, 0.0, 0.0, 0.0

    threshold = float(gamma) * total_energy
    cumulative = 0.0
    k = 0
    for value in sorted_cpu:
        k += 1
        cumulative += value
        if cumulative >= threshold:
            break
    # Scale the boundary tolerance with the spectrum so exact power-of-two
    # rescalings preserve K and the selected cluster.
    tolerance = 1e-12 * max(sorted_cpu[-1], 1e-300)
    boundary = sorted_cpu[k - 1]
    while k < len(sorted_cpu) and abs(sorted_cpu[k] - boundary) <= tolerance:
        k += 1
    selected_energy = math.fsum(sorted_cpu[:k])
    selected_order = order[:k]
    basis = eigenvectors[:, selected_order].transpose(0, 1).contiguous()
    # ``eigh`` may choose either sign for an eigenvector.  Fix a deterministic
    # sign per row so auxiliary outputs and repeated runs are stable across
    # devices; the corrected weight itself is invariant to these signs.
    anchors = basis.abs().argmax(dim=1, keepdim=True)
    signs = basis.gather(1, anchors).sign()
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    basis.mul_(signs)
    del eigenvectors, eigenvalues, scaled, absolute, sorted_abs
    return basis, selected_order, k, total_energy, selected_energy, selected_energy / total_energy


@_solver_precision
def osaq_preprocess(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    gamma: float = 1e-4,
    temperature: float = 0.1,
    mu1: float = 1e-3,
    mu2: float = 1e-3,
    work_dtype: torch.dtype = torch.float64,
    device: Union[torch.device, str, None] = None,
    hessian_scale: float = 1.0,
    return_aux: bool = False,
    _hessian_owned: bool = False,
    _output_buffer: Optional[torch.Tensor] = None,
) -> OSAQResult:
    """Apply the OSAQ additive correction to a weight copy.

    Args:
        weight: ``[out_features, in_features]`` source weight.
        hessian: ``[in_features, in_features]`` calibration Gram matrix.
        gamma: Tail-energy fraction in ``(0, 1)`` selecting the null-space basis.
        temperature: Softmax temperature ``tau > 0`` for row salience.
        mu1: Positive ridge regularization on the coefficient vector.
        mu2: Non-negative anti-shift regularization on ``U 1_N``.
        work_dtype: ``float32`` or ``float64`` for the row solves.
        device: Solver device; ``None`` or ``"auto"`` follows the Hessian.
        hessian_scale: Multiplier converting ``hessian`` to the paper's
            ``H = X^T X / T`` units. Eigenvectors and K are invariant to a
            positive scale; diagnostics use the scaled energy.
        return_aux: Return the basis and coefficient matrix for tests or
            diagnostics. FP64 auxiliaries for MPS weights stay on CPU.
        _hessian_owned: Internal ownership handoff. When true, the caller
            transfers a disposable Hessian whose storage may be overwritten.
        _output_buffer: Internal ownership handoff. When supplied, the caller
            transfers a disposable tensor with the source shape/dtype/device
            to receive corrected rows without allocating another full plane.

    Returns:
        An :class:`OSAQResult` holding a corrected copy of ``weight`` in the
        source dtype/device.  Without the internal ownership handoffs, the
        input tensors are never mutated.
    """

    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError("OSAQ: `weight` must be a 2-D tensor.")
    if not weight.is_floating_point():
        raise ValueError("OSAQ: `weight` must be a floating-point tensor.")
    if not torch.is_tensor(hessian) or hessian.ndim != 2:
        raise ValueError("OSAQ: `hessian` must be a 2-D tensor.")
    if not hessian.is_floating_point():
        raise ValueError("OSAQ: `hessian` must be a floating-point tensor.")
    rows, columns = weight.shape
    if hessian.shape != (columns, columns):
        raise ValueError(
            f"OSAQ: `hessian` shape {tuple(hessian.shape)} does not match weight "
            f"columns {columns}."
        )
    _validate_parameters(
        gamma=gamma,
        temperature=temperature,
        mu1=mu1,
        mu2=mu2,
        hessian_scale=hessian_scale,
        work_dtype=work_dtype,
    )
    if not _all_finite(weight):
        raise ValueError("OSAQ received non-finite weight values.")
    if not _all_finite(hessian):
        raise ValueError("OSAQ received non-finite Hessian values.")

    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        compute_device = torch.device(hessian.device)
    else:
        compute_device = torch.device(device)
    if compute_device.type == "mps":
        # The spectral selection always uses float64, which MPS cannot hold.
        # Run the arithmetic on the host and move the corrected copy back.
        compute_device = torch.device("cpu")

    aux_device = weight.device
    if aux_device.type == "mps" and work_dtype == torch.float64:
        aux_device = torch.device("cpu")

    basis_fp64, _, k, total_energy, selected_energy, energy_fraction = _select_basis(
        hessian,
        gamma=gamma,
        hessian_scale=hessian_scale,
        compute_device=compute_device,
        hessian_is_owned=_hessian_owned,
    )
    skipped = k == 0
    if skipped:
        result = OSAQResult(
            weight=weight.detach().clone(),
            k=0,
            total_energy=0.0,
            selected_energy=0.0,
            energy_fraction=0.0,
            skipped=True,
            coefficients=(
                torch.empty((rows, 0), dtype=work_dtype, device=aux_device)
                if return_aux
                else None
            ),
            basis=(
                torch.empty((0, columns), dtype=work_dtype, device=aux_device)
                if return_aux
                else None
            ),
        )
        return result

    if rows == 0:
        basis = basis_fp64.to(dtype=work_dtype)
        result = OSAQResult(
            weight=weight.detach().clone(),
            k=k,
            total_energy=total_energy,
            selected_energy=selected_energy,
            energy_fraction=energy_fraction,
            skipped=False,
            coefficients=(
                torch.empty((0, k), dtype=work_dtype, device=aux_device)
                if return_aux
                else None
            ),
            basis=(
                safe_move_to(basis, aux_device, copy=True) if return_aux else None
            ),
        )
        return result

    basis = basis_fp64.to(dtype=work_dtype, device=compute_device)
    del basis_fp64
    if not _all_finite(basis):
        raise ValueError("OSAQ produced a non-finite basis after dtype conversion.")
    v = basis.sum(dim=1)
    vv = torch.outer(v, v)

    if _output_buffer is None:
        output = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    else:
        if (
            _output_buffer.shape != weight.shape
            or _output_buffer.dtype != weight.dtype
            or _output_buffer.device != weight.device
        ):
            raise ValueError(
                "OSAQ output buffer must match weight shape, dtype and device."
            )
        output = _output_buffer
    coefficients_full = (
        torch.empty((rows, k), dtype=work_dtype, device=compute_device)
        if return_aux
        else None
    )
    preserve_grad = torch.is_grad_enabled() and (
        weight.requires_grad or hessian.requires_grad
    )
    element_size = torch.empty(0, dtype=work_dtype).element_size()
    row_bytes = max(1, (columns + k) * element_size)
    chunk_rows = max(1, min(rows, _WORK_BYTES // row_bytes))
    # A solve batch holds both the system matrices and their Cholesky factors.
    solve_bytes = max(1, 2 * k * k * element_size)
    solve_batch_rows = max(1, _WORK_BYTES // solve_bytes)
    max_residual = 0.0

    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        w_chunk = weight[start:stop]
        if w_chunk.device.type == "mps" and work_dtype == torch.float64:
            w_chunk = w_chunk.cpu()
        w_chunk = safe_move_to(w_chunk, compute_device, dtype=work_dtype)
        if not _all_finite(w_chunk):
            raise ValueError("OSAQ received non-finite values after dtype conversion.")
        if preserve_grad:
            absolute = w_chunk.abs()
            row_max = absolute.amax(dim=1, keepdim=True)
            logits = (absolute - row_max) / float(temperature)
            weights = logits.exp()
            weights = weights / weights.sum(dim=1, keepdim=True)
        else:
            weights = w_chunk.abs()
            row_max = weights.amax(dim=1, keepdim=True)
            weights.sub_(row_max).div_(float(temperature))
            weights.exp_()
            weights.div_(weights.sum(dim=1, keepdim=True))
        coefficients = torch.empty(
            (stop - start, k), dtype=work_dtype, device=compute_device
        )
        chunk_count = stop - start
        batch_rows = min(chunk_count, solve_batch_rows)
        for batch_start in range(0, chunk_count, batch_rows):
            batch_stop = min(chunk_count, batch_start + batch_rows)
            batch_count = batch_stop - batch_start
            matrices = torch.empty(
                (batch_count, k, k), dtype=work_dtype, device=compute_device
            )
            rhs_batch = torch.empty(
                (batch_count, k), dtype=work_dtype, device=compute_device
            )
            for local_offset in range(batch_count):
                offset = batch_start + local_offset
                s = weights[offset]
                if preserve_grad:
                    matrix = (basis * s.unsqueeze(0)) @ basis.T
                    matrix.diagonal().add_(float(mu1))
                    if mu2 != 0.0:
                        matrix.add_(vv, alpha=float(mu2))
                    matrices[local_offset].copy_(matrix)
                    rhs_batch[local_offset].copy_(basis @ (s * w_chunk[offset]))
                else:
                    scaled = basis * s.unsqueeze(0)
                    torch.mm(scaled, basis.T, out=matrices[local_offset])
                    matrices[local_offset].diagonal().add_(float(mu1))
                    if mu2 != 0.0:
                        matrices[local_offset].add_(vv, alpha=float(mu2))
                    torch.mm(
                        basis,
                        (s * w_chunk[offset]).unsqueeze(1),
                        out=rhs_batch[local_offset].unsqueeze(1),
                    )
            coefficient_batch = _solve_cholesky_batch(
                matrices, rhs_batch, row_start=start + batch_start
            )
            coefficient_finite = torch.isfinite(coefficient_batch).all(dim=1)
            residual = (
                (matrices @ coefficient_batch.unsqueeze(-1)).squeeze(-1)
                + rhs_batch
            )
            row_residual = residual.abs().amax(dim=1)
            summary_residual = torch.where(
                coefficient_finite,
                row_residual,
                row_residual.new_full(row_residual.shape, float("nan")),
            )
            batch_residual = float(summary_residual.amax().item())
            if not math.isfinite(batch_residual):
                bad_coefficient = ~coefficient_finite
                bad_residual = ~torch.isfinite(row_residual)
                bad = bad_coefficient | bad_residual
                first_bad = int(torch.nonzero(bad, as_tuple=False)[0, 0].item())
                if bool(bad_coefficient[first_bad]):
                    raise ValueError(
                        "OSAQ produced a non-finite row coefficient; the row system "
                        "is numerically unsolvable in the configured precision."
                    )
                raise ValueError("OSAQ row residual is non-finite.")
            if batch_residual > max_residual:
                max_residual = batch_residual
            coefficients[batch_start:batch_stop].copy_(coefficient_batch)
        if coefficients_full is not None:
            coefficients_full[start:stop].copy_(coefficients)
        if preserve_grad:
            corrected = w_chunk + coefficients @ basis
            corrected_source = corrected.to(dtype=weight.dtype)
            if not _all_finite(corrected_source):
                raise ValueError(
                    "OSAQ produced non-finite weights after conversion to the source dtype."
                )
            if compute_device != weight.device:
                corrected_source = safe_move_to(corrected_source, weight.device)
            output[start:stop].copy_(corrected_source)
        else:
            # Reuse the softmax plane for the correction so only the cast weight
            # chunk and one work plane coexist.
            torch.mm(coefficients, basis, out=weights)
            weights.add_(w_chunk)
            if compute_device == weight.device:
                output[start:stop].copy_(weights)
                if not _all_finite(output[start:stop]):
                    raise ValueError(
                        "OSAQ produced non-finite weights after conversion to the source dtype."
                    )
            else:
                corrected_source = weights.to(dtype=weight.dtype)
                if not _all_finite(corrected_source):
                    raise ValueError(
                        "OSAQ produced non-finite weights after conversion to the source dtype."
                    )
                corrected_source = safe_move_to(corrected_source, weight.device)
                output[start:stop].copy_(corrected_source)

    if not _all_finite(output):
        raise ValueError("OSAQ produced non-finite weights.")

    coefficients_out = None
    basis_out = None
    if return_aux:
        coefficients_out = safe_move_to(coefficients_full, aux_device, copy=True)
        basis_out = safe_move_to(basis, aux_device, copy=True)

    return OSAQResult(
        weight=output,
        k=k,
        total_energy=total_energy,
        selected_energy=selected_energy,
        energy_fraction=energy_fraction,
        max_residual=max_residual,
        skipped=False,
        coefficients=coefficients_out,
        basis=basis_out,
    )


__all__ = ["OSAQResult", "osaq_preprocess"]
