# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""TWLA: ternary weights with low-bit activations.

Clean-room implementation of the post-training quantization framework in
"TWLA: Achieving Ternary Weights and Low-Bit Activations for LLMs via
Post-Training Quantization" (arXiv:2606.13054).  The reference implementation
at https://github.com/Kishon-zzx/TWLA was read for behavior only; no code,
comments, or identifiers are copied.

The implementation has three pieces:

* ``e2m_atq``: the Euclidean-to-Manifold Asymmetric Ternary Quantizer.  Stage I
  alternates the row shift, the row scale, and the ternary pattern under the
  Frobenius objective.  Stage II freezes the pattern and solves the per-row
  two-by-two system induced by the calibration second moment.
* ``learn_kotms_rotation``: the Kronecker Orthogonal Tri-Modal Shaping pass.
  Two small orthogonal factors are trained with the Cayley parameterization to
  maximize a three-component Gaussian-mixture likelihood, with a zero-mass
  regularizer.  The same factors rotate the weight and the layer input, so the
  full-precision function is preserved.
* ``ila_amp_dp``: the Inter-Layer Aware Activation Mixed Precision allocator.
  Unary and adjacent-pair NLL costs are combined in a chain-structured dynamic
  program under a global activation-bit budget.

The weight layout is two-bit ternary codes plus one FP16 scale and one FP16
shift per group.  The effective codebook rate is log2(3) ~= 1.58 bits per
weight; the stored rate is 2 bits plus the group metadata.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..utils import twla_feedback
from ..utils.logger import setup_logger
from .config import QuantizeConfig
from .gptq import GPTQ
from .quantizer import _neutralize_dead_columns


log = setup_logger()

#: Number of ternary codes packed into one INT32 word.
TRITS_PER_WORD = 16

#: Upper bound on the INT32 decode scratch allocated per unpack call on CUDA.
#: Unpacking one whole 4096-wide layer at once expands every two-bit lane
#: through a full-width INT32 tensor; tiling the output rows keeps the
#: transient bounded while preserving the exact decoded values.
_UNPACK_TILE_BYTES = 8 * 1024 * 1024

#: Upper bound on the INT64 packing scratch allocated per ``pack_trits`` call.
#: The old full-layer INT64 expansion allocated 16 bytes per code element; the
#: row tile keeps both the widened codes and shifted words bounded.
_PACK_TILE_BYTES = 8 * 1024 * 1024

#: Ternary codes are stored as ``trit + 1`` in ``{0, 1, 2}``; code 3 is unused.
TERNARY_OFFSET = 1

#: The KOTMS loop checks its early-stop state at this cadence.  Reading the
#: loss every step forces a device-to-host synchronization; checking every
#: second step keeps the stop point within one step of the documented window.
_KOTMS_CHECK_INTERVAL = 2

#: Gaussian normalizer shared by every TriGMM component.
_LOG_2PI = math.log(2.0 * math.pi)

#: Maximum accepted larger KOTMS factor.  TWLA stores each factor as a dense
#: FP32 square matrix per layer: ``dim_l x dim_l`` and ``dim_r x dim_r``.  A
#: large prime factor in the width (for example 65584 = 16 * 4099) otherwise
#: makes ``dim_l`` approach the width and allocates O(dim_l^2) per layer.
TWLA_MAX_ROTATION_DIM = 1024

#: Bound the flattened rows evaluated together for independent TWLA groups.
_GROUP_ROW_BUDGET = 16384

#: Bound the transient product of one Torch column-feedback rank-one update.
_FEEDBACK_UPDATE_BYTES = 8 * 1024 * 1024


def _column_feedback_available() -> bool:
    return twla_feedback.available()


def _subtract_rank_one(
    destination: torch.Tensor,
    error: torch.Tensor,
    factor: torch.Tensor,
    *,
    budget_bytes: int = _FEEDBACK_UPDATE_BYTES,
) -> None:
    """Subtract ``error[:, None] * factor[None, :]`` into ``destination``.

    Rows are processed in chunks so the transient product stays within
    ``budget_bytes``.  Each element still performs the same multiply and the
    same subtraction, so the result is bitwise identical to the unchunked
    expression.
    """

    rows, width = destination.shape
    if rows == 0 or width == 0:
        return
    row_bytes = width * error.element_size()
    chunk_rows = max(1, int(budget_bytes) // max(1, row_bytes))
    if chunk_rows >= rows:
        destination.sub_(error[:, None] * factor[None, :])
        return
    for row_start in range(0, rows, chunk_rows):
        row_stop = min(row_start + chunk_rows, rows)
        destination[row_start:row_stop].sub_(
            error[row_start:row_stop, None] * factor[None, :]
        )


def _round_metadata(
    alpha: torch.Tensor,
    mu: torch.Tensor,
    metadata_dtype: Optional[torch.dtype],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if metadata_dtype is None:
        return alpha, mu
    alpha_meta = alpha.to(metadata_dtype)
    mu_meta = mu.to(metadata_dtype)
    finite = torch.isfinite(alpha_meta).all() & torch.isfinite(mu_meta).all()
    underflowed = ((alpha != 0) & (alpha_meta == 0)) | ((mu != 0) & (mu_meta == 0))
    status = int((~finite).int().mul_(2).add_(underflowed.any()))
    if status & 2:
        raise ValueError(
            "TWLA scale/shift overflowed the metadata dtype; "
            "the layer needs a wider scale/shift storage type."
        )
    if status & 1:
        raise ValueError(
            f"TWLA scale/shift underflowed to zero in {metadata_dtype}; "
            "the layer needs a wider scale/shift storage type."
        )
    return alpha_meta.to(torch.float32), mu_meta.to(torch.float32)


def _kotms_rotation_width_message(width: int, dim_l: int, dim_r: int, context: str) -> str:
    return (
        f"{context}: in_features={width} needs a dense rotation factor "
        f"{dim_l} x {dim_l} (with {dim_r} x {dim_r}), above the supported maximum "
        f"{TWLA_MAX_ROTATION_DIM}. TWLA stores both KOTMS factors as dense FP32 "
        f"matrices per layer, so building them costs O(dim_l^3) and the checkpoint "
        f"payload costs O(dim_l^2 + dim_r^2). Quantize a width whose larger KOTMS "
        f"factor is at most {TWLA_MAX_ROTATION_DIM}."
    )


def validate_kotms_rotation_width(width: int, *, context: str = "TWLA") -> Tuple[int, int]:
    """Return ``(dim_l, dim_r)``, rejecting an oversized dense KOTMS factor."""

    width = int(width)
    if width < 1:
        raise ValueError(f"{context}: kotms_factorize requires a positive dimension")
    max_width = TWLA_MAX_ROTATION_DIM**2
    if width > max_width:
        raise ValueError(
            f"{context}: in_features={width} exceeds the maximum input width {max_width} "
            f"for dense rotation factors capped at {TWLA_MAX_ROTATION_DIM}."
        )
    dim_r = math.isqrt(width)
    while width % dim_r:
        dim_r -= 1
    dim_l = width // dim_r
    if dim_l > TWLA_MAX_ROTATION_DIM:
        raise ValueError(_kotms_rotation_width_message(width, dim_l, dim_r, context))
    return dim_l, dim_r


def kotms_factorize(dim: int) -> Tuple[int, int]:
    """Return ``(dim_l, dim_r)`` with ``dim_l * dim_r == dim`` and balanced sizes.

    This is Algorithm 1 of the paper: start at ``floor(sqrt(dim))`` and walk
    down to the closest divisor.  Unlike the reference code's budget rule, the
    factors stay comparable so the two matrix products are both small.
    Widths whose larger factor exceeds ``TWLA_MAX_ROTATION_DIM`` are rejected
    before a dense rotation matrix can be allocated.
    """

    return validate_kotms_rotation_width(dim, context="TWLA KOTMS")


def _cayley(skew: torch.Tensor) -> torch.Tensor:
    """Return the Cayley transform ``(I + A)^-1 (I - A)`` of a skew matrix."""

    eye = torch.eye(skew.shape[-1], device=skew.device, dtype=skew.dtype)
    # ``I + skew`` is nonsingular for every skew-symmetric ``skew``, so the
    # pivot-status read that ``torch.linalg.solve`` performs on every call is
    # unnecessary here.  ``solve_ex(check_errors=False)`` keeps the gradient
    # path and avoids that host synchronization in the KOTMS training loop.
    result, _ = linalg_dispatch(
        "solve_ex",
        eye + skew,
        eye - skew,
        check_errors=False,
    )
    return result


def apply_kronecker(x: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Apply ``left @ V @ right`` to every row of ``x`` reshaped as ``[l, r]``."""

    dim_l = left.shape[0]
    dim_r = right.shape[0]
    if x.shape[-1] != dim_l * dim_r:
        raise ValueError(
            f"Kronecker transform expects {dim_l * dim_r} input features, got {x.shape[-1]}"
        )
    shape = x.shape
    x2 = x.reshape(-1, dim_l, dim_r)
    x2 = torch.matmul(torch.matmul(left, x2), right)
    return x2.reshape(shape)


def _apply_kronecker_owned(
    x: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    """Apply ``left @ V @ right`` and release the owned ``x`` after use.

    ``x`` must be a private tensor the caller is done with: the first
    intermediate is released before the second matmul allocates its result,
    so the peak stays at two activation-sized buffers instead of three.
    """

    dim_l = left.shape[0]
    dim_r = right.shape[0]
    if x.shape[-1] != dim_l * dim_r:
        raise ValueError(
            f"Kronecker transform expects {dim_l * dim_r} input features, got {x.shape[-1]}"
        )
    shape = x.shape
    x2 = x.reshape(-1, dim_l, dim_r)
    first = torch.matmul(left, x2)
    # ``x``/``x2`` are consumed: dropping both before the second product
    # returns their storage to the allocator for the output allocation.
    del x2
    del x
    return torch.matmul(first, right).reshape(shape)


def rotate_second_moment(
    second_moment: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    chunk: int = 1024,
) -> torch.Tensor:
    """Return ``K S K^T`` for the Kronecker rotation ``K = left (x) right^T``.

    ``apply_kronecker`` rotates a row vector ``x`` as ``left @ X @ right``
    with ``X = x.reshape(dim_l, dim_r)``, i.e. its row-major vectorization is
    multiplied by ``K``.  The calibration second moment of the rotated inputs
    is therefore ``K S K^T``.  Both passes below reuse the row transform on a
    bounded chunk so the temporary working set stays at one extra matrix.
    """

    if second_moment.ndim != 2:
        raise ValueError("rotate_second_moment expects a two-dimensional tensor")
    if second_moment.shape[0] != second_moment.shape[1]:
        raise ValueError("rotate_second_moment expects a square tensor")
    dim_l, dim_r = left.shape[0], right.shape[0]
    if left.shape != (dim_l, dim_l) or right.shape != (dim_r, dim_r):
        raise ValueError("rotate_second_moment expects square rotation factors")
    if dim_l * dim_r != second_moment.shape[0]:
        raise ValueError("rotation factors do not span the second-moment width")
    if chunk <= 0:
        raise ValueError("rotate_second_moment chunk must be positive")

    cols = second_moment.shape[0]
    # ``K S`` transforms the columns of ``S``, i.e. the rows of ``S^T``.
    left_pass = torch.empty_like(second_moment)
    transposed = second_moment.t()
    for start in range(0, cols, chunk):
        end = min(start + chunk, cols)
        left_pass[start:end] = apply_kronecker(transposed[start:end], left, right)
    # ``(K S) K^T`` transforms the rows of ``K S`` with the same row operator.
    rotated = torch.empty_like(second_moment)
    left_pass = left_pass.t().contiguous()
    for start in range(0, cols, chunk):
        end = min(start + chunk, cols)
        rotated[start:end] = apply_kronecker(left_pass[start:end], left, right)
    return (rotated + rotated.mT) * 0.5


@lru_cache(maxsize=32)
def _trigmm_constants(
    device: torch.device,
    dtype: torch.dtype,
    pi0: float,
    rho: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(log_weights, target)`` tensors for TriGMM.

    The mixture weights and responsibility targets depend only on the
    configuration.  Building them with ``torch.tensor(..., device=...)`` on
    every KOTMS step issues a synchronous host-to-device copy, so cache the
    two read-only vectors per device, dtype, and parameter pair.
    """

    weights = torch.tensor(
        [(1.0 - pi0) * 0.5, pi0, (1.0 - pi0) * 0.5],
        device=device,
        dtype=dtype,
    )
    target = torch.tensor(
        [(1.0 - rho) * 0.5, rho, (1.0 - rho) * 0.5],
        device=device,
        dtype=dtype,
    )
    return torch.log(weights), target


def trigmm_loss(
    z: torch.Tensor,
    *,
    pi0: float = 1.0 / 3.0,
    rho: float = 1.0 / 3.0,
    beta: float = 0.1,
    sigma_min: float = 1e-6,
    sigma0_ratio: float = 0.25,
    sigma1_ratio: float = 0.25,
) -> torch.Tensor:
    """Symmetric three-component Gaussian-mixture shaping objective.

    ``z`` is ``[rows, columns]`` in the rotated frame.  Each row is centered
    first because E2M-ATQ models the weight as ``mu + alpha * T``: the rotation
    shapes the residual around the per-row shift, not the shift itself.  The
    mixture anchors are ``{-c_i, 0, +c_i}`` with ``c_i = mean(|z_i - mean|)``,
    and the two outer components share ``sigma1 = sigma1_ratio * c_i`` while
    the central component uses ``sigma0 = sigma0_ratio * c_i``.  The balance
    term steers all three average responsibilities toward the mixture weights,
    which keeps the zero component from absorbing the whole row.
    """

    if z.ndim != 2:
        raise ValueError("trigmm_loss expects a two-dimensional tensor")
    if not 0.0 < pi0 < 1.0:
        raise ValueError("trigmm_loss pi0 must be in (0, 1)")
    if not 0.0 < rho < 1.0:
        raise ValueError("trigmm_loss rho must be in (0, 1)")
    if beta < 0.0:
        raise ValueError("trigmm_loss beta must be non-negative")
    if sigma_min <= 0.0:
        raise ValueError("trigmm_loss sigma_min must be positive")
    if sigma0_ratio <= 0.0 or sigma1_ratio <= 0.0:
        raise ValueError("trigmm_loss sigma ratios must be positive")

    pi0 = float(pi0)
    rho = float(rho)
    log_weights, target = _trigmm_constants(z.device, z.dtype, pi0, rho)

    centered = z - z.mean(dim=1, keepdim=True)
    c = centered.abs().mean(dim=1, keepdim=True).detach().clamp_min(sigma_min)
    sigma0 = (float(sigma0_ratio) * c).clamp_min(sigma_min)
    sigma1 = (float(sigma1_ratio) * c).clamp_min(sigma_min)
    log_norm0 = -0.5 * (_LOG_2PI + 2.0 * torch.log(sigma0))
    log_norm1 = -0.5 * (_LOG_2PI + 2.0 * torch.log(sigma1))
    logp_neg = log_norm1 - 0.5 * (centered + c).square() / sigma1.square()
    logp_zero = log_norm0 - 0.5 * centered.square() / sigma0.square()
    logp_pos = log_norm1 - 0.5 * (centered - c).square() / sigma1.square()
    logps = torch.stack((logp_neg, logp_zero, logp_pos), dim=-1)
    log_mix = torch.logsumexp(logps + log_weights, dim=-1)
    nll = -log_mix.mean()
    resp = torch.softmax(logps + log_weights, dim=-1)
    balance = (resp.mean(dim=(0, 1)) - target).square().sum()
    return nll + beta * balance


def learn_kotms_rotation(
    weight: torch.Tensor,
    *,
    iters: int = 100,
    lr: float = 0.01,
    pi0: float = 1.0 / 3.0,
    rho: float = 1.0 / 3.0,
    beta: float = 0.1,
    sigma_min: float = 1e-6,
    sigma0_ratio: float = 0.25,
    sigma1_ratio: float = 0.25,
    factors: Optional[Tuple[int, int]] = None,
    tol: float = 1e-3,
    patience: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Learn the KOTMS Kronecker factors for one linear weight.

    Returns ``(left, right, rotated_weight)``.  The weight is rotated as
    ``left @ W @ right`` per row block, matching the activation transform the
    runtime applies to the layer input.

    ``iters`` is an upper bound.  The Adam loop stops once the TriGMM objective
    has failed to improve by more than the absolute ``tol`` for ``patience``
    consecutive steps, so a converged layer does not pay for the full cap.
    The TriGMM loss carries a scale-dependent Gaussian normalizer, but its
    differences do not, so the absolute threshold is scale invariant.
    ``tol=0`` disables the early stop and runs every step.
    """

    if weight.ndim != 2:
        raise ValueError("learn_kotms_rotation expects a two-dimensional weight")
    if iters < 0:
        raise ValueError("kotms_iters must be non-negative")
    if lr <= 0:
        raise ValueError("kotms_lr must be positive")
    if not 0.0 < pi0 < 1.0:
        raise ValueError("kotms_pi0 must be in (0, 1)")
    if not 0.0 < rho < 1.0:
        raise ValueError("kotms_rho must be in (0, 1)")
    if beta < 0.0:
        raise ValueError("kotms_beta must be non-negative")
    if sigma_min <= 0.0:
        raise ValueError("kotms_sigma_min must be positive")
    if sigma0_ratio <= 0.0 or sigma1_ratio <= 0.0:
        raise ValueError("kotms sigma ratios must be positive")
    if tol < 0.0:
        raise ValueError("kotms_tol must be non-negative")
    if patience < 1:
        raise ValueError("kotms_patience must be at least 1")

    rows, cols = weight.shape
    if factors is None:
        dim_l, dim_r = kotms_factorize(cols)
    else:
        dim_l, dim_r = int(factors[0]), int(factors[1])
        if min(dim_l, dim_r) < 1:
            raise ValueError("KOTMS factors must be positive")
        if dim_l * dim_r != cols:
            raise ValueError(
                f"KOTMS factors {dim_l}x{dim_r} do not multiply to in_features={cols}"
            )
        if max(dim_l, dim_r) > TWLA_MAX_ROTATION_DIM:
            larger, smaller = sorted((dim_l, dim_r), reverse=True)
            raise ValueError(
                _kotms_rotation_width_message(cols, larger, smaller, "KOTMS rotation")
            )
    device = weight.device
    w = weight.detach().float()
    w3 = w.reshape(rows, dim_l, dim_r)

    s_left = torch.zeros(dim_l, dim_l, device=device, dtype=torch.float32)
    s_right = torch.zeros(dim_r, dim_r, device=device, dtype=torch.float32)
    s_left.requires_grad_(True)
    s_right.requires_grad_(True)
    optimizer = torch.optim.Adam([s_left, s_right], lr=float(lr))

    tol_value = float(tol)
    patience_steps = int(patience)
    if tol_value > 0.0:
        best_loss = torch.full((), math.inf, device=device, dtype=w.dtype)
        stale_steps = torch.zeros((), device=device, dtype=torch.int64)
        zero_stale = torch.zeros_like(stale_steps)
    for step in range(1, int(iters) + 1):
        optimizer.zero_grad(set_to_none=True)
        left = _cayley(s_left - s_left.transpose(0, 1))
        right = _cayley(s_right - s_right.transpose(0, 1))
        z = torch.matmul(torch.matmul(left, w3), right)
        loss = trigmm_loss(
            z.reshape(rows, cols),
            pi0=pi0,
            rho=rho,
            beta=beta,
            sigma_min=sigma_min,
            sigma0_ratio=sigma0_ratio,
            sigma1_ratio=sigma1_ratio,
        )
        loss.backward()
        optimizer.step()
        if tol_value > 0.0:
            value = loss.detach()
            improved = (best_loss - value) > tol_value
            best_loss = torch.where(improved, value, best_loss)
            stale_steps = torch.where(improved, zero_stale, stale_steps + 1)
            if step % _KOTMS_CHECK_INTERVAL == 0:
                stop = (stale_steps >= patience_steps) | ~torch.isfinite(value)
                if bool(stop.item()):
                    break

    with torch.no_grad():
        left = _cayley(s_left - s_left.transpose(0, 1))
        right = _cayley(s_right - s_right.transpose(0, 1))
        rotated = torch.matmul(torch.matmul(left, w3), right).reshape(rows, cols)
    return left.detach(), right.detach(), rotated.detach()


@torch.no_grad()
def e2m_atq(
    weight: torch.Tensor,
    second_moment: Optional[torch.Tensor] = None,
    *,
    iters: int = 15,
    eps: float = 1e-8,
    ridge: float = 1e-6,
    det_floor: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Euclidean-to-Manifold Asymmetric Ternary Quantizer.

    Stage I minimizes the Frobenius reconstruction error with alternating
    row-shift, support-aware row-scale and ternary-threshold updates.  Stage II
    freezes the ternary pattern and solves the per-row two-by-two system from
    the calibration second moment ``S = X^T X``.

    Returns ``(trits, alpha, mu, reconstruction)`` with ``trits`` in
    ``{-1, 0, +1}`` and one ``alpha``/``mu`` per row.

    ``weight`` must be finite.  Stage I widens to FP64 when an FP32
    intermediate could overflow, and a row whose scale or shift is not
    representable in FP32 raises ``ValueError`` instead of returning
    non-finite metadata.
    """

    if weight.ndim != 2:
        raise ValueError("e2m_atq expects a two-dimensional weight")
    if iters < 0:
        raise ValueError("e2m_iters must be non-negative")
    if eps <= 0.0:
        raise ValueError("e2m eps must be positive")
    if ridge < 0.0:
        raise ValueError("e2m ridge must be non-negative")
    if not 0.0 < det_floor < 1.0:
        raise ValueError("e2m det_floor must be in (0, 1)")

    w = weight.detach().float()
    rows, cols = w.shape

    # A finite row near the FP32 maximum can still overflow ``w.mean(dim=1)``
    # and the centered difference.  Keep the common case in FP32 and widen the
    # whole block when any element is large enough to make an intermediate
    # overflow possible.  ``cols + 1`` covers the mean, centered difference,
    # scale and reconstruction reductions with one conservative bound.
    safe_limit = torch.finfo(torch.float32).max / float(cols + 1)
    max_abs = float(w.abs().amax())
    if not math.isfinite(max_abs):
        raise ValueError("e2m_atq requires finite weights")
    if max_abs > safe_limit:
        w = w.to(torch.float64)

    def support_aware_scale(
        centered: torch.Tensor,
        codes: torch.Tensor,
        scratch: torch.Tensor,
    ) -> torch.Tensor:
        # The product and absolute value both reuse one caller-owned full-size
        # buffer, so the Stage I pass does not materialize extra full matrices.
        torch.mul(codes, centered, out=scratch)
        numerator = scratch.sum(dim=1)
        torch.abs(codes, out=scratch)
        support = scratch.sum(dim=1)
        return numerator / support.clamp_min(eps)

    def ternary_codes(
        centered: torch.Tensor,
        scale: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        # Algorithm 3 step 8 with the appendix's element-wise form: for fixed
        # ``(mu, alpha)`` the objective separates per entry and the minimizing
        # code is ``argmin_{t in {-1,0,1}} (u - alpha * t)^2``, i.e. keep the
        # signed value when it is farther than half a scale from the shift.
        # The TWN rule ``Delta = 0.75 * mean|u|`` is only the initializer.
        threshold = 0.5 * scale.abs()
        torch.abs(centered, out=out)
        outside = out > threshold[:, None]
        torch.sign(centered, out=out)
        out.mul_(outside)
        return out

    mu = w.mean(dim=1)
    centered = torch.empty_like(w, memory_format=torch.contiguous_format)
    trits = torch.empty_like(centered)
    reconstruction = torch.empty_like(centered)
    torch.sub(w, mu[:, None], out=centered)
    torch.abs(centered, out=reconstruction)
    delta = 0.75 * reconstruction.mean(dim=1)
    torch.sign(centered, out=trits)
    trits.mul_(reconstruction > delta[:, None])
    alpha = support_aware_scale(centered, trits, reconstruction)
    torch.mul(alpha[:, None], trits, out=reconstruction)
    reconstruction.add_(mu[:, None])

    # Algorithm 3's coordinate order is mu -> alpha -> (Delta, T).  Updating T
    # before alpha (as an earlier draft did) makes the returned alpha stale for
    # the pattern it is paired with and breaks the monotone-decrease argument.
    for _ in range(int(iters)):
        # The residual reuses ``centered``; once it has updated ``mu`` the same
        # buffer receives the new centered weights.  ``reconstruction`` is
        # reused as the row-product scratch before being rebuilt below.
        torch.sub(w, reconstruction, out=centered)
        mu = mu + centered.mean(dim=1)
        torch.sub(w, mu[:, None], out=centered)
        alpha = support_aware_scale(centered, trits, reconstruction)
        trits = ternary_codes(centered, alpha, trits)
        torch.mul(alpha[:, None], trits, out=reconstruction)
        reconstruction.add_(mu[:, None])

    # Re-fit the scale once for the final pattern.  This is the same
    # support-aware least-squares update and cannot increase the Euclidean
    # objective; Stage II below then relocates (alpha, mu) in the metric.
    torch.sub(w, mu[:, None], out=centered)
    alpha = support_aware_scale(centered, trits, reconstruction)
    torch.mul(alpha[:, None], trits, out=reconstruction)
    reconstruction.add_(mu[:, None])

    if second_moment is not None:
        raw = second_moment.detach()
        if tuple(raw.shape) != (cols, cols):
            raise ValueError(
                f"second moment shape {tuple(raw.shape)} does not match weight width {cols}"
            )
        # Appendix B.2 solves the row-wise normal equations in double
        # precision: the calibration metric is ill-conditioned, and the
        # 2x2 determinant is a difference of large Gram terms.  The
        # accumulator can also differ from its transpose by a few ULPs after
        # cross-device reduction, so symmetrize first.
        s = raw.to(torch.float64)
        s = (s + s.mT) * 0.5
        # Appendix B.2's moment regularization ``S + eps * Tr(S)/m * I``
        # keeps the Gram determinant away from machine precision.
        if ridge > 0.0:
            diagonal_mass = s.diagonal().mean()
            s.diagonal().add_(float(ridge) * diagonal_mass)
        t64 = trits.to(torch.float64)
        w64 = w.to(torch.float64)
        s_t = s @ t64.t()  # [cols, rows]
        s_one = s.sum(dim=1)  # [cols]
        gram_t = (t64 * s_t.t()).sum(dim=1)  # [rows]
        gram_cross = t64 @ s_one  # [rows]
        gram_one = s.sum()
        s_w = s @ w64.t()  # [cols, rows]
        rhs_t = (t64 * s_w.t()).sum(dim=1)  # [rows]
        rhs_one = s_w.sum(dim=0)  # [rows]
        det = gram_t * gram_one - gram_cross.square()
        # ``gram_t * gram_one`` is the Cauchy-Schwarz scale of the
        # determinant, so the ratio is a well-conditioned relative measure.
        gram_scale = (gram_t * gram_one).clamp_min(torch.finfo(torch.float64).tiny)
        valid = det > float(det_floor) * gram_scale
        safe_det = torch.where(valid, det, torch.ones_like(det))
        alpha_stage2 = (rhs_t * gram_one - gram_cross * rhs_one) / safe_det
        mu_stage2 = (gram_t * rhs_one - gram_cross * rhs_t) / safe_det
        # A row with an empty ternary support is independent of alpha.  Its
        # relocation is the metric least-squares shift of Eq. (50).
        empty = gram_t <= 0.0
        if bool(empty.any()):
            mu_empty = torch.where(
                gram_one > 0.0, rhs_one / gram_one.clamp_min(torch.finfo(torch.float64).tiny), mu
            )
            alpha_stage2 = torch.where(empty, torch.zeros_like(alpha_stage2), alpha_stage2)
            mu_stage2 = torch.where(empty, mu_empty, mu_stage2)
            valid = valid | empty
        # The public metadata is FP32.  A finite FP64 solution can still
        # overflow when narrowed, so validate the values that are actually
        # returned and fall back to Stage I when they are not representable.
        alpha_stage2_32 = alpha_stage2.to(torch.float32)
        mu_stage2_32 = mu_stage2.to(torch.float32)
        finite = torch.isfinite(alpha_stage2_32) & torch.isfinite(mu_stage2_32)
        use = valid & finite
        alpha = torch.where(use, alpha_stage2_32, alpha)
        mu = torch.where(use, mu_stage2_32, mu)

    trits = trits.to(torch.float32)
    alpha = alpha.to(torch.float32)
    mu = mu.to(torch.float32)
    if reconstruction.dtype != torch.float32:
        reconstruction = torch.empty(
            (rows, cols), dtype=torch.float32, device=w.device
        )
    torch.mul(alpha[:, None], trits, out=reconstruction)
    reconstruction.add_(mu[:, None])
    finite = bool(torch.isfinite(alpha).all() & torch.isfinite(mu).all())
    if finite and reconstruction.numel():
        # Extremum reductions propagate NaN and report infinities without
        # materialising a full-layer boolean mask beside the Stage I buffers.
        finite = math.isfinite(float(reconstruction.amax())) and math.isfinite(
            float(reconstruction.amin())
        )
    if not finite:
        raise ValueError(
            "e2m_atq produced a non-finite row scale or shift in float32; "
            "the weight block is outside the representable range"
        )
    return trits, alpha, mu, reconstruction


@torch.no_grad()
def twla_block_quantize(
    weight: torch.Tensor,
    hessian: Optional[torch.Tensor],
    hinv: Optional[torch.Tensor],
    *,
    group_size: int,
    blocksize: int,
    e2m_iters: int,
    metadata_dtype: Optional[torch.dtype] = None,
    use_native_feedback: bool = True,
) -> Dict[str, torch.Tensor]:
    """Quantize one layer with block-wise E2M-ATQ and GPTQ error feedback.

    ``weight`` is ``[out, in]`` float32, ``hessian`` is the calibration second
    moment (or ``None`` when calibration is unavailable), and ``hinv`` is the
    GPTQ inverse-Cholesky factor (or ``None`` for the calibration-free path).
    One group is one E2M block, so
    ``blocksize == group_size`` for grouped quantization and both equal the
    input width for ``group_size == -1``.

    ``metadata_dtype`` rounds each block's scale and shift before the GPTQ
    error is propagated, so the reconstruction used for calibration is the
    one the deployed kernel computes from the stored metadata.  A block whose
    nonzero scale or shift would overflow or underflow to zero in that dtype
    is rejected instead of silently storing degenerate metadata.  ``None``
    keeps full precision.

    ``use_native_feedback=False`` forces the Torch column-feedback loop; it
    exists for bitwise A/B validation and does not change the result.
    """

    if weight.ndim != 2:
        raise ValueError("twla_block_quantize expects a two-dimensional weight")
    rows, cols = weight.shape
    if hessian is not None and hessian.shape != (cols, cols):
        raise ValueError("hessian shape does not match the weight width")
    if group_size == 0:
        raise ValueError("group_size must be -1 or positive")
    if group_size == -1:
        if blocksize != cols:
            raise ValueError("group_size=-1 requires blocksize == in_features")
        num_groups = 1
    else:
        if blocksize != group_size:
            raise ValueError("TWLA requires blocksize == group_size")
        num_groups = (cols + group_size - 1) // group_size

    w = weight.detach().float().clone()
    trits_all = torch.zeros(rows, cols, dtype=torch.int8, device=w.device)
    alpha_all = torch.zeros(rows, num_groups, dtype=torch.float32, device=w.device)
    mu_all = torch.zeros(rows, num_groups, dtype=torch.float32, device=w.device)

    feedback_ops = None
    if (
        use_native_feedback
        and hinv is not None
        and w.stride(1) == 1
        and w.dtype == torch.float32
        and hinv.dtype == torch.float32
    ):
        if _column_feedback_available():
            feedback_ops = twla_feedback.column_feedback_ops(w.device)

    valid_diagonal = None

    group_rows = max(1, _GROUP_ROW_BUDGET // max(1, rows))
    batch_groups = (
        hinv is None
        and hessian is None
        and w.stride(1) == 1
        and cols > 0
        and cols % blocksize == 0
        and rows > 0
        and not bool(
            w.abs().amax() > torch.finfo(torch.float32).max / float(blocksize + 1)
        )
    )
    if batch_groups:
        for group_start in range(0, num_groups, group_rows):
            group_stop = min(group_start + group_rows, num_groups)
            group_count = group_stop - group_start
            start = group_start * blocksize
            stop = group_stop * blocksize
            flat = w[:, start:stop].reshape(rows * group_count, blocksize)
            trits, alpha, mu, recon = e2m_atq(flat, None, iters=e2m_iters)
            alpha, mu = _round_metadata(alpha, mu, metadata_dtype)
            if metadata_dtype is not None:
                recon = alpha[:, None] * trits + mu[:, None]
            trits_all[:, start:stop] = trits.reshape(rows, group_count * blocksize).to(
                torch.int8
            )
            # This group range has been consumed by E2M, so its ``w`` columns
            # become the reconstruction output instead of allocating a second
            # full-layer FP32 tensor.
            w[:, start:stop].copy_(recon.reshape(rows, group_count * blocksize))
            alpha_all[:, group_start:group_stop] = alpha.reshape(rows, group_count)
            mu_all[:, group_start:group_stop] = mu.reshape(rows, group_count)

    if not batch_groups:
        for block_index, start in enumerate(range(0, cols, blocksize)):
            end = min(start + blocksize, cols)
            w1 = w[:, start:end]
            s = None if hessian is None else hessian[start:end, start:end]
            trits, alpha, mu, recon = e2m_atq(w1, s, iters=e2m_iters)
            alpha, mu = _round_metadata(alpha, mu, metadata_dtype)
            if metadata_dtype is not None:
                recon = alpha[:, None] * trits + mu[:, None]
            trits_all[:, start:end] = trits.to(torch.int8)
            alpha_all[:, block_index] = alpha
            mu_all[:, block_index] = mu

            # The final block has no remaining columns to receive feedback, so
            # skipping the update preserves the result.
            if hinv is None or end == cols:
                w1.copy_(recon)
                continue
            if feedback_ops is not None:
                feedback_ops.column_feedback(w, recon, hinv, start, end)
            else:
                if valid_diagonal is None:
                    diagonal = hinv.diagonal()
                    valid_diagonal = (
                        torch.isfinite(diagonal) & (diagonal != 0)
                    ).tolist()
                hinv1 = hinv[start:end, start:end]
                count = end - start
                for column in range(count):
                    if not valid_diagonal[start + column]:
                        continue
                    diagonal = hinv1[column, column]
                    error = (w1[:, column] - recon[:, column]) / diagonal
                    if column + 1 < count:
                        _subtract_rank_one(
                            w1[:, column + 1:],
                            error,
                            hinv1[column, column + 1:],
                        )
                    if end < cols:
                        _subtract_rank_one(
                            w[:, end:],
                            error,
                            hinv[start + column, end:],
                        )
            # Feedback only updates trailing columns.  The current block is
            # finished, so reuse its storage for the reconstruction output.
            w1.copy_(recon)

    if group_size == -1:
        g_idx = torch.zeros(cols, dtype=torch.int32, device=w.device)
    else:
        g_idx = (torch.arange(cols, device=w.device) // group_size).to(torch.int32)

    return {
        "trits": trits_all,
        "scales": alpha_all,
        "shifts": mu_all,
        "g_idx": g_idx,
        "reconstruction": w,
    }


@torch.no_grad()
def e2m_weighted_result(
    weight: torch.Tensor,
    second_moment: Optional[torch.Tensor],
    *,
    group_size: int,
    blocksize: int,
    e2m_iters: int,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Return the E2M block result and its calibration-weighted error.

    This is the E2M-only objective used by the guarded KOTMS decision: it
    scores a candidate rotation before the GPTQ error-propagation pass runs.
    ``second_moment=None`` falls back to the Euclidean objective.

    The returned block result is exactly what ``twla_block_quantize`` produces
    with ``hinv=None``, so the guard can hand it to the final quantization
    instead of recomputing it when there is no GPTQ error feedback.
    """

    result = twla_block_quantize(
        weight,
        second_moment,
        None,
        group_size=group_size,
        blocksize=blocksize,
        e2m_iters=e2m_iters,
        metadata_dtype=torch.float16,
    )
    error = weight - result["reconstruction"]
    if second_moment is None:
        return result, float(error.square().sum())
    return result, float(torch.einsum("oi,ij,oj->", error, second_moment, error))


@torch.no_grad()
def e2m_weighted_error(
    weight: torch.Tensor,
    second_moment: Optional[torch.Tensor],
    *,
    group_size: int,
    blocksize: int,
    e2m_iters: int,
) -> float:
    """Return the calibration-weighted E2M reconstruction error."""

    _, error = e2m_weighted_result(
        weight,
        second_moment,
        group_size=group_size,
        blocksize=blocksize,
        e2m_iters=e2m_iters,
    )
    return error


def pack_trits(trits: torch.Tensor) -> torch.Tensor:
    """Pack ``[out, in]`` ternary codes into ``[in // 16, out]`` INT32 words."""

    if trits.ndim != 2:
        raise ValueError("pack_trits expects a two-dimensional tensor")
    if trits.shape[1] % TRITS_PER_WORD:
        raise ValueError(
            f"TWLA packing requires in_features divisible by {TRITS_PER_WORD}, "
            f"got {trits.shape[1]}"
        )
    if not bool(((trits == -1) | (trits == 0) | (trits == 1)).all()):
        raise ValueError("TWLA codes must be ternary values in {-1, 0, 1}")
    rows, cols = trits.shape
    words = cols // TRITS_PER_WORD
    shifts = torch.arange(TRITS_PER_WORD, device=trits.device, dtype=torch.int64) * 2
    packed = torch.empty((words, rows), dtype=torch.int32, device=trits.device)
    if rows == 0:
        return packed
    # Widening every code to INT64 costs 16 bytes per element (the widened
    # code and its shifted value).  Pack one row tile at a time and copy the
    # final INT32 words into the transposed checkpoint layout.
    element_bytes = 8 * 2
    chunk_rows = max(1, _PACK_TILE_BYTES // max(1, cols * element_bytes))
    chunk_rows = min(rows, chunk_rows)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk_rows_actual = stop - start
        codes = trits[start:stop].to(torch.int64)
        codes.add_(TERNARY_OFFSET)
        codes = codes.reshape(
            chunk_rows_actual, words, TRITS_PER_WORD
        )
        chunk = (codes << shifts).sum(dim=-1)
        packed[:, start:stop].copy_(chunk.t())
    return packed


def unpack_trits(qweight: torch.Tensor, in_features: int) -> torch.Tensor:
    """Unpack ``[in // 16, out]`` INT32 words into ``[out, in]`` ternary codes."""

    if qweight.ndim != 2:
        raise ValueError("unpack_trits expects a two-dimensional tensor")
    if in_features % TRITS_PER_WORD:
        raise ValueError(
            f"TWLA unpacking requires in_features divisible by {TRITS_PER_WORD}, "
            f"got {in_features}"
        )
    words = in_features // TRITS_PER_WORD
    if qweight.shape[0] != words:
        raise ValueError(
            f"qweight has {qweight.shape[0]} words, expected {words} for in_features={in_features}"
        )
    out_features = qweight.shape[1]
    result = torch.empty(
        (out_features, in_features), dtype=torch.int8, device=qweight.device
    )
    if words == 0 or out_features == 0:
        return result
    # A 2-bit lane fits in INT32; the old INT64 expansion tripled the
    # transient memory. Masking and subtracting in place keeps one scratch
    # tensor, and the final copy narrows directly into the INT8 result.
    shift_dtype = torch.int32 if qweight.dtype == torch.int32 else torch.int64
    shifts = torch.arange(TRITS_PER_WORD, device=qweight.device, dtype=shift_dtype) * 2
    target = result.view(out_features, words, TRITS_PER_WORD)
    if qweight.device.type == "cuda":
        # Bound the INT32 lane expansion on CUDA; CPU pays too much launch
        # overhead per tile for the smaller peak to win.
        element_bytes = qweight.element_size()
        chunk_rows = max(
            1, _UNPACK_TILE_BYTES // (words * TRITS_PER_WORD * element_bytes)
        )
        chunk_rows = min(out_features, chunk_rows)
        for start in range(0, out_features, chunk_rows):
            stop = min(start + chunk_rows, out_features)
            codes = qweight[:, start:stop].unsqueeze(-1) >> shifts
            codes.bitwise_and_(3)
            codes.sub_(TERNARY_OFFSET)
            target[start:stop].copy_(codes.permute(1, 0, 2))
        return result
    codes = qweight.unsqueeze(-1) >> shifts
    codes.bitwise_and_(3)
    codes.sub_(TERNARY_OFFSET)
    target.copy_(codes.permute(1, 0, 2))
    return result


def _round_activation_groups(groups, minimum, scale, levels):
    """Round a view of the owned activation buffer in place.

    ``groups`` is a view of the local FP32 working copy (or of a fresh
    selected copy), never of the caller's input. Each arithmetic step reuses
    the previous allocation so one activation-sized temporary replaces four.
    """

    zero = torch.round(-minimum / scale).unsqueeze(-1)
    scale = scale.unsqueeze(-1)
    groups.div_(scale)
    groups.add_(zero)
    groups.round_()
    groups.clamp_(0.0, levels)
    groups.sub_(zero)
    groups.mul_(scale)
    return groups


@torch.no_grad()
def quantize_activation(
    x: torch.Tensor,
    bits: int,
    clip: float = 1.0,
    *,
    group_size: Optional[int] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-token, per-group asymmetric uniform activation quantization.

    Each row of ``x`` is split into groups of ``group_size`` input channels
    and every group gets its own range.  The deployed kernel passes the weight
    group size, so activation groups mirror the weight groups; ``group_size``
    of ``None``, ``-1`` or a value covering the whole row uses one group per
    token.  ``clip`` shrinks both endpoints toward zero, matching the
    deployment grid's clipping knob.  ``bits >= 16`` is the identity, which is
    the weight-only configuration.

    The unsigned code grid is ``0 .. 2**bits - 1`` and the per-group offset is
    not restricted to that interval.  A group whose values are all positive
    has a negative offset, which keeps both endpoints representable; clamping
    the offset into the code range would silently compress such a group toward
    zero.

    ``eps`` selects the FP64 path for small grid steps so nonconstant groups
    can use their actual range.

    Infinities are saturated to the source dtype's finite range before the
    range fit, because an upstream rotation can overflow the activation dtype
    even when every source value is finite.  FP64 inputs are accepted but
    computed in FP32, so they saturate to the FP32 finite range.  NaN is left
    to propagate.
    """

    if bits >= 16:
        return x
    if bits < 2:
        raise ValueError("activation bits must be at least 2")
    if not 0.0 < clip <= 1.0:
        raise ValueError("activation clip must be in (0, 1]")
    if eps <= 0.0:
        raise ValueError("activation eps must be positive")
    if x.is_floating_point():
        limit = torch.finfo(x.dtype).max
    else:
        limit = torch.finfo(torch.float32).max
    # The working buffer is FP32, so a wider source dtype (FP64) must use the
    # working dtype's finite bound; passing an FP64 bound to clamp raises on
    # conversion.
    limit = min(limit, torch.finfo(torch.float32).max)
    rows, cols = x.shape
    if group_size is None or int(group_size) <= 0:
        group = cols
    else:
        group = min(int(group_size), cols)
    groups = (cols + group - 1) // group
    pad = groups * group - cols
    if pad:
        # Convert, clamp and pad into one owned FP32 buffer.  Padding a
        # separate widened copy first kept two full FP32 activation planes
        # alive while the result was still being rounded.
        work = torch.zeros(
            (rows, cols + pad), dtype=torch.float32, device=x.device
        )
        work[:, :cols].copy_(x)
        # An upstream rotation can overflow the activation dtype even when
        # every source value is finite.  Saturate those infinities before the
        # range fit; NaN is left untouched so non-finite inputs still surface.
        work.clamp_(min=-limit, max=limit)
        # Only the quantization buffer needs padding. Reduce the actual tail
        # separately so padded values cannot contribute either extremum.
        prefix = (groups - 1) * group
        full = work[:, :prefix].reshape(rows, groups - 1, group)
        tail = work[:, prefix:cols]
        grouped_min = torch.cat((full.amin(-1), tail.amin(1, keepdim=True)), dim=1)
        grouped_max = torch.cat((full.amax(-1), tail.amax(1, keepdim=True)), dim=1)
    else:
        wide = x.float()
        # An upstream rotation can overflow the activation dtype even when
        # every source value is finite.  Saturate those infinities before the
        # range fit; NaN is left untouched so non-finite inputs still surface.
        if x.dtype == torch.float32:
            wide = wide.clamp(min=-limit, max=limit)
        else:
            wide.clamp_(min=-limit, max=limit)
        work = wide
        grouped_min = wide.reshape(rows, groups, group).amin(-1)
        grouped_max = wide.reshape(rows, groups, group).amax(-1)
    grouped = work.reshape(rows, groups, group)
    levels = float((1 << int(bits)) - 1)
    xmin = grouped_min * float(clip)
    xmax = grouped_max * float(clip)
    # Two finite endpoints near ``+-finfo.max`` have a span wider than the
    # widened dtype can hold, so the FP32 subtraction would become ``inf`` and
    # every reconstruction below would collapse to ``0 * inf = NaN``.  Compute
    # the per-group span in FP64 and narrow only the scale.
    step = (xmax.double() - xmin.double()) / levels
    scale = step.clamp_min(eps).to(work.dtype)
    small_step = step < eps
    precise = None
    selected = None
    if bool(small_step.any()):
        selected = small_step.nonzero(as_tuple=True)
        minimum = xmin[selected].double()
        precise_scale = step[selected]
        constant = precise_scale == 0
        # Keep the real nonzero step in FP64. An exactly constant group
        # has no grid to resolve, so publish its clipped minimum directly.
        precise = _round_activation_groups(
            grouped[selected].double(), minimum, torch.where(constant, 1.0, precise_scale), levels,
        )
        precise = torch.where(constant.unsqueeze(-1), minimum.unsqueeze(-1), precise)
    dequant = _round_activation_groups(grouped, xmin, scale, levels)
    if selected is not None:
        dequant[selected] = precise.to(dequant.dtype)
    # Rounding the integer offset to the nearest code can place an endpoint up
    # to half a step outside the source range.  At the dtype maximum that
    # reconstruction is not representable, so saturate it before narrowing.
    dequant.clamp_(min=-limit, max=limit)
    dequant = dequant.reshape(rows, -1)
    if pad:
        dequant = dequant[:, :cols]
    return dequant.reshape(x.shape).to(x.dtype)


def ila_amp_dp(
    unary: torch.Tensor,
    pair: torch.Tensor,
    candidates: Sequence[int],
    budget: int,
    *,
    pair_beta: float = 1.0,
) -> Tuple[Tuple[int, ...], float, int]:
    """Chain-structured activation-bit allocation.

    ``unary[l, k]`` is the NLL cost of layer ``l`` at ``candidates[k]``.
    ``pair[l, k_prev, k]`` is the adjacent interaction cost for layers
    ``l - 1`` and ``l``.  Returns ``(bits, objective, used_budget)``.
    """

    if unary.ndim != 2:
        raise ValueError("ILA-AMP: unary costs must be [layers, candidates]")
    layers, count = unary.shape
    if layers < 1:
        raise ValueError("ILA-AMP: at least one layer is required")
    if len(candidates) != count:
        raise ValueError("ILA-AMP: candidate count does not match the unary cost table")
    if pair.shape != (layers, count, count):
        raise ValueError("ILA-AMP: pair costs must be [layers, candidates, candidates]")
    if budget < 0:
        raise ValueError("ILA-AMP: budget must be non-negative")
    bits = tuple(int(value) for value in candidates)
    if any(value <= 0 for value in bits):
        raise ValueError("ILA-AMP: candidate bit widths must be positive")
    if all(value > budget for value in bits):
        raise ValueError("ILA-AMP: no candidate bit width fits inside the budget")

    inf = float("inf")
    dp = [[[inf] * count for _ in range(budget + 1)] for _ in range(layers)]
    prev = [[[None] * count for _ in range(budget + 1)] for _ in range(layers)]
    unary_cpu = unary.detach().to("cpu", torch.float64).tolist()
    pair_cpu = pair.detach().to("cpu", torch.float64).tolist()

    for index, width in enumerate(bits):
        if width <= budget:
            dp[0][width][index] = unary_cpu[0][index]
            prev[0][width][index] = (0, None)

    for layer in range(1, layers):
        for cost in range(budget + 1):
            for index, width in enumerate(bits):
                if cost - width < 0:
                    continue
                best = inf
                best_prev = None
                for prev_index in range(count):
                    previous = dp[layer - 1][cost - width][prev_index]
                    if previous == inf:
                        continue
                    value = previous + unary_cpu[layer][index] + float(pair_beta) * pair_cpu[layer][prev_index][index]
                    if value < best:
                        best = value
                        best_prev = (cost - width, prev_index)
                dp[layer][cost][index] = best
                prev[layer][cost][index] = best_prev

    best_value = inf
    best_cost = 0
    best_index = 0
    for cost in range(budget + 1):
        for index in range(count):
            value = dp[layers - 1][cost][index]
            if value < best_value:
                best_value = value
                best_cost = cost
                best_index = index

    if not math.isfinite(best_value):
        raise ValueError(
            f"ILA-AMP: no activation-bit assignment fits budget={budget} with candidates={bits}"
        )

    assignment = [0] * layers
    cost = best_cost
    index = best_index
    for layer in range(layers - 1, -1, -1):
        assignment[layer] = bits[index]
        previous = prev[layer][cost][index]
        if previous is None:
            break
        cost, index = previous
    return tuple(assignment), float(best_value), int(best_cost)


class TWLA(GPTQ):
    """Calibration solve for one TWLA linear.

    KOTMS runs here rather than during preprocessing: the layer's calibration
    forward has already been replayed with the dense weight, the module is on
    its calibration device, and the learned factors can rotate a private
    weight copy without touching the live module.  The calibration second
    moment is rotated by the same Kronecker operator, so the block pass sees
    the exact metric of the deployed activation path.

    The block pass follows the reference TWLA/GPTQ schedule: E2M-ATQ fits one
    group, then the usual GPTQ error is propagated into the remaining columns.
    The returned tensors are still shaped like GPTQ's so the shared processor
    can stream them to host storage; ``twla_result`` carries the packed ternary
    payload that the TWLA kernel actually consumes.
    """

    def __init__(self, module: nn.Module, qcfg: Optional[QuantizeConfig] = None, region_timer=None):
        super().__init__(module=module, qcfg=qcfg, region_timer=region_timer)
        # KOTMS allocates two dense factors once per layer during quantization.
        # Reject an oversized width here instead of after calibration.
        if self._named_module is None or not self._named_module.state.get("capture_only"):
            validate_kotms_rotation_width(self.columns, context=f"TWLA: `{self.name}`")

    @torch.inference_mode()
    def _quantize_impl(self, blocksize=128):
        if isinstance(self.module, torch.nn.Embedding):
            raise NotImplementedError("TWLA does not quantize embedding layers")

        target_device = getattr(self.module, "target_device", None)
        if target_device is None:
            target_device = self.module.weight.device
        target_device = torch.device(target_device)
        # KOTMS trains on a private FP32 copy. Keep its rotation, Hessian and
        # replay reconstruction in that precision under model autocast.
        with torch.autocast(device_type=target_device.type, enabled=False):
            return self._quantize_fp32(target_device)

    def _quantize_fp32(self, target_device: torch.device):
        start = time.time()
        if self._named_module is not None and self._named_module.state.get("capture_only"):
            return self._capture_only_result(start)

        hessian = None
        hinv = None
        damp = 0.0
        zero_samples = self.nsamples == 0
        if zero_samples:
            log.warn(
                "Quantization: Module `%s` -> no calibration samples; "
                "using the calibration-free E2M-ATQ path.",
                self.name,
            )
            weight = self.clone_module(device=target_device)
        else:
            hessian = self.finalize_hessian(target_device=target_device)
            self._release_deferred_hessian_sources()
            weight = self.clone_module(device=hessian.device)
            _neutralize_dead_columns(hessian, weight)

        in_features = int(weight.shape[1])
        dim_l, dim_r = kotms_factorize(in_features)
        group_size = int(self.qcfg.group_size)
        block = in_features if group_size == -1 else group_size
        kotms_enabled = bool(self.qcfg.kotms)
        guard_result = None
        if kotms_enabled:
            base_weight = weight
            base_hessian = hessian
            # ``_quantize_impl`` runs under ``torch.inference_mode`` but the
            # Cayley factors are trained with autograd.  Re-enter grad mode
            # around a normal (non-inference) weight copy.
            with torch.inference_mode(False):
                left, right, rotated_weight = learn_kotms_rotation(
                    base_weight.clone(),
                    iters=int(self.qcfg.kotms_iters),
                    lr=float(self.qcfg.kotms_lr),
                    pi0=float(self.qcfg.kotms_pi0),
                    rho=float(self.qcfg.kotms_rho),
                    beta=float(self.qcfg.kotms_beta),
                    sigma_min=float(self.qcfg.kotms_sigma_min),
                    sigma0_ratio=float(self.qcfg.kotms_sigma0_ratio),
                    sigma1_ratio=float(self.qcfg.kotms_sigma1_ratio),
                    factors=(dim_l, dim_r),
                    tol=float(self.qcfg.kotms_tol),
                    patience=int(self.qcfg.kotms_patience),
                )
            rotated_hessian = None
            if hessian is not None:
                rotated_hessian = rotate_second_moment(hessian, left, right)

            # KOTMS shapes the weight distribution, but a rotation that wins
            # on the Euclidean objective can still lose on the calibration
            # metric (the MLP projections are the common case).  Keep the
            # shaped rotation only when it also improves the E2M objective
            # under that metric; otherwise fall back to the identity rotation
            # for this module.  ``kotms_guard=False`` reproduces the
            # unguarded paper schedule.
            if bool(getattr(self.qcfg, "kotms_guard", True)):
                base_result, base_error = e2m_weighted_result(
                    base_weight,
                    base_hessian,
                    group_size=group_size,
                    blocksize=block,
                    e2m_iters=int(self.qcfg.e2m_iters),
                )
                rotated_result, rotated_error = e2m_weighted_result(
                    rotated_weight,
                    rotated_hessian,
                    group_size=group_size,
                    blocksize=block,
                    e2m_iters=int(self.qcfg.e2m_iters),
                )
                if rotated_error <= base_error:
                    weight = rotated_weight
                    hessian = rotated_hessian
                    guard_result = rotated_result
                else:
                    left = torch.eye(dim_l, device=base_weight.device, dtype=torch.float32)
                    right = torch.eye(dim_r, device=base_weight.device, dtype=torch.float32)
                    kotms_enabled = False
                    weight = base_weight
                    hessian = base_hessian
                    guard_result = base_result
            else:
                weight = rotated_weight
                hessian = rotated_hessian
        else:
            left = torch.eye(dim_l, device=weight.device, dtype=torch.float32)
            right = torch.eye(dim_r, device=weight.device, dtype=torch.float32)

        if hessian is not None:
            # ``hessian_inverse`` damps the diagonal in place.  E2M Stage II
            # must see the undamped calibration metric, so restore only the
            # diagonal after the factor has been built.
            raw_diagonal = hessian.diagonal().clone()
            try:
                hinv, damp = self.hessian_inverse(hessian)
            finally:
                hessian.diagonal().copy_(raw_diagonal)
            if hinv is None:
                log.warn(
                    "Quantization: Module `%s` -> Hessian inverse unavailable; "
                    "continuing with E2M-ATQ without GPTQ error feedback.",
                    self.name,
                )

        if guard_result is not None and hinv is None:
            # No GPTQ error feedback means the final block pass is exactly the
            # E2M pass the guard already ran for the winning candidate.
            result = guard_result
        else:
            result = twla_block_quantize(
                weight,
                hessian,
                hinv,
                group_size=group_size,
                blocksize=block,
                e2m_iters=int(self.qcfg.e2m_iters),
                # The kernel stores one FP16 scale and shift per group.  Round
                # the metadata before propagating the GPTQ error so calibration
                # and deployment reconstruct the same weight.
                metadata_dtype=torch.float16,
            )

        reconstruction = result["reconstruction"]
        # Calibration replay installs this tensor as the dense module's plain
        # ``F.linear`` weight and feeds it the *unrotated* activation, while the
        # deployed kernel rotates its input before the ternary matmul.  The
        # replay copy therefore has to be rotated back into the model frame or
        # every later layer calibrates on a corrupted input distribution.
        replay_reconstruction = reconstruction
        if kotms_enabled:
            replay_reconstruction = apply_kronecker(
                reconstruction,
                left.t().contiguous(),
                right.t().contiguous(),
            )
        qweight = pack_trits(result["trits"]).to(device="cpu", dtype=torch.int32)
        scales = result["scales"].t().contiguous().to(device="cpu", dtype=torch.float32)
        shifts = result["shifts"].t().contiguous().to(device="cpu", dtype=torch.float32)
        g_idx = result["g_idx"].to(device="cpu", dtype=torch.int32)
        left = left.detach().to(device="cpu", dtype=torch.float32)
        right = right.detach().to(device="cpu", dtype=torch.float32)

        loss = (
            (weight - reconstruction).square().sum() / max(int(self.nsamples), 1)
        ).item()
        twla_result = {
            "qweight": qweight,
            "scales": scales,
            "shifts": shifts,
            "g_idx": g_idx,
            "left": left,
            "right": right,
            "dim_l": dim_l,
            "dim_r": dim_r,
            "kotms_enabled": kotms_enabled,
            "act_bits": int(self.qcfg.act_bits),
            "act_clip": float(self.qcfg.act_clip),
        }
        self.twla_result = twla_result
        if self._named_module is not None:
            self._named_module.state["twla_result"] = twla_result

        # Publish the same replay/pack handoff the shared processor consumes.
        handoff = self.finalize_replay_pack(replay_reconstruction)
        reconstruction = handoff.replay

        self.H = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        return (
            reconstruction,
            scales,
            shifts,
            g_idx,
            time.time() - start,
            loss,
            damp,
            self.nsamples,
        )

    def _capture_only_result(self, start):
        """Return a lightweight payload for a forward-only capture module.

        Capture-only projections keep their dense weight and are never
        finalized, so running E2M/KOTMS on them would only burn calibration
        time.  The shared processor still requires the usual result tuple and
        a replay handoff.
        """

        weight = self.clone_module()
        in_features = int(weight.shape[1])
        out_features = int(weight.shape[0])
        scales = torch.ones((1, out_features), dtype=torch.float32)
        shifts = torch.zeros((1, out_features), dtype=torch.float32)
        g_idx = torch.zeros(in_features, dtype=torch.int32)
        handoff = self.finalize_replay_pack(weight)
        self.H = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        return (
            handoff.replay,
            scales,
            shifts,
            g_idx,
            time.time() - start,
            0.0,
            0.0,
            self.nsamples,
        )


__all__ = [
    "TWLA",
    "TWLA_MAX_ROTATION_DIM",
    "TRITS_PER_WORD",
    "TERNARY_OFFSET",
    "apply_kronecker",
    "e2m_atq",
    "e2m_weighted_error",
    "e2m_weighted_result",
    "ila_amp_dp",
    "kotms_factorize",
    "learn_kotms_rotation",
    "pack_trits",
    "quantize_activation",
    "rotate_second_moment",
    "trigmm_loss",
    "twla_block_quantize",
    "unpack_trits",
    "validate_kotms_rotation_width",
]
