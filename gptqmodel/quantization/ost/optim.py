# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Riemannian Adam for the OSTQuant orthogonal parameters.

The orthogonal transforms live on the Stiefel manifold. Each step projects the
Euclidean gradient onto the tangent space and adapts the step size using
the gradient's manifold norm. After the QR retraction, the first moment is
projected onto the new tangent space. The diagonal scaling parameters use
ordinary Adam. Both groups share a cosine learning-rate decay.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import torch

from ...utils.metal_linalg import (
    cholesky as _metal_cholesky,
)
from ...utils.metal_linalg import (
    qr as _metal_qr,
)
from ...utils.metal_linalg import (
    solve_triangular as _metal_solve_triangular,
)


_CHOLESKY_QR_MIN_SIZE = 128


def _symmetrize(matrix: torch.Tensor) -> torch.Tensor:
    symmetric = torch.empty_like(matrix)
    symmetric.copy_(matrix)
    symmetric.add_(matrix.transpose(-1, -2))
    symmetric.mul_(0.5)
    return symmetric


def project_stiefel(gradient: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Project ``gradient`` onto the tangent space at orthogonal ``param``.

    Accepts one matrix ``[n, n]`` or a batch ``[..., n, n]``. The projection is
    ``G - R sym(R^T G)``, which removes the component along the normal
    ``R sym(...)``.
    """

    if gradient.shape != param.shape:
        raise ValueError(
            f"OSTQuant: gradient shape {tuple(gradient.shape)} does not match "
            f"parameter shape {tuple(param.shape)}."
        )
    normal = torch.matmul(param.transpose(-1, -2), gradient)
    symmetric = _symmetrize(normal)
    del normal
    projected = torch.matmul(param, symmetric)
    del symmetric
    projected.sub_(gradient).neg_()
    return projected


def _canonical_columns(matrix: torch.Tensor, diagonal: torch.Tensor) -> torch.Tensor:
    signs = torch.where(diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal))
    return matrix.mul_(signs.unsqueeze(-2))


def _cholesky_qr_matrix(matrix: torch.Tensor) -> torch.Tensor:
    """Return orthonormal columns from a well-conditioned square matrix.

    For ``X = Q R`` the Gram matrix is ``X^T X = R^T R``. Its Cholesky factor
    ``L`` gives ``R = L^T``, so ``Q = X R^{-1}`` needs one bounded triangular
    solve and no pivoting workspace. The caller falls back to Householder QR
    when the matrix is not safely conditioned for this route.
    """

    gram = matrix.transpose(-1, -2) @ matrix
    try:
        factor = _metal_cholesky(gram)
    finally:
        del gram
    diagonal = torch.diagonal(factor, dim1=-2, dim2=-1).clone()
    scale = diagonal.abs().amax(dim=-1, keepdim=True)
    # Cholesky QR squares the input condition number. Only take it when the
    # factor's diagonal ratio bounds the original matrix near orthogonality.
    floor = 0.25
    if not bool(torch.isfinite(diagonal).all()) or bool(
        (diagonal.abs() <= scale * floor).any()
    ):
        raise torch.linalg.LinAlgError(
            "OSTQuant: matrix is ill-conditioned for Cholesky QR."
        )
    solution = _metal_solve_triangular(
        factor, matrix.transpose(-1, -2), upper=False
    )
    del factor
    q = solution.transpose(-1, -2).contiguous()
    del solution
    return _canonical_columns(q, diagonal)


def _retract_qr_matrix(matrix: torch.Tensor) -> torch.Tensor:
    square = matrix.ndim >= 2 and matrix.shape[-2] == matrix.shape[-1]
    if (
        square
        and matrix.shape[-1] > _CHOLESKY_QR_MIN_SIZE
        and matrix.dtype in (torch.float32, torch.float64)
    ):
        try:
            return _cholesky_qr_matrix(matrix)
        except torch.linalg.LinAlgError:
            pass
    q, r = _metal_qr(matrix, mode="reduced")
    return _canonical_columns(q, torch.diagonal(r, dim1=-2, dim2=-1))


def retract_qr(param: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
    """Retract ``param + step`` back onto the Stiefel manifold with QR.

    The column signs are canonicalized from the diagonal of ``R`` so the
    retraction stays close to the previous iterate instead of flipping whole
    columns at random.
    """

    return _retract_qr_matrix(param + step)


def cosine_learning_rate(base: float, step: int, total: int) -> float:
    """Cosine decay from ``base`` at step 0 to ~0 at the final step."""

    if total <= 1:
        return float(base)
    progress = min(max(step, 0), total - 1) / (total - 1)
    return float(base) * 0.5 * (1.0 + math.cos(math.pi * progress))


class OstOptimizer:
    """Minimal RiemannAdam/Adam pair used by the OSTQuant training loop."""

    def __init__(
        self,
        orthogonal: Sequence[Tuple[str, torch.nn.Parameter]],
        scaling: Sequence[Tuple[str, torch.nn.Parameter]],
        *,
        rotation_learning_rate: float,
        scaling_learning_rate: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        scaling_min: float = 1e-3,
    ) -> None:
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"OSTQuant: invalid Adam betas {betas!r}.")
        self._orthogonal = list(orthogonal)
        self._scaling = list(scaling)
        self._rotation_lr = float(rotation_learning_rate)
        self._scaling_lr = float(scaling_learning_rate)
        self._beta1, self._beta2 = float(betas[0]), float(betas[1])
        self._eps = float(eps)
        self._scaling_min = float(scaling_min)
        self._step = 0
        self._orthogonal_m = [torch.zeros_like(param, dtype=torch.float32) for _, param in self._orthogonal]
        self._orthogonal_v = [
            param.new_zeros((*param.shape[:-2], 1, 1), dtype=torch.float32)
            for _, param in self._orthogonal
        ]
        self._scaling_m = [torch.zeros_like(param, dtype=torch.float32) for _, param in self._scaling]
        self._scaling_v = [torch.zeros_like(param, dtype=torch.float32) for _, param in self._scaling]

    @property
    def step_index(self) -> int:
        return self._step

    def zero_grad(self) -> None:
        for _, param in self._orthogonal:
            param.grad = None
        for _, param in self._scaling:
            param.grad = None

    @torch.no_grad()
    def step(self, total_steps: int) -> None:
        """Apply one update; ``total_steps`` drives the cosine schedule."""

        self._step += 1
        bias1 = 1.0 - self._beta1**self._step
        bias2 = 1.0 - self._beta2**self._step
        rotation_lr = cosine_learning_rate(self._rotation_lr, self._step - 1, total_steps)
        scaling_lr = cosine_learning_rate(self._scaling_lr, self._step - 1, total_steps)

        if rotation_lr != 0.0:
            for index, (_, param) in enumerate(self._orthogonal):
                gradient = param.grad
                if gradient is None:
                    continue
                gradient = gradient.to(torch.float32)
                param_work = param.to(torch.float32)
                tangent = project_stiefel(gradient, param_work)
                moment = self._orthogonal_m[index]
                variance = self._orthogonal_v[index]
                moment.mul_(self._beta1).add_(tangent, alpha=1.0 - self._beta1)
                norm_sq = tangent.square().sum(dim=(-2, -1), keepdim=True)
                variance.mul_(self._beta2).add_(norm_sq, alpha=1.0 - self._beta2)
                del tangent, norm_sq
                denominator = variance / bias2
                denominator.sqrt_().add_(self._eps)
                update = moment / bias1
                update.div_(denominator)
                update.mul_(-rotation_lr).add_(param_work)
                retracted = _retract_qr_matrix(update)
                del update
                param.copy_(retracted.to(param.dtype))
                moment.copy_(project_stiefel(moment, retracted))
                del retracted

        if scaling_lr != 0.0:
            for index, (_, param) in enumerate(self._scaling):
                gradient = param.grad
                if gradient is None:
                    continue
                gradient = gradient.to(torch.float32)
                moment = self._scaling_m[index]
                variance = self._scaling_v[index]
                moment.mul_(self._beta1).add_(gradient, alpha=1.0 - self._beta1)
                variance.mul_(self._beta2).addcmul_(gradient, gradient, value=1.0 - self._beta2)
                denominator = variance / bias2
                denominator.sqrt_().add_(self._eps)
                update = moment / bias1
                update.div_(denominator)
                update = update.to(param.dtype)
                update.mul_(-scaling_lr)
                param.add_(update)
                # The product S * (1/S) is the equivalence; a zero crossing
                # would divide by zero during fusion.
                param.clamp_(min=self._scaling_min)

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        """Return the largest ``|R^T R - I|`` over the orthogonal parameters."""

        error = 0.0
        for _, param in self._orthogonal:
            value = param.to(torch.float32)
            identity = torch.eye(value.shape[-1], dtype=value.dtype, device=value.device)
            product = torch.matmul(value.transpose(-1, -2), value)
            product.sub_(identity).abs_()
            error = max(error, float(product.max().item()))
        return error


def orthogonal_parameters(state) -> List[Tuple[str, torch.nn.Parameter]]:
    """Flatten a state's orthogonal parameters into ``(name, parameter)`` pairs."""

    return [("r_res", state.r_res)] + [
        (f"layers.{index}.r_ov", layer.r_ov) for index, layer in enumerate(state.layers)
    ]


def scaling_parameters(state) -> List[Tuple[str, torch.nn.Parameter]]:
    """Flatten a state's diagonal scaling parameters into ``(name, parameter)`` pairs."""

    pairs: List[Tuple[str, torch.nn.Parameter]] = []
    for index, layer in enumerate(state.layers):
        pairs.extend(
            (
                (f"layers.{index}.s_norm_qkv", layer.s_norm_qkv),
                (f"layers.{index}.s_norm_upgate", layer.s_norm_upgate),
                (f"layers.{index}.s_qk", layer.s_qk),
                (f"layers.{index}.s_ov", layer.s_ov),
                (f"layers.{index}.s_up_down", layer.s_up_down),
            )
        )
    return pairs


def iter_named_parameters(state) -> Iterable[Tuple[str, torch.nn.Parameter]]:
    """Yield every trainable parameter with a diagnostic name."""

    yield "r_res", state.r_res
    for index, layer in enumerate(state.layers):
        yield f"layers.{index}.r_ov", layer.r_ov
        yield f"layers.{index}.s_qk", layer.s_qk
        yield f"layers.{index}.s_ov", layer.s_ov
        yield f"layers.{index}.s_up_down", layer.s_up_down
        yield f"layers.{index}.s_norm_qkv", layer.s_norm_qkv
        yield f"layers.{index}.s_norm_upgate", layer.s_norm_upgate


__all__ = [
    "OstOptimizer",
    "cosine_learning_rate",
    "iter_named_parameters",
    "orthogonal_parameters",
    "project_stiefel",
    "retract_qr",
    "scaling_parameters",
]
