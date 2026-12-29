# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""G2PTQ: GPTQ with generalized (exact) gradient compensation.

Clean-room port of "Improving LLM Post-Training Quantization with Generalized
Gradient Compensation" (Liu et al., arXiv:2609.31009).

The solver keeps GPTQ's column-wise second-order compensation and adds the
first-order term the paper derives from a block-wise objective. For one linear
layer the update is

    dW = dW_gptq + beta * dW_grad
    dW_gptq[:, t:] = ((w_hat_t - w_t) / Hinv[t, t]) * Hinv[t, :]
    dW_grad[:, t:] = ((g Hinv e_t) / Hinv[t, t]) * Hinv[t, :] - g Hinv

with ``Hinv = H^-1`` and a per-row trust-region factor ``beta`` in [0, 1]
(Theorem 3). The recursion is evaluated with the Cholesky factor
``Hinv = U^T U`` in ``O(max{C^3, R C^2})``, matching GPTQ, and it keeps GPTQ's
lazy-batch update so the remaining columns move once per block.

The paper's ``L`` satisfies ``Hinv = L L^T``. This port stores the upper
factor ``U = L^T``, so ``M = (G @ U^T) * beta``, ``F = M @ U`` and
``E_t = (W_t - Q_t - F_t) / U[t, t]``.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Callable, Optional

import torch
import torch.nn as nn

from ..utils.fallback import resolve_threshold, should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from ..utils.torch import torch_sync
from .gar import (
    compose_final_perm,
    compute_global_perm,
    compute_local_perms,
    extend_perm_with_tail,
    invert_perm,
)
from .gptq import GPTQ, _move_static_groups, _static_group_of_column


log = setup_logger()

# Bound the per-row trust-region and first-order scratch to a bounded
# element count so one layer's planes never scale with its full
# ``groups * rows * columns`` size.
_TRUST_REGION_CHUNK_ELEMENTS = 2 * 1024 * 1024


def _storage_is_exclusively_owned(tensor: torch.Tensor) -> bool:
    """Whether no other Tensor object shares ``tensor``'s storage."""

    try:
        use_count = torch._C._storage_Use_Count(
            tensor.untyped_storage()._cdata
        )
    except (AttributeError, RuntimeError):
        return False
    # The owning tensor and its storage account for two uses.
    return use_count <= 2


def _permute_factor_inplace(hessians: torch.Tensor, perm: torch.Tensor) -> None:
    """Apply ``hessians[:, perm][:, :, perm]`` without another full plane."""

    order = perm.tolist()
    groups, columns, _ = hessians.shape
    chunk = max(
        1, _TRUST_REGION_CHUNK_ELEMENTS // max(1, groups * columns)
    )
    for axis in (1, 2):
        visited = bytearray(columns)
        for start in range(columns):
            if visited[start]:
                continue
            cycle = []
            index = start
            while not visited[index]:
                visited[index] = 1
                cycle.append(index)
                index = order[index]
            if len(cycle) <= 1:
                continue
            if axis == 1:
                saved = hessians[:, cycle[0], :].clone()
                for offset in range(0, len(cycle) - 1, chunk):
                    end = min(offset + chunk, len(cycle) - 1)
                    dest = torch.tensor(
                        cycle[offset:end],
                        dtype=torch.long,
                        device=hessians.device,
                    )
                    src = torch.tensor(
                        cycle[offset + 1:end + 1],
                        dtype=torch.long,
                        device=hessians.device,
                    )
                    hessians[:, dest, :] = hessians[:, src, :]
                    del dest, src
                hessians[:, cycle[-1], :] = saved
            else:
                saved = hessians[:, :, cycle[0]].clone()
                for offset in range(0, len(cycle) - 1, chunk):
                    end = min(offset + chunk, len(cycle) - 1)
                    dest = torch.tensor(
                        cycle[offset:end],
                        dtype=torch.long,
                        device=hessians.device,
                    )
                    src = torch.tensor(
                        cycle[offset + 1:end + 1],
                        dtype=torch.long,
                        device=hessians.device,
                    )
                    hessians[:, :, dest] = hessians[:, :, src]
                    del dest, src
                hessians[:, :, cycle[-1]] = saved


def trust_region_beta(
    weight: torch.Tensor,
    inverse_hessian: Optional[torch.Tensor] = None,
    gradient: Optional[torch.Tensor] = None,
    fake_quantized: Optional[torch.Tensor] = None,
    alpha: float = 0.0,
    *,
    factor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return the row-wise trust-region factor from Eq. 13/14 and Eq. 56.

    Args:
        weight: ``[groups, rows, columns]`` working weights.
        inverse_hessian: ``[groups, columns, columns]`` dense ``H^-1``. Kept
            for tests and callers that already hold the dense matrix; the
            solver passes ``factor`` instead so it never materializes it.
        gradient: ``[groups, rows, columns]`` weight gradient ``G``.
        fake_quantized: ``[groups, rows, columns]`` fake-quantized ``W``.
        alpha: Trust-region budget; ``alpha == 0`` disables the gradient step.
        factor: ``[groups, columns, columns]`` upper Cholesky factor ``U`` of
            ``H^-1`` with ``U^T U = H^-1``. Mutually exclusive with
            ``inverse_hessian``.

    Returns:
        ``[groups, rows, 1]`` factors in ``[0, 1]``. A zero budget, zero
        gradient or zero diagonal yields zeros rather than NaNs.
    """

    if gradient is None or fake_quantized is None:
        raise ValueError("G2PTQ trust region: `gradient` and `fake_quantized` are required.")
    if (inverse_hessian is None) == (factor is None):
        raise ValueError(
            "G2PTQ trust region: provide exactly one of `inverse_hessian` or `factor`."
        )
    if weight.shape != gradient.shape or weight.shape != fake_quantized.shape:
        raise ValueError("G2PTQ trust region: weight, gradient and fake-quantized shapes must match.")
    if weight.ndim != 3:
        raise ValueError("G2PTQ trust region: expected [groups, rows, columns] tensors.")
    expected_matrix = (weight.shape[0], weight.shape[2], weight.shape[2])
    matrix = factor if factor is not None else inverse_hessian
    if matrix.shape != expected_matrix:
        source = "factor" if factor is not None else "inverse_hessian"
        raise ValueError(
            f"G2PTQ trust region: `{source}` must be "
            f"{expected_matrix}, got {tuple(matrix.shape)}."
        )
    if alpha <= 0.0:
        return torch.zeros(
            (weight.shape[0], weight.shape[1], 1),
            dtype=weight.dtype,
            device=weight.device,
        )

    # ``g H^-1`` for every row (Eq. 14). The paper's cross term is
    # ``+(w_hat - w) * (g H^-1 e_t)``; ``quant_err`` is ``w_hat - w``.
    if factor is not None:
        # ``H^-1 = U^T U``, so ``g H^-1 = (g U^T) U``. This keeps the
        # ``[groups, columns, columns]`` dense inverse out of memory; the two
        # batched products only hold ``[groups, rows, columns]`` scratch.
        ghinv = torch.bmm(torch.bmm(gradient, factor.transpose(1, 2)), factor)
        # ``diag(U^T U)`` is the column-wise sum of squared factor entries.
        # Reduce bounded row strips of each group so the diagonal never
        # materializes two full ``columns x columns`` copies.
        groups, _, columns = factor.shape
        diag = torch.empty(
            (groups, 1, columns), dtype=factor.dtype, device=factor.device
        )
        diag_chunk_rows = max(
            1, _TRUST_REGION_CHUNK_ELEMENTS // max(1, columns)
        )
        for group_index in range(groups):
            factor_group = factor[group_index]
            accumulator = torch.zeros(
                columns, dtype=factor.dtype, device=factor.device
            )
            for start in range(0, columns, diag_chunk_rows):
                end = min(start + diag_chunk_rows, columns)
                strip = factor_group[start:end]
                accumulator.add_(strip.square().sum(dim=0))
                del strip
            diag[group_index, 0].copy_(accumulator)
            del accumulator
    else:
        ghinv = torch.bmm(gradient, inverse_hessian)
        diag = torch.diagonal(inverse_hessian, dim1=-2, dim2=-1).unsqueeze(1)
    # Match the working dtype: a float64 inverse Hessian may have a live
    # diagonal far below the smallest normal FP32 value.
    tiny = torch.finfo(diag.dtype).tiny

    # ``diag`` can only be zero for a dead channel; the caller neutralizes
    # those before this point. Keep the guard so a direct caller cannot emit
    # inf/NaN factors.
    safe_diag = torch.where(diag.abs() > tiny, diag, torch.ones_like(diag))

    groups, rows, columns = weight.shape
    output = torch.empty(
        (groups, rows, 1), dtype=weight.dtype, device=weight.device
    )
    chunk_rows = max(1, _TRUST_REGION_CHUNK_ELEMENTS // max(1, columns))
    worst = torch.zeros((), dtype=weight.dtype, device=weight.device)
    for group_index in range(groups):
        safe_group = safe_diag[group_index]
        diag_group = diag[group_index]
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            weight_chunk = weight[group_index, start:end]
            gradient_chunk = gradient[group_index, start:end]
            fake_chunk = fake_quantized[group_index, start:end]
            ghinv_chunk = ghinv[group_index, start:end]
            quant_err = fake_chunk - weight_chunk
            loss_gptq = (
                (quant_err * ghinv_chunk + 0.5 * quant_err.square()) / safe_group
            ).abs()
            loss_gptq = torch.where(
                diag_group.abs() > tiny,
                loss_gptq,
                torch.zeros_like(loss_gptq),
            )
            del quant_err

            c = (
                (gradient_chunk * ghinv_chunk).sum(dim=-1, keepdim=True)
                - ghinv_chunk.square() / safe_group
            )
            c = torch.where(
                diag_group.abs() > tiny, c, torch.zeros_like(c)
            )
            del ghinv_chunk
            # Eq. 13 saturates at one when c <= 2 * alpha * |dL_gptq|.
            budget = 2.0 * alpha * loss_gptq
            del loss_gptq
            denominator = c.clamp_min(budget).clamp_min(tiny)
            if weight.dtype == torch.float32:
                worst = torch.maximum(
                    worst,
                    torch.maximum(
                        denominator.amax(),
                        torch.maximum(
                            c.abs().amax(), diag_group.abs().amax()
                        ),
                    ),
                )
            del c
            fraction = budget / denominator
            del budget, denominator
            # Rationalize 1 - sqrt(1 - x) to retain small positive budgets in
            # FP32.
            beta = fraction / (1.0 + torch.sqrt(1.0 - fraction))
            del fraction
            output[group_index, start:end] = beta.mean(dim=-1, keepdim=True)
            del beta, weight_chunk, gradient_chunk, fake_chunk

    del ghinv
    if weight.dtype == torch.float32 and not math.isfinite(float(worst)):
        # The row-wise ratio can fit in FP32 even if its curvature does not.
        # Use host scratch only on this range failure to avoid doubling the
        # device's factor allocation. Keep the factor form on the retry.
        wide = {"device": "cpu", "dtype": torch.float64}
        return trust_region_beta(
            weight.to(**wide),
            inverse_hessian=matrix.to(**wide) if factor is None else None,
            gradient=gradient.to(**wide),
            fake_quantized=fake_quantized.to(**wide),
            alpha=alpha,
            factor=matrix.to(**wide) if factor is not None else None,
        ).to(device=weight.device, dtype=weight.dtype)
    return output


def g2ptq_compensate(
    weight: torch.Tensor,
    factor: torch.Tensor,
    gradient: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    quantize_column: Callable[[int], torch.Tensor],
    *,
    blocksize: int,
    loss_terms: Optional[torch.Tensor] = None,
    dynamic_group_size: int = -1,
    return_error: bool = True,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run the G2PTQ column loop over a batch of channel groups.

    ``weight`` is mutated in place, exactly like GPTQ's block pass. Returns the
    quantized weights ``Q`` and the per-column errors ``E``. A positive
    ``dynamic_group_size`` gives the width read by a group grid refit.
    Omit both ``gradient`` and ``beta`` to run grouped second-order feedback only.
    When ``return_error`` is false, only the current block's column errors are
    retained and the returned error tensor is ``None``. A one-element
    ``loss_terms`` tensor accumulates the scalar loss instead of retaining a
    full loss plane.
    """

    if weight.ndim != 3:
        raise ValueError("G2PTQ: `weight` must be [groups, rows, columns].")
    groups, rows, columns = weight.shape
    if factor.shape != (groups, columns, columns):
        raise ValueError("G2PTQ: `factor` must be [groups, columns, columns].")
    if (gradient is None) != (beta is None):
        raise ValueError("G2PTQ: gradient and beta must both be provided or omitted.")
    if gradient is not None and gradient.shape != weight.shape:
        raise ValueError("G2PTQ: `gradient` must match `weight`.")
    if beta is not None and beta.shape != (groups, rows, 1):
        raise ValueError("G2PTQ: `beta` must be [groups, rows, 1].")
    if blocksize < 1:
        raise ValueError("G2PTQ: `blocksize` must be positive.")

    # Eq. 17: M = (beta . G) L and F = M L^T. With this port's upper factor
    # ``U = L^T`` that is ``M = (G @ U^T) * beta`` and ``F = M @ U``.
    # ``M`` is only needed as the current column block's slice, so the full
    # plane is released after forming ``F`` and each block recomputes its
    # own ``M`` slice instead of retaining the whole plane.
    f = lazy_diag = None
    if gradient is not None and beta is not None:
        m_full = torch.bmm(gradient, factor.transpose(1, 2))
        m_full.mul_(beta)
        # Per-row zero trust factors may coexist with enabled rows. Keep an
        # inactive row zero even if the intermediate gradient product
        # overflowed.
        m_full.masked_fill_(beta == 0, 0)
        f = torch.bmm(m_full, factor)
        del m_full
        offsets = torch.arange(blocksize, dtype=torch.long, device=weight.device)
        lazy_diag = (blocksize - 1 - offsets).to(weight.dtype)

    q = torch.empty_like(weight)
    if return_error:
        error = torch.empty_like(weight)
    else:
        error = torch.empty(
            (groups, rows, min(blocksize, columns)),
            dtype=weight.dtype,
            device=weight.device,
        )
    block_start = 0
    while block_start < columns:
        block_end = min(block_start + blocksize, columns)
        if dynamic_group_size > 0 and block_end < columns:
            # A refit reads the whole group. Flush pending updates before
            # starting a group whose tail would lie outside this block.
            boundary = block_end - block_end % dynamic_group_size
            if boundary > block_start:
                block_end = boundary
        count = block_end - block_start
        if f is not None:
            m_block = torch.bmm(
                gradient,
                factor[:, block_start:block_end, :].transpose(1, 2),
            )
            m_block.mul_(beta)
            m_block.masked_fill_(beta == 0, 0)
        else:
            m_block = None
        work = torch.empty(
            (groups, rows, count), dtype=weight.dtype, device=weight.device
        )

        for column in range(block_start, block_end):
            w = weight[:, :, column]
            quantized = quantize_column(column)
            if quantized.shape != w.shape:
                raise ValueError("G2PTQ: `quantize_column` returned the wrong shape.")
            q[:, :, column] = quantized
            # Eq. 18: E_t = (W_t - Q_t - F_t) / U[t, t].
            column_error = w - quantized
            if f is not None:
                column_error.sub_(f[:, :, column])
            column_error.div_(factor[:, column, column].unsqueeze(-1))
            if return_error:
                error[:, :, column] = column_error
            else:
                error[:, :, column - block_start] = column_error
            if loss_terms is not None:
                term = (
                    (w - quantized).square()
                    / factor[:, column, column].unsqueeze(-1).square()
                )
                if loss_terms.numel() == 1:
                    loss_terms.add_(term.sum())
                else:
                    loss_terms[:, :, column] = term
                del term
            if column + 1 < block_end:
                # Eq. 16/17 inside the block. W uses F before line 14 moves it.
                width = block_end - column - 1
                factor_slice = factor[
                    :, column:column + 1, column + 1:block_end
                ]
                torch.mul(
                    column_error.unsqueeze(-1),
                    factor_slice,
                    out=work[:, :, :width],
                )
                if f is not None:
                    f_slice = f[:, :, column + 1:block_end]
                    work[:, :, :width].add_(f_slice)
                weight[:, :, column + 1:block_end] -= work[:, :, :width]
                if f is not None:
                    torch.mul(
                        m_block[
                            :, :, column - block_start:column - block_start + 1
                        ],
                        factor_slice,
                        out=work[:, :, :width],
                    )
                    f_slice -= work[:, :, :width]

        if block_end < columns:
            # Eq. 19. D = diag(B-1, ..., 0) for the block actually solved.
            block_factor = factor[:, block_start:block_end, block_end:]
            if return_error:
                error_block = error[:, :, block_start:block_end]
            else:
                error_block = error[:, :, :count]
            update = error_block @ block_factor
            if f is not None:
                scaled = m_block * lazy_diag[-count:]
                product = torch.empty_like(update)
                torch.mul(f[:, :, block_end:], count, out=product)
                update.add_(product)
                torch.bmm(scaled, block_factor, out=product)
                update -= product
                torch.bmm(m_block, block_factor, out=product)
                f[:, :, block_end:] -= product
                del scaled, product
            weight[:, :, block_end:] -= update
            del update, block_factor

        del work, m_block

        block_start = block_end

    return q, error if return_error else None


class G2PTQ(GPTQ):
    """GPTQ solver with grouped Fisher Hessians and exact gradient compensation."""

    # The gradient pass lives in the processor; this task never reads the
    # module's forward output through the capture hook.
    needs_module_output = False

    def __init__(self, module: nn.Module, qcfg=None, region_timer=None):
        super().__init__(module, qcfg, region_timer=region_timer)
        # ``[num_groups, columns, columns]`` grouped Fisher Hessians.
        self.group_hessians: Optional[torch.Tensor] = None
        # ``[rows, columns]`` exact weight gradient from the block objective.
        self.weight_gradient: Optional[torch.Tensor] = None
        # ``[columns]`` accumulated squared module input; only its ordering
        # is read, by ``desc_act`` and ``act_group_aware``.
        self.activation_square: Optional[torch.Tensor] = None
        # ``None`` means "use ``alpha_mse``"; the processor sets an
        # explicit value per subset (MSE blocks vs. the final KL block).
        self._g2ptq_trust_alpha: Optional[float] = None

    # ------------------------------------------------------------------
    # statistics plumbing
    # ------------------------------------------------------------------
    def set_block_statistics(
        self,
        *,
        group_hessians: torch.Tensor,
        weight_gradient: torch.Tensor,
        activation_square: Optional[torch.Tensor] = None,
        trust_alpha: Optional[float] = None,
    ) -> None:
        """Install one block's refreshed first- and second-order statistics."""

        if group_hessians.ndim != 3:
            raise ValueError("G2PTQ: `group_hessians` must be [groups, columns, columns].")
        groups, columns, columns_again = group_hessians.shape
        if groups == 0 or self.rows % groups:
            raise ValueError("G2PTQ: Hessian groups must evenly divide the module's output rows.")
        if columns != columns_again:
            raise ValueError(
                f"G2PTQ: Hessian is not square ({columns}x{columns_again})."
            )
        if weight_gradient.shape != (self.rows, columns):
            raise ValueError(
                f"G2PTQ: gradient is {tuple(weight_gradient.shape)}, "
                f"module expects {(self.rows, columns)}."
            )
        if activation_square is not None and activation_square.shape != (columns,):
            raise ValueError("G2PTQ: `activation_square` must be [columns].")
        if columns > self.columns:
            raise ValueError(
                f"G2PTQ: Hessian has {columns} columns, module expects at most {self.columns}."
            )
        if not torch.isfinite(group_hessians).all() or not torch.isfinite(weight_gradient).all():
            raise ValueError("G2PTQ: Hessian and weight gradient must be finite.")
        if columns < self.columns:
            # Tensor-parallel runs pad the column axis. The padding is never
            # calibrated, so it enters with zero signal, exactly like GPTQ's
            # padded Hessian.
            pad = self.columns - columns
            group_hessians = torch.nn.functional.pad(group_hessians, (0, pad, 0, pad))
            weight_gradient = torch.nn.functional.pad(weight_gradient, (0, pad))
            if activation_square is not None:
                activation_square = torch.nn.functional.pad(activation_square, (0, pad))

        self.group_hessians = group_hessians.detach().to(
            device=group_hessians.device, dtype=torch.float32
        )
        self.weight_gradient = weight_gradient.detach().to(dtype=torch.float32)
        self.activation_square = (
            None
            if activation_square is None
            else activation_square.detach().to(dtype=torch.float32)
        )
        self._g2ptq_trust_alpha = None if trust_alpha is None else float(trust_alpha)

    def clear_block_statistics(self) -> None:
        self.group_hessians = None
        self.weight_gradient = None
        self.activation_square = None
        self._g2ptq_trust_alpha = None

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        if row_weights is not None:
            raise ValueError("MoEQuant AGQ cannot be combined with G2PTQ.")
        super().add_batch(inp, out, batch_index=batch_index)

    # ------------------------------------------------------------------
    # quantization
    # ------------------------------------------------------------------
    def _g2ptq_config(self):
        config = getattr(self.qcfg, "g2ptq", None)
        if config is None:
            raise ValueError("G2PTQ requires a `g2ptq` configuration.")
        return config

    def _gptq_fallback_requested(self) -> bool:
        """Whether GPTQ's standard zero-sample, mock or threshold fallback applies."""

        return (
            self.nsamples == 0
            or getattr(self.qcfg, "mock_quantization", False)
            or isinstance(self.module, nn.Embedding)
            or should_use_fallback(
                self.fallback,
                float(self.nsamples),
                self.expected_nsamples,
            )
        )

    @torch.inference_mode()
    def quantize(self, blocksize: int = 128):
        try:
            standard_fallback = self._gptq_fallback_requested()
            if self.group_hessians is None or self.weight_gradient is None:
                if not standard_fallback:
                    log.warn.once(
                        "G2PTQ: Module `%s` has no block statistics; using plain "
                        "GPTQ compensation. The G2PTQ block refresh did not provide "
                        "statistics for this module (for example, a direct "
                        "`hf_quantize` solve, a failed refresh, or a module outside "
                        "the captured subset). Further modules with missing "
                        "statistics also fall back.",
                        self.name,
                    )
                return super().quantize(blocksize=blocksize)
            if standard_fallback:
                # Keep GPTQ's zero-sample and SmoothMSE fallback contracts.
                return super().quantize(blocksize=blocksize)
            return self._g2ptq_quantize(blocksize=blocksize)
        finally:
            self.clear_block_statistics()

    def _resolve_group_count(self) -> int:
        config = self._g2ptq_config()
        groups = int(config.num_groups)
        if self.rows % groups != 0:
            # lm_head vocabularies and some fused projections are not
            # divisible by the configured group count. Sharing one Hessian
            # keeps the solver valid instead of dropping rows.
            log.warn(
                "G2PTQ: Module `%s` has %s output channels, not divisible by "
                "`num_groups=%s`; using one group.",
                self.name,
                self.rows,
                groups,
            )
            return 1
        return groups

    def _g2ptq_quantize(self, blocksize: int = 128):
        compute_device = self._select_hessian_target_device(getattr(self.module, "target_device", None))
        # The trust region and grouped feedback are defined on FP32
        # statistics, regardless of the model's calibration autocast.
        with torch.autocast(device_type=compute_device.type, enabled=False):
            return self._solve_grouped_quantization(compute_device, blocksize)

    def _solve_grouped_quantization(self, compute_device: torch.device, blocksize: int):
        config = self._g2ptq_config()
        start = time.time()
        result_device = torch.device(self.module.weight.data.device)
        fallback_configured = (
            resolve_threshold(self.fallback, self.expected_nsamples)[0] is not None
        )

        hessians = self.group_hessians
        gradient = self.weight_gradient
        activation_square = self.activation_square
        num_groups = self._resolve_group_count()
        rows_per_group = self.rows // num_groups

        if num_groups != hessians.shape[0]:
            # Reconcile a configured group count that changed between capture
            # and solve (dynamic overrides). A single captured group is the
            # average over every output channel, so broadcasting it is exact;
            # collapsing several groups keeps the same Fisher estimate.
            captured_groups = hessians.shape[0]
            if captured_groups == 1:
                hessians = hessians.expand(num_groups, -1, -1)
            elif num_groups == 1:
                hessians = hessians.mean(dim=0, keepdim=True)
            else:
                raise ValueError(
                    f"G2PTQ: captured {captured_groups} channel groups but the "
                    f"module is configured for {num_groups}."
                )
        gradient = gradient.reshape(num_groups, rows_per_group, self.columns)

        hessians = safe_move_to(hessians, compute_device, dtype=torch.float32)
        gradient = safe_move_to(gradient, compute_device, dtype=torch.float32)

        if self.module_copy is None:
            W = self.clone_module(device=compute_device)
            weight_from_module = True
        else:
            W = safe_move_to(self.module_copy, compute_device)
            self.module_copy = None
            weight_from_module = False

        # Capture is deferred into device-local GPTQ partials. Its diagonal
        # distinguishes dead inputs from live columns with zero Fisher weight.
        # The full matrix is never a grouped-solve input, so keep only the
        # diagonal and release the capture before the solve instead of
        # materializing another columns x columns copy.
        input_energy = self._captured_hessian_diagonal(compute_device)
        if input_energy is None:
            input_energy = activation_square
            if input_energy is None:
                input_energy = hessians.diagonal(dim1=-2, dim2=-1).mean(dim=0)
            input_energy = safe_move_to(input_energy, compute_device)
        retry_hessian_diag = (
            input_energy.detach().clone()
            if fallback_configured and not self.qcfg.mock_quantization
            else None
        )
        self.release_hessian_state()

        # Symmetrize before writes, since the grouped input may be a shared
        # expansion or a tensor held by the processor. When the task owns the
        # storage exclusively, write the bounded row strips back in place so
        # no second full ``columns x columns`` plane is allocated.
        factor_groups = None
        if _storage_is_exclusively_owned(hessians):
            groups, _, columns = hessians.shape
            strip_rows = max(
                1, _TRUST_REGION_CHUNK_ELEMENTS // max(1, columns)
            )
            minimum = maximum = None
            overflow_groups = torch.zeros(
                groups, dtype=torch.bool, device=hessians.device
            )
            for group_index in range(groups):
                group_overflow = torch.zeros(
                    (), dtype=torch.bool, device=hessians.device
                )
                for start in range(0, columns, strip_rows):
                    end = min(start + strip_rows, columns)
                    row = hessians[group_index, start:end, :]
                    col = hessians[group_index, :, start:end].transpose(0, 1)
                    raw = (row + col).mul_(0.5)
                    chunk_min, chunk_max = torch.aminmax(raw)
                    if minimum is None:
                        minimum, maximum = chunk_min, chunk_max
                    else:
                        minimum = torch.minimum(minimum, chunk_min)
                        maximum = torch.maximum(maximum, chunk_max)
                    overflow = torch.isinf(raw)
                    group_overflow = torch.logical_or(
                        group_overflow, overflow.any()
                    )
                    # Average before adding only at overflowed entries. Summing
                    # first keeps the original FP32 rounding for subnormal entries.
                    fixed = 0.5 * row + 0.5 * col
                    sym = torch.where(overflow, fixed, raw)
                    hessians[group_index, start:end, :] = sym
                    hessians[group_index, :, start:end] = sym.transpose(0, 1)
                    del row, col, raw, overflow, fixed, sym
                overflow_groups[group_index] = group_overflow
            minimum, maximum = float(minimum), float(maximum)
            nonfinite = not (
                math.isfinite(minimum) and math.isfinite(maximum)
            )
            if nonfinite:
                factor_groups = overflow_groups
        else:
            transpose = hessians.transpose(1, 2)
            symmetric = (hessians + transpose).mul_(0.5)
            minimum, maximum = torch.stack(
                torch.aminmax(symmetric)
            ).tolist()
            nonfinite = not (
                math.isfinite(minimum) and math.isfinite(maximum)
            )
            if nonfinite:
                overflow = torch.isinf(symmetric)
                # Average before adding only at overflowed entries. Summing
                # first keeps the original FP32 rounding for subnormal entries.
                symmetric[overflow] = (
                    0.5 * hessians[overflow] + 0.5 * transpose[overflow]
                )
                factor_groups = overflow.any(dim=-1).any(dim=-1)
            del transpose
            hessians = symmetric
            del symmetric
        self.group_hessians = None
        dead = input_energy == 0
        W.masked_fill_(dead, 0)
        gradient = gradient.masked_fill(dead, 0)
        self.weight_gradient = None
        hessians.masked_fill_(dead, 0)
        hessians.masked_fill_(dead.unsqueeze(1), 0)

        diagonal = hessians.diagonal(dim1=-2, dim2=-1)
        live = diagonal > 0
        live_count = live.sum(dim=-1, keepdim=True)
        count = live_count.clamp_min(1)
        live_mean = diagonal.sum(dim=-1, keepdim=True) / count
        # Reuse the symmetrization range check to avoid another host read
        # on ordinary Hessians. Reserve margin for FP32 reduction rounding.
        sum_limit = torch.finfo(diagonal.dtype).max / (2 * self.columns)
        if nonfinite or max(abs(minimum), abs(maximum)) >= sum_limit:
            overflow = torch.isinf(live_mean)
            if bool(overflow.any()):
                # The sum may overflow even when the live diagonal average fits.
                peak = diagonal.abs().amax(dim=-1, keepdim=True)
                normalizer = torch.where(peak > 0, peak, 1.0)
                recovered = ((diagonal / normalizer).sum(dim=-1, keepdim=True) / count) * normalizer
                live_mean = torch.where(overflow, recovered, live_mean)
                affected = overflow.squeeze(-1)
                factor_groups = affected if factor_groups is None else factor_groups | affected
        # A zero Fisher diagonal has no correlations. Give it a positive
        # diagonal for Cholesky while keeping any calibration-live weight.
        diagonal.copy_(torch.where(live, diagonal, torch.where(live_count > 0, live_mean, 1.0)))
        gradient.masked_fill_(live_count.unsqueeze(-1) == 0, 0)
        del diagonal

        inverse_scale = None
        if factor_groups is not None:
            # Factor high-range groups in a power-of-two-scaled domain.
            # Restoring the inverse factors preserves the original solve.
            peak = hessians.abs().amax(dim=(-2, -1))
            _, exponent = torch.frexp(peak)
            exponent = torch.where(factor_groups, (exponent - 1) & ~1, 0)
            # The scale is itself a power of two, so avoid the current-device
            # launch in ldexp and keep the arithmetic in the Hessian dtype.
            factor_scale = torch.pow(2.0, exponent.to(peak.dtype))
            hessians.div_(factor_scale.reshape(-1, 1, 1))
            inverse_scale = factor_scale.rsqrt()

        if self.qcfg.group_size == -1:
            self._fit_weight_params(W)

        scale = []
        zero = []
        now_idx = 1
        groups = []
        static_groups = self.qcfg.static_groups and self.qcfg.group_size != -1
        if static_groups:
            for i in range(0, self.columns, self.qcfg.group_size):
                quantizer = copy.deepcopy(self.quantizer)
                self._fit_weight_params(
                    W[:, i:i + self.qcfg.group_size], quantizer
                )
                scale.append(quantizer.scale)
                zero.append(quantizer.zero)
                groups.append(quantizer)

        perm = None
        invperm = None
        final_perm = None
        global_perm = None
        if self.qcfg.desc_act:
            ordering_source = input_energy
            perm = torch.argsort(ordering_source, descending=True, stable=True)
            W = W[:, perm]
            _permute_factor_inplace(hessians, perm)
            gradient = gradient[:, :, perm]
            invperm = torch.argsort(perm, stable=True)
        elif self.qcfg.act_group_aware:
            ordering_source = input_energy
            local_perms, local_values = compute_local_perms(
                ordering_source, self.qcfg.group_size, return_values=True
            )
            global_perm = compute_global_perm(
                ordering_source,
                self.qcfg.group_size,
                precomputed_values=local_values,
            )
            del local_values
            final_perm = compose_final_perm(
                local_perms, global_perm, self.qcfg.group_size
            )
            final_perm = extend_perm_with_tail(final_perm, self.columns)
            W = W[:, final_perm]
            _permute_factor_inplace(hessians, final_perm)
            gradient = gradient[:, :, final_perm]

        static_group_perm = None
        if static_groups:
            static_group_perm = perm if self.qcfg.desc_act else final_perm
        static_group_of_column = _static_group_of_column(
            static_group_perm, self.qcfg.group_size
        )

        weight_groups = W.reshape(num_groups, rows_per_group, self.columns)
        del W

        inversion_next = 0
        inversion_damps = []

        def _invert_groups():
            nonlocal hessians, inversion_next
            # Factorize each owned group slice in place. If a group allocation
            # fails, ``_prepare_cpu`` moves the partially converted tensor to
            # the host and this loop resumes at the failed group; the
            # remaining slices still hold the symmetrized Hessian.
            for group_index in range(inversion_next, num_groups):
                group = hessians[group_index]
                saved_diag = group.diagonal().clone()
                try:
                    group_factor, group_damp = self.hessian_inverse(group)
                except BaseException:
                    group.diagonal().copy_(saved_diag)
                    raise
                if group_factor is None:
                    group.diagonal().copy_(saved_diag)
                    return None, 1.0
                if inverse_scale is not None:
                    group_factor.mul_(inverse_scale[group_index])
                group.copy_(group_factor)
                del group_factor, saved_diag
                inversion_damps.append(group_damp)
                inversion_next = group_index + 1
            return hessians, max(inversion_damps)

        def _prepare_cpu(cpu_device):
            nonlocal hessians, gradient, weight_groups, scale, zero, inverse_scale
            hessians = hessians.to(device=cpu_device)
            if inverse_scale is not None:
                inverse_scale = inverse_scale.to(cpu_device)
            gradient = gradient.to(device=cpu_device)
            # Keep the pre-inversion activation ordering and dead-column mask.
            weight_groups = weight_groups.to(device=cpu_device)
            if static_groups:
                scale, zero = _move_static_groups(groups, cpu_device)
            elif self.qcfg.group_size == -1:
                self._fit_weight_params(weight_groups.reshape(-1, self.columns))

        factor, damp = self._run_with_accelerator_oom_cpu_fallback(
            _invert_groups,
            source_device=compute_device,
            stage="G2PTQ Hessian inverse",
            prepare_cpu=_prepare_cpu,
        )[0]
        if factor is None:
            return self._rtn_fallback_after_hessian_failure(blocksize)

        # Release the full Hessian before building the trust region: only the
        # factor and the gradient are read from here on.
        # ``hessians`` is a closure variable of ``_invert_groups``; clear the
        # cell instead of deleting it so a stale reference cannot survive.
        hessians = None

        alpha = (
            float(config.alpha_mse)
            if self._g2ptq_trust_alpha is None
            else float(self._g2ptq_trust_alpha)
        )

        if alpha > 0:
            fake = self._fake_quantize_groups(
                weight_groups, groups, static_group_of_column
            )
            beta = trust_region_beta(
                weight_groups,
                gradient=gradient,
                fake_quantized=fake,
                alpha=alpha,
                factor=factor,
            )
            del fake
        else:
            gradient = beta = None

        loss_terms = None
        block_input_host = None
        if not weight_from_module and weight_groups.device.type == "cuda":
            # ``module_copy`` is consumed above, so a retry cannot rebuild the
            # pre-pass weight from the module. Keep the host snapshot for the
            # uncommon explicit-copy path only; module-sourced weights are
            # rebuilt from the untouched module weight.
            block_input_host = weight_groups.detach().to(device="cpu")

        def _quantize_column(column: int) -> torch.Tensor:
            nonlocal now_idx
            index = column
            if self.qcfg.group_size != -1:
                if not static_groups:
                    if index % self.qcfg.group_size == 0:
                        # Fit on the *current* stacked weights: the solver
                        # mutates them column by column, exactly like GPTQ.
                        self._fit_weight_params(
                            weight_groups.reshape(-1, self.columns)[
                                :, index:index + self.qcfg.group_size
                            ]
                        )
                    if index // self.qcfg.group_size - now_idx == -1:
                        scale.append(self.quantizer.scale)
                        zero.append(self.quantizer.zero)
                        now_idx += 1
                else:
                    if static_group_of_column is not None:
                        self.quantizer = groups[static_group_of_column[index]]
                    else:
                        self.quantizer = groups[index // self.qcfg.group_size]
            w = weight_groups[:, :, column].reshape(-1, 1)
            return self.quantizer.quantize(w).flatten().view(num_groups, rows_per_group)

        def _restore_pre_pass_weights(cpu_device):
            nonlocal weight_groups
            if weight_from_module:
                restored = self.clone_module(device=cpu_device)
                restored.masked_fill_(dead.to(device=cpu_device).unsqueeze(0), 0)
                if self.qcfg.group_size == -1:
                    self._fit_weight_params(restored)
                if perm is not None:
                    restored = restored[:, perm.to(device=cpu_device)]
                elif final_perm is not None:
                    restored = restored[:, final_perm.to(device=cpu_device)]
                weight_groups = restored.reshape(
                    num_groups, rows_per_group, self.columns
                )
            else:
                weight_groups = block_input_host.to(device=cpu_device)

        def _prepare_cpu_for_block_retry(cpu_device):
            nonlocal factor, gradient, beta, scale, zero, now_idx, loss_terms
            _restore_pre_pass_weights(cpu_device)
            factor = factor.to(device=cpu_device)
            if gradient is not None:
                gradient = gradient.to(device=cpu_device)
                beta = beta.to(device=cpu_device)
            if static_groups:
                scale, zero = _move_static_groups(groups, cpu_device)
            else:
                scale = []
                zero = []
            now_idx = 1
            if not weight_from_module and self.qcfg.group_size == -1:
                # The host snapshot carries the pre-pass weight, but the
                # failed attempt's quantizer parameters still live on the
                # accelerator.
                self._fit_weight_params(
                    weight_groups.reshape(-1, self.columns)
                )
            loss_terms = None

        def _block_pass():
            nonlocal loss_terms
            if loss_terms is None:
                loss_terms = torch.zeros(
                    (), dtype=weight_groups.dtype, device=weight_groups.device
                )
            return g2ptq_compensate(
                weight_groups,
                factor,
                gradient,
                beta,
                _quantize_column,
                blocksize=blocksize,
                loss_terms=loss_terms,
                dynamic_group_size=-1 if static_groups else self.qcfg.group_size,
                return_error=False,
            )

        q, _error = self._run_with_accelerator_oom_cpu_fallback(
            _block_pass,
            source_device=weight_groups.device,
            stage="G2PTQ block update",
            prepare_cpu=_prepare_cpu_for_block_retry,
        )[0]
        block_input_host = None

        # ``gradient`` and ``weight_groups`` are closure variables of
        # ``_invert_groups``/``_quantize_column``. Clearing the cells releases
        # the tensors at the same point as ``del`` would.
        factor = beta = _error = None
        gradient = None
        weight_groups = None

        torch_sync()
        avg_loss = (loss_terms.sum() / (2.0 * self.nsamples)).item()
        del loss_terms
        if math.isnan(avg_loss):
            if fallback_configured and retry_hessian_diag is not None:
                log.info(
                    "Quantization: Failed due to `NaN` loss for `%s`, "
                    "use mock quantization retry for `%s`",
                    self.name,
                    self.name,
                )
                del q
                self.H = torch.diag(retry_hessian_diag)
                self.qcfg.mock_quantization = True
                return self.quantize(blocksize=blocksize)
            raise ValueError(
                f"Quantization: Failed due to `NaN` loss for `{self.name}`, "
                "please try increasing calibration data samples or enable fallback=True"
            )

        Q = q.reshape(self.rows, self.columns)
        group_size = self.qcfg.group_size if self.qcfg.group_size != -1 else self.columns

        if static_groups and self.qcfg.desc_act:
            g_idx = (perm // group_size).to(dtype=torch.int32, device=Q.device)
        else:
            g_idx = torch.arange(
                self.columns, dtype=torch.int32, device=Q.device
            ) // group_size

        if self.qcfg.desc_act:
            invperm = invperm.to(device=Q.device)
            Q = Q[:, invperm]
            g_idx = g_idx[invperm]
        elif self.qcfg.act_group_aware:
            inv_final = invert_perm(final_perm).to(device=Q.device)
            Q = Q[:, inv_final]
            if not static_groups:
                inv_global = invert_perm(global_perm).tolist()
                reordered = len(inv_global)
                scale = [scale[i] for i in inv_global] + scale[reordered:]
                zero = [zero[i] for i in inv_global] + zero[reordered:]

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            Q = Q[:, :valid_cols]
            g_idx = g_idx[:valid_cols]

        Q = self._narrow_reconstruction(Q)

        if not scale:
            scale.append(self.quantizer.scale)
            zero.append(self.quantizer.zero)

        scale = torch.cat(scale, dim=1)
        zero = torch.cat(zero, dim=1)

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            scale = self.truncate_last_dim(scale, valid_cols)
            zero = self.truncate_last_dim(zero, valid_cols)

        scale, zero = self._sanitize_scale_and_log(scale, zero)
        Q = safe_move_to(Q, result_device)

        return (
            Q,
            scale,
            zero,
            g_idx,
            time.time() - start,
            avg_loss,
            damp,
            self.nsamples,
        )

    def _fake_quantize_groups(
        self,
        weight_groups: torch.Tensor,
        groups,
        static_group_of_column,
    ) -> torch.Tensor:
        """Quantize the current weights with the active grid, without GPTQ updates."""

        num_groups, rows_per_group, columns = weight_groups.shape
        flat = weight_groups.reshape(-1, columns)
        output = torch.empty_like(flat)
        group_size = self.qcfg.group_size
        if group_size == -1:
            output.copy_(self.quantizer.quantize(flat))
        elif self.qcfg.static_groups:
            for column in range(columns):
                if static_group_of_column is not None:
                    quantizer = groups[static_group_of_column[column]]
                else:
                    quantizer = groups[column // group_size]
                output[:, column:column + 1] = quantizer.quantize(
                    flat[:, column:column + 1]
                )
        else:
            for start in range(0, columns, group_size):
                end = min(start + group_size, columns)
                self._fit_weight_params(flat[:, start:end])
                output[:, start:end] = self.quantizer.quantize(flat[:, start:end])
        return output.view(num_groups, rows_per_group, columns)

    def free(self):
        super().free()
        self.clear_block_statistics()


__all__ = ["G2PTQ", "g2ptq_compensate", "trust_region_beta"]
