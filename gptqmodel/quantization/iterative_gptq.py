# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Iterative-GPTQ for symmetric, contiguous groups of 128 inputs.

Adapted from bryanzhang/Iterative-GPTQ (bab63ce, DOI 10.5281/zenodo.25743846).
This integration uses the upstream GPTQ pass and its replay handoff. A
candidate must improve after FP16 rounding. Export
can reflect both integers and zero points or preserve the fixed midpoint.
"""

import time

import torch
from torch import nn

from ..utils.p2p import safe_move_to
from .gar import compute_global_perm, compute_local_perms
from .gptq import GPTQ, _is_memory_allocation_failure
from .iterative_nfx import PackedRows, pack_rows
from .quantizer import SCALE_STORAGE_FLOOR, WeightGrid


_GROUP = 128
_CPU_ROWS = 256
_FIT_COLUMN_CHUNK = 1024
_REENC_CODE_ROWS = 1024
_ROW_CHUNK_ELEMENTS = 2 * 1024 * 1024
_FIT_ROW_CHUNK_ELEMENTS = 4 * 1024 * 1024
_FIT_ROW_CHUNK_ROWS = 1024


def _row_chunk_rows(rows, columns, *, elements=_ROW_CHUNK_ELEMENTS, max_rows=None):
    """Split rows evenly so a small tail does not change BLAS blocking."""
    if rows <= 0:
        return 1
    step = max(1, elements // max(1, columns))
    if max_rows is not None:
        step = min(step, max_rows)
    count = max(1, (rows + step - 1) // step)
    return (rows + count - 1) // count


def _cuda_workspace_bytes(device):
    """Budget half the currently free and potentially reusable bytes for row scratch."""
    if device.type != "cuda":
        return None
    free, _ = torch.cuda.mem_get_info(device)
    cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return (free + max(0, cached)) // 2


def _bounded_solve(matrix, rhs, previous, limit):
    """Active-set fallback for singular or out-of-box rows, in FP64 on CPU."""
    matrix = matrix.cpu()
    rhs = rhs.cpu()
    x = previous.double().cpu().clamp(-limit, limit)
    active = torch.zeros_like(x)
    for _ in range(10 * x.numel() + 10):
        free = active == 0
        y = x.clone()
        if free.any():
            residual = rhs[free] - matrix[free][:, ~free] @ x[~free]
            y[free] = torch.linalg.lstsq(matrix[free][:, free], residual, driver="gelsd").solution
        outside = y.abs() > limit
        if outside.any():
            # Walk to the first bound along the feasible segment.
            indices = outside.nonzero().flatten()
            bounds = y[indices].sign() * limit
            alpha = (bounds - x[indices]) / (y[indices] - x[indices])
            step = alpha.argmin()
            k = indices[step]
            x = (x + alpha[step].clamp_min(0) * (y - x)).clamp(-limit, limit)
            x[k] = bounds[step]
            active[k] = y[k].sign()
        else:
            x = y
            violation = (matrix @ x - rhs) * active
            if violation.max() <= 1e-11 * rhs.abs().max().clamp_min(1e-16):
                return x
            active[violation.argmax()] = 0
    raise ArithmeticError("Iterative-GPTQ scale fit did not converge.")


def _fit_scales(codes, previous, gram, weight_gram, midpoint, active=None, *, return_system=False):
    """Solve Bᵀ G B s = Bᵀ G w without forming a dense B for each row."""
    # Keep the gathered FP64 rows local to the RHS contraction. Holding
    # them through the projected GEMMs doubles the full-width scratch.
    if active is not None:
        weight_gram = weight_gram[active]
    rows, groups, size = codes.shape
    dot = None
    if (
        codes.device.type == "cuda" and torch.version.hip is None
        and size == _GROUP and codes.dtype == torch.int8 and codes.stride() == (groups * size, size, 1)
        and codes.data_ptr() % 4 == 0
        and (isinstance(weight_gram, PackedRows) or (
            weight_gram.is_contiguous() and weight_gram.dtype == torch.float64 and weight_gram.data_ptr() % 16 == 0
        ))
    ):
        from .gptq_cuda import iterative_group_dot_op

        dot = iterative_group_dot_op()
    if isinstance(weight_gram, PackedRows):
        rhs = weight_gram.read(codes)
    elif dot is not None:
        rhs = dot(weight_gram.view(rows, groups, size), codes)
    else:
        target = weight_gram.view(rows, groups, size)
        rhs = weight_gram.new_empty(rows, groups)
        for index in range(groups):
            rhs[:, index] = (codes[:, index].double() * target[:, index]).sum(-1)
        del target
    del weight_gram
    system = rhs.new_empty(rows, groups, groups)
    # The calibration Gram is symmetric. Project only the remaining
    # group pairs and mirror each result, reusing the GEMM scratch.
    blocks = gram.split(size)
    if dot is not None:
        for index, block in enumerate(blocks):
            # The native contraction reads the projected columns independently,
            # so a bounded column window is bitwise identical to the full row
            # matrix and avoids materializing rows x width FP64 scratch.
            left = codes[:, index].double()
            columns = groups * size
            for start in range(index * size, columns, _FIT_COLUMN_CHUNK):
                end = min(columns, start + _FIT_COLUMN_CHUNK)
                first, last = start // size, end // size
                projected = (left @ block[:, start:end]).view(rows, last - first, size)
                values = dot(projected, codes[:, first:last])
                system[:, index, first:last] = values
                system[:, first:last, index] = values
                del projected
            del left
    else:
        # Row chunks keep the column width fixed, so each dot product sees the
        # same reduction order as the full rows x width projection. A column
        # split changes BLAS blocking on CPU and can round the last bit
        # differently.
        step = _row_chunk_rows(
            rows, groups * size,
            elements=_FIT_ROW_CHUNK_ELEMENTS, max_rows=_FIT_ROW_CHUNK_ROWS,
        )
        for row_start in range(0, rows, step):
            row_end = min(rows, row_start + step)
            chunk_codes = codes[row_start:row_end]
            for index, block in enumerate(blocks):
                left = chunk_codes[:, index].double()
                projected = (left @ block[:, index * size:]).view(
                    row_end - row_start, groups - index, size
                )
                values = projected.mul_(chunk_codes[:, index:]).sum(-1)
                system[row_start:row_end, index, index:] = values
                system[row_start:row_end, index:, index] = values
                del projected, left
    # A zero projected column leaves its step unconstrained.
    dead = system.diagonal(dim1=1, dim2=2) == 0
    system.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0)
    system.diagonal(dim1=1, dim2=2).masked_fill_(dead, 1)
    rhs = torch.where(dead, previous.double(), rhs)

    limit = torch.finfo(torch.float16).max / midpoint
    steps, info = torch.linalg.solve_ex(system, rhs.unsqueeze(-1))
    steps = steps.squeeze(-1)
    bad = (info != 0) | ((steps.abs() > limit) | ~torch.isfinite(steps)).any(1)
    for row in bad.nonzero().flatten().tolist():
        steps[row] = _bounded_solve(system[row], rhs[row], previous[row], limit).to(steps.device)

    # A zero after storage rounding would make the next GPTQ grid invalid.
    sign = torch.where(steps == 0, previous.double(), steps)
    stored = steps.half().float().abs().clamp_min_(SCALE_STORAGE_FLOOR)
    fit = torch.copysign(stored, sign.float())
    if return_system:
        return fit, system, rhs, dead.any(1)
    return fit


def _score_tolerance(gram):
    """Use projected comparisons only for symmetric CUDA calibration statistics."""
    if not gram.is_cuda or torch.version.hip is not None or not torch.equal(gram, gram.T):
        return None
    # The maximum absolute row sum bounds ||abs(G)||₂. Allow for rounding
    # in both GEMMs, the group reductions and the quadratic comparison.
    return torch.linalg.vector_norm(gram, ord=1, dim=1).amax() * (
        16 * gram.size(0) * torch.finfo(torch.float64).eps
    )


def _relative_score(system, rhs, steps, midpoint):
    """Return the quadratic objective less the row constant wᵀGw and a scale bound."""
    s = steps.double()
    projected = torch.bmm(system, s.unsqueeze(-1)).squeeze(-1)
    score = ((projected - 2 * rhs) * s).sum(1)
    # Bound ||B s||² even when every code is at the negative endpoint.
    return score, s.square().sum(1) * (_GROUP * midpoint**2)


def _compare_grids(weight, gram, codes, steps, proposal, fit, active, score, current, uncertain):
    """Resolve close calls on the original residuals before committing any rows."""
    improved = score < current[active]
    index = uncertain.nonzero().flatten()
    if index.numel():
        rows = active[index]
        old = _row_loss(weight[rows], gram, codes[rows], steps[rows])
        new = _row_loss(weight[rows], gram, proposal[index], fit[index])
        improved[index] = new < old
    return improved


def _export_grid(codes, steps, midpoint, *, signed=False):
    """Keep the signed grid or mirror negative groups for positive-scale packing.

    M = 2*midpoint-1. With q' = M-q and z' = M-z the reconstruction is
    exactly s*(q-z), including q=0. No clipping or re-scoring is necessary.
    """
    decoded = (codes * steps.unsqueeze(-1)).flatten(1)
    if signed:
        return decoded, steps, torch.full_like(steps, midpoint)
    return decoded, steps.abs(), midpoint - (steps < 0).float()


def _row_loss(weight, gram, codes, scales):
    rows = len(weight)
    columns = gram.size(0)
    if rows == 0:
        return gram.new_empty(0)
    step = _row_chunk_rows(rows, columns)
    result = gram.new_empty(rows)
    for start in range(0, rows, step):
        end = min(rows, start + step)
        chunk_codes = codes[start:end]
        if isinstance(weight, PackedRows):
            error = weight[start:end].read(chunk_codes, scales[start:end])
        else:
            error = (chunk_codes * scales[start:end].unsqueeze(-1)).flatten(1).double()
            error.sub_(weight[start:end])
        result[start:end] = (error @ gram).mul_(error).sum(1)
        del error
    return result


def _initial_codes(initial, scales, rows_per_chunk=512):
    """Recover the warm-start codes in bounded row slices."""
    rows, columns = initial.shape
    groups = columns // _GROUP
    scales = safe_move_to(scales, initial.device, dtype=torch.float32)
    codes = torch.empty((rows, groups, _GROUP), dtype=torch.int8, device=initial.device)
    for start in range(0, rows, rows_per_chunk):
        end = min(rows, start + rows_per_chunk)
        values = initial[start:end].float().reshape(end - start, groups, _GROUP)
        codes[start:end] = (values / scales[start:end].unsqueeze(-1)).round().to(torch.int8)
    return codes


def _symmetric_candidate(codes, steps, loss, target, gram, weight_gram, midpoint):
    """Reflect centered codes. Only -midpoint can overflow on reflection."""
    reflected = torch.where((steps < 0).unsqueeze(-1), -codes, codes)
    positive = steps.abs()
    overflow = (reflected == midpoint).any(dim=(1, 2))
    if overflow.any():
        # The endpoint +midpoint cannot be stored. Try saturation both
        # with the current steps and with a joint refit on the changed row.
        clipped = reflected[overflow].clamp_max_(midpoint - 1)
        old = positive[overflow]
        refit = _fit_scales(clipped, old, gram, weight_gram[overflow], midpoint)
        refit = torch.where(refit > 0, refit, old)
        original = target[overflow]
        first = _row_loss(original, gram, clipped, old)
        second = _row_loss(original, gram, clipped, refit)
        reflected[overflow] = clipped
        positive[overflow] = torch.where((second < first).unsqueeze(1), refit, old)
        loss = loss.clone()
        loss[overflow] = torch.minimum(first, second)
    return reflected, positive, loss


class _FixedGrid(GPTQ):
    """Reuse GPTQ's ordering and error feedback, substituting a fixed grid."""

    def _fallback_requested(self):
        # The parent already admitted this calibrated Hessian, including FEED
        # augmentation. A fixed-grid retry must never select a different grid.
        return self.nsamples == 0

    def prepare_block_grid(self, weight, hessian=None, correction=None, *, fit_whole_row=True, energy=None):
        dead = super().prepare_block_grid(
            weight, hessian, correction, fit_whole_row=False, energy=energy
        )
        # GAR runs after neutralizing silent channels. Follow precisely that
        # permutation so a group always receives its own step.
        diagonal = hessian.diagonal()
        _, values = compute_local_perms(diagonal, _GROUP, return_values=True)
        self.order = iter(compute_global_perm(diagonal, _GROUP, precomputed_values=values).tolist())
        return dead

    def _fit_weight_params(self, weight, quantizer=None, limits=None, *, energy=None):
        if weight.shape[1] != _GROUP or quantizer is not None:
            raise RuntimeError("Iterative-GPTQ requires one dynamic grid per complete group.")
        index = next(self.order)
        q = self.quantizer
        q._prepared_grid_cache = None
        q.scale = self.steps[:, index:index + 1].contiguous()
        q.zero = self.zeros[:, index:index + 1].contiguous()
        q.code_lo = torch.zeros_like(q.scale)
        q.code_hi = torch.full_like(q.scale, (1 << self.qcfg.bits) - 1)
        q._last_grid = WeightGrid(q.scale, q.zero, q.code_lo, q.code_hi)
        return q._last_grid

    def hessian_inverse(self, H, *, damp_percent_override=None):
        # This cache is local to one projection with one immutable capture.
        key = (H.device, damp_percent_override)
        if key not in self.factors:
            self.factors[key] = super().hessian_inverse(H, damp_percent_override=damp_percent_override)
        return self.factors[key]


def _ordered_hessian(gram, perm):
    """Narrow the FP64 Gram into permuted FP32 working coordinates."""
    size = gram.size(0)
    working = torch.empty((size, size), dtype=torch.float32, device=gram.device)
    step = max(1, min(size, 512))
    for start in range(0, size, step):
        end = min(size, start + step)
        block = gram.index_select(0, perm[start:end]).index_select(1, perm)
        block.mul_(2)
        working[start:end].copy_(block)
        del block
    return working


def _cached_reencode(weight, steps, config, factors, gram=None):
    from ..utils.kernel import resolve_kernel_config
    from ..utils.rocm import quant_blas_backend
    from .gar import compose_final_perm, invert_perm
    from .gptq import _propagate_block_error, _uniform_column_group, recover_damped_hessian_factor
    from .gptq_cuda import block_update_available, gptq_block_update

    # Only a matching, already ordered factor can bypass _FixedGrid.
    key = (weight.device, None)
    if "ordering" not in factors or config.mock_quantization:
        return None
    packed = isinstance(weight, PackedRows)
    if not packed and weight.dtype != torch.float32:
        return None
    if weight.device.type != "cuda" or not resolve_kernel_config(config).gptq_fused_block_update:
        return None
    if not block_update_available():
        return None
    if "perm" not in factors:
        dead, diagonal = factors["ordering"]
        local, values = compute_local_perms(diagonal, _GROUP, return_values=True)
        order = compute_global_perm(diagonal, _GROUP, precomputed_values=values)
        perm = compose_final_perm(local, order, _GROUP)
        factors["perm"] = (perm, invert_perm(perm), order, dead[perm])
    perm, inv, order, dead = factors["perm"]
    cached = factors.get(key)
    if cached is not None:
        factor, _ = cached
    else:
        if gram is None:
            return None
        working = _ordered_hessian(gram, perm)
        # Replay the neutralized diagonal so silent channels do not dilute damping.
        working.diagonal().copy_(factors["ordering"][1].index_select(0, perm))
        try:
            with quant_blas_backend(working.device):
                factors[key] = recover_damped_hessian_factor(
                    working,
                    damp_percent=float(config.damp_percent),
                    damp_auto_increment=float(config.damp_auto_increment),
                    name="",
                )
        finally:
            del working
        factor, _ = factors[key]
    if isinstance(factor, PackedRows):
        factor = factor.read()
    if factor is None or factor.dtype != torch.float32:
        return None
    rows, columns = len(weight), perm.numel()
    groups = columns // _GROUP
    out = torch.empty((rows, groups, _GROUP), dtype=torch.int8, device=weight.device)
    total = GPTQ._loss_accumulator(weight.device)
    column_group = _uniform_column_group(_GROUP, weight.device)
    for row_start in range(0, rows, _REENC_CODE_ROWS):
        row_end = min(rows, row_start + _REENC_CODE_ROWS)
        chunk_rows = row_end - row_start
        if packed:
            work = weight[row_start:row_end].read().index_select(1, perm)
        else:
            work = weight[row_start:row_end].index_select(1, perm)
        work.masked_fill_(dead.unsqueeze(0), 0.0)
        signed = steps[row_start:row_end].index_select(1, order)
        # contiguous() may preserve a non-unit stride for a single active
        # row. The block kernel requires unit stride even on singleton axes.
        ordered = signed.T.clone(memory_format=torch.contiguous_format)
        scales = ordered.abs()
        zeros = (1 << (config.bits - 1)) - (ordered < 0).float()
        err = work.new_empty(chunk_rows, _GROUP)
        losses = torch.empty_like(err)
        for i in range(scales.size(0)):
            column_start = i * _GROUP
            column_end = column_start + _GROUP
            block = work[:, column_start:column_end]
            gptq_block_update(
                block, factor[column_start:column_end, column_start:column_end],
                scales[i:i + 1], zeros[i:i + 1],
                column_group, None, None, block, err, losses, (1 << config.bits) - 1,
            )
            GPTQ._accumulate_block_loss(total, losses)
            _propagate_block_error(
                work[:, column_end:], err, factor[column_start:column_end, column_end:]
            )
        if not bool(torch.isfinite(total)):
            return None
        out[row_start:row_end] = (
            work.view(chunk_rows, groups, _GROUP).div_(signed.unsqueeze(-1)).round_().to(torch.int8)
        )
    return out.flatten(1).index_select(1, inv).view_as(out)


def _working_hessian(hessian, gram):
    if hessian is not None:
        return hessian.clone()
    # Double before narrowing so the smallest FP32 subnormal survives.
    return torch.mul(gram, 2, out=torch.empty_like(gram, dtype=torch.float32))


def _reencode(weight, hessian, steps, config, nsamples, factors, gram=None):
    """Temporarily reflect the zero point for a negative step during search."""
    direct = _cached_reencode(weight, steps, config, factors, gram)
    if direct is not None:
        return direct
    if isinstance(weight, PackedRows):
        weight = weight.read()
    layer = nn.Linear(weight.shape[1], weight.shape[0], device="meta", bias=False)
    layer.weight = nn.Parameter(weight, requires_grad=False)
    task = _FixedGrid(layer, qcfg=config)
    task.quantizer.configure(perchannel=True)
    task.nsamples = nsamples
    task.H = _working_hessian(hessian, gram)
    task.factors = factors
    midpoint = 1 << (config.bits - 1)
    negative = steps < 0
    task.steps = steps.abs()
    task.zeros = midpoint - negative.float()
    try:
        reconstructed, scales, zeros, _, _, loss, _, _ = task.quantize(blocksize=_GROUP)
        if isinstance(loss, str) or not torch.equal(scales, task.steps) or not torch.equal(zeros, task.zeros):
            raise RuntimeError("Iterative-GPTQ re-encoding did not use the supplied grid.")
        # The scratch layer is FP32. Dividing by a signed step recovers the
        # logical centered integer even for a reflected search grid.
        return (reconstructed.view(*steps.shape, _GROUP) / steps.unsqueeze(-1)).round().to(torch.int8)
    finally:
        task.release_replay_pack()


def _refine_rows(
    weight, hessian, gram, initial, steps, config, nsamples, factors, diagnostics,
    tolerance=None, initial_codes=None, release_factors=False,
):
    midpoint = 1 << (config.bits - 1)
    cap = config.iterative.max_rounds
    # GPTQ recovers integers with the unrounded grid, then stores scales
    # in FP16. Evaluate even the warm start on the actual storage grid.
    if initial_codes is None:
        codes = (initial.float().reshape(*steps.shape, _GROUP) / steps.unsqueeze(-1)).round().to(torch.int8)
    else:
        codes = initial_codes.clone()
    steps = steps.half().float()
    if not bool(((steps > 0) & torch.isfinite(steps)).all()):
        raise ValueError("Iterative-GPTQ requires finite positive FP16 initial scales.")
    # Only the matrix product needs a widened weight copy. Row losses
    # subtract the original weights from FP64 reconstructions.
    symmetric = config.iterative.mode == "symmetric"
    compact = tolerance is not None
    rows, columns = len(weight), gram.size(0)
    step = _row_chunk_rows(rows, columns)
    product = torch.empty((rows, columns), dtype=torch.float64, device=weight.device)
    weight_norm = torch.empty(rows, dtype=torch.float64, device=weight.device) if compact else None
    for start in range(0, rows, step):
        end = min(rows, start + step)
        wide = (
            weight[start:end].read(widen=True)
            if isinstance(weight, PackedRows) else weight[start:end].double()
        )
        if compact:
            weight_norm[start:end] = torch.linalg.vector_norm(wide, dim=1).square_()
        torch.matmul(wide, gram, out=product[start:end])
        del wide
    weight_gram = pack_rows(product, diagnostics.get("nf57"))
    del product
    if not compact:
        current = _row_loss(weight, gram, codes, steps)
    if symmetric and not compact:
        # Track a second incumbent to keep the signed search independent
        # of export. The warm start is always a legal rollback point.
        best_codes, best_steps, best_loss = codes.clone(), steps.clone(), current.clone()
    active = torch.arange(len(weight), device=weight.device)
    attempt = 0
    while active.numel() and (cap is None or attempt < cap):
        tried = active.numel()
        if attempt:
            proposal = _reencode(weight[active], hessian, steps[active], config, nsamples, factors, gram)
            # Each incumbent has already been fit on these codes. Repeating
            # that solve cannot improve an unchanged storage grid.
            changed = (proposal != codes[active]).any(dim=(1, 2)).nonzero().flatten()
            active = active[changed]
            proposal = proposal[changed]
        else:
            # The warm start covers every row in order. Avoid gathering
            # full copies of both FP64 matrices and the initial grid.
            proposal = codes
        selected = active
        if active.numel():
            previous = steps[active] if attempt else steps
            indices = active if attempt else None
            if compact:
                fit, system, rhs, dead = _fit_scales(
                    proposal, previous, gram, weight_gram, midpoint, indices, return_system=True,
                )
                # Until a negative step appears, the signed and symmetric
                # incumbents are identical. Switch both to direct losses
                # before a reflected endpoint could need clipping and refit.
                if symmetric and bool((fit < 0).any()):
                    del system, rhs
                    compact = False
                    current = _row_loss(weight, gram, codes, steps)
                    best_codes, best_steps, best_loss = codes.clone(), steps.clone(), current.clone()
            else:
                fit = _fit_scales(proposal, previous, gram, weight_gram, midpoint, indices)
            if compact:
                if not attempt:
                    current, norm = _relative_score(system, rhs, previous, midpoint)
                    invalid = dead.clone()
                loss, bound = _relative_score(system, rhs, fit, midpoint)
                del system, rhs
                margin = tolerance * (weight_norm[active] + norm[active] + bound)
                gap = (loss - current[active]).abs()
                uncertain = dead | invalid[active] | ~(gap > margin) | ~torch.isfinite(gap)
                improved = _compare_grids(
                    weight, gram, codes, steps, proposal, fit, active, loss, current, uncertain,
                )
            else:
                loss = _row_loss(weight[active] if attempt else weight, gram, proposal, fit)
                improved = loss < current[active]
            if not attempt:
                # A one-ulp score fluctuation is not a new storage grid.
                improved &= (fit != steps).any(dim=1)
            accept = improved.nonzero().flatten()
            selected = active[accept]
            if attempt:
                codes[selected] = proposal[accept]
            if compact:
                norm[selected] = bound[accept]
                invalid[selected] = dead[accept]
            steps[selected] = fit[accept]
            current[selected] = loss[accept]
        if symmetric and not compact and selected.numel():
            candidate, positive, score = _symmetric_candidate(
                codes[selected], steps[selected], current[selected], weight[selected], gram,
                weight_gram[selected], midpoint,
            )
            improve = score < best_loss[selected]
            rows = selected[improve]
            best_codes[rows] = candidate[improve]
            best_steps[rows] = positive[improve]
            best_loss[rows] = score[improve]
        if attempt == len(diagnostics["tried"]):
            diagnostics["tried"].append(0)
            diagnostics["accepted"].append(0)
        diagnostics["tried"][attempt] += tried
        diagnostics["accepted"][attempt] += selected.numel()
        active = selected
        attempt += 1

    if release_factors:
        factors.clear()
    del weight_gram
    if compact:
        current = _row_loss(weight, gram, codes, steps)
    elif symmetric:
        codes, steps, current = best_codes, best_steps, best_loss
    if not bool(((codes >= -midpoint) & (codes < midpoint)).all()):
        raise RuntimeError("Iterative-GPTQ produced an out-of-grid code.")
    if not bool(torch.isfinite(current).all()):
        raise ValueError("Iterative-GPTQ encountered non-finite calibration error.")
    return (*_export_grid(codes, steps, midpoint, signed=config.iterative.mode == "signed"), current.sum())


class IterativeGPTQ(GPTQ):
    """Apply row-wise refinement to an ordinary GPTQ warm start."""

    def __init__(self, module, qcfg, region_timer=None):
        super().__init__(module, qcfg, region_timer=region_timer)
        qcfg.validate_iterative_gptq()
        if qcfg.iterative is None:
            raise ValueError("IterativeGPTQ requires an enabled iterative configuration.")
        if not qcfg.sym:
            raise ValueError("IterativeGPTQ requires a symmetric solver configuration before export.")
        if not isinstance(self.module, nn.Linear) or self._tp_pad_cols or self.columns % _GROUP:
            raise ValueError("Iterative-GPTQ requires linear projections with complete, unpadded G128 groups.")
        self.iterative_gptq_diagnostics = {}

    def prepare_block_grid(self, weight, hessian=None, correction=None, *, fit_whole_row=True, energy=None):
        dead = super().prepare_block_grid(
            weight, hessian, correction, fit_whole_row=fit_whole_row, energy=energy,
        )
        cache = getattr(self, "_warm_cache", None)
        if cache is not None and dead is not None and weight.is_cuda and torch.version.hip is None:
            cache["ordering"] = (dead, hessian.diagonal().clone())
        return dead

    def _quantize_guarded(self, blocksize=128):
        self.iterative_gptq_diagnostics = {"tried": [], "accepted": []}
        if self._fallback_requested():
            return super()._quantize_guarded(blocksize)

        start = time.perf_counter()
        hessian = self.finalize_hessian(target_device=getattr(self.module, "target_device", None))
        if hessian.device.type not in ("cpu", "cuda"):
            raise ValueError("Iterative-GPTQ requires CPU or CUDA FP64 arithmetic.")
        if not bool(torch.isfinite(hessian).all()):
            raise ValueError("Iterative-GPTQ requires a finite calibration Hessian.")
        if not bool(hessian.diagonal().any()):
            return super()._quantize_guarded(blocksize)

        # Keep the original, undamped statistic. GPTQ consumes and permutes
        # its working copy. An externally supplied module_copy is mutable too.
        self.H = hessian.clone()
        weight = self.clone_module(device=hessian.device) if self.module_copy is None else safe_move_to(
            self.module_copy, hessian.device, dtype=torch.float32, copy=True
        )
        factors = {}
        self._warm_cache = (
            factors if self.qcfg.iterative.max_rounds != 1 and hessian.device.type == "cuda"
            and torch.version.hip is None and blocksize == _GROUP else None
        )
        try:
            base = super()._quantize_guarded(blocksize)
        finally:
            del self._warm_cache
        if isinstance(base[5], str):
            return base
        self.release_replay_pack()
        initial, scales, zeros, g_idx, _, _, damp, samples = base
        del base
        expected_groups = torch.arange(self.columns, device=g_idx.device) // _GROUP
        if not torch.equal(g_idx, expected_groups) or not bool((zeros == (1 << (self.qcfg.bits - 1))).all()):
            raise ValueError("Iterative-GPTQ requires contiguous groups and the symmetric midpoint.")

        device = hessian.device
        gram = hessian.to(dtype=torch.float64, copy=True).mul_(0.5)
        # The normalized FP64 Gram already contains every FP32 capture bit.
        # Reconstruct directly into the scratch Hessian when a row retries.
        if hessian.dtype == torch.float32:
            hessian = None
        codes = _initial_codes(initial, scales)
        del initial
        output = None
        stats = self.iterative_gptq_diagnostics
        stats["nf28"] = {}
        stats["nf57"] = {}
        weight = pack_rows(weight, stats["nf28"])
        refined = torch.empty_like(scales, device=device, dtype=torch.float32)
        exported_zeros = torch.empty_like(refined)
        loss = gram.new_zeros(())
        budget = _cuda_workspace_bytes(device)
        # Approximate live row vectors and FP64 group systems, including solve scratch.
        row_bytes = 64 * self.columns + 32 * (self.columns // _GROUP) ** 2
        batch = _CPU_ROWS if budget is None else max(1, budget // row_bytes)
        tolerance = _score_tolerance(gram)
        start_row = 0
        while start_row < self.rows:
            count = min(batch, self.rows - start_row)
            rows = slice(start_row, start_row + count)
            # Only successful slices contribute to the histogram or the loss.
            stats = {key: values.copy() for key, values in self.iterative_gptq_diagnostics.items()}
            try:
                if count < self.rows and output is None:
                    output = torch.empty((self.rows, self.columns), device=device, dtype=torch.float32)
                result, refined[rows], exported_zeros[rows], error = _refine_rows(
                    weight[rows], hessian, gram, None,
                    safe_move_to(scales[rows], device, dtype=torch.float32),
                    self.qcfg, samples, factors, stats, tolerance,
                    safe_move_to(codes[rows], device, copy=True),
                    start_row + count >= self.rows,
                )
            except RuntimeError as exc:
                if budget is None or count == 1 or not _is_memory_allocation_failure(exc):
                    raise
                batch = count // 2
                continue
            if output is None:
                output = result
            else:
                output[rows] = result
            del result
            self.iterative_gptq_diagnostics = stats
            loss += error
            start_row += count
        replay = self.finalize_replay_pack(output).replay
        return (
            safe_move_to(replay, self.module.weight.device), refined, exported_zeros, g_idx,
            time.perf_counter() - start, loss.item(), damp, samples,
        )
