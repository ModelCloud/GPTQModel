# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""JointQ: joint scale-and-integer refinement of a GPTQ solution.

Clean-room implementation of the method described in

    Keiji Kimura and Yuma Ichikawa,
    "JointQ: Joint Scale-and-Integer Quantization for Large Language Models",
    arXiv:2611.20384 (2026), Fujitsu Limited.

No code was copied from the authors' reference implementation. The
implementation keeps the GPTQ checkpoint format: only the centered integers
and the per-group scales change, so packing, loading and inference kernels are
untouched.

The refinement keeps two warm-start candidates (a clipping-based solution and
the GPTQ solution itself), refits every candidate's group scales jointly with
its integers fixed, selects the better candidate per output row, and then runs
a block-coordinate local search. A candidate move changes one integer and is
scored with the closed-form best-response scale of the affected group, while
the other groups enter the score through the full Hessian.
"""

import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..looper.named_module import NamedModule
from ..utils.fallback import resolve_fallback_strategy, should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .config import QuantizeConfig
from .gptq import GPTQ, _is_memory_allocation_failure, native_correction_precision
from .quantizer import SCALE_STORAGE_FLOOR


log = setup_logger()


#: Layer-type-specific regularization strengths from Table 6 of the paper.
#: ``None`` as the second key component means per-channel quantization.
_PAPER_REGULARIZATION = {
    (4, 128): {
        "q": 0.0,
        "k": 0.0,
        "v": 0.01,
        "o": 0.0,
        "gate": 0.01,
        "up": 0.01,
        "down": 0.0,
    },
    (4, None): {
        "q": 0.0,
        "k": 0.0,
        "v": 0.15,
        "o": 0.0,
        "gate": 0.15,
        "up": 0.15,
        "down": 0.01,
    },
    (3, 128): {
        "q": 0.01,
        "k": 0.01,
        "v": 0.01,
        "o": 0.0,
        "gate": 0.01,
        "up": 0.01,
        "down": 0.0,
    },
    (3, None): {
        "q": 0.15,
        "k": 0.15,
        "v": 0.15,
        "o": 0.15,
        "gate": 0.15,
        "up": 0.15,
        "down": 0.01,
    },
    (2, 32): {
        "q": 0.1,
        "k": 0.1,
        "v": 0.1,
        "o": 0.0,
        "gate": 0.0,
        "up": 0.0,
        "down": 0.0,
    },
}

#: Largest FP16 magnitude, used for the paper's scale bound ``65504 / L``.
_FP16_MAX = 65504.0

#: Smallest positive scale the GPTQ checkpoint layout can store.
_STORAGE_FLOOR = SCALE_STORAGE_FLOOR

#: Row tile for elementwise full-width tensors. Operations inside a tile are
#: elementwise or row-independent, so the tile width does not change results.
_SCRATCH_ROWS = 512


def paper_regularization(
    bits: int,
    group_size: int,
    columns: int,
    layer_name: str,
    *,
    roles: Optional[Tuple[str, ...]] = None,
) -> float:
    """Return the paper's layer-type strength, or ``0`` when untuned."""

    per_channel = group_size == -1 or group_size >= columns
    key = (bits, None) if per_channel else (bits, group_size)
    table = _PAPER_REGULARIZATION.get(key)
    if table is None:
        return 0.0
    if roles is None:
        # Direct solver users and legacy calls may lack a compiled model plan.
        role = layer_name.rsplit(".", 1)[-1].removesuffix("_proj")
        if role == "out":
            role = "o"
    elif len(roles) == 1:
        role = roles[0]
    else:
        # A multi-role fused projection has no single table row.
        return 0.0
    return table.get(role, 0.0)


@dataclass(frozen=True)
class _GroupPlan:
    """Column layout of one layer's quantization groups."""

    columns: Tuple[torch.Tensor, ...]
    g_idx: torch.Tensor
    num_groups: int
    size: int
    order: torch.Tensor
    counts: Tuple[int, ...]
    offsets: Tuple[int, ...]
    identity_order: bool
    uniform: bool

    @property
    def device(self) -> torch.device:
        return self.g_idx.device

    def expand(self, scales: torch.Tensor) -> torch.Tensor:
        """Broadcast one scale per group to one scale per input column."""

        return scales.index_select(1, self.g_idx)


def _build_group_plan(g_idx: torch.Tensor, num_groups: int) -> _GroupPlan:
    """Group columns by their ``g_idx`` value.

    Grouping by the returned ``g_idx`` (instead of assuming contiguous
    natural-order groups) keeps activation ordering and group-aware ordering
    correct without replaying either permutation.
    """

    if g_idx.dim() != 1:
        raise ValueError("JointQ: `g_idx` must be one-dimensional.")
    if num_groups < 1:
        raise ValueError("JointQ: the quantizer returned no groups.")
    if g_idx.numel() == 0:
        raise ValueError("JointQ: the quantizer returned an empty column layout.")
    g_idx = g_idx.to(torch.int64)
    # Validate and lay out the groups on the host in one transfer. Reading
    # min/max/count scalars directly from a device tensor synchronizes the
    # device once per read.
    g_idx_cpu = g_idx.detach().cpu()
    minimum = int(g_idx_cpu.min())
    maximum = int(g_idx_cpu.max())
    if minimum < 0 or maximum >= num_groups:
        raise ValueError(f"JointQ: `g_idx` values must lie in [0, {num_groups}); observed [{minimum}, {maximum}].")
    counts = torch.bincount(g_idx_cpu, minlength=num_groups)
    counts_list = tuple(int(count) for count in counts.tolist())
    if sum(counts_list) != g_idx_cpu.numel():
        raise ValueError("JointQ: `g_idx` does not cover every input column.")
    if any(count == 0 for count in counts_list):
        raise ValueError("JointQ: `g_idx` leaves an empty group.")
    offsets_list = []
    running = 0
    for count in counts_list:
        offsets_list.append(running)
        running += count
    order_cpu = torch.argsort(g_idx_cpu, stable=True)
    order = order_cpu.to(g_idx.device)
    columns = tuple(order[offset : offset + count] for offset, count in zip(offsets_list, counts_list))
    return _GroupPlan(
        columns=columns,
        g_idx=g_idx,
        num_groups=num_groups,
        size=max(counts_list),
        order=order,
        counts=counts_list,
        offsets=tuple(offsets_list),
        identity_order=bool(
            torch.equal(
                order_cpu,
                torch.arange(g_idx_cpu.numel(), dtype=torch.int64),
            )
        ),
        uniform=len(set(counts_list)) == 1,
    )


def _group_hessian_block(
    hessian: torch.Tensor,
    plan: _GroupPlan,
    group_index: int,
) -> torch.Tensor:
    """Return the Hessian submatrix for one group without redundant copies."""

    if plan.identity_order:
        offset = plan.offsets[group_index]
        count = plan.counts[group_index]
        return hessian[offset : offset + count, offset : offset + count]
    columns = plan.columns[group_index]
    return hessian.index_select(0, columns).index_select(1, columns)


def _group_hessian_blocks(
    hessian: torch.Tensor,
    plan: _GroupPlan,
) -> Tuple[torch.Tensor, ...]:
    return tuple(_group_hessian_block(hessian, plan, group_index) for group_index in range(plan.num_groups))


def _select_group_columns(
    tensor: torch.Tensor,
    plan: _GroupPlan,
    group_index: int,
) -> torch.Tensor:
    if plan.identity_order:
        offset = plan.offsets[group_index]
        count = plan.counts[group_index]
        return tensor[:, offset : offset + count]
    return tensor.index_select(1, plan.columns[group_index])


def _codes_from_reconstruction(
    reconstruction: torch.Tensor,
    scales: torch.Tensor,
    zero: float,
    plan: _GroupPlan,
    max_code: int,
) -> torch.Tensor:
    """Recover the integer codes the packer will store.

    The packer recovers integers from the reconstruction with the affine
    scale table in FP32. Use the same arithmetic to read the GPTQ warm start.
    """

    out = torch.empty(reconstruction.shape, dtype=torch.int64, device=reconstruction.device)
    for start in range(0, reconstruction.shape[0], _SCRATCH_ROWS):
        stop = min(start + _SCRATCH_ROWS, reconstruction.shape[0])
        scale_cols = plan.expand(scales[start:stop].float())
        # A zero scale carries no information; pin its lane to the fixed zero
        # point so the reconstruction stays exactly zero.
        zero_scale = scale_cols == 0
        scale_cols.masked_fill_(zero_scale, 1.0)
        # The packer rebuilds integers from ``(W + zero * scale) / scale`` in
        # FP32, not from ``W / scale + zero``. Mirror that arithmetic so a value
        # sitting on a rounding boundary cannot land on a different code in the
        # checkpoint than in the replay weight.
        codes = torch.round((reconstruction[start:stop].float() + zero * scale_cols) / scale_cols)
        codes = codes.clamp_(0, max_code).to(torch.int64)
        out[start:stop] = codes.masked_fill_(zero_scale, int(zero))
    return out


def _dequantize(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zero: float,
    plan: _GroupPlan,
) -> torch.Tensor:
    out = torch.empty(codes.shape, dtype=scales.dtype, device=codes.device)
    for start in range(0, codes.shape[0], _SCRATCH_ROWS):
        stop = min(start + _SCRATCH_ROWS, codes.shape[0])
        chunk = out[start:stop]
        chunk.copy_(codes[start:stop])
        chunk.sub_(zero)
        chunk.mul_(plan.expand(scales[start:stop]))
    return out


def _row_objectives(
    weight: torch.Tensor,
    reconstruction: torch.Tensor,
    hessian: torch.Tensor,
    *,
    rows: Optional[torch.Tensor] = None,
    chunk_rows: int = 512,
    reconstruction_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Return ``phi_i = (w_i - w_hat_i) H (w_i - w_hat_i)^T`` per row."""

    if rows is not None:
        weight = weight.index_select(0, rows)
        reconstruction = reconstruction.index_select(0, rows)
    total = weight.shape[0]
    out = torch.empty(total, dtype=weight.dtype, device=weight.device)
    for start in range(0, total, chunk_rows):
        stop = min(start + chunk_rows, total)
        reconstruction_chunk = reconstruction[start:stop]
        if reconstruction_dtype is not None:
            reconstruction_chunk = reconstruction_chunk.to(reconstruction_dtype)
        diff = weight[start:stop] - reconstruction_chunk
        out[start:stop] = (diff @ hessian).mul_(diff).sum(dim=1)
        del diff
    return out


#: Search iterations fused into one block. The block keeps the stall decision
#: on the device, so the host synchronizes once per block instead of twice per
#: iteration. 16 keeps the wasted tail after convergence small relative to the
#: saved launch and synchronization overhead.
_INTEGER_SEARCH_BLOCK = 16

_integer_search_compiled = None
_integer_search_compile_unavailable = False
_integer_search_compile_lock = threading.Lock()


def _integer_search_step(
    codes: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
    cache: torch.Tensor,
    group_energy: torch.Tensor,
    diag: torch.Tensor,
    hessian_block: torch.Tensor,
    max_code: int,
    tolerance: float,
    stall_fraction: float,
    stopped: torch.Tensor,
):
    """Run one ``+-1`` best-improvement round, entirely on the device.

    The stall and no-move decisions accumulate into ``stopped`` so the caller
    can defer its host synchronization. Once ``stopped`` is set, later rounds
    change no code, which reproduces the original early exit exactly.
    """

    beta_plus = beta.unsqueeze(1) + group_energy
    gamma_plus = gamma.unsqueeze(1) + 2.0 * cache + diag.unsqueeze(0)
    ok_plus = (codes < max_code) & (gamma_plus > tolerance)
    kappa_plus = torch.where(
        ok_plus,
        beta_plus.clamp_min(0.0).square() / gamma_plus.clamp_min(tolerance),
        torch.zeros_like(beta_plus),
    )
    beta_minus = beta.unsqueeze(1) - group_energy
    gamma_minus = gamma.unsqueeze(1) - 2.0 * cache + diag.unsqueeze(0)
    ok_minus = (codes > 0) & (gamma_minus > tolerance)
    kappa_minus = torch.where(
        ok_minus,
        beta_minus.clamp_min(0.0).square() / gamma_minus.clamp_min(tolerance),
        torch.zeros_like(beta_minus),
    )
    best_plus, index_plus = kappa_plus.max(dim=1)
    best_minus, index_minus = kappa_minus.max(dim=1)
    # Ties prefer the +1 move, as Algorithm 2 does.
    take_plus = best_plus >= best_minus
    best = torch.where(take_plus, best_plus, best_minus)
    improvement = best - kappa
    move = improvement > tolerance
    stalled = (improvement < tolerance).sum() > stall_fraction * codes.shape[0]
    stopped = stopped | stalled | (~move.any())
    move = move & ~stopped
    index = torch.where(take_plus, index_plus, index_minus)
    step = torch.where(take_plus, torch.ones_like(index), -torch.ones_like(index)) * move.to(index.dtype)
    # A dense scatter keeps the update shape-static, so torch.compile can fuse
    # the round without re-tracing on the number of rows that actually move.
    codes = codes + torch.zeros_like(codes).scatter(1, index.unsqueeze(1), step.unsqueeze(1))
    chosen_beta = torch.where(
        take_plus,
        beta_plus.gather(1, index_plus.unsqueeze(1)).squeeze(1),
        beta_minus.gather(1, index_minus.unsqueeze(1)).squeeze(1),
    )
    chosen_gamma = torch.where(
        take_plus,
        gamma_plus.gather(1, index_plus.unsqueeze(1)).squeeze(1),
        gamma_minus.gather(1, index_minus.unsqueeze(1)).squeeze(1),
    )
    chosen_kappa = torch.where(
        take_plus,
        kappa_plus.gather(1, index_plus.unsqueeze(1)).squeeze(1),
        kappa_minus.gather(1, index_minus.unsqueeze(1)).squeeze(1),
    )
    beta = torch.where(move, chosen_beta, beta)
    gamma = torch.where(move, chosen_gamma, gamma)
    kappa = torch.where(move, chosen_kappa, kappa)
    # This is the original per-row update ``delta * H[:, index].T``, evaluated
    # for every row with a zero step for rows that do not move. Selecting the
    # column (not the row) keeps the arithmetic identical for a Hessian block
    # that is not exactly symmetric in floating point.
    cache = cache + step.to(cache.dtype).unsqueeze(1) * hessian_block.index_select(1, index).T
    return codes, beta, gamma, kappa, cache, stopped


def _integer_search_block_body(
    codes: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    kappa: torch.Tensor,
    cache: torch.Tensor,
    group_energy: torch.Tensor,
    diag: torch.Tensor,
    hessian_block: torch.Tensor,
    max_code: int,
    tolerance: float,
    stall_fraction: float,
    stopped: torch.Tensor,
):
    """Run ``_INTEGER_SEARCH_BLOCK`` rounds with no host synchronization."""

    for _ in range(_INTEGER_SEARCH_BLOCK):
        codes, beta, gamma, kappa, cache, stopped = _integer_search_step(
            codes,
            beta,
            gamma,
            kappa,
            cache,
            group_energy,
            diag,
            hessian_block,
            max_code,
            tolerance,
            stall_fraction,
            stopped,
        )
    return codes, beta, gamma, kappa, cache, stopped


def _integer_search_block():
    """Return the compiled block, or ``None`` when compilation is unavailable."""

    global _integer_search_compiled, _integer_search_compile_unavailable
    if _integer_search_compile_unavailable:
        return None
    if _integer_search_compiled is None:
        with _integer_search_compile_lock:
            if _integer_search_compiled is None:
                try:
                    from ..utils.torch import torch_compile

                    _integer_search_compiled = torch_compile(_integer_search_block_body)
                except Exception:
                    _integer_search_compile_unavailable = True
                    return None
    return _integer_search_compiled


def _integer_search(
    group_energy: torch.Tensor,
    codes: torch.Tensor,
    hessian_block: torch.Tensor,
    *,
    zero: float,
    max_code: int,
    tolerance: float,
    stall_fraction: float,
    iteration_cap: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Best-improvement ``+-1`` search on one group for every row.

    ``codes`` are raw codes in ``[0, max_code]``; the paper works with the
    centered integers ``q = code - zero``. ``group_energy`` is the group slice
    of ``H (w - w_hat) + H_t w_hat`` during the layer search, or ``H_t w`` for
    the group-local warm start. Every candidate move is scored with the
    closed-form best-response scale of the group.

    The search is latency-bound on accelerators: reading the stall decision
    back to the host every round stalls the device pipeline. Rounds are fused
    into blocks and the decision stays on the device, so the host synchronizes
    once per block instead of twice per round. Results are unchanged.
    """

    dtype = group_energy.dtype
    device = group_energy.device
    size = codes.shape[1]
    work = codes.to(dtype) - zero
    cache = work @ hessian_block
    beta = (work * group_energy).sum(dim=1)
    gamma = (work * cache).sum(dim=1)
    kappa = torch.where(
        gamma > tolerance,
        beta.clamp_min(0.0).square() / gamma.clamp_min(tolerance),
        torch.zeros_like(beta),
    )
    diag = hessian_block.diagonal()
    cap = int(iteration_cap) if iteration_cap else 10 * size
    stopped = torch.zeros((), dtype=torch.bool, device=device)
    block = None
    if device.type == "cuda":
        # The compiled path fuses floating-point operations, which is exact
        # for the default float64 solver but can reorder float32 rounding.
        # Keep float32 and other dtypes on the eager block.
        if dtype == torch.float64:
            block = _integer_search_block()
        if block is None:
            block = _integer_search_block_body
    iteration = 0
    while iteration < cap and not bool(stopped):
        if block is not None and iteration + _INTEGER_SEARCH_BLOCK <= cap:
            codes, beta, gamma, kappa, cache, stopped = block(
                codes,
                beta,
                gamma,
                kappa,
                cache,
                group_energy,
                diag,
                hessian_block,
                max_code,
                tolerance,
                stall_fraction,
                stopped,
            )
            iteration += _INTEGER_SEARCH_BLOCK
        else:
            codes, beta, gamma, kappa, cache, stopped = _integer_search_step(
                codes,
                beta,
                gamma,
                kappa,
                cache,
                group_energy,
                diag,
                hessian_block,
                max_code,
                tolerance,
                stall_fraction,
                stopped,
            )
            iteration += 1
    # Recompute the accumulated scalars from the final integers, as the paper
    # does, so incremental rounding cannot drift the returned scale.
    work = codes.to(dtype) - zero
    cache = work @ hessian_block
    beta = (work * group_energy).sum(dim=1)
    gamma = (work * cache).sum(dim=1)
    sigma = torch.where(
        (gamma > tolerance) & (beta > 0),
        beta / gamma.clamp_min(tolerance),
        torch.zeros_like(beta),
    )
    return codes, sigma


def _solve_scales(
    gram: torch.Tensor,
    rhs: torch.Tensor,
    *,
    scale_bound: float,
    active: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Solve the per-row group-scale systems with the paper's damping fallback.

    Rows that factor cleanly keep their undamped solution; rows that are
    singular, violate the FP16 scale bound, or produce a nonpositive scale for
    an active group are re-solved with the paper's diagonal damping. Rows that
    still fail keep the caller's previous scale, which the returned ``solved``
    mask reports. Inactive groups are allowed to solve to zero.
    """

    size = gram.shape[-1]

    def solve(
        matrix: torch.Tensor,
        target: torch.Tensor,
        valid_groups: Optional[torch.Tensor],
    ):
        solution, info = linalg_dispatch("solve_ex", matrix, target.unsqueeze(-1))
        solution = solution.squeeze(-1)
        positive = solution > 0
        if valid_groups is not None:
            positive = positive | ~valid_groups
        ok = (
            (info == 0)
            & torch.isfinite(solution).all(dim=1)
            & (solution.abs() <= scale_bound).all(dim=1)
            & positive.all(dim=1)
        )
        return solution, ok

    solution, solved = solve(gram, rhs, active)
    if not bool(solved.all()):
        retry_rows = (~solved).nonzero().flatten()
        selected = gram.index_select(0, retry_rows)
        eye = torch.eye(size, dtype=gram.dtype, device=gram.device).unsqueeze(0)
        damping = (0.01 * selected.diagonal(dim1=1, dim2=2).amax(dim=1)).clamp_min(1e-6)
        selected.add_(damping.unsqueeze(1).unsqueeze(2) * eye)
        selected_active = None if active is None else active.index_select(0, retry_rows)
        damped_solution, damped_solved = solve(
            selected,
            rhs.index_select(0, retry_rows),
            selected_active,
        )
        solution.index_copy_(0, retry_rows, damped_solution)
        solved.index_copy_(0, retry_rows, damped_solved)
    return solution, solved


def _joint_scale_solve(
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    hessian: torch.Tensor,
    plan: _GroupPlan,
    zero: float,
    *,
    tolerance: float,
    nsamples: int,
    scale_bound: float,
    row_chunk: int = 512,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Re-solve all group scales of the given rows with their integers fixed."""

    dtype = weight.dtype
    total = weight.shape[0]
    num_groups = plan.num_groups
    columns = plan.columns
    order = plan.order
    identity_order = plan.identity_order
    uniform = plan.uniform
    out_scales = scales.clone()
    out_phi = torch.empty(total, dtype=dtype, device=weight.device)
    for start in range(0, total, row_chunk):
        stop = min(start + row_chunk, total)
        rows = stop - start
        weight_chunk = weight[start:stop]
        codes_chunk = codes[start:stop]
        scale_chunk = scales[start:stop]
        centered = codes_chunk.to(dtype) - zero
        centered_grouped = centered if identity_order else centered.index_select(1, order)
        centered_groups = tuple(
            centered_grouped[:, offset : offset + count] for offset, count in zip(plan.offsets, plan.counts)
        )
        reconstruction = _dequantize(codes_chunk, scale_chunk, zero, plan)
        phi_old = _row_objectives(weight_chunk, reconstruction, hessian)
        del reconstruction
        hessian_weight = weight_chunk @ hessian  # [rows, p]
        hessian_weight_grouped = hessian_weight if identity_order else hessian_weight.index_select(1, order)
        if uniform:
            group_size = plan.size
            centered_3d = centered_grouped.view(rows, num_groups, group_size)
            weighted_3d = hessian_weight_grouped.view(rows, num_groups, group_size)
            rhs = (centered_3d * weighted_3d).sum(dim=2)
        else:
            centered_3d = None
            rhs = torch.stack(
                [
                    (centered_groups[group_index] * hessian_weight_grouped[:, offset : offset + count]).sum(dim=1)
                    for group_index, (offset, count) in enumerate(zip(plan.offsets, plan.counts))
                ],
                dim=1,
            )
        gram = torch.empty((rows, num_groups, num_groups), dtype=dtype, device=weight.device)
        if uniform:
            for group_index, group_columns in enumerate(columns):
                if identity_order:
                    offset = plan.offsets[group_index]
                    hessian_rows = hessian[offset : offset + plan.size]
                else:
                    hessian_rows = hessian.index_select(0, group_columns)
                projection = centered_groups[group_index] @ hessian_rows
                if not identity_order:
                    projection = projection.index_select(1, order)
                gram[:, group_index, :] = (projection.view(rows, num_groups, plan.size) * centered_3d).sum(dim=2)
            active = centered_3d.ne(0).any(dim=2)
        else:
            for group_index, group_columns in enumerate(columns):
                if identity_order:
                    offset = plan.offsets[group_index]
                    count = plan.counts[group_index]
                    hessian_rows = hessian[offset : offset + count]
                else:
                    hessian_rows = hessian.index_select(0, group_columns)
                projection = centered_groups[group_index] @ hessian_rows
                if not identity_order:
                    projection = projection.index_select(1, order)
                for other_index, (offset, count) in enumerate(zip(plan.offsets, plan.counts)):
                    gram[:, group_index, other_index] = (
                        projection[:, offset : offset + count] * centered_groups[other_index]
                    ).sum(dim=1)
            active = torch.stack([group.ne(0).any(dim=1) for group in centered_groups], dim=1)
        del centered, centered_grouped, centered_groups, centered_3d
        del hessian_weight, hessian_weight_grouped, hessian_rows, projection
        if uniform:
            del weighted_3d
        gram = gram * active.unsqueeze(2) * active.unsqueeze(1)
        gram = gram + torch.diag_embed((~active).to(dtype))
        rhs = rhs * active.to(dtype)
        solution, solved = _solve_scales(
            gram,
            rhs,
            scale_bound=scale_bound,
            active=active,
        )
        del gram, rhs
        candidate = torch.where(active & solved.unsqueeze(1), solution, scale_chunk)
        # An all-zero group has no reconstruction regardless of its scale;
        # zero it here and let the storage pass install the representable
        # placeholder.
        candidate = torch.where(active, candidate, torch.zeros_like(candidate))
        del solution, solved, active
        candidate_reconstruction = _dequantize(codes_chunk, candidate, zero, plan)
        phi_new = _row_objectives(weight_chunk, candidate_reconstruction, hessian)
        del candidate_reconstruction
        accept = phi_new < phi_old - nsamples * tolerance
        out_scales[start:stop] = torch.where(accept.unsqueeze(1), candidate, scale_chunk)
        out_phi[start:stop] = torch.where(accept, phi_new, phi_old)
    return out_scales, out_phi


def _clip_candidate(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    plan: _GroupPlan,
    zero: float,
    max_code: int,
    *,
    tolerance: float,
    stall_fraction: float,
    iteration_cap: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build the paper's Clip-Optimize candidate, one group at a time."""

    dtype = weight.dtype
    rows, columns = weight.shape
    codes = torch.zeros((rows, columns), dtype=torch.int64, device=weight.device)
    scales = torch.zeros((rows, plan.num_groups), dtype=dtype, device=weight.device)
    for group_index, group_columns in enumerate(plan.columns):
        group_weight = _select_group_columns(weight, plan, group_index)
        scale = group_weight.abs().amax(dim=1) / max(zero - 1.0, 1.0)
        scale = scale.clamp_min(1e-8)
        initial = torch.round(group_weight / scale.unsqueeze(1)).clamp_(-zero, zero - 1)
        initial = (initial + zero).to(torch.int64)
        hessian_block = _group_hessian_block(hessian, plan, group_index)
        energy = group_weight @ hessian_block.T
        group_codes, group_scale = _integer_search(
            energy,
            initial,
            hessian_block,
            zero=zero,
            max_code=max_code,
            tolerance=tolerance,
            stall_fraction=stall_fraction,
            iteration_cap=iteration_cap,
        )
        codes[:, group_columns] = group_codes
        scales[:, group_index] = group_scale
        del energy, group_codes, group_scale, initial, group_weight, hessian_block
    return codes, scales


def _local_search(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    plan: _GroupPlan,
    zero: float,
    max_code: int,
    *,
    tolerance: float,
    stall_fraction: float,
    active_fraction: float,
    re_solve_low: float,
    re_solve_high: float,
    iteration_cap: int,
    max_passes: int,
    nsamples: int,
    scale_bound: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run the paper's block-coordinate layer search."""

    rows = weight.shape[0]
    num_groups = plan.num_groups
    # Keep one reconstruction across passes and update it as proposals
    # change the current codes or scales.
    reconstruction = _dequantize(codes, scales, zero, plan)
    phi = _row_objectives(weight, reconstruction, hessian)
    hessian_blocks = _group_hessian_blocks(hessian, plan)
    active = torch.ones(rows, dtype=torch.bool, device=weight.device)
    passes = 0
    for _ in range(max_passes):
        passes += 1
        previous_phi = phi.clone()
        mu = torch.zeros(rows, dtype=torch.int64, device=weight.device)
        for group_index, group_columns in enumerate(plan.columns):
            hessian_block = hessian_blocks[group_index]
            difference = weight - reconstruction
            energy = difference @ _select_group_columns(hessian, plan, group_index)
            del difference
            energy = energy + _select_group_columns(reconstruction, plan, group_index) @ hessian_block
            current = _select_group_columns(codes, plan, group_index)
            group_codes, group_scale = _integer_search(
                energy,
                current,
                hessian_block,
                zero=zero,
                max_code=max_code,
                tolerance=tolerance,
                stall_fraction=stall_fraction,
                iteration_cap=iteration_cap,
            )
            del energy
            moved = (group_codes != current).any(dim=1)
            # Algorithm 1 installs group proposals only if an integer moved
            # in at least one row. Otherwise the joint refit owns scale updates.
            changed = moved | ((group_scale != scales[:, group_index]) & moved.any())
            changed_rows = changed.nonzero(as_tuple=False).squeeze(1)
            if changed_rows.numel():
                changed_current = current.index_select(0, changed_rows)
                changed_codes = group_codes.index_select(0, changed_rows)
                changed_scale = group_scale.index_select(0, changed_rows).unsqueeze(1)
                updated = reconstruction.index_select(0, changed_rows)
                group_values = (changed_codes.to(weight.dtype) - zero) * changed_scale
                updated[:, group_columns] = group_values
                updated_phi = _row_objectives(weight.index_select(0, changed_rows), updated, hessian)
                del updated
                # The curvature guard can return a zero scale for a
                # nonzero group. Check the true objective before committing.
                accept = updated_phi <= phi.index_select(0, changed_rows)
                row_index = changed_rows.unsqueeze(1)
                column_index = group_columns.unsqueeze(0)
                codes[row_index, column_index] = torch.where(accept.unsqueeze(1), changed_codes, changed_current)
                current_scales = scales[changed_rows, group_index]
                scales[changed_rows, group_index] = torch.where(accept, changed_scale.squeeze(1), current_scales)
                mu[changed_rows] = mu.index_select(0, changed_rows) + accept.to(mu.dtype)
                phi[changed_rows] = torch.where(accept, updated_phi, phi.index_select(0, changed_rows))
                old_group_values = reconstruction.index_select(0, changed_rows).index_select(1, group_columns)
                reconstruction[row_index, column_index] = torch.where(
                    accept.unsqueeze(1), group_values, old_group_values
                )
                del old_group_values
            del group_codes, group_scale, current, moved, changed
        selected = active & ((mu > re_solve_high * num_groups) | (mu < re_solve_low * num_groups))
        selected_rows = selected.nonzero(as_tuple=False).squeeze(1)
        has_selected_rows = selected_rows.numel() > 0
        if has_selected_rows:
            new_scales, new_phi = _joint_scale_solve(
                weight.index_select(0, selected_rows),
                codes.index_select(0, selected_rows),
                scales.index_select(0, selected_rows),
                hessian,
                plan,
                zero,
                tolerance=tolerance,
                nsamples=nsamples,
                scale_bound=scale_bound,
            )
            scales[selected_rows] = new_scales
            phi[selected_rows] = new_phi
        active = phi < previous_phi - nsamples * tolerance
        if passes == max_passes or int(active.sum()) < active_fraction * rows:
            break
        if has_selected_rows:
            # Decode with the new scales so a large decrease cannot lose the
            # refitted value through cancellation in a scale-delta update.
            reconstruction[selected_rows] = _dequantize(codes.index_select(0, selected_rows), new_scales, zero, plan)
    return codes, scales, phi, passes


class JointQ(GPTQ):
    """GPTQ refinement that jointly optimizes group scales and integers."""

    needs_module_output = False

    def __init__(
        self,
        module: NamedModule,
        qcfg: Optional[QuantizeConfig] = None,
        region_timer=None,
    ):
        super().__init__(module, qcfg, region_timer=region_timer)
        config = self.qcfg.jointq
        if config is None:
            raise ValueError("JointQ requires `jointq` in the quantization config.")
        if self.qcfg.gptaq is not None or self.qcfg.foem is not None or self.qcfg.rescomp is not None:
            raise ValueError("JointQ cannot be combined with GPTAQ, FOEM or ResComp.")
        if isinstance(self.module, nn.Embedding):
            raise ValueError("JointQ supports linear projections only.")
        if self._tp_pad_cols:
            raise ValueError("JointQ does not support tensor-parallel padded projections.")
        if self.qcfg.static_groups:
            raise ValueError("JointQ does not support `static_groups=True`.")
        if not self.qcfg.sym:
            raise ValueError("JointQ supports symmetric quantization only (`sym=True`).")
        self.jointq_diagnostics = {}

    # ------------------------------------------------------------------
    # configuration helpers
    # ------------------------------------------------------------------
    def _paper_setting(self) -> Tuple[int, int, bool]:
        bits = int(self.qcfg.bits)
        group_size = int(self.qcfg.group_size)
        per_channel = group_size == -1 or group_size >= self.columns
        return bits, group_size, per_channel

    def _resolve_regularization(self) -> float:
        setting = self.qcfg.jointq.regularization
        if not isinstance(setting, str):
            return float(setting)
        bits, group_size, _ = self._paper_setting()
        roles = self._named_module.state.get("projection_roles") if self._named_module is not None else None
        return paper_regularization(bits, group_size, self.columns, self.name, roles=roles)

    def _retry_enabled(self, regularization: float) -> bool:
        config = self.qcfg.jointq
        if regularization != 0.0:
            return False
        if config.adaptive_retry is not None:
            return bool(config.adaptive_retry)
        # The paper retries every layer assigned ``lambda == 0`` and disables
        # the retry for its 2-bit setting.
        bits, _, _ = self._paper_setting()
        return bits >= 3

    @staticmethod
    def _work_dtype(config, device: torch.device) -> torch.dtype:
        if config.dtype == "float32":
            return torch.float32
        # Allocation alone does not prove that the device implements FP64
        # linear algebra, so probe the operation the solver actually calls.
        try:
            probe = torch.eye(2, dtype=torch.float64, device=device)
            torch.linalg.solve_ex(probe, probe, check_errors=True)
        except (RuntimeError, TypeError) as exc:
            if _is_memory_allocation_failure(exc):
                raise
            log.warn(
                "Quantization: JointQ -> float64 linear algebra is unavailable on `%s`; using float32.",
                device,
            )
            return torch.float32
        return torch.float64

    # ------------------------------------------------------------------
    # orchestration
    # ------------------------------------------------------------------
    @torch.inference_mode()
    def quantize(self, blocksize: int = 128):
        config = self.qcfg.jointq
        start = time.time()
        self.jointq_diagnostics.clear()
        if self.nsamples == 0 or should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples):
            return super().quantize(blocksize=blocksize)

        target_device = getattr(self.module, "target_device", None)
        hessian = self.finalize_hessian(target_device=target_device)
        dead_columns = hessian.diagonal() == 0 if hessian is not None else None
        if dead_columns is None or bool(dead_columns.all()):
            strategy = resolve_fallback_strategy(self.fallback)
            log.warn(
                "Quantization: Module `%s` -> JointQ has no usable Hessian; using `%s` fallback quantization.",
                self.name,
                strategy.value,
            )
            return self._fallback_quantize(strategy, blocksize)

        weight = (
            self.clone_module(device=hessian.device)
            if self.module_copy is None
            else safe_move_to(self.module_copy, hessian.device)
        )
        self.module_copy = None
        weight.masked_fill_(dead_columns.unsqueeze(0), 0.0)
        regularization = self._resolve_regularization()
        solver_device = hessian.device if config.device == "auto" else torch.device(config.device)
        work_dtype = self._work_dtype(config, solver_device)
        result = self._run(weight, hessian, regularization, blocksize, solver_device, work_dtype)
        if self._retry_enabled(regularization):
            relative_error = self._relative_weight_error(result[0], weight)
            self.jointq_diagnostics["relative_error"] = relative_error
            if relative_error >= config.retry_ratio:
                log.info(
                    "Quantization: Module `%s` -> JointQ retry with regularization %s (relative weight error %.4f).",
                    self.name,
                    config.retry_regularization,
                    relative_error,
                )
                result = self._run(weight, hessian, config.retry_regularization, blocksize, solver_device, work_dtype)
                self.jointq_diagnostics["retried"] = True

        quantized, scales, zeros, g_idx, damp, nsamples = result
        # The capture already holds 2 X^T X / n. Keep the reported loss in
        # per-token squared output-error units.
        with native_correction_precision(hessian.device):
            phi = _row_objectives(weight, quantized, hessian, reconstruction_dtype=torch.float32)
        avg_loss = 0.5 * phi.sum().item()
        self.jointq_diagnostics.update(dead_columns=int(dead_columns.sum()), avg_loss=avg_loss)

        # Keep the canonical [out, in] layout through the solve and retry.
        # Restore the source layout when handing weights back for replay.
        quantized = self._narrow_reconstruction(quantized)
        quantized = safe_move_to(quantized, self.module.weight.device)
        scales = safe_move_to(scales, hessian.device)
        zeros = safe_move_to(zeros, hessian.device)
        g_idx = safe_move_to(g_idx, hessian.device)
        return quantized, scales, zeros, g_idx, time.time() - start, avg_loss, damp, nsamples

    def _run(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        regularization: float,
        blocksize: int,
        solver_device: torch.device,
        work_dtype: torch.dtype,
    ):
        # GPTQ mutates its Hessian and weight during the warm start. Keep
        # the captured Hessian and reference weight for the solve and retry.
        try:
            self.H = self._regularized_hessian(hessian, regularization, torch.float32)
            self.module_copy = weight.clone()
            with native_correction_precision(hessian.device):
                candidate = super().quantize(blocksize=blocksize)
        finally:
            self.H = None
            self.module_copy = None

        solver_hessian = self._regularized_hessian(hessian, regularization, work_dtype, device=solver_device)
        # The paper's search and damping tolerances are in unnormalized
        # Hessian units. The warm start above uses GPTQ's normalized units.
        solver_hessian.mul_(self.nsamples / 2.0)
        solver_weight = safe_move_to(weight, solver_device, dtype=work_dtype)
        # The refinement releases the GPTQ reconstruction as soon as it has
        # recovered the warm-start codes, so hand it an owned list.
        candidate = list(candidate)
        # An explicit FP32 solver (including an FP64 fallback) still needs
        # the same quadratic objective when called under model autocast.
        with native_correction_precision(hessian.device, solver_device):
            quantized, scales, zeros, g_idx, damp, nsamples = self._refine(
                solver_weight, solver_hessian, candidate, regularization
            )
        return safe_move_to(quantized, hessian.device), scales, zeros, g_idx, damp, nsamples

    def _regularized_hessian(
        self,
        hessian: torch.Tensor,
        regularization: float,
        dtype: torch.dtype,
        *,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        result = safe_move_to(hessian, device or hessian.device, dtype=dtype, copy=True)
        if regularization > 0.0:
            diagonal = result.diagonal()
            mean = diagonal.mean()
            if float(mean) > 0.0:
                rho = (diagonal / mean).clamp_min(0.0).pow(self.qcfg.jointq.eta)
                # Converting H + n * lambda * R to GPTQ's 2/n units
                # yields H_gptq + 2 * lambda * R.
                diagonal.add_(rho, alpha=2.0 * regularization)
        return result

    def _refine(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        candidate,
        regularization: float,
    ):
        config = self.qcfg.jointq
        reconstruction_gptq, scales_gptq, zeros, g_idx, _, _, damp, nsamples = candidate
        if isinstance(candidate, list):
            candidate.clear()
        bits = int(self.qcfg.bits)
        max_code = (1 << bits) - 1
        zero = float(1 << (bits - 1))
        device = weight.device
        zeros = safe_move_to(zeros, device)
        if not torch.allclose(zeros, torch.full_like(zeros, zero)):
            raise ValueError("JointQ requires the symmetric fixed zero point.")

        if isinstance(self.module, Conv1D):
            reconstruction_gptq = reconstruction_gptq.T
        reconstruction_gptq = safe_move_to(reconstruction_gptq.reshape(weight.shape), device)
        g_idx = safe_move_to(g_idx, device)
        num_groups = int(scales_gptq.shape[1])
        plan = _build_group_plan(g_idx, num_groups)
        work_dtype = hessian.dtype

        # The packer rebuilds the integers from the returned FP32 scales and
        # only then casts them to FP16 for the checkpoint, so the warm start
        # keeps GPTQ's computed scales and merely verifies that they can be
        # stored.
        stored_gptq = safe_move_to(scales_gptq, device, dtype=torch.float32)
        del scales_gptq
        gptq_stored_fp16 = stored_gptq.to(torch.float16)
        if (
            not bool(torch.isfinite(stored_gptq).all())
            or bool((stored_gptq <= 0).any())
            or not bool(torch.isfinite(gptq_stored_fp16).all())
            or bool(((gptq_stored_fp16 == 0) & (stored_gptq != 0)).any())
        ):
            raise ValueError(
                f"JointQ: module `{self.name}` returned GPTQ scales that are not "
                "finite and strictly positive in the FP16 checkpoint layout."
            )
        codes_gptq = _codes_from_reconstruction(reconstruction_gptq, stored_gptq, zero, plan, max_code)
        del reconstruction_gptq

        tolerance = float(config.tolerance)
        iteration_cap = int(config.max_iterations_per_group) if config.max_iterations_per_group else 10 * plan.size
        scale_bound = _FP16_MAX / zero

        codes_clip, scales_clip = _clip_candidate(
            weight,
            hessian,
            plan,
            zero,
            max_code,
            tolerance=tolerance,
            stall_fraction=float(config.inner_stall_fraction),
            iteration_cap=iteration_cap,
        )
        scales_gptq, phi_gptq = _joint_scale_solve(
            weight,
            codes_gptq,
            stored_gptq.to(dtype=work_dtype),
            hessian,
            plan,
            zero,
            tolerance=tolerance,
            nsamples=nsamples,
            scale_bound=scale_bound,
        )
        scales_clip, phi_clip = _joint_scale_solve(
            weight,
            codes_clip,
            scales_clip,
            hessian,
            plan,
            zero,
            tolerance=tolerance,
            nsamples=nsamples,
            scale_bound=scale_bound,
        )
        # Prefer the clipping candidate on ties, as the paper does.
        choose_clip = phi_clip <= phi_gptq
        torch.where(choose_clip.unsqueeze(1), codes_clip, codes_gptq, out=codes_clip)
        codes = codes_clip
        scales = torch.where(choose_clip.unsqueeze(1), scales_clip, scales_gptq)

        codes, scales, _, passes = _local_search(
            weight,
            hessian,
            codes,
            scales,
            plan,
            zero,
            max_code,
            tolerance=tolerance,
            stall_fraction=float(config.inner_stall_fraction),
            active_fraction=float(config.outer_active_fraction),
            re_solve_low=float(config.re_solve_low),
            re_solve_high=float(config.re_solve_high),
            iteration_cap=iteration_cap,
            max_passes=int(config.max_passes),
            nsamples=nsamples,
            scale_bound=scale_bound,
        )

        codes, final_scales = self._finalize_storage(
            codes,
            scales,
            codes_gptq,
            stored_gptq,
            plan,
            zero,
            bound_for_fp16=self.module.weight.dtype == torch.float16,
        )

        quantized = torch.empty(codes.shape, dtype=self.module.weight.dtype, device=codes.device)
        for start in range(0, codes.shape[0], _SCRATCH_ROWS):
            stop = min(start + _SCRATCH_ROWS, codes.shape[0])
            quantized[start:stop] = _dequantize(codes[start:stop], final_scales[start:stop], zero, plan).to(
                self.module.weight.dtype
            )
        if not bool(torch.isfinite(quantized).all()):
            raise ValueError(
                f"JointQ: module `{self.name}` produced a reconstruction that is not "
                f"finite in `{self.module.weight.dtype}`."
            )
        self.jointq_diagnostics.update(
            regularization=float(regularization),
            passes=passes,
            candidate="clip" if bool(choose_clip.any()) else "gptq",
            clip_rows=int(choose_clip.sum()),
        )
        return quantized, final_scales, zeros, g_idx, damp, nsamples

    @staticmethod
    def _finalize_storage(
        codes: torch.Tensor,
        scales: torch.Tensor,
        fallback_codes: torch.Tensor,
        fallback_scales: torch.Tensor,
        plan: _GroupPlan,
        zero: float,
        *,
        bound_for_fp16: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Use a single FP16 scale grid for replay and packing."""

        stored = scales.float().half()
        zero_scale = scales == 0
        bad = ~torch.isfinite(scales) | (scales < 0) | ~torch.isfinite(stored) | ((stored == 0) & ~zero_scale)
        has_bad = bool(bad.any())
        has_zero_scale = bool(zero_scale.any())
        if has_bad:
            fallback = fallback_scales.float()
            fallback_stored = fallback.half()
            fallback_valid = (
                torch.isfinite(fallback) & (fallback > 0) & torch.isfinite(fallback_stored) & (fallback_stored > 0)
            )
            if not bool(fallback_valid.all()):
                raise ValueError(
                    "JointQ: fallback scales must be finite, strictly positive, and representable in FP16."
                )
            stored = torch.where(bad, fallback_stored, stored)
        if has_zero_scale:
            stored.masked_fill_(zero_scale, _STORAGE_FLOOR)
        if has_bad or has_zero_scale:
            out_codes = torch.empty(codes.shape, dtype=codes.dtype, device=codes.device)
            for start in range(0, codes.shape[0], _SCRATCH_ROWS):
                stop = min(start + _SCRATCH_ROWS, codes.shape[0])
                chunk = codes[start:stop]
                if has_bad:
                    chunk = torch.where(
                        plan.expand(bad[start:stop]),
                        fallback_codes[start:stop],
                        chunk,
                    )
                if has_zero_scale:
                    chunk = chunk.masked_fill(plan.expand(zero_scale[start:stop]), int(zero))
                out_codes[start:stop] = chunk
            codes = out_codes

        if bound_for_fp16 and bool((stored > _FP16_MAX / zero).any()):
            for group_index, group_columns in enumerate(plan.columns):
                centered = codes.index_select(1, group_columns) - int(zero)
                peak_code = centered.abs().amax(dim=1).clamp_min(1)
                limit = _FP16_MAX / peak_code.float()
                rounded_limit = limit.half()
                # Round the bound down if the nearest stored scale would
                # make a selected code exceed the source dtype's finite range.
                bound = torch.where(
                    rounded_limit.float() > limit,
                    torch.nextafter(rounded_limit, torch.zeros_like(rounded_limit)),
                    rounded_limit,
                )
                stored[:, group_index].clamp_(max=bound)
        return codes, stored.float()

    @staticmethod
    def _relative_weight_error(quantized: torch.Tensor, weight: torch.Tensor) -> float:
        # The ratio is invariant to a common scale. Normalize before squaring
        # so small weights retain their relative error in FP32.
        dtype = torch.float32
        if not (weight.is_contiguous() and quantized.is_contiguous()):
            # Preserve the full-plane layout and reduction order for unusual
            # non-contiguous views.
            weight_f = weight.float()
            peak = weight_f.abs().amax()
            zero_peak = peak == 0
            safe_peak = torch.where(zero_peak, torch.ones_like(peak), peak)
            difference = quantized.float() - weight_f
            numerator = difference.div_(safe_peak).square_().sum()
            denominator = (weight_f / safe_peak).square_().sum()
            ratio = torch.where(zero_peak, torch.zeros_like(numerator), numerator / denominator)
            return float(ratio.item())
        peak = torch.zeros((), dtype=dtype, device=weight.device)
        for start in range(0, weight.shape[0], _SCRATCH_ROWS):
            stop = min(start + _SCRATCH_ROWS, weight.shape[0])
            chunk_peak = weight[start:stop].to(dtype).abs().amax()
            peak = torch.maximum(peak, chunk_peak)
        zero_peak = peak == 0
        safe_peak = torch.where(zero_peak, torch.ones_like(peak), peak)
        terms = torch.empty_like(weight, dtype=dtype)
        for start in range(0, weight.shape[0], _SCRATCH_ROWS):
            stop = min(start + _SCRATCH_ROWS, weight.shape[0])
            difference = quantized[start:stop].to(dtype) - weight[start:stop].to(dtype)
            terms[start:stop] = difference.div_(safe_peak).square_()
        numerator = terms.sum()
        for start in range(0, weight.shape[0], _SCRATCH_ROWS):
            stop = min(start + _SCRATCH_ROWS, weight.shape[0])
            terms[start:stop] = (weight[start:stop].to(dtype) / safe_peak).square_()
        denominator = terms.sum()
        ratio = torch.where(zero_peak, torch.zeros_like(numerator), numerator / denominator)
        return float(ratio.item())
