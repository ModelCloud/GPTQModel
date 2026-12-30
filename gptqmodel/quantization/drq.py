# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Distributionally robust integer-code refinement (DRQ).

This module implements the offline refinement stage described in
arXiv:2610.11226v1.  It changes only integer codes on an existing fixed
quantization grid; scales, zero points, grouping and checkpoint formats are
owned by the base quantizer.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from functools import wraps
from threading import Lock
from typing import Dict, Optional, Sequence, Tuple

import torch

from ..utils.deterministic_order import deterministic_topk


_CHUNK_BYTES = 8 * 1024 * 1024
_UPDATE_CHUNK_BYTES = 8 * 1024 * 1024


def _row_chunk_size(rows: int, columns: int, itemsize: int) -> int:
    """Bound a row-chunk plane by ``_CHUNK_BYTES`` bytes."""

    per_row = max(1, int(columns) * max(1, int(itemsize)))
    return max(1, min(max(1, int(rows)), _CHUNK_BYTES // per_row))


@dataclass
class DRQResult:
    """Refined codes and decoded weights for one linear layer."""

    codes: torch.Tensor
    weight: torch.Tensor
    diagnostics: Dict[str, object]


def _row_priority(indices: torch.Tensor, seed: int) -> torch.Tensor:
    """Stable pseudo-random priority for a calibration row index."""

    mask = (1 << 63) - 1
    x = indices.to(torch.int64).clone()
    # SplitMix64 constants are wider than a signed int64; masking each constant
    # keeps the tensor arithmetic in range.  Masking after multiplication
    # recovers the low 63 bits of the wrapped product.
    seed_term = (int(seed) * (0x9E3779B97F4A7C15 & mask)) & mask
    x = (x + seed_term) & mask
    x = torch.bitwise_xor(x, x >> 30)
    x = (x * (0xBF58476D1CE4E5B9 & mask)) & mask
    x = torch.bitwise_xor(x, x >> 27)
    x = (x * (0x94D049BB133111EB & mask)) & mask
    x = torch.bitwise_xor(x, x >> 31)
    return x


class DRQCapture:
    """Bounded deterministic row reservoir for one module.

    The reservoir keeps at most ``capacity`` calibration rows.  Selection is
    based on a deterministic priority derived from the configured seed and
    each row's batch and position. Untagged rows use stream order.
    """

    def __init__(
        self,
        columns: int,
        *,
        capacity: int,
        seed: int = 42,
    ) -> None:
        if columns <= 0:
            raise ValueError("DRQCapture: columns must be positive.")
        if capacity <= 0:
            raise ValueError("DRQCapture: capacity must be positive.")
        self.columns = int(columns)
        self.capacity = int(capacity)
        self.seed = int(seed)
        self.rows: Optional[torch.Tensor] = None
        self.priorities: Optional[torch.Tensor] = None
        self.next_index = 0
        self._batch_offsets: Dict[int, int] = {}
        self._lock = Lock()

    def add(self, rows: Optional[torch.Tensor], *, batch_index: Optional[int] = None) -> None:
        if rows is None:
            return
        if rows.ndim == 0:
            raise ValueError("DRQCapture: rows must have at least one dimension.")
        rows = rows.detach().reshape(-1, rows.shape[-1])
        if rows.shape[0] == 0:
            return
        if rows.shape[1] != self.columns:
            raise ValueError(f"DRQCapture: expected {self.columns} columns, got {rows.shape[1]}.")
        count = rows.shape[0]
        storage_dtype = torch.float64 if rows.dtype == torch.float64 else torch.float32
        with self._lock:
            if batch_index is None or batch_index < 0:
                start = self.next_index
            else:
                offset = self._batch_offsets.get(batch_index, 0)
                start = (batch_index << 32) + offset
            indices = torch.arange(start, start + count, device="cpu", dtype=torch.int64)
            priorities = _row_priority(indices, self.seed)
            existing_rows = self.rows
            existing_count = 0 if existing_rows is None else existing_rows.shape[0]
            if existing_rows is None:
                combined_priorities = priorities
            else:
                combined_priorities = torch.cat((self.priorities, priorities))
            if combined_priorities.numel() > self.capacity:
                keep = torch.argsort(combined_priorities, stable=True)[: self.capacity]
            else:
                keep = None

            if keep is None:
                # Every incoming row survives; copy them before the caller can
                # reuse its input storage.
                new_rows = rows.to(device="cpu", dtype=storage_dtype, copy=True)
                selected_rows = new_rows if existing_rows is None else torch.cat((existing_rows, new_rows), dim=0)
                selected_priorities = combined_priorities
            else:
                is_new = keep >= existing_count
                # Preserve the promotion from concatenating both batches
                # before selection, even if one batch has no surviving rows.
                selected_dtype = (
                    storage_dtype if existing_rows is None else torch.promote_types(existing_rows.dtype, storage_dtype)
                )
                selected_rows = torch.empty((keep.numel(), self.columns), dtype=selected_dtype, device="cpu")
                if is_new.any():
                    new_positions = keep[is_new] - existing_count
                    selected_rows[is_new] = (
                        rows.index_select(0, new_positions.to(rows.device))
                        .to(device="cpu", dtype=storage_dtype)
                        .to(dtype=selected_dtype)
                    )
                if existing_rows is not None and not is_new.all():
                    old_positions = keep[~is_new]
                    selected_rows[~is_new] = existing_rows.index_select(0, old_positions).to(dtype=selected_dtype)
                selected_priorities = combined_priorities.index_select(0, keep)

            self.rows = selected_rows
            self.priorities = selected_priorities
            if batch_index is None or batch_index < 0:
                self.next_index += count
            else:
                self._batch_offsets[batch_index] = offset + count

    def finalize(self) -> Optional[torch.Tensor]:
        """Return the selected rows in deterministic priority order."""

        with self._lock:
            if self.rows is None:
                return None
            order = torch.argsort(self.priorities, stable=True)
            return self.rows.index_select(0, order)

    def release(self) -> None:
        with self._lock:
            self.rows = None
            self.priorities = None
            self.next_index = 0
            self._batch_offsets.clear()


def _split_rows(
    rows: Optional[torch.Tensor],
    *,
    search_size: int,
    check_size: int,
    seed: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if rows is None or rows.shape[0] == 0:
        return None, None, None
    rows = rows.detach()
    count = rows.shape[0]
    if count < 3:
        return rows[:search_size], None, None

    capacity = search_size + 2 * check_size
    if count > capacity:
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        order = torch.randperm(count, generator=generator, device="cpu")[:capacity].to(rows.device)
        rows = rows.index_select(0, order)
        count = capacity
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    order = torch.randperm(count, generator=generator, device="cpu").to(rows.device)
    rows = rows.index_select(0, order)
    # Keep the sparse-data quarter split when it fits the search budget.
    # Give the checks more rows if needed to respect that budget.
    check_count = min(
        check_size,
        (count - 1) // 2,
        max(1, count // 4, (count - search_size + 1) // 2),
    )
    search_count = min(search_size, count - 2 * check_count)
    return (
        rows[:search_count].contiguous(),
        rows[search_count : search_count + check_count].contiguous(),
        rows[search_count + check_count : search_count + 2 * check_count].contiguous(),
    )


def _group_index(
    columns: int,
    group_size: int,
    g_idx: Optional[torch.Tensor],
    groups: int,
    device: torch.device,
) -> torch.Tensor:
    if g_idx is not None:
        if g_idx.numel() != columns:
            raise ValueError(f"DRQ: g_idx must have {columns} entries, got {g_idx.numel()}.")
        index = g_idx.detach().to(device=device, dtype=torch.long).reshape(-1)
    else:
        effective = columns if group_size <= 0 else min(int(group_size), columns)
        index = torch.arange(columns, device=device, dtype=torch.long) // effective
    if index.numel() and (int(index.min()) < 0 or int(index.max()) >= groups):
        raise ValueError(
            f"DRQ: group indices must be in [0, {groups - 1}], got [{int(index.min())}, {int(index.max())}]."
        )
    return index


def _projection_loss(
    errors: torch.Tensor,
    rows: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return the layer loss and the row-projection matrix when rows exist."""

    if rows is None:
        return errors.square().sum(), None
    projection = errors @ rows.to(device=errors.device, dtype=errors.dtype).T
    loss = projection.square().sum() / rows.shape[0]
    return loss, projection


def _sparse_delta_loss(
    errors: torch.Tensor,
    projection: Optional[torch.Tensor],
    rows: Optional[torch.Tensor],
    row_index: torch.Tensor,
    col1: torch.Tensor,
    delta1: torch.Tensor,
    col2: torch.Tensor,
    delta2: torch.Tensor,
) -> torch.Tensor:
    """Change in reconstruction loss for one sparse row update."""

    if rows is None:
        flat = errors.reshape(-1)
        cols = errors.shape[1]
        e1 = flat[row_index * cols + col1]
        term = 2.0 * e1 * delta1 + delta1.square()
        valid2 = col2 >= 0
        if bool(valid2.any()):
            safe_col2 = torch.where(valid2, col2, torch.zeros_like(col2))
            e2 = flat[row_index * cols + safe_col2]
            term = term + torch.where(
                valid2,
                2.0 * e2 * delta2 + delta2.square(),
                0.0,
            )
        return term.sum()

    rows = rows.to(device=errors.device, dtype=errors.dtype)
    n = rows.shape[0]
    dp = rows[:, col1].T  # [k, n]
    dp.mul_(delta1.unsqueeze(-1))
    valid2 = col2 >= 0
    if bool(valid2.any()):
        safe_col2 = torch.where(valid2, col2, torch.zeros_like(col2))
        second = rows[:, safe_col2].T
        second.mul_(delta2.unsqueeze(-1))
        dp.add_(second)
    current = projection.index_select(0, row_index)
    term = dp.square()
    term.add_(current.mul(dp).mul_(2.0))
    return term.sum() / n


def _update_projection(
    projection: torch.Tensor,
    rows: torch.Tensor,
    selected: torch.Tensor,
    col1: torch.Tensor,
    delta1: torch.Tensor,
    col2: torch.Tensor,
    delta2: torch.Tensor,
) -> None:
    """Update ``E @ rows.T`` in place after one accepted sparse row update."""

    rows_w = rows.to(device=projection.device, dtype=projection.dtype)
    n = rows_w.shape[0]
    budget_rows = max(
        1,
        _UPDATE_CHUNK_BYTES // max(1, n * rows_w.element_size() * 2),
    )
    chunk_rows = max(1, min(selected.numel(), budget_rows))
    for start in range(0, selected.numel(), chunk_rows):
        stop = min(start + chunk_rows, selected.numel())
        row_chunk = selected[start:stop]
        c1 = col1[start:stop]
        c2 = col2[start:stop]
        d1 = delta1[start:stop]
        d2 = delta2[start:stop]
        dp = rows_w[:, c1].T
        dp.mul_(d1.unsqueeze(-1))
        valid2 = c2 >= 0
        if bool(valid2.any()):
            safe_c2 = torch.where(valid2, c2, torch.zeros_like(c2))
            second = rows_w[:, safe_c2].T
            second.mul_(d2.unsqueeze(-1))
            dp.add_(second)
        projection.index_add_(0, row_chunk, dp)


def _exceeds_tolerance(candidate: float, initial: float, tolerance: float) -> bool:
    """Whether a candidate loss exceeds ``(1 + tolerance) * initial``."""

    if initial == 0.0:
        return candidate != 0.0
    limit = (1.0 + float(tolerance)) * initial
    return candidate > limit + 1e-12 * abs(initial)


def _right_singular_from_subspace(
    basis_rows: torch.Tensor, cols: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """Pick the first coordinate basis projected onto a singular subspace."""

    del cols, device
    column_energy = basis_rows.square().sum(dim=0)
    threshold = 1e-12 if dtype == torch.float64 else 1e-6
    nonzero = torch.nonzero(column_energy > threshold, as_tuple=False)
    if nonzero.numel() == 0:
        return basis_rows[0]
    index = int(nonzero[0, 0])
    projected = basis_rows.T @ basis_rows[:, index]
    norm = projected.norm()
    if float(norm) <= threshold:
        return basis_rows[0]
    return projected / norm


def _lanczos_top_eigenpair(
    matrix: torch.Tensor,
    start: torch.Tensor,
    steps: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Approximate the largest eigenpair of ``matrix.T @ matrix``."""

    cols = matrix.shape[1]
    dtype = matrix.dtype
    device = matrix.device
    steps = max(1, min(int(steps), cols))
    basis = torch.empty((cols, steps), dtype=dtype, device=device)
    vector = start / start.norm().clamp_min(1e-30)
    basis[:, 0] = vector
    alpha = torch.zeros(steps, dtype=dtype, device=device)
    beta = torch.zeros(steps, dtype=dtype, device=device)
    previous = None
    previous_beta = 0.0
    tolerance = 1e-12 if dtype == torch.float64 else 1e-6
    count = steps
    for index in range(steps):
        residual = matrix.T @ (matrix @ vector)
        coefficient = torch.dot(vector, residual)
        alpha[index] = coefficient
        residual = residual - coefficient * vector
        if previous is not None:
            residual = residual - previous_beta * previous
        subspace = basis[:, : index + 1]
        residual = residual - subspace @ (subspace.T @ residual)
        residual = residual - subspace @ (subspace.T @ residual)
        next_beta = residual.norm()
        if float(next_beta) <= tolerance * abs(float(coefficient)):
            count = index + 1
            break
        beta[index] = next_beta
        if index + 1 >= steps:
            count = steps
            break
        previous = vector
        previous_beta = next_beta
        vector = residual / next_beta
        basis[:, index + 1] = vector

    tridiagonal = torch.diag(alpha[:count])
    if count > 1:
        off_diagonal = beta[: count - 1]
        tridiagonal = tridiagonal + torch.diag(off_diagonal, 1)
        tridiagonal = tridiagonal + torch.diag(off_diagonal, -1)
    eigenvalues, eigenvectors = torch.linalg.eigh(tridiagonal)
    top_value = eigenvalues[-1]
    eps = torch.finfo(dtype).eps
    eigenvalue_tolerance = abs(float(top_value)) * eps * count * 8.0
    selected = eigenvalues >= top_value - eigenvalue_tolerance
    ritz_vectors = basis[:, :count] @ eigenvectors[:, selected]
    right = _right_singular_from_subspace(ritz_vectors.T, cols, dtype, device)
    return top_value, right


def _max_singular(
    matrix: torch.Tensor,
    *,
    exact_limit: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(sigma_max^2, right_singular_vector)`` for ``matrix``.

    Small layers use an exact SVD with a deterministic repeated-singular-value
    tie break.  Large layers use deterministic Lanczos iteration from several
    fixed starts, including a nonzero row of the matrix; the paper permits
    numerical estimates of the worst-case direction.
    """

    rows, cols = matrix.shape
    dtype = matrix.dtype
    device = matrix.device
    eps = torch.finfo(dtype).eps

    if min(rows, cols) <= exact_limit or rows * cols <= exact_limit * exact_limit:
        # Some CPU LAPACK builds abort in DLASCL on rank-deficient
        # matrices with repeated rows. A run of n copies of r contributes
        # n * r.T @ r to the Gram matrix, so one sqrt(n) * r preserves
        # the singular values of interest and their right subspace.
        if device.type == "cpu" and rows > 1:
            distinct, counts = torch.unique_consecutive(matrix, dim=0, return_counts=True)
            if distinct.size(0) < rows:
                distinct.mul_(counts.to(dtype).sqrt().unsqueeze(1))
                matrix = distinct
            del distinct, counts
        _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
        del _
        sigma_max = singular[0]
        if float(sigma_max) == 0.0:
            vector = torch.zeros(cols, dtype=dtype, device=device)
            vector[0] = 1.0
            return sigma_max.square(), vector
        tolerance = float(sigma_max) * eps * max(rows, cols) * 8.0
        degenerate = singular >= sigma_max - tolerance
        right = _right_singular_from_subspace(vh[degenerate], cols, dtype, device)
        return sigma_max.square(), right

    starts = []
    # A nonzero row of the matrix is a right-space vector, so a rank-one
    # matrix is found even when a fixed random start is orthogonal to its range.
    row_norms = torch.empty(rows, dtype=dtype, device=device)
    norm_chunk = _row_chunk_size(rows, cols, matrix.element_size())
    for start in range(0, rows, norm_chunk):
        stop = min(start + norm_chunk, rows)
        row_norms[start:stop] = matrix[start:stop].abs().sum(dim=1)
    nonzero_rows = torch.nonzero(row_norms > 0, as_tuple=False)
    if nonzero_rows.numel():
        row_index = int(nonzero_rows[0, 0])
        row = matrix[row_index]
        row_norm = row.norm()
        if float(row_norm) > 0.0:
            starts.append(row / row_norm)
    generator = torch.Generator(device="cpu").manual_seed(0x445251)
    random_start = torch.randn(cols, generator=generator, device="cpu", dtype=torch.float32)
    random_start = random_start.to(device=device, dtype=dtype)
    random_norm = random_start.norm()
    if float(random_norm) > 0.0:
        starts.append(random_start / random_norm)
    if not starts:
        best_vector = torch.zeros(cols, dtype=dtype, device=device)
        best_vector[0] = 1.0
        return torch.zeros((), dtype=dtype, device=device), best_vector

    best_sigma = None
    best_vector = None
    steps = min(48, cols)
    for start in starts:
        sigma, vector = _lanczos_top_eigenpair(matrix, start, steps)
        if best_sigma is None or float(sigma) > float(best_sigma):
            best_sigma = sigma
            best_vector = vector
    if best_sigma is None:
        best_sigma = torch.zeros((), dtype=dtype, device=device)
        best_vector = torch.zeros(cols, dtype=dtype, device=device)
        best_vector[0] = 1.0
    return best_sigma, best_vector


def _fill_covariance(
    matrix: torch.Tensor,
    search_rows: Optional[torch.Tensor],
    beta: float,
    jitter: float = 0.0,
) -> None:
    """Fill ``matrix`` with ``(1 - beta) H + beta I`` plus optional jitter."""

    if search_rows is not None:
        torch.mm(search_rows.T, search_rows, out=matrix)
        matrix.div_(search_rows.shape[0])
        matrix.mul_(1.0 - beta)
        diagonal = matrix.diagonal()
        diagonal.add_(beta)
        if jitter != 0.0:
            diagonal.add_(jitter)
    else:
        matrix.zero_()
        diagonal = matrix.diagonal()
        diagonal.fill_(beta)
        diagonal.add_(1.0 - beta)
        if jitter != 0.0:
            diagonal.add_(jitter)


def _safe_cholesky_inplace(matrix: torch.Tensor, fill) -> float:
    """Cholesky-factorize ``matrix`` in place, retrying with diagonal jitter."""

    try:
        torch.linalg.cholesky(matrix, out=matrix)
        return 0.0
    except RuntimeError as exc:
        fill(matrix, 0.0)
        diag = matrix.diagonal()
        scale = float(diag.abs().max()) if diag.numel() else 1.0
        jitter = max(scale, 1.0) * float(torch.finfo(matrix.dtype).eps)
        for _ in range(8):
            fill(matrix, jitter)
            try:
                torch.linalg.cholesky(matrix, out=matrix)
                return jitter
            except RuntimeError:
                jitter *= 10.0
        raise ValueError("DRQ: C is not numerically positive definite.") from exc


def _choose_row_updates(
    errors: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_map: torch.Tensor,
    a_mat: torch.Tensor,
    max_code: int,
    shortlist: int,
    code_lo: Optional[torch.Tensor] = None,
    code_hi: Optional[torch.Tensor] = None,
    chunk_rows: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the best single/pair update for each row.

    Returns ``(score, col1, col2, new1, new2)`` with ``col2 == -1`` for a
    single-code update.  Rows without a negative update have ``score >= 0``.
    """

    rows, cols = errors.shape
    code_count = max_code + 1
    k = min(int(shortlist), cols * code_count)
    diag = torch.diagonal(a_mat)
    all_scores = []
    all_col1 = []
    all_col2 = []
    all_new1 = []
    all_new2 = []
    codes_flat = torch.arange(code_count, device=errors.device, dtype=codes.dtype)
    budget_rows = max(
        1,
        _UPDATE_CHUNK_BYTES // max(1, cols * code_count * errors.element_size()),
    )
    chunk_rows = max(1, min(int(chunk_rows), rows, budget_rows))
    ea_block_rows = max(
        chunk_rows,
        _UPDATE_CHUNK_BYTES // max(1, cols * errors.element_size()),
    )

    def process_chunk(start: int, stop: int, ea_chunk: torch.Tensor) -> None:
        s_chunk = scales[start:stop].index_select(1, group_map)
        c_chunk = codes[start:stop]
        lo_chunk = None if code_lo is None else code_lo[start:stop].index_select(1, group_map)
        hi_chunk = None if code_hi is None else code_hi[start:stop].index_select(1, group_map)
        count = stop - start

        delta = s_chunk.unsqueeze(-1) * (codes_flat.view(1, 1, -1) - c_chunk.unsqueeze(-1))
        scores = delta.square()
        scores.mul_(diag.view(1, -1, 1))
        delta.mul_(ea_chunk.unsqueeze(-1))
        delta.mul_(2.0)
        scores.add_(delta)
        del delta
        scores.masked_fill_(
            codes_flat.view(1, 1, -1) == c_chunk.unsqueeze(-1),
            float("inf"),
        )
        if lo_chunk is not None or hi_chunk is not None:
            code_view = codes_flat.view(1, 1, -1)
            allowed = None
            if lo_chunk is not None:
                allowed = code_view >= lo_chunk.unsqueeze(-1)
            if hi_chunk is not None:
                upper = code_view <= hi_chunk.unsqueeze(-1)
                allowed = upper if allowed is None else (allowed & upper)
            allowed.logical_not_()
            scores.masked_fill_(allowed, float("inf"))
        flat = scores.reshape(count, cols * code_count)
        if flat.dtype == torch.float32:
            top_scores, top_index = deterministic_topk(flat, k, dim=-1, largest=False, prefer_direct=True)
        else:
            order = torch.argsort(flat, dim=-1, stable=True)[:, :k]
            top_index = order
            top_scores = flat.gather(1, top_index)
        top_col = top_index // code_count
        top_new = top_index % code_count
        top_delta = s_chunk.gather(1, top_col) * (top_new - c_chunk.gather(1, top_col)).to(s_chunk.dtype)

        col_a = top_col.unsqueeze(2).expand(count, k, k)
        col_b = top_col.unsqueeze(1).expand(count, k, k)
        pair_scores = (
            top_scores.unsqueeze(2)
            + top_scores.unsqueeze(1)
            + 2.0 * top_delta.unsqueeze(2) * top_delta.unsqueeze(1) * a_mat[col_a, col_b]
        )
        pair_scores = pair_scores.masked_fill(col_a == col_b, float("inf"))

        candidate_scores = torch.cat((top_scores, pair_scores.reshape(count, k * k)), dim=1)
        best_index = torch.argsort(candidate_scores, dim=1, stable=True)[:, 0]
        best_score = candidate_scores.gather(1, best_index.unsqueeze(1)).squeeze(1)

        single_col1 = top_col
        single_col2 = torch.full_like(top_col, -1)
        single_new1 = top_new
        single_new2 = torch.full_like(top_new, -1)

        pair_col1 = col_a.reshape(count, k * k)
        pair_col2 = col_b.reshape(count, k * k)
        pair_new1 = top_new.unsqueeze(2).expand(count, k, k).reshape(count, k * k)
        pair_new2 = top_new.unsqueeze(1).expand(count, k, k).reshape(count, k * k)

        cand_col1 = torch.cat((single_col1, pair_col1), dim=1)
        cand_col2 = torch.cat((single_col2, pair_col2), dim=1)
        cand_new1 = torch.cat((single_new1, pair_new1), dim=1)
        cand_new2 = torch.cat((single_new2, pair_new2), dim=1)

        picked_col1 = cand_col1.gather(1, best_index.unsqueeze(1)).squeeze(1)
        picked_col2 = cand_col2.gather(1, best_index.unsqueeze(1)).squeeze(1)
        picked_new1 = cand_new1.gather(1, best_index.unsqueeze(1)).squeeze(1)
        picked_new2 = cand_new2.gather(1, best_index.unsqueeze(1)).squeeze(1)

        no_update = best_score >= 0
        if bool(no_update.any()):
            picked_col1 = torch.where(no_update, torch.full_like(picked_col1, -1), picked_col1)
            picked_col2 = torch.where(no_update, torch.full_like(picked_col2, -1), picked_col2)
            picked_new1 = torch.where(no_update, torch.full_like(picked_new1, -1), picked_new1)
            picked_new2 = torch.where(no_update, torch.full_like(picked_new2, -1), picked_new2)
            best_score = torch.where(no_update, torch.zeros_like(best_score), best_score)

        all_scores.append(best_score)
        all_col1.append(picked_col1)
        all_col2.append(picked_col2)
        all_new1.append(picked_new1)
        all_new2.append(picked_new2)

    for block_start in range(0, rows, ea_block_rows):
        block_stop = min(block_start + ea_block_rows, rows)
        ea_block = errors[block_start:block_stop] @ a_mat
        for start in range(block_start, block_stop, chunk_rows):
            stop = min(start + chunk_rows, block_stop)
            ea_chunk = ea_block[start - block_start : stop - block_start]
            process_chunk(start, stop, ea_chunk)
        del ea_block

    return (
        torch.cat(all_scores),
        torch.cat(all_col1),
        torch.cat(all_col2),
        torch.cat(all_new1),
        torch.cat(all_new2),
    )


def _hessian_matrix(
    search_rows: Optional[torch.Tensor],
    columns: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if search_rows is None:
        return torch.eye(columns, dtype=dtype, device=device)
    matrix = torch.empty((columns, columns), dtype=dtype, device=device)
    torch.mm(search_rows.T, search_rows, out=matrix)
    matrix.div_(search_rows.shape[0])
    return matrix


def _update_basis_rows(
    basis: torch.Tensor,
    rows: torch.Tensor,
    col1: torch.Tensor,
    col2: torch.Tensor,
    delta1: torch.Tensor,
    delta2: torch.Tensor,
    inverse_transpose: torch.Tensor,
) -> None:
    """Apply sparse row updates to ``basis`` in bounded row chunks."""

    columns = basis.shape[1]
    budget_rows = max(
        1,
        _UPDATE_CHUNK_BYTES // max(1, columns * basis.element_size() * 2),
    )
    chunk_rows = max(1, min(rows.numel(), budget_rows))
    for start in range(0, rows.numel(), chunk_rows):
        stop = min(start + chunk_rows, rows.numel())
        row_chunk = rows[start:stop]
        c1 = col1.index_select(0, row_chunk)
        c2 = col2.index_select(0, row_chunk)
        d1 = delta1.index_select(0, row_chunk)
        d2 = delta2.index_select(0, row_chunk)
        update = inverse_transpose[c1]
        update.mul_(d1.unsqueeze(1))
        valid2 = c2 >= 0
        if bool(valid2.any()):
            safe_c2 = torch.where(valid2, c2, torch.zeros_like(c2))
            second = inverse_transpose[safe_c2]
            second.mul_(d2.unsqueeze(1))
            update.add_(second)
        basis.index_add_(0, row_chunk, update)


def _solver_precision(refine):
    @wraps(refine)
    def run(*, weight, **kwargs):
        device_type = weight.device.type
        if device_type == "mps":
            device_type = "cpu"
        context = (
            torch.autocast(device_type, enabled=False)
            if torch.amp.is_autocast_available(device_type)
            else nullcontext()
        )
        with context:
            return refine(weight=weight, **kwargs)

    return run


@_solver_precision
def refine_drq(
    *,
    weight: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: Optional[torch.Tensor],
    bits: int,
    group_size: int,
    rows: Optional[torch.Tensor],
    alpha: float,
    beta: float,
    rounds: int,
    shortlist: int,
    fractions: Sequence[float],
    tolerance: float,
    work_dtype: torch.dtype = torch.float64,
    search_size: int = 512,
    check_size: int = 256,
    seed: int = 42,
    code_lo: Optional[torch.Tensor] = None,
    code_hi: Optional[torch.Tensor] = None,
    offsets: Optional[torch.Tensor] = None,
) -> DRQResult:
    """Refine integer codes of one linear layer under the DRQ objective."""

    if bits not in (2, 3, 4):
        raise ValueError("DRQ: only 2, 3, and 4 bit codes are supported.")
    if weight.ndim != 2 or codes.shape != weight.shape:
        raise ValueError("DRQ: weight and codes must be matching 2-D tensors.")
    rows_count, columns = weight.shape
    finite_chunk = _row_chunk_size(rows_count, columns, weight.element_size())
    for start in range(0, rows_count, finite_chunk):
        stop = min(start + finite_chunk, rows_count)
        if not bool(torch.isfinite(weight[start:stop]).all()):
            raise ValueError("DRQ: weight must be finite.")
    if not (0.0 < beta <= 1.0):
        raise ValueError("DRQ: beta must be in (0, 1].")
    if alpha < 0.0 or not math.isfinite(alpha):
        raise ValueError("DRQ: alpha must be finite and non-negative.")
    if work_dtype not in (torch.float32, torch.float64):
        raise ValueError("DRQ: work_dtype must be float32 or float64.")
    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise ValueError("DRQ: tolerance must be finite and non-negative.")
    if int(rounds) < 0 or int(shortlist) < 1:
        raise ValueError("DRQ: rounds must be >= 0 and shortlist must be >= 1.")
    if int(search_size) < 1 or int(check_size) < 1:
        raise ValueError("DRQ: search_size and check_size must be positive.")
    if rows is not None and rows.ndim != 2:
        raise ValueError("DRQ: rows must be a 2-D [tokens, columns] tensor.")

    # MPS lacks FP64 and the required SVD. Keep the solver on CPU there.
    device = torch.device("cpu") if weight.device.type == "mps" else weight.device
    if rows_count <= 0 or columns <= 0:
        raise ValueError("DRQ: weight must have positive rows and columns.")
    max_code = (1 << bits) - 1
    code_chunk = _row_chunk_size(rows_count, columns, codes.element_size())
    if codes.is_floating_point():
        for start in range(0, rows_count, code_chunk):
            stop = min(start + code_chunk, rows_count)
            chunk = codes[start:stop]
            if not bool((chunk == chunk.round()).all()):
                raise ValueError("DRQ: codes must be integers.")
    # Codes fit in a signed byte for the supported 2-4 bit grids; the solver
    # widens to int64 only for index arithmetic.
    codes_w = torch.empty((rows_count, columns), dtype=torch.int8, device=device)
    for start in range(0, rows_count, code_chunk):
        stop = min(start + code_chunk, rows_count)
        chunk = codes[start:stop].detach().to(device=device, dtype=torch.long)
        if bool((chunk < 0).any()) or bool((chunk > max_code).any()):
            raise ValueError(f"DRQ: codes must be in [0, {max_code}].")
        codes_w[start:stop] = chunk.to(torch.int8)

    scales_w = scales.detach().to(device=device, dtype=work_dtype)
    zeros_w = zeros.detach().to(device=device, dtype=work_dtype)
    if scales_w.ndim != 2 or zeros_w.shape != scales_w.shape or scales_w.shape[0] != rows_count:
        raise ValueError("DRQ: scales and zeros must have shape [out_features, groups].")
    if scales_w.shape[1] < 1:
        raise ValueError("DRQ: at least one group is required.")
    if not bool(torch.isfinite(scales_w).all()) or not bool(torch.isfinite(zeros_w).all()):
        raise ValueError("DRQ requires finite scales and zero points.")
    if bool((scales_w <= 0).any()):
        raise ValueError("DRQ requires strictly positive scales.")
    if bool((zeros_w != zeros_w.round()).any()):
        raise ValueError("DRQ requires integer zero points.")
    if bool((zeros_w < 0).any()) or bool((zeros_w > max_code).any()):
        raise ValueError(f"DRQ requires zero points in [0, {max_code}].")

    groups = scales_w.shape[1]
    group_map = _group_index(columns, group_size, g_idx, groups, device)
    work_chunk = _row_chunk_size(
        rows_count,
        columns,
        8 if work_dtype == torch.float64 else 4,
    )

    if code_lo is not None or code_hi is not None:
        if code_lo is None or code_hi is None:
            raise ValueError("DRQ: code_lo and code_hi must be provided together.")
        if (
            code_lo.ndim != 2
            or code_hi.ndim != 2
            or code_lo.shape != code_hi.shape
            or code_lo.shape[0] != rows_count
            or code_lo.shape[1] != groups
        ):
            raise ValueError("DRQ: code_lo and code_hi must have shape [out_features, groups].")
        bound_chunk = _row_chunk_size(rows_count, groups, code_lo.element_size())
        for tensor, message in (
            (code_lo, "DRQ: code_lo must contain integers."),
            (code_hi, "DRQ: code_hi must contain integers."),
        ):
            if not tensor.is_floating_point():
                continue
            for start in range(0, rows_count, bound_chunk):
                stop = min(start + bound_chunk, rows_count)
                chunk = tensor[start:stop]
                if not bool((chunk == chunk.round()).all()):
                    raise ValueError(message)
        code_lo_w = code_lo.detach().to(device=device, dtype=torch.long).clamp(0, max_code)
        code_hi_w = code_hi.detach().to(device=device, dtype=torch.long).clamp(0, max_code)
        for start in range(0, rows_count, work_chunk):
            stop = min(start + work_chunk, rows_count)
            lo_chunk = code_lo_w[start:stop].index_select(1, group_map)
            hi_chunk = code_hi_w[start:stop].index_select(1, group_map)
            if bool((lo_chunk > hi_chunk).any()):
                raise ValueError("DRQ: code_lo must not exceed code_hi.")
        for start in range(0, rows_count, work_chunk):
            stop = min(start + work_chunk, rows_count)
            lo_chunk = code_lo_w[start:stop].index_select(1, group_map)
            hi_chunk = code_hi_w[start:stop].index_select(1, group_map)
            c_chunk = codes_w[start:stop]
            if bool((c_chunk < lo_chunk).any()) or bool((c_chunk > hi_chunk).any()):
                raise ValueError("DRQ: initial codes are outside the allowed code bounds.")
    else:
        code_lo_w = None
        code_hi_w = None

    if offsets is not None:
        if offsets.shape != scales_w.shape or not bool(torch.isfinite(offsets).all()):
            raise ValueError("DRQ: stored offsets must be finite and match the scale shape.")
        offset_w = offsets.detach().to(device=device, dtype=work_dtype)
    else:
        offset_w = None

    current_codes = codes_w

    def decode_chunk(codes_chunk: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        scale_chunk = scales_w[start:stop].index_select(1, group_map)
        if offset_w is not None:
            offset_chunk = offset_w[start:stop].index_select(1, group_map)
            return scale_chunk * codes_chunk + offset_chunk
        zero_chunk = zeros_w[start:stop].index_select(1, group_map)
        return scale_chunk * (codes_chunk - zero_chunk)

    current_error = torch.empty((rows_count, columns), dtype=work_dtype, device=device)

    def refresh_error(target: torch.Tensor) -> None:
        for start in range(0, rows_count, work_chunk):
            stop = min(start + work_chunk, rows_count)
            decoded = decode_chunk(current_codes[start:stop], start, stop)
            weight_chunk = weight[start:stop].detach().to(device=device, dtype=work_dtype)
            target[start:stop] = decoded - weight_chunk

    refresh_error(current_error)

    if rows is not None:
        if rows.shape[1] != columns:
            raise ValueError(f"DRQ: rows must have {columns} columns, got {rows.shape[1]}.")
        row_check_chunk = _row_chunk_size(rows.shape[0], columns, rows.element_size())
        for start in range(0, rows.shape[0], row_check_chunk):
            stop = min(start + row_check_chunk, rows.shape[0])
            if not bool(torch.isfinite(rows[start:stop]).all()):
                raise ValueError("DRQ: rows must be finite.")
    search_rows, check1_rows, check2_rows = _split_rows(
        rows, search_size=search_size, check_size=check_size, seed=seed
    )
    if search_rows is not None:
        search_rows = search_rows.to(device=device, dtype=work_dtype)
    if check1_rows is not None:
        check1_rows = check1_rows.to(device=device, dtype=work_dtype)
    if check2_rows is not None:
        check2_rows = check2_rows.to(device=device, dtype=work_dtype)

    search_loss, search_projection = _projection_loss(current_error, search_rows)
    if check1_rows is None:
        check1_loss = torch.zeros((), dtype=work_dtype, device=device)
        check1_projection = None
    else:
        check1_loss, check1_projection = _projection_loss(current_error, check1_rows)
    if check2_rows is None:
        check2_loss = torch.zeros((), dtype=work_dtype, device=device)
        check2_projection = None
    else:
        check2_loss, check2_projection = _projection_loss(current_error, check2_rows)
    initial_search_loss = float(search_loss)
    initial_check1_loss = float(check1_loss) if check1_rows is not None else 0.0
    initial_check2_loss = float(check2_loss) if check2_rows is not None else 0.0

    beta = float(beta)
    factor = torch.empty((columns, columns), dtype=work_dtype, device=device)

    def fill_covariance(matrix: torch.Tensor, jitter: float) -> None:
        _fill_covariance(matrix, search_rows, beta, jitter)

    _fill_covariance(factor, search_rows, beta)
    jitter = _safe_cholesky_inplace(factor, fill_covariance)
    inverse_transpose = torch.eye(columns, dtype=work_dtype, device=device)
    torch.linalg.solve_triangular(
        factor.T,
        inverse_transpose,
        upper=True,
        out=inverse_transpose,
    )
    del factor

    direction = None
    sigma2 = torch.zeros((), dtype=work_dtype, device=device)
    current_j = float(search_loss)
    if float(alpha) > 0.0:
        basis = current_error @ inverse_transpose
        sigma2, right_vector = _max_singular(basis)
        del basis
        direction = inverse_transpose @ right_vector
        current_j = float(search_loss) + float(alpha) * float(sigma2)

    if not all(map(math.isfinite, (current_j, initial_check1_loss, initial_check2_loss))):
        raise ValueError("DRQ: initial objective and reconstruction losses must be finite.")

    accepted_rounds = 0
    changed_codes = 0
    diagnostics: Dict[str, object] = {
        "cholesky_jitter": jitter,
        "initial_j": current_j,
        "initial_search_loss": initial_search_loss,
        "initial_check1_loss": initial_check1_loss,
        "initial_check2_loss": initial_check2_loss,
        "search_rows": 0 if search_rows is None else int(search_rows.shape[0]),
        "check1_rows": 0 if check1_rows is None else int(check1_rows.shape[0]),
        "check2_rows": 0 if check2_rows is None else int(check2_rows.shape[0]),
    }

    prefix_fractions = tuple(float(value) for value in fractions)
    if any(value <= 0.0 or value > 1.0 for value in prefix_fractions):
        raise ValueError("DRQ: prefix fractions must be in (0, 1].")
    for _ in range(int(rounds)):
        a_mat = _hessian_matrix(search_rows, columns, work_dtype, device)
        if direction is not None:
            a_mat.addr_(direction, direction, alpha=float(alpha))
        row_scores, col1, col2, new1, new2 = _choose_row_updates(
            current_error,
            current_codes,
            scales_w,
            group_map,
            a_mat,
            max_code,
            int(shortlist),
            code_lo_w,
            code_hi_w,
        )
        del a_mat

        active = torch.nonzero(row_scores < 0, as_tuple=False).flatten()
        if active.numel() == 0:
            break
        active_order = torch.argsort(row_scores[active], stable=True)
        ordered = active.index_select(0, active_order)

        row_arange = torch.arange(rows_count, device=device)
        safe_col1 = col1.clamp_min(0)
        safe_col2 = col2.clamp_min(0)
        group_col1 = group_map[safe_col1]
        group_col2 = group_map[safe_col2]
        delta1_all = torch.where(
            col1 >= 0,
            scales_w[row_arange, group_col1] * (new1 - current_codes[row_arange, safe_col1]),
            torch.zeros_like(row_scores),
        )
        delta2_all = torch.where(
            col2 >= 0,
            scales_w[row_arange, group_col2] * (new2 - current_codes[row_arange, safe_col2]),
            torch.zeros_like(row_scores),
        )

        update_count = ordered.numel()
        prefixes = sorted({min(update_count, max(1, int(math.ceil(p * update_count)))) for p in prefix_fractions})
        basis_work = current_error @ inverse_transpose if float(alpha) > 0.0 else None
        applied_prefix = 0
        best = None
        for prefix in prefixes:
            selected = ordered[:prefix]
            if basis_work is not None and prefix > applied_prefix:
                _update_basis_rows(
                    basis_work,
                    ordered[applied_prefix:prefix],
                    col1,
                    col2,
                    delta1_all,
                    delta2_all,
                    inverse_transpose,
                )
                applied_prefix = prefix
            c1 = col1.index_select(0, selected)
            c2 = col2.index_select(0, selected)
            d1 = delta1_all.index_select(0, selected)
            d2 = delta2_all.index_select(0, selected)

            if search_rows is None:
                delta_search = _sparse_delta_loss(current_error, None, None, selected, c1, d1, c2, d2)
                cand_search_loss = search_loss + delta_search
            else:
                delta_search = _sparse_delta_loss(
                    current_error,
                    search_projection,
                    search_rows,
                    selected,
                    c1,
                    d1,
                    c2,
                    d2,
                )
                cand_search_loss = search_loss + delta_search

            if _exceeds_tolerance(float(cand_search_loss), initial_search_loss, tolerance):
                continue

            cand_check1 = check1_loss
            if check1_rows is not None:
                cand_check1 = check1_loss + _sparse_delta_loss(
                    current_error,
                    check1_projection,
                    check1_rows,
                    selected,
                    c1,
                    d1,
                    c2,
                    d2,
                )
                if _exceeds_tolerance(float(cand_check1), initial_check1_loss, tolerance):
                    continue
            cand_check2 = check2_loss
            if check2_rows is not None:
                cand_check2 = check2_loss + _sparse_delta_loss(
                    current_error,
                    check2_projection,
                    check2_rows,
                    selected,
                    c1,
                    d1,
                    c2,
                    d2,
                )
                if _exceeds_tolerance(float(cand_check2), initial_check2_loss, tolerance):
                    continue

            if not (
                math.isfinite(float(cand_search_loss))
                and math.isfinite(float(cand_check1))
                and math.isfinite(float(cand_check2))
            ):
                continue

            candidate_j = float(cand_search_loss)
            candidate_right = None
            if float(alpha) > 0.0:
                cand_sigma2, candidate_right = _max_singular(basis_work)
                candidate_j += float(alpha) * float(cand_sigma2)

            if not math.isfinite(candidate_j) or candidate_j >= current_j:
                continue
            if best is None or candidate_j < best[0]:
                best = (
                    candidate_j,
                    prefix,
                    selected,
                    c1,
                    c2,
                    new1.index_select(0, selected),
                    new2.index_select(0, selected),
                    d1,
                    d2,
                    candidate_right,
                )

        del basis_work
        if best is None:
            break
        (
            new_j,
            _prefix,
            selected,
            c1,
            c2,
            n1,
            n2,
            d1,
            d2,
            new_right_vector,
        ) = best

        valid2 = c2 >= 0
        current_codes[selected, c1] = n1.to(current_codes.dtype)
        if bool(valid2.any()):
            current_codes[selected[valid2], c2[valid2]] = n2[valid2].to(current_codes.dtype)
        refresh_error(current_error)
        if search_rows is not None:
            _update_projection(
                search_projection,
                search_rows,
                selected,
                c1,
                d1,
                c2,
                d2,
            )
            search_loss = search_projection.square().sum() / search_rows.shape[0]
        else:
            search_loss = current_error.square().sum()
        if check1_rows is not None:
            _update_projection(
                check1_projection,
                check1_rows,
                selected,
                c1,
                d1,
                c2,
                d2,
            )
            check1_loss = check1_projection.square().sum() / check1_rows.shape[0]
        if check2_rows is not None:
            _update_projection(
                check2_projection,
                check2_rows,
                selected,
                c1,
                d1,
                c2,
                d2,
            )
            check2_loss = check2_projection.square().sum() / check2_rows.shape[0]
        current_j = new_j
        if new_right_vector is not None:
            direction = inverse_transpose @ new_right_vector
        else:
            direction = None
        accepted_rounds += 1

    changed_codes = 0
    for start in range(0, rows_count, work_chunk):
        stop = min(start + work_chunk, rows_count)
        original = codes[start:stop].detach().to(device=device, dtype=torch.long)
        changed_codes += int((current_codes[start:stop] != original).sum())
    diagnostics.update(
        {
            "rounds": accepted_rounds,
            "changed_codes": changed_codes,
            "final_j": current_j,
            "final_search_loss": float(search_loss),
            "final_check1_loss": float(check1_loss),
            "final_check2_loss": float(check2_loss),
        }
    )
    del current_error
    refined_weight = torch.empty((rows_count, columns), dtype=work_dtype, device=device)
    for start in range(0, rows_count, work_chunk):
        stop = min(start + work_chunk, rows_count)
        refined_weight[start:stop] = decode_chunk(current_codes[start:stop], start, stop)
    if weight.device.type == "mps":
        refined_weight = refined_weight.to(device=weight.device, dtype=torch.float32)
    return DRQResult(
        codes=current_codes.to(dtype=codes.dtype, device=codes.device),
        weight=refined_weight,
        diagnostics=diagnostics,
    )


__all__ = ["DRQCapture", "DRQResult", "refine_drq"]
