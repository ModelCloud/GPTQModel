# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Multi-envelope double-binary factorization (arXiv:2512.24545v1)."""

import math

import torch
from torch.nn import functional as F

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


def mdbf_shapes(rows, columns, rank, envelopes, paths):
    """MDBF v1 buffers. Each path packs its two sign matrices independently."""
    return {
        "mdbf_u_signs": ((paths, (rows * rank + 7) // 8), torch.uint8),
        "mdbf_v_signs": ((paths, (columns * rank + 7) // 8), torch.uint8),
        "mdbf_u_row": ((paths, rows, envelopes), torch.float16),
        "mdbf_u_rank": ((paths, rank, envelopes), torch.float16),
        "mdbf_v_row": ((paths, columns, envelopes), torch.float16),
        "mdbf_v_rank": ((paths, rank, envelopes), torch.float16),
    }


class MDBFBudgetError(ValueError):
    """The requested MDBF representation cannot fit a projection."""


def mdbf_rank(rows, columns, target_bits, envelopes, paths):
    """Largest inner rank whose physically stored payload fits the BPW budget."""
    numerator, denominator = target_bits.as_integer_ratio()
    budget = numerator * rows * columns // (denominator * 8 * paths)
    # Ignore sign padding for the upper bound, then account for each stream's
    # partial byte. Their combined padding costs less than two bytes per path.
    remaining = budget - 2 * envelopes * (rows + columns)
    rank = min(rows, columns, remaining * 8 // (rows + columns + 32 * envelopes))
    while rank >= envelopes:
        used = (rows * rank + 7) // 8 + (columns * rank + 7) // 8
        used += 2 * envelopes * (rows + columns + 2 * rank)
        if used <= budget:
            return rank
        rank -= 1
    raise MDBFBudgetError(
        f"MDBF cannot fit {envelopes} envelopes and {paths} paths for "
        f"a {rows}x{columns} projection at {target_bits} bits per weight."
    )


def _pack_signs(negative):
    bits = negative.flatten().to(torch.uint8)
    bits = F.pad(bits, (0, -bits.numel() % 8))
    shifts = torch.arange(8, dtype=torch.uint8, device=bits.device)
    return (bits.reshape(-1, 8) << shifts).sum(dim=1, dtype=torch.int32).to(torch.uint8)


def decode_factor(signs, rows, rank):
    """Unpack one factor into float32 in its original [side, inner rank] axes."""
    shifts = torch.arange(8, dtype=torch.uint8, device=signs.device)
    negative = ((signs[:, None] >> shifts) & 1).flatten()[:rows.shape[0] * rank.shape[0]]
    amplitude = rows.float() @ rank.float().T
    return amplitude * (1.0 - 2.0 * negative.view_as(amplitude).float())


def _truncated_svd(matrix, rank, generator):
    # Use exact SVD for small problems. Randomized subspace iteration keeps the
    # intermediate width bounded on large layers and uses a local generator.
    width = min(rank + 8, min(matrix.shape))
    if width == min(matrix.shape):
        u, values, vh = torch.linalg.svd(matrix, full_matrices=False)
    else:
        basis = matrix @ torch.randn(
            matrix.shape[1], width, generator=generator, dtype=matrix.dtype, device=matrix.device,
        )
        for _ in range(2):
            basis = torch.linalg.qr(basis).Q
            basis = matrix @ torch.linalg.qr(matrix.T @ basis).Q
        basis = torch.linalg.qr(basis).Q
        u, values, vh = torch.linalg.svd(basis.T @ matrix, full_matrices=False)
        u = basis @ u
    root = values[:rank].sqrt()
    return u[:, :rank] * root, vh[:rank, :].T * root


def _project(matrix, envelopes, generator):
    """MSVID projection onto a sign carrier with a truncated-SVD envelope."""
    left, right = _truncated_svd(matrix.abs(), envelopes, generator)
    negative = matrix < 0
    projected = (left @ right.T) * (1.0 - 2.0 * negative.float())
    return projected, (negative, left, right)


def _admm_update(matrix, fixed, current, config, generator):
    gram = fixed.T @ fixed
    rho = config.admm_reg * gram.diagonal().mean()
    if not bool(rho > 0):
        rho = gram.new_tensor(config.admm_reg)
    gram.diagonal().add_(rho)
    cholesky = linalg_dispatch("cholesky", gram)
    del gram
    cross = matrix @ fixed
    dual = torch.zeros_like(current)
    for _ in range(config.admm_inner_iters):
        relaxed = torch.cholesky_solve((cross + rho * (current - dual)).T, cholesky).T
        current, parts = _project(relaxed + dual, config.envelope_rank, generator)
        dual.add_(relaxed - current)
        del relaxed
    return current, parts


def _encode_factor(parts, envelope_scale):
    negative, rows, rank = parts
    rows = (rows * envelope_scale).to(torch.float16)
    rank = (rank * envelope_scale).to(torch.float16)
    if not bool(torch.isfinite(rows).all() & torch.isfinite(rank).all()):
        raise ValueError("MDBF amplitude envelopes exceed the finite FP16 range.")
    return _pack_signs(negative), rows, rank


def _fit_path(residual, rank, config, generator):
    scale = residual.abs().amax()
    if not bool(scale > 0):
        scale = scale.new_ones(())
    target = residual / scale
    envelope_scale = scale.sqrt().sqrt()
    u, v = _truncated_svd(target, rank, generator)
    u, parts_u = _project(u, config.envelope_rank, generator)
    v, parts_v = _project(v, config.envelope_rank, generator)
    best_loss = math.inf
    for iteration in range(config.admm_steps + 1):
        if iteration:
            u, parts_u = _admm_update(target, v, u, config, generator)
            v, parts_v = _admm_update(target.T, u, v, config, generator)
        encoded_u, encoded_v = _encode_factor(parts_u, envelope_scale), _encode_factor(parts_v, envelope_scale)
        del parts_u, parts_v
        # Score the stored envelopes, but keep only the packed winner between
        # iterations. Reuse the dense product as scratch for the error norm.
        error = decode_factor(*encoded_u) @ decode_factor(*encoded_v).T
        loss = float(torch.linalg.vector_norm(error.div_(scale).sub_(target)))
        del error
        if loss < best_loss:
            best_loss = loss
            best = encoded_u, encoded_v
    if not math.isfinite(best_loss):
        raise ValueError("MDBF did not produce a finite candidate.")
    return best


@torch.no_grad()
def encode_mdbf(weight, rank, config):
    """Fit residual paths and return only the six packed checkpoint tensors."""
    residual = weight.detach().to(dtype=torch.float32, copy=True)
    if not bool(torch.isfinite(residual).all()):
        raise ValueError("MDBF requires finite source weights.")
    generator = torch.Generator(device=residual.device).manual_seed(config.seed)
    paths = []
    with torch.autocast(device_type=residual.device.type, enabled=False):
        for path in range(config.paths):
            u, v = _fit_path(residual, rank, config, generator)
            paths.append((u[0], v[0], u[1], u[2], v[1], v[2]))
            if path + 1 < config.paths:
                residual.sub_(decode_factor(*u) @ decode_factor(*v).T)
    layout = mdbf_shapes(*weight.shape, rank, config.envelope_rank, config.paths)
    return {name: torch.stack(parts).cpu() for name, parts in zip(layout, zip(*paths, strict=True), strict=True)}
