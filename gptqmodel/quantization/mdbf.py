# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Multi-envelope double-binary factorization (arXiv:2512.24545v1)."""

import math

import torch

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


#: Element budget for the sign-mask scratch used while decoding one factor.
#: The amplitude plane itself is the output and must stay full-size.
_SIGN_CHUNK_BYTES = 16 * 1024 * 1024
_SIGN_CHUNK_MAX_ROWS = 1024
#: Bit budget for one sign-packing scratch tile.
_PACK_CHUNK_BITS = 1 << 20


def _apply_packed_signs(amplitude, signs):
    """Apply packed sign bits to ``amplitude`` in bounded row chunks."""

    rows, rank = amplitude.shape
    if rows == 0 or rank == 0:
        return amplitude
    chunk_rows = min(
        _SIGN_CHUNK_MAX_ROWS,
        max(1, _SIGN_CHUNK_BYTES // (rank * 4)),
    )
    shifts = torch.arange(8, dtype=torch.uint8, device=signs.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        start_bit = start * rank
        stop_bit = stop * rank
        packed = signs[start_bit // 8 : (stop_bit + 7) // 8]
        bits = ((packed[:, None] >> shifts) & 1).flatten()
        offset = start_bit % 8
        negative = bits[offset : offset + (stop - start) * rank].view(stop - start, rank)
        sign = negative.float()
        sign.mul_(-2.0).add_(1.0)
        amplitude[start:stop].mul_(sign)
        # Drop both the byte views and FP32 sign tile before unpacking the next chunk.
        del bits, negative, sign
    return amplitude


def _apply_negative_mask(amplitude, negative):
    """Apply a boolean sign mask to ``amplitude`` in bounded row chunks."""

    rows, width = amplitude.shape
    if rows == 0 or width == 0:
        return amplitude
    chunk_rows = min(
        _SIGN_CHUNK_MAX_ROWS,
        max(1, _SIGN_CHUNK_BYTES // (width * 4)),
    )
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        sign = negative[start:stop].to(torch.float32)
        sign.mul_(-2.0).add_(1.0)
        amplitude[start:stop].mul_(sign)
        # Release the FP32 tile before converting the next mask slice.
        del sign
    return amplitude


def _pack_signs(negative):
    flat = negative.flatten()
    total = flat.numel()
    packed = torch.empty((total + 7) // 8, dtype=torch.uint8, device=flat.device)
    if total == 0:
        return packed
    shifts = torch.arange(8, dtype=torch.uint8, device=flat.device)
    # Eight distinct bit positions sum to at most 255. Avoid widening the
    # shifted tile to int32 on CPU and CUDA, keeping other backends unchanged.
    sum_dtype = torch.uint8 if flat.device.type in ("cpu", "cuda") else torch.int32
    chunk_bits = max(8, _PACK_CHUNK_BITS - _PACK_CHUNK_BITS % 8)
    # Reuse one private byte tile for both conversion and shifting. Copy
    # even byte inputs so the in-place shift cannot modify the source mask.
    scratch = packed.new_empty(min(chunk_bits, packed.numel() * 8))
    for start in range(0, total, chunk_bits):
        stop = min(start + chunk_bits, total)
        count = stop - start
        bits = scratch[: ((count + 7) // 8) * 8]
        bits[:count].copy_(flat[start:stop])
        if count % 8:
            bits[count:].zero_()
        lanes = bits.view(-1, 8).bitwise_left_shift_(shifts)
        out_start = start // 8
        packed[out_start : out_start + lanes.size(0)] = lanes.sum(dim=1, dtype=sum_dtype).to(torch.uint8)
    return packed


def decode_factor(signs, rows, rank):
    """Unpack one factor into float32 in its original [side, inner rank] axes."""
    amplitude = rows.float() @ rank.float().T
    return _apply_packed_signs(amplitude, signs)


def _orthonormal_basis(matrix):
    """Orthonormalize the columns of a tall matrix without cuSOLVER QR."""

    if matrix.shape[1] == 0:
        return matrix
    factor = matrix.T @ matrix
    try:
        # Replace the Gram matrix before allocating the tall solve output.
        factor = torch.linalg.cholesky(factor)
        return torch.linalg.solve_triangular(factor, matrix.T, upper=False).T
    except RuntimeError:
        del factor
        # A rank-deficient matrix has no Cholesky factor; keep the exact
        # Householder fallback instead of emitting NaNs.
        return torch.linalg.qr(matrix).Q


def _gram_svd(matrix):
    """Return ``(left, values, right^T)`` through the smaller Gram matrix.

    Rectangular cuSOLVER SVD reserves a fixed ~192 MiB workspace on CUDA 13
    even for tiny factors.  Eigen-decomposing the smaller Gram matrix keeps
    the same singular subspaces without that allocation.
    """

    rows, columns = matrix.shape
    if rows <= columns:
        values_sq, left = torch.linalg.eigh(matrix @ matrix.T)
        values_sq = values_sq.clamp_min(0.0)
        values = values_sq.sqrt()
        order = torch.arange(rows - 1, -1, -1, device=matrix.device)
        values = values[order]
        left = left[:, order]
        inverse = torch.where(
            values > 0, values, torch.ones_like(values)
        ).reciprocal()
        inverse = torch.where(values > 0, inverse, torch.zeros_like(values))
        right = (matrix.T @ left).mul_(inverse.unsqueeze(0))
        return left, values, right.T
    values_sq, right = torch.linalg.eigh(matrix.T @ matrix)
    values_sq = values_sq.clamp_min(0.0)
    values = values_sq.sqrt()
    order = torch.arange(columns - 1, -1, -1, device=matrix.device)
    values = values[order]
    right = right[:, order]
    inverse = torch.where(
        values > 0, values, torch.ones_like(values)
    ).reciprocal()
    inverse = torch.where(values > 0, inverse, torch.zeros_like(values))
    left = (matrix @ right).mul_(inverse.unsqueeze(0))
    return left, values, right.T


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
            basis = _orthonormal_basis(basis)
            basis = matrix @ _orthonormal_basis(matrix.T @ basis)
        basis = _orthonormal_basis(basis)
        u, values, vh = _gram_svd(basis.T @ matrix)
        u = basis @ u
        # Release the subspace before allocating both scaled factors.
        del basis
    root = values[:rank].sqrt()
    # Drop the unscaled left factor before allocating the scaled right factor.
    u = u[:, :rank] * root
    return u, vh[:rank, :].T * root


def _project(matrix, envelopes, generator):
    """MSVID projection onto a sign carrier with a truncated-SVD envelope."""
    left, right = _truncated_svd(matrix.abs(), envelopes, generator)
    negative = matrix < 0
    projected = left @ right.T
    _apply_negative_mask(projected, negative)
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
    for step in range(config.admm_inner_iters):
        rhs = current - dual
        del current
        rhs.mul_(rho).add_(cross)
        relaxed = torch.cholesky_solve(rhs.T, cholesky).T
        del rhs
        final = step + 1 == config.admm_inner_iters
        if final:
            del cross, cholesky
        projected_input = relaxed + dual
        # The last projection has no subsequent dual update to feed.
        if final:
            del relaxed, dual
            return _project(projected_input, config.envelope_rank, generator)
        current, parts = _project(projected_input, config.envelope_rank, generator)
        del projected_input
        del parts
        delta = relaxed - current
        dual.add_(delta)
        del delta, relaxed
    raise ValueError("MDBF requires at least one ADMM inner iteration.")


def _encode_factor(parts, envelope_scale):
    negative, rows, rank = parts
    rows = (rows * envelope_scale).to(torch.float16)
    rank = (rank * envelope_scale).to(torch.float16)
    if not bool(torch.isfinite(rows).all() & torch.isfinite(rank).all()):
        raise ValueError("MDBF amplitude envelopes exceed the finite FP16 range.")
    return _pack_signs(negative), rows, rank


def _fit_path(residual, rank, config, generator, *, consume=False):
    scale = residual.abs().amax()
    if not bool(scale > 0):
        scale = scale.new_ones(())
    # Only earlier paths need the unscaled residual for the next subtraction.
    target = residual.div_(scale) if consume else residual / scale
    envelope_scale = scale.sqrt().sqrt()
    u, v = _truncated_svd(target, rank, generator)
    u, parts_u = _project(u, config.envelope_rank, generator)
    v, parts_v = _project(v, config.envelope_rank, generator)
    best_loss = math.inf
    for iteration in range(config.admm_steps + 1):
        if iteration:
            u, parts_u = _admm_update(target, v, u, config, generator)
            v, parts_v = _admm_update(target.T, u, v, config, generator)
        # Only a subsequent ADMM update needs the dense projections.
        if iteration == config.admm_steps:
            del u, v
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
            u, v = _fit_path(residual, rank, config, generator, consume=path + 1 == config.paths)
            paths.append((u[0], v[0], u[1], u[2], v[1], v[2]))
            if path + 1 < config.paths:
                residual.sub_(decode_factor(*u) @ decode_factor(*v).T)
    layout = mdbf_shapes(*weight.shape, rank, config.envelope_rank, config.paths)
    return {name: torch.stack(parts).cpu() for name, parts in zip(layout, zip(*paths, strict=True), strict=True)}
