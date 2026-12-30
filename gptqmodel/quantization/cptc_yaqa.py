# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPTC packing with signed Hadamard transforms and two-sided LDLQ."""

from __future__ import annotations

import math
import zlib

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..utils.cptc import encoder_ops
from ..utils.hadamard import hadamard_available, hadamard_transform
from ..utils.torch import as_torch_device, tf32_high_precision_guard
from ..utils.triangular import solve_triangular as _solve_triangular
from ..utils.triangular import try_cptc_feedback as _try_cptc_feedback
from .cptc import (
    CPTC_CODEBOOK_BF16,
    CPTC_CODEBOOK_E2M5,
    CPTC_CODEBOOK_INSTREAM,
    _codebook_limits,
    _encode_block_batch,
    _indices,
    _lookup,
    absolute_search_table,
    absolute_search_units,
    decode_e2m5,
    encode_absolute_blocks,
    fit_projection_codebook,
    gaussian_table,
    pack_states,
    prepare_encode_table,
    projection_scale_anchor,
    validate_codebook_format,
)
from .cptc_parity import SCALE_GROUP, encode_scaled_parity
from .rotation.hadamard_utils import hadamard_supported, is_pow2, matmul_hadU


TILE_COLUMNS = 16


def validate_tile_shape(in_features, out_features, block_size):
    tile_rows = block_size // TILE_COLUMNS
    if in_features % TILE_COLUMNS or out_features % tile_rows:
        raise ValueError(f"CPTC YAQA requires projection dimensions divisible by {tile_rows} × {TILE_COLUMNS}")
    if not (hadamard_supported(in_features) and hadamard_supported(out_features)):
        raise ValueError(f"CPTC YAQA needs supported Hadamard widths, got {in_features} and {out_features}")
    return tile_rows


def hadamard(value, *, transpose=False):
    width = value.shape[-1]
    if (value.is_cuda and value.dtype == torch.float32 and is_pow2(width)
            and not (torch.is_grad_enabled() and value.requires_grad) and hadamard_available()):
        return hadamard_transform(value.contiguous(), 1.0 / math.sqrt(width))
    if (value.device.type == "cpu" and is_pow2(width)
            and not (torch.is_grad_enabled() and value.requires_grad)):
        # The portable reference clones twice and then allocates again for the
        # normalization. A ping-pong butterfly keeps one owned copy and one
        # destination buffer while preserving the exact summation tree.
        shape = value.shape
        rows = value.reshape(-1, width)
        if not rows.is_contiguous():
            rows = rows.contiguous()
        result = _butterfly_last(rows.clone(), torch.empty_like(rows))
        result.div_(torch.tensor(width).sqrt())
        return result.reshape(shape)
    return matmul_hadU(value.contiguous(), transpose=transpose)


def _hadamard_owned(value):
    """CPU Hadamard that consumes an owned contiguous FP32 tensor as scratch.

    The caller must not need the input afterwards and must not require
    gradients. Unlike :func:`hadamard`, this does not clone the input before
    the butterfly, so only the ping-pong destination is allocated.
    """

    width = value.shape[-1]
    if not (
        value.device.type == "cpu"
        and value.dtype == torch.float32
        and is_pow2(width)
        and not (torch.is_grad_enabled() and value.requires_grad)
    ):
        return hadamard(value)
    shape = value.shape
    rows = value.reshape(-1, width)
    if not rows.is_contiguous():
        rows = rows.contiguous()
    result = _butterfly_last(rows, torch.empty_like(rows))
    result.div_(torch.tensor(width).sqrt())
    return result.reshape(shape)


def _butterfly_last(x, out):
    """Unnormalized Walsh-Hadamard butterfly along the last axis of a 2-D tensor.

    Stages visit the axes in the same order as the portable ``matmul_hadU``
    loop, so the elementwise summation tree (and therefore every result bit)
    is unchanged. The difference is memory traffic: each stage writes its two
    halves straight into a preallocated buffer and the two buffers ping-pong,
    instead of allocating two full-size temporaries and copying them into an
    output slice.
    """

    rows, width = x.shape
    src, dst = x, out
    stride = 1
    while stride < width:
        view_src = src.view(rows, width // (2 * stride), 2, stride)
        view_dst = dst.view(rows, width // (2 * stride), 2, stride)
        torch.add(view_src[:, :, 0, :], view_src[:, :, 1, :], out=view_dst[:, :, 0, :])
        torch.sub(view_src[:, :, 0, :], view_src[:, :, 1, :], out=view_dst[:, :, 1, :])
        src, dst = dst, src
        stride *= 2
    return src


def _hadamard_axis1(x, out, *, transpose_out):
    """Normalized Hadamard along axis 1 of ``x``, returned in the requested layout.

    The portable path normalizes with ``/ torch.tensor(width).sqrt()``, which is
    a float64 division by a float32-rounded scalar. Dividing a transposed view
    reproduces that arithmetic while fusing the layout change into the same
    pass, which removes the standalone ``.contiguous()`` copies.
    """

    width = x.shape[1]
    transformed = _butterfly_last(x, out)
    divisor = torch.tensor(width).sqrt()
    if transpose_out:
        return transformed.T.div(divisor)
    return transformed.div(divisor)


def _pow2_rotate(matrix):
    """True when the fused CPU butterfly can rotate this tensor."""

    return (matrix.dim() == 2 and matrix.is_contiguous() and matrix.device.type == "cpu"
            and is_pow2(matrix.shape[0]) and is_pow2(matrix.shape[1]))


def _rotate_pow2_(matrix, input_signs, output_signs, *, inverse):
    """Orthogonal congruence for power-of-two 2-D CPU tensors.

    Forward computes ``H_n S_out M S_in H_k`` and inverse the left inverse
    ``S_out H_n M H_k S_in``, with ``H`` the normalized Walsh-Hadamard matrix.
    Each Hadamard runs as one last-axis butterfly followed by a normalization
    fused into the transpose, so a stage never materializes a full-size
    temporary. Every arithmetic step keeps the order used by ``matmul_hadU``;
    only the memory traffic is reduced.

    The forward path consumes ``matrix`` as scratch and the caller must own it.
    The inverse path leaves ``matrix`` untouched and returns a new tensor.
    """

    rows = matrix.shape[0]
    if inverse:
        # H_k M / sqrt(k), then scale the input axis, then H_n on the output axis.
        rows_rot = _hadamard_axis1(matrix, torch.empty_like(matrix), transpose_out=False)
        rows_rot.mul_(input_signs)
        transposed = rows_rot.T.contiguous()
        transposed = _butterfly_last(transposed, torch.empty_like(transposed))
        result = transposed.T.div(torch.tensor(rows).sqrt())
        result.mul_(output_signs[:, None])
        return result
    # S_in M H_k / sqrt(k): the signs commute with the later division exactly.
    matrix.mul_(input_signs)
    rows_rot = _hadamard_axis1(matrix, torch.empty_like(matrix), transpose_out=True)
    rows_rot.mul_(output_signs)
    return _hadamard_axis1(rows_rot, torch.empty_like(rows_rot), transpose_out=True)


def rotate_matrix(matrix, input_signs, output_signs, *, inverse=False):
    if _pow2_rotate(matrix):
        return _rotate_pow2_(matrix.clone(), input_signs, output_signs, inverse=inverse)
    if inverse:
        rows = hadamard(matrix, transpose=True) * input_signs
        return (hadamard(rows.T, transpose=True).T * output_signs[:, None]).contiguous()
    rows = hadamard(matrix * input_signs)
    return hadamard(rows.T * output_signs).T.contiguous()


def _cholesky(matrix):
    """Lower Cholesky factor through the native dispatchers.

    The trailing update in a factorization cancels against the damping floor,
    so reduced precision is not an option here; the win comes from shaping the
    exact FP64 factorization around MLX's faster LAPACK. The GPU dispatcher also covers measured FP64
    shapes on CUDA and ROCm.
    """

    try:
        from gptqmodel_torch.linalg import fp64_cholesky, fp64_cholesky_supported
    except ImportError:  # pragma: no cover - standalone runtime without gptqmodel_torch
        return linalg_dispatch("cholesky", matrix)
    if fp64_cholesky_supported(matrix):
        try:
            return fp64_cholesky(matrix)
        except (RuntimeError, ValueError):
            pass
    return linalg_dispatch("cholesky", matrix)


def block_feedback(sketch, signs, tile, damping):
    # Orthogonal congruence preserves the mean diagonal. Damping makes the
    # empirical sketches positive definite even with few calibration rows.
    hessian = sketch.to(device=signs.device, dtype=torch.float64)
    if hessian is sketch or hessian.data_ptr() == sketch.data_ptr():
        hessian = hessian.clone()
    if _pow2_rotate(hessian):
        hessian = _rotate_pow2_(hessian, signs, signs, inverse=False)
    else:
        hessian = rotate_matrix(hessian, signs, signs)
    mean = hessian.diagonal().mean()
    if not bool(torch.isfinite(hessian).all()) or mean < 0:
        raise ValueError("CPTC YAQA requires finite Hessian sketches with nonnegative trace")
    if mean == 0:
        return torch.zeros_like(hessian, dtype=torch.float32)
    hessian = hessian + hessian.T
    hessian.div_(2 * mean)
    hessian.diagonal().add_(damping)
    chol = _cholesky(hessian)
    feedback = _try_cptc_feedback(chol, tile)
    if feedback is not None:
        return feedback
    width = chol.shape[0]
    groups = width // tile
    diagonal = chol.reshape(groups, tile, groups, tile).diagonal(dim1=0, dim2=2).movedim(-1, 0)
    columns = chol.reshape(width, groups, tile).permute(1, 2, 0)
    feedback = _solve_triangular(diagonal.mT, columns, upper=True)
    feedback = feedback.permute(2, 0, 1).contiguous().view(width, width)
    index = torch.arange(groups, device=feedback.device)
    feedback.view(groups, tile, groups, tile)[index, :, index, :] = 0
    return feedback.float()


def _wavefront_tiles(weight, input_feedback, output_feedback, tile_rows, encode):
    """Quantize each tile after its right, lower and lower-right neighbors."""
    n, k = weight.shape
    device = weight.device
    row_count, col_count = n // tile_rows, k // TILE_COLUMNS
    row_offsets = torch.arange(tile_rows, device=device)
    col_offsets = torch.arange(TILE_COLUMNS, device=device)
    error = torch.zeros_like(weight)
    left_error = torch.zeros_like(weight)
    for diagonal in range(row_count + col_count - 2, -1, -1):
        row_tiles = torch.arange(max(0, diagonal - col_count + 1), min(row_count, diagonal + 1), device=device)
        col_tiles = diagonal - row_tiles
        rows = row_tiles[:, None] * tile_rows + row_offsets
        cols = col_tiles[:, None] * TILE_COLUMNS + col_offsets
        indices = (rows[:, :, None], cols[:, None, :])
        source = weight[indices]
        # left_error is L_out.T @ E with a block identity diagonal.
        # The right update therefore includes the bilinear cross term.
        below = torch.bmm(output_feedback[:, rows].permute(1, 2, 0), error[:, cols].permute(1, 0, 2))
        right = torch.bmm(left_error[rows], input_feedback[:, cols].permute(1, 0, 2))
        reconstructed = encode(source + below + right, row_tiles, col_tiles)
        residual = source - reconstructed
        error[indices] = residual
        left_error[indices] = residual + below


@torch.no_grad()
def quantize_calibrated_weight(
    weight, spec, sketch, *, device, seed, name, damping=0.01, loading=0.9,
    codebook_format=CPTC_CODEBOOK_E2M5,
):
    """Return rotated tile streams and two Rademacher sign vectors."""
    n, k = weight.shape
    device = as_torch_device(device)
    validate_codebook_format(codebook_format)
    tile_rows = validate_tile_shape(k, n, spec.block_size)
    generator = torch.Generator(device=device).manual_seed(seed + zlib.crc32(name.encode()))
    input_signs = torch.randint(0, 2, (k,), generator=generator, dtype=torch.int8, device=device).mul_(2).sub_(1)
    output_signs = torch.randint(0, 2, (n,), generator=generator, dtype=torch.int8, device=device).mul_(2).sub_(1)
    coefficients = torch.tensor(spec.coefficients(), dtype=torch.int32, device=device)
    native = encoder_ops(device, bits=spec.bits, trellis_depth=spec.trellis_depth)
    shape = (n // tile_rows, k // TILE_COLUMNS)
    packed = torch.empty((*shape, spec.block_bytes), dtype=torch.uint8, device=device)
    valid = torch.ones((), dtype=torch.bool, device=device)
    overflow = torch.zeros((), dtype=torch.bool, device=device)
    overflow_peak = torch.zeros((), dtype=torch.float32, device=device)
    with tf32_high_precision_guard(), torch.autocast(device_type=device.type, enabled=False):
        rotated = rotate_matrix(weight.to(device=device, dtype=torch.float32), input_signs, output_signs)
        indices = _indices(spec, device)
        if codebook_format == CPTC_CODEBOOK_BF16:
            table = fit_projection_codebook(
                rotated, spec, device=device, native=native, tile_rows=tile_rows,
                seed=seed ^ zlib.crc32(name.encode()) ^ 73421, loading=loading,
            )
            units = absolute_search_units(table)
            decoded = absolute_search_table(table, indices, spec, native, units)
            search_table = prepare_encode_table(decoded, spec, native)
            values = _lookup(indices, table.float())
            scales = None

            def encode(target, rows, cols):
                valid.logical_and_(torch.isfinite(target).all())
                paths = encode_absolute_blocks(target.flatten(1), search_table, spec, native, units)
                packed[rows, cols] = pack_states(paths, spec)
                return values[paths.long()].reshape_as(target)

            table = table.view(torch.int16)
        else:
            table = gaussian_table(spec, device)
            decoded = _lookup(indices, decode_e2m5(table))
            limits = _codebook_limits(decoded)
            table_loading = decoded.square().mean().sqrt() * loading
            if native is not None and device.type != "cpu" and spec.trellis_depth == 16:
                decoded = decoded.half()
            search_table = prepare_encode_table(decoded, spec, native)
            if codebook_format == CPTC_CODEBOOK_INSTREAM:
                scales = projection_scale_anchor(rotated, table_loading, device)

                def encode(target, rows, cols):
                    paths, reconstructed, finite = encode_scaled_parity(
                        target.flatten(1), SCALE_GROUP, table_loading, limits, decoded, spec, native, scales, search_table,
                    )
                    valid.logical_and_(finite)
                    packed[rows, cols] = pack_states(paths, spec)
                    return reconstructed.reshape_as(target)
            else:
                scales = torch.empty(shape, dtype=torch.float32, device=device)

                def encode(target, rows, cols):
                    blocks = target.flatten(1)
                    scale, paths, finite, block_overflow, block_peak, reconstructed = _encode_block_batch(
                        blocks, spec.block_size, table_loading, limits, decoded, spec, native, search_table,
                    )
                    valid.logical_and_(finite)
                    overflow.logical_or_(block_overflow)
                    overflow_peak.copy_(
                        torch.maximum(
                            overflow_peak,
                            torch.where(block_overflow, block_peak, overflow_peak.new_zeros(())),
                        )
                    )
                    packed[rows, cols] = pack_states(paths, spec)
                    scales[rows, cols] = scale
                    return reconstructed.reshape_as(target)

        input_feedback = block_feedback(sketch.input, input_signs, TILE_COLUMNS, damping)
        output_feedback = block_feedback(sketch.output, output_signs, tile_rows, damping)
        _wavefront_tiles(rotated, input_feedback, output_feedback, tile_rows, encode)
    if bool(overflow):
        raise ValueError(
            f"CPTC cannot encode this weight: a decoded block value reaches {float(overflow_peak):.6g}, "
            "which exceeds the float32 range; use a method with a wider scale format or keep "
            "the layer dense"
        )
    if not bool(valid):
        raise ValueError("CPTC YAQA cannot encode non-finite weights or feedback")
    return packed, table, coefficients, scales, input_signs, output_signs
