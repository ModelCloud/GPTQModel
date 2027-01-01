# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Frozen exported Paro coordinate system for a GSQ candidate adapter.

This module prepares the reconstruction problem; lifecycle integration and
native validation are separate. It does not enable GSQ in ParoConfig.
"""

import torch


# Row chunks bound the transient planes of the reference rotation and the
# exported-grid replay. Every row is transformed independently, so chunking
# changes only the live scratch size, not the arithmetic or its order.
_PARO_GSQ_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _row_chunk_rows(width):
    return max(1, _PARO_GSQ_CHUNK_ELEMENTS // max(1, int(width)))


def _prepare_basis(weight, inputs, pairs, theta, channel_scales, *, group_size, storage_dtype):
    """Validate the exported transform and resolve its work dtype and geometry."""
    from .gsq_scalar import _all_finite

    if weight.ndim != 2 or inputs.ndim != 2 or weight.shape[1] != inputs.shape[1]:
        raise ValueError("Paro GSQ requires [out,in] weights and [tokens,in] inputs")
    width = weight.shape[1]
    if min(weight.shape) == 0 or inputs.shape[0] == 0:
        raise ValueError("Paro GSQ requires nonempty weights and calibration")
    group = width if group_size == -1 else group_size
    if isinstance(group, bool) or not isinstance(group, int) or group <= 0 or group % 2 or width % group:
        raise ValueError("Paro GSQ requires an even group size dividing input width")
    if storage_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Paro GSQ requires a supported floating export dtype")
    if pairs.ndim != 2 or pairs.shape[1] != width or theta.shape != (pairs.shape[0], width // 2):
        raise ValueError("Paro GSQ rotation metadata dimensions do not match input width")
    if pairs.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError("Paro GSQ pairs must be integer permutations")
    grouped_pairs = pairs.reshape(pairs.shape[0], width // group, group).long()
    expected = torch.arange(group, device=pairs.device).expand_as(grouped_pairs)
    if not torch.equal(grouped_pairs.sort(dim=-1, stable=True).values, expected):
        raise ValueError("Paro GSQ pairs must be disjoint permutations within each group")
    if channel_scales.numel() != width:
        raise ValueError("Paro GSQ requires one exported channel scale per input")
    if any(t.device != weight.device for t in (inputs, pairs, theta, channel_scales)):
        raise ValueError("Paro GSQ tensors must share a device")
    if any(not t.is_floating_point() or not _all_finite(t)
           for t in (weight, inputs, theta, channel_scales)):
        raise ValueError("Paro GSQ requires finite floating weights, inputs and transform metadata")
    dtype = torch.float64 if torch.float64 in (weight.dtype, inputs.dtype) else torch.float32
    angles = theta.to(storage_dtype).to(dtype)
    scales = channel_scales.reshape(-1).to(storage_dtype).to(dtype)
    if not torch.isfinite(angles).all() or not torch.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Paro GSQ exported transform must remain finite with positive channel scales")
    return group, dtype, angles, scales


def _rotation_tables(pairs, angles, group, width):
    """Precompute the reference rotation indices and trigonometric tables."""
    num_groups = width // group
    half = group // 2
    pairs_view = pairs.to(device=angles.device, dtype=torch.long).view(
        pairs.shape[0], num_groups, half, 2,
    )
    theta_view = angles.view(angles.shape[0], num_groups, half)
    offsets = torch.arange(num_groups, device=angles.device, dtype=torch.long).unsqueeze(1) * group
    return pairs_view, torch.cos(theta_view), torch.sin(theta_view), offsets


def _apply_reference_rotation_inplace(part, pairs_view, cos_table, sin_table, offsets):
    """Apply the reference rotation in place with identical elementwise math.

    This mirrors ``_apply_rotation(fused_rotation=False)`` exactly, including
    its per-rotation rounding, but reuses the fresh chunk buffer instead of
    cloning a full plane per rotation.
    """
    rows = part.shape[0]
    num_groups, half = cos_table.shape[1:]
    for rot_idx in range(pairs_view.shape[0]):
        idx_i = (pairs_view[rot_idx, :, :, 0] + offsets).reshape(-1)
        idx_j = (pairs_view[rot_idx, :, :, 1] + offsets).reshape(-1)
        xi = part[:, idx_i].view(rows, num_groups, half)
        xj = part[:, idx_j].view(rows, num_groups, half)
        cos_t = cos_table[rot_idx].unsqueeze(0)
        sin_t = sin_table[rot_idx].unsqueeze(0)
        part[:, idx_i] = (xi * cos_t + xj * sin_t).reshape(rows, -1)
        part[:, idx_j] = (-xi * sin_t + xj * cos_t).reshape(rows, -1)
    return part


def _rotate_teacher(weight, pairs, angles, scales, group, dtype):
    rows, width = weight.shape
    out = torch.empty((rows, width), dtype=dtype, device=weight.device)
    pairs_view, cos_table, sin_table, offsets = _rotation_tables(pairs, angles, group, width)
    step = _row_chunk_rows(width)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        part = weight[start:end].to(dtype) / scales
        out[start:end] = _apply_reference_rotation_inplace(
            part, pairs_view, cos_table, sin_table, offsets,
        )
    return out


def _rotate_inputs(inputs, pairs, angles, scales, group, dtype):
    rows, width = inputs.shape
    out = torch.empty((rows, width), dtype=dtype, device=inputs.device)
    pairs_view, cos_table, sin_table, offsets = _rotation_tables(pairs, angles, group, width)
    step = _row_chunk_rows(width)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        part = inputs[start:end].to(dtype) * scales.view(1, -1)
        out[start:end] = _apply_reference_rotation_inplace(
            part, pairs_view, cos_table, sin_table,
            offsets,
        )
    return out


def _clean_input_diff(teacher, teacher_inputs, features, pairs, theta, channel_scales, *,
                      group_size, storage_dtype):
    """Return clean_features.float() - features.float() without a clean full plane."""
    from .gsq_scalar import _all_finite

    group, dtype, angles, scales = _prepare_basis(
        teacher, teacher_inputs, pairs, theta, channel_scales,
        group_size=group_size, storage_dtype=storage_dtype,
    )
    rows, width = teacher_inputs.shape
    diff = torch.empty((rows, width), dtype=torch.float32, device=teacher_inputs.device)
    pairs_view, cos_table, sin_table, offsets = _rotation_tables(pairs, angles, group, width)
    step = _row_chunk_rows(width)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        part = teacher_inputs[start:end].to(dtype) * scales.view(1, -1)
        transformed = _apply_reference_rotation_inplace(
            part, pairs_view, cos_table, sin_table, offsets,
        )
        if not _all_finite(transformed):
            raise ValueError("Paro GSQ transformed reconstruction problem is nonfinite")
        diff[start:end] = transformed.float() - features[start:end].float()
    return diff


def _replay_pseudo_weight(fitted, groups, pairs, angles, channel, *, group_size, storage_dtype):
    """Build the exported replay grid in bounded row chunks."""
    from .gsq_scalar import affine_codes

    rows, width = fitted.weight.shape
    out = torch.empty((rows, width), dtype=torch.float32, device=fitted.weight.device)
    stored_scales = fitted.scales.to(storage_dtype).float()
    pairs_view, cos_table, sin_table, offsets = _rotation_tables(
        pairs.flip(0), -angles.flip(0), group_size, width,
    )
    step = _row_chunk_rows(width)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        chunk_codes = affine_codes(
            fitted.weight[start:end], fitted.scales[start:end], fitted.zeros[start:end],
            groups, 4, packing="awq_gemm", scale_dtype=storage_dtype,
        ).float()
        chunk_scales = stored_scales[start:end][:, groups]
        chunk_zeros = fitted.zeros[start:end][:, groups].float()
        packed = chunk_scales * (chunk_codes - chunk_zeros)
        rotated = _apply_reference_rotation_inplace(
            packed, pairs_view, cos_table, sin_table, offsets,
        )
        rotated.mul_(channel)
        out[start:end] = rotated
    return out


def paro_gsq_basis(weight, inputs, pairs, theta, channel_scales, *, group_size, storage_dtype=torch.float16):
    """Return teacher W S^-1 R and calibration X S R in export coordinates.

    Runtime applies X S R, where S contains *exported reciprocal* channel
    scales. Do not substitute the optimizer's channel-scale parameters for S.
    Freeze angles/scales after their export dtype conversion. Accumulate the
    reference transform in at least FP32; this is not native FP16 kernel parity.
    """
    group, dtype, angles, scales = _prepare_basis(
        weight, inputs, pairs, theta, channel_scales,
        group_size=group_size, storage_dtype=storage_dtype,
    )
    transformed_teacher = _rotate_teacher(weight, pairs, angles, scales, group, dtype)
    transformed_inputs = _rotate_inputs(inputs, pairs, angles, scales, group, dtype)
    from .gsq_scalar import _all_finite

    if not _all_finite(transformed_teacher) or not _all_finite(transformed_inputs):
        raise ValueError("Paro GSQ transformed reconstruction problem is nonfinite")
    return transformed_teacher, transformed_inputs


def refine_paro_export(result, *, teacher, inputs, group_size, config=None, storage_dtype=torch.float16,
                       teacher_inputs=None):
    """Fit the affine grid after rotation export; return tensors and diagnostics.

    The returned dictionary deliberately excludes initializer train/validation
    losses: callers must not relabel those as post-GSQ losses. Rotation metadata
    remains owned by ``result``. Optional row-aligned ``teacher_inputs`` encode
    clean targets while ``inputs`` encode noisy runtime activations. In that
    case losses omit the candidate-independent asymmetric constant; they can
    be negative and are not normalized clean-target MSE. This low-level adapter
    is not processor wiring.
    """
    from .config import normalize_gsq_config
    from .gsq_scalar import refine_affine_scalar

    config = normalize_gsq_config(config)

    def retained(before=None, after=None, history=None):
        return {"pack_weight": result.pack_weight.clone(), "pseudo_weight": result.pseudo_weight.clone(),
                    "q_scales": result.q_scales.clone(), "q_zeros": result.q_zeros.clone(),
                    "before": before, "after": after, "history": [] if history is None else history}

    if config is None or not config.enabled:
        return retained()
    if storage_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Paro GSQ fitting requires FP16 or BF16 exported metadata")
    target, features = paro_gsq_basis(teacher, inputs, result.pairs, result.theta,
                                     result.channel_scales, group_size=group_size, storage_dtype=storage_dtype)
    cross = None
    if teacher_inputs is not None:
        if teacher_inputs.shape != inputs.shape:
            raise ValueError("Paro GSQ clean/noisy inputs must have identical row-aligned shapes")
        diff = _clean_input_diff(teacher, teacher_inputs, features, result.pairs, result.theta,
                                 result.channel_scales, group_size=group_size, storage_dtype=storage_dtype)
        # E = candidate - teacher; expand ||X_noisy E^T -
        # (X_clean-X_noisy) teacher^T||^2 and omit its constant.
        features32 = features.float()
        cross = diff.T @ features32
        del diff, features32
    width = teacher.shape[1]
    group = width if group_size == -1 else group_size
    groups = torch.arange(width, device=teacher.device) // group
    fitted = refine_affine_scalar(
        result.pack_weight.to(storage_dtype), result.q_scales.to(storage_dtype), result.q_zeros, groups,
        target=target, bits=4, config=config, inputs=features, cross_moment=cross,
        packing="awq_gemm", scale_dtype=storage_dtype)
    if fitted.after >= fitted.before:
        return retained(fitted.before, fitted.after, fitted.history)
    # Replay must use the actual packed grid, not merely the floating transport
    # weights: export casts can otherwise desynchronize replay and inference.
    angles = result.theta.to(storage_dtype).float()
    channel = result.channel_scales.to(storage_dtype).float().reshape(-1)
    pseudo = _replay_pseudo_weight(fitted, groups, result.pairs, angles, channel,
                                   group_size=group, storage_dtype=storage_dtype)
    return {"pack_weight": fitted.weight, "pseudo_weight": pseudo, "q_scales": fitted.scales, "q_zeros": fitted.zeros,
                "before": fitted.before, "after": fitted.after, "history": fitted.history}
