# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room DuQuant W4A4 solver.

DuQuant smooths channel magnitudes, searches block rotations that spread
activation outliers across each block, balances channel peaks with a zigzag
permutation, and then encodes the transformed weight with the asymmetric
four-bit grid from :mod:`gptqmodel.quantization.duquant_codec`.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D

from ..looper.named_module import NamedModule
from ..nn_modules.qlinear._numerics import fp32_epilogue_context
from ..utils.logger import setup_logger
from . import duquant_codec as codec


log = setup_logger()

__all__ = [
    "DuQuantResult",
    "DuQuant",
    "RotationSearchResult",
    "fit_duquant",
    "search_rotation",
    "rotation_score",
    "build_zigzag_permutation",
    "compute_smoothing_scale",
    "apply_block_rotation",
    "duquant_forward",
    "duquant_effective_weight",
]


@dataclass
class DuQuantResult:
    """Packed DuQuant payload for one linear projection."""

    codes: torch.Tensor
    delta: torch.Tensor
    zero: torch.Tensor
    smooth_scale: torch.Tensor
    perm: torch.Tensor
    rotations: torch.Tensor
    in_features: int
    out_features: int
    bits: int
    activation_bits: int
    block_size: int
    shared_rotation: bool
    layout_version: str
    alpha: float
    clip_ratio_weight: float
    clip_ratio_activation: float
    max_rotation_steps: int
    permutation_rounds: int
    rotation_seed: int
    smoothing: bool
    bias: Optional[torch.Tensor] = None
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RotationSearchResult:
    rotation: torch.Tensor
    exchange_ids: List[int]
    scores: List[float]
    selected_steps: int
    peak: float


_BASE_CACHE: Dict[Tuple[int, int], torch.Tensor] = {}
_BASE_LOCK = threading.Lock()

# Bound row chunks by one FP32 plane of this many elements.  Large matrices
# process a bounded row window at a time instead of materializing several
# full FP32 planes.
_CHUNK_VALUES = 4 << 20
_VALIDATE_CHUNK_VALUES = 4 << 20


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"DuQuant {name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"DuQuant {name} must be a non-negative integer, got {value!r}.")
    return int(value)


def _validate_2d(
    tensor: torch.Tensor, name: str, columns: Optional[int] = None, *, allow_empty_rows: bool = False
):
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        raise ValueError(f"DuQuant {name} must be a two-dimensional tensor.")
    if tensor.shape[1] == 0 or (tensor.shape[0] == 0 and not allow_empty_rows):
        raise ValueError(f"DuQuant {name} must be non-empty.")
    if not tensor.is_floating_point():
        raise ValueError(f"DuQuant {name} must be floating point.")
    if columns is not None and int(tensor.shape[1]) != int(columns):
        raise ValueError(f"DuQuant {name} has {tensor.shape[1]} input features, expected {columns}.")
    return tensor


def _validate_finite_2d(
    tensor: torch.Tensor, name: str, columns: Optional[int] = None, *, allow_empty_rows: bool = False
):
    tensor = _validate_2d(tensor, name, columns, allow_empty_rows=allow_empty_rows)
    rows, width = int(tensor.shape[0]), int(tensor.shape[1])
    rows_per_chunk = max(1, _VALIDATE_CHUNK_VALUES // max(1, width))
    for start in range(0, rows, rows_per_chunk):
        if not bool(torch.isfinite(tensor[start : min(start + rows_per_chunk, rows)]).all()):
            raise ValueError(f"DuQuant {name} must contain only finite values.")
    return tensor


def _rows_per_chunk(columns: int) -> int:
    return max(1, _CHUNK_VALUES // max(1, int(columns)))


def _column_max_abs(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Column-wise maximum absolute value without a full FP32 copy."""

    rows, columns = int(tensor.shape[0]), int(tensor.shape[1])
    result = torch.zeros((columns,), dtype=torch.float32, device=device)
    if rows == 0:
        return result
    rows_per_chunk = _rows_per_chunk(columns)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        values = tensor[start:stop].to(device=device, dtype=torch.float32).abs()
        if values.requires_grad:
            # Match max(dim=0) by keeping the first row on ties across chunks.
            chunk = values.max(dim=0).values
            result = torch.where(chunk > result, chunk, result)
        else:
            torch.maximum(result, values.amax(dim=0), out=result)
    return result


def _all_finite_rows(tensor: torch.Tensor) -> bool:
    rows, columns = int(tensor.shape[0]), int(tensor.shape[1])
    rows_per_chunk = max(1, _VALIDATE_CHUNK_VALUES // max(1, columns))
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        if not bool(torch.isfinite(tensor[start:stop]).all()):
            return False
    return True


def _rotation_base(block_size: int, seed: int) -> torch.Tensor:
    """Return a cached CPU FP32 orthogonal base with a uniform first row."""

    key = (block_size, seed)
    with _BASE_LOCK:
        cached = _BASE_CACHE.get(key)
        if cached is not None:
            return cached
    dtype = torch.float32
    if block_size == 1:
        base = torch.ones((1, 1), dtype=dtype, device="cpu")
    else:
        eye = torch.eye(block_size, dtype=dtype, device="cpu")
        v = torch.zeros(block_size, dtype=dtype, device="cpu")
        v[0] = 1.0
        v = v - torch.full((block_size,), 1.0 / math.sqrt(block_size), dtype=dtype, device="cpu")
        denom = float(torch.dot(v, v))
        house = eye - (2.0 / denom) * torch.outer(v, v)
        # The Householder reflection above has a uniform first row of
        # +/-1/sqrt(B); verify the sign convention numerically.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        random = torch.randn((block_size - 1, block_size - 1), generator=generator, dtype=dtype, device="cpu")
        q, r = torch.linalg.qr(random)
        diag = torch.diagonal(r)
        signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
        q = q * signs.unsqueeze(0)
        embedded = torch.eye(block_size, dtype=dtype, device="cpu")
        embedded[1:, 1:] = q
        # Left-multiplying by the embedded random orthogonal block preserves
        # the Householder matrix's uniform first row.
        with fp32_epilogue_context("cpu"):
            base = embedded @ house
    base = base.contiguous()
    with _BASE_LOCK:
        cached = _BASE_CACHE.get(key)
        if cached is None:
            _BASE_CACHE[key] = base
            cached = base
    return cached


def _first_extreme_index(values: torch.Tensor, *, maximum: bool) -> int:
    flat = values.reshape(-1)
    extreme = flat.max() if maximum else flat.min()
    matches = torch.nonzero(flat == extreme, as_tuple=False)
    return int(matches[0, 0])


def _exchange_matrix(block_size: int, index: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    order = torch.arange(block_size, device=device)
    order[0], order[index] = order[index].clone(), order[0].clone()
    matrix = torch.zeros((block_size, block_size), dtype=dtype, device=device)
    matrix[order, torch.arange(block_size, device=device)] = 1.0
    return matrix


def rotation_score(values: torch.Tensor, objective: str = "max_abs") -> float:
    if objective == "max_abs":
        return float(values.abs().max().item())
    if objective == "range":
        return float((values.max() - values.min()).item())
    raise ValueError(f"DuQuant rotation objective must be 'max_abs' or 'range', got {objective!r}.")


def search_rotation(
    values: torch.Tensor,
    *,
    max_steps: int = 256,
    seed: int = 0,
    objective: str = "max_abs",
    exchange_index: str = "channel",
    block_size: Optional[int] = None,
) -> RotationSearchResult:
    """Search a prefix of block rotations for one ``[rows, B]`` block."""

    values = _validate_finite_2d(values, "rotation values")
    if block_size is None:
        block_size = int(values.shape[1])
    block_size = int(block_size)
    if exchange_index not in ("channel", "token"):
        raise ValueError(f"DuQuant exchange_index must be 'channel' or 'token', got {exchange_index!r}.")
    if exchange_index == "token":
        if values.shape[1] % block_size:
            raise ValueError(
                f"DuQuant token-index rotation needs width divisible by {block_size}, got {values.shape[1]}."
            )
        work = values.to(torch.float32).reshape(-1, block_size)
    else:
        if values.shape[1] != block_size:
            raise ValueError(f"DuQuant channel-index rotation needs width {block_size}, got {values.shape[1]}.")
        work = values.to(torch.float32)
    max_steps = _validate_nonnegative_int(max_steps, "max_rotation_steps")
    seed = _validate_nonnegative_int(seed, "rotation_seed")
    if objective not in ("max_abs", "range"):
        raise ValueError(f"DuQuant rotation objective must be 'max_abs' or 'range', got {objective!r}.")
    device = values.device
    base = _rotation_base(block_size, seed).to(device=device)
    identity = torch.eye(block_size, dtype=torch.float32, device=device)
    current = work
    scores = [rotation_score(current, objective)]
    best_score = scores[0]
    best_prefix = 0
    best_rotation = identity.clone()
    exchange_ids: List[int] = []
    accumulated = identity.clone()

    for _ in range(max_steps):
        if exchange_index == "channel":
            channel_max = current.abs().max(dim=0).values
            exchange_id = _first_extreme_index(channel_max, maximum=True)
        else:
            flat = current.reshape(-1)
            max_pos = _first_extreme_index(flat, maximum=True)
            min_pos = _first_extreme_index(flat, maximum=False)
            max_row = max_pos // block_size
            min_row = min_pos // block_size
            max_value = flat[max_pos]
            min_value = flat[min_pos]
            exchange_id = max_row if abs(float(max_value)) > abs(float(min_value)) else min_row
            exchange_id = exchange_id % block_size
        exchange_ids.append(int(exchange_id))
        order = torch.arange(block_size, device=device)
        order[0], order[exchange_id] = order[exchange_id].clone(), order[0].clone()
        step = base[order][:, order]
        with fp32_epilogue_context(device.type):
            current = current @ step
            accumulated = accumulated @ step
        score = rotation_score(current, objective)
        scores.append(score)
        if score < best_score:
            best_score = score
            best_prefix = len(exchange_ids)
            best_rotation = accumulated.clone()

    return RotationSearchResult(
        rotation=best_rotation,
        exchange_ids=exchange_ids,
        scores=scores,
        selected_steps=best_prefix,
        peak=best_score,
    )


def build_zigzag_permutation(values: torch.Tensor, block_size: int) -> torch.Tensor:
    if not isinstance(values, torch.Tensor) or values.ndim != 1:
        raise ValueError("DuQuant channel values must be a 1-D tensor.")
    if values.numel() == 0:
        raise ValueError("DuQuant channel values must be non-empty.")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("DuQuant channel values must be finite.")
    block_size = _validate_positive_int(block_size, "block_size")
    in_features = int(values.numel())
    if in_features % block_size:
        raise ValueError(f"DuQuant block_size {block_size} must divide in_features {in_features}.")
    blocks = in_features // block_size
    _, order = torch.sort(values.to(torch.float32), descending=True, stable=True)
    buckets: List[List[int]] = [[] for _ in range(blocks)]
    current = 0
    ascending = True
    for index in order.tolist():
        buckets[current].append(index)
        if ascending:
            current += 1
            if current == blocks:
                current = blocks - 1
                ascending = False
        else:
            current -= 1
            if current == -1:
                current = 0
                ascending = True
    flattened = [index for bucket in buckets for index in bucket]
    return torch.tensor(flattened, dtype=torch.int32, device=values.device)


def _smoothing_scale_from_columns(
    channel_act: torch.Tensor,
    channel_weight: torch.Tensor,
    alpha: float,
    min_scale: float,
    max_scale: float,
) -> torch.Tensor:
    dead = (channel_act <= 0) | (channel_weight <= 0)
    safe_act = torch.where(dead, torch.ones_like(channel_act), channel_act)
    safe_weight = torch.where(dead, torch.ones_like(channel_weight), channel_weight)
    ratio = safe_act.pow(alpha) / safe_weight.pow(1.0 - alpha)
    ratio = torch.where(dead, torch.ones_like(ratio), ratio)
    ratio = torch.clamp(ratio, min=float(min_scale), max=float(max_scale))
    scale = ratio.to(torch.float16)
    if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError("DuQuant smoothing scale is not representable as positive float16.")
    return scale


def _validate_smoothing_alpha(alpha) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError("DuQuant alpha must be a finite number.")
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("DuQuant alpha must be in [0, 1].")
    return alpha


def compute_smoothing_scale(
    weight: torch.Tensor,
    activations: torch.Tensor,
    alpha: float = 0.6,
    *,
    min_scale: float = codec.MIN_SCALE,
    max_scale: float = codec.MAX_SCALE,
) -> torch.Tensor:
    weight = _validate_finite_2d(weight, "weight")
    activations = _validate_finite_2d(activations, "activations", columns=int(weight.shape[1]))
    alpha = _validate_smoothing_alpha(alpha)
    device = weight.device
    channel_act = _column_max_abs(activations, device)
    channel_weight = _column_max_abs(weight, device)
    return _smoothing_scale_from_columns(channel_act, channel_weight, alpha, min_scale, max_scale)


def _compute_smoothing_scale_validated(
    weight: torch.Tensor,
    activations: torch.Tensor,
    alpha: float,
    *,
    min_scale: float = codec.MIN_SCALE,
    max_scale: float = codec.MAX_SCALE,
) -> torch.Tensor:
    """Compute the smoothing scale for tensors whose shape and finiteness were validated."""

    alpha = _validate_smoothing_alpha(alpha)
    device = weight.device
    channel_act = _column_max_abs(activations, device)
    channel_weight = _column_max_abs(weight, device)
    return _smoothing_scale_from_columns(channel_act, channel_weight, alpha, min_scale, max_scale)


def apply_block_rotation(x: torch.Tensor, rotations: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply a shared or per-block rotation on the last dimension of ``x``."""

    if not isinstance(x, torch.Tensor) or x.ndim < 1:
        raise ValueError("DuQuant rotation input must be a tensor.")
    in_features = int(x.shape[-1])
    block_size = _validate_positive_int(block_size, "block_size")
    if in_features % block_size:
        raise ValueError(f"DuQuant block_size {block_size} must divide input width {in_features}.")
    blocks = in_features // block_size
    if rotations.ndim != 3 or rotations.shape[1:] != (block_size, block_size):
        raise ValueError(
            f"DuQuant rotations must have shape (L, {block_size}, {block_size}), got {tuple(rotations.shape)}."
        )
    if rotations.shape[0] not in (1, blocks):
        raise ValueError(f"DuQuant rotations need 1 shared or {blocks} per-block matrices, got {rotations.shape[0]}.")
    shape = x.shape
    grouped = x.reshape(*shape[:-1], blocks, block_size)
    with fp32_epilogue_context(x.device.type):
        if rotations.shape[0] == 1:
            out = torch.matmul(grouped, rotations[0])
        else:
            out = torch.einsum("...ki,kij->...kj", grouped, rotations)
    return out.reshape(shape)


def _apply_block_rotation_inplace(x: torch.Tensor, rotations: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply a block rotation to a contiguous FP32 plane in bounded row chunks."""

    rows, columns = int(x.shape[0]), int(x.shape[1])
    rows_per_chunk = _rows_per_chunk(columns)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        rotated = apply_block_rotation(x[start:stop], rotations, block_size)
        x[start:stop].copy_(rotated)
    return x


def _permute_columns_inplace(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    rows, columns = int(x.shape[0]), int(x.shape[1])
    rows_per_chunk = _rows_per_chunk(columns)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        chunk = x[start:stop]
        chunk.copy_(chunk[:, perm])
    return x


def _transform_activation_rows(
    x: torch.Tensor,
    smooth_scale: torch.Tensor,
    rotations: torch.Tensor,
    perm: torch.Tensor,
    permutation_enabled: bool,
    block_size: int,
    clip_ratio: float,
    chunk_values: int = _CHUNK_VALUES,
) -> torch.Tensor:
    """Apply the DuQuant activation transform in bounded row chunks.

    Returns a contiguous FP32 ``[rows, in_features]`` plane.  The output
    itself is the activation operand consumed by the GEMM; all intermediate
    rotation, permutation and quantization planes are bounded by
    ``chunk_values`` elements.
    """

    in_features = int(x.shape[-1])
    rows = 1
    for dimension in x.shape[:-1]:
        rows *= int(dimension)
    scale = smooth_scale.to(device=x.device, dtype=torch.float32)
    rotations_f = rotations.to(device=x.device, dtype=torch.float32)
    perm_index = perm.to(device=x.device, dtype=torch.long)
    rows_per_chunk = max(1, int(chunk_values) // max(1, in_features))
    clip_ratio = codec.validate_clip_ratio(clip_ratio, "clip_ratio")

    def transform_chunk(rows_slice: torch.Tensor) -> torch.Tensor:
        chunk = rows_slice.to(device=x.device, dtype=torch.float32)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("DuQuant forward input must be finite.")
        chunk = chunk / scale.unsqueeze(0)
        if rotations_f.shape[0] >= 1:
            chunk = apply_block_rotation(chunk, rotations_f[0], block_size)
        if permutation_enabled:
            chunk = chunk[:, perm_index]
        if rotations_f.shape[0] >= 2:
            chunk = apply_block_rotation(chunk, rotations_f[1], block_size)
        if not bool(torch.isfinite(chunk).all()):
            raise ValueError("DuQuant input must be finite in float32.")
        codes, delta, zero = codec._quantize_affine_trusted(chunk, clip_ratio)
        del chunk
        decoded = codec._dequantize_affine_trusted(codes, delta, zero)
        del codes, delta, zero
        return decoded

    if rows == 0:
        return torch.empty((0, in_features), dtype=torch.float32, device=x.device)
    flat = x.reshape(rows, in_features)
    if rows <= rows_per_chunk:
        return transform_chunk(flat)
    transformed = torch.empty((rows, in_features), dtype=torch.float32, device=x.device)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        transformed[start:stop].copy_(transform_chunk(flat[start:stop]))
    return transformed


def _fit_rotations(
    activations: torch.Tensor,
    block_size: int,
    *,
    max_steps: int,
    seed: int,
    shared_rotation: bool,
    objective: str,
    exchange_index: str,
) -> torch.Tensor:
    """Search rotations on activation blocks and return FP16 readback matrices."""

    rows, in_features = int(activations.shape[0]), int(activations.shape[1])
    blocks = in_features // block_size
    if shared_rotation:
        grouped = activations.reshape(rows, blocks, block_size)
        stacked = grouped.permute(1, 0, 2).reshape(blocks * rows, block_size)
        result = search_rotation(
            stacked,
            max_steps=max_steps,
            seed=seed,
            objective=objective,
            exchange_index=exchange_index,
        )
        matrices = result.rotation.unsqueeze(0)
    else:
        matrices = []
        grouped = activations.reshape(rows, blocks, block_size)
        for index in range(blocks):
            result = search_rotation(
                grouped[:, index, :],
                max_steps=max_steps,
                seed=seed,
                objective=objective,
                exchange_index=exchange_index,
            )
            matrices.append(result.rotation)
        matrices = torch.stack(matrices, dim=0)
    stored = matrices.to(torch.float16)
    if not bool(torch.isfinite(stored).all()):
        raise ValueError("DuQuant rotation matrix overflowed float16 storage.")
    return stored


def _linear_rows_weight_t(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows = int(x.shape[0])
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    out = torch.empty((rows, out_features), dtype=torch.float32, device=x.device)
    if rows == 0 or out_features == 0:
        return out
    rows_per_tile = max(1, _CHUNK_VALUES // max(1, in_features))
    for start in range(0, out_features, rows_per_tile):
        stop = min(start + rows_per_tile, out_features)
        tile = weight[start:stop].to(device=x.device, dtype=torch.float32)
        out[:, start:stop].copy_(torch.nn.functional.linear(x, tile))
    return out


def _inverse_weight_chunk(
    weight: torch.Tensor,
    rotations: torch.Tensor,
    inverse_perm: Optional[torch.Tensor],
    smooth_scale: torch.Tensor,
    block_size: int,
    permutation_rounds: bool,
) -> torch.Tensor:
    if rotations.shape[0] >= 2:
        weight = apply_block_rotation(weight, rotations[1].transpose(-1, -2), block_size)
    if permutation_rounds:
        weight = weight[:, inverse_perm]
    if rotations.shape[0] >= 1:
        weight = apply_block_rotation(weight, rotations[0].transpose(-1, -2), block_size)
    return weight / smooth_scale.unsqueeze(0)


def _inverse_weight_inplace(
    weight: torch.Tensor,
    rotations: torch.Tensor,
    inverse_perm: Optional[torch.Tensor],
    smooth_scale: torch.Tensor,
    block_size: int,
    permutation_rounds: bool,
) -> torch.Tensor:
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    rows_per_chunk = _rows_per_chunk(columns)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        chunk = _inverse_weight_chunk(
            weight[start:stop],
            rotations,
            inverse_perm,
            smooth_scale,
            block_size,
            permutation_rounds,
        )
        weight[start:stop].copy_(chunk)
    return weight


def _iter_effective_weight_chunks(
    codes: torch.Tensor,
    delta: torch.Tensor,
    zero: torch.Tensor,
    rotations: torch.Tensor,
    perm: torch.Tensor,
    smooth_scale: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    block_size: int,
    permutation_rounds: bool,
):
    """Yield ``(start, stop, chunk)`` FP32 effective-weight row chunks."""

    device = codes.device
    rotations_f = rotations.to(device=device, dtype=torch.float32)
    inverse_perm = (
        torch.argsort(perm.to(device=device), stable=True).long() if permutation_rounds else None
    )
    scale = smooth_scale.to(device=device, dtype=torch.float32)
    rows_per_chunk = _rows_per_chunk(in_features)
    for start in range(0, out_features, rows_per_chunk):
        stop = min(start + rows_per_chunk, out_features)
        decoded = codec._decode_weight_trusted(
            codes[start:stop],
            delta[start:stop],
            zero[start:stop],
            in_features=in_features,
        )
        chunk = _inverse_weight_inplace(
            decoded,
            rotations_f,
            inverse_perm,
            scale,
            block_size,
            permutation_rounds,
        )
        yield start, stop, chunk
        del chunk, decoded


def _weight_mse(result: DuQuantResult, source: torch.Tensor) -> float:
    device = source.device
    rotations = result.rotations.to(device=device, dtype=torch.float32)
    permutation_rounds = bool(result.permutation_rounds)
    inverse_perm = (
        torch.argsort(result.perm.to(device=device), stable=True).long() if permutation_rounds else None
    )
    scale = result.smooth_scale.to(device=device, dtype=torch.float32)
    codes = result.codes.to(device=device)
    delta = result.delta.to(device=device)
    zero = result.zero.to(device=device)
    rows_per_chunk = _rows_per_chunk(result.in_features)
    total = 0.0
    for start in range(0, result.out_features, rows_per_chunk):
        stop = min(start + rows_per_chunk, result.out_features)
        decoded = codec._decode_weight_trusted(
            codes[start:stop],
            delta[start:stop],
            zero[start:stop],
            in_features=result.in_features,
        )
        effective = _inverse_weight_inplace(
            decoded,
            rotations,
            inverse_perm,
            scale,
            result.block_size,
            permutation_rounds,
        )
        source_chunk = source[start:stop].to(device=device, dtype=torch.float32)
        effective.sub_(source_chunk)
        effective.square_()
        total += float(effective.sum().item())
        del effective, decoded, source_chunk
    return total / (result.out_features * result.in_features)


def _encode_weight_transformed_chunks(
    weight: torch.Tensor,
    smooth: torch.Tensor,
    rotations: torch.Tensor,
    perm: torch.Tensor,
    *,
    rotation_enabled: bool,
    permutation_enabled: bool,
    block_size: int,
    clip_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale, transform and encode weight rows without a full FP32 plane."""

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    packed = torch.empty(
        (out_features, codec.packed_bytes(in_features)), dtype=torch.uint8, device=device
    )
    delta = torch.empty((out_features,), dtype=torch.float16, device=device)
    zero = torch.empty((out_features,), dtype=torch.int16, device=device)
    rows_per_chunk = _rows_per_chunk(in_features)
    perm_long = perm.long()
    for start in range(0, out_features, rows_per_chunk):
        stop = min(start + rows_per_chunk, out_features)
        source = weight[start:stop].detach()
        if source.dtype == torch.float32 and source.device == device:
            chunk = source * smooth.unsqueeze(0)
        else:
            chunk = source.to(device=device, dtype=torch.float32, copy=True)
            chunk.mul_(smooth.unsqueeze(0))
        if rotation_enabled:
            _apply_block_rotation_inplace(chunk, rotations[0], block_size)
        if permutation_enabled:
            _permute_columns_inplace(chunk, perm_long)
        if rotation_enabled and rotations.shape[0] >= 2:
            _apply_block_rotation_inplace(chunk, rotations[1], block_size)
        if not _all_finite_rows(chunk):
            raise ValueError("DuQuant transform produced non-finite values.")
        codes, chunk_delta, chunk_zero = codec._quantize_affine_rows(
            chunk, clip_ratio, validate=False
        )
        packed[start:stop].copy_(codec._pack_codes_trusted(codes))
        delta[start:stop].copy_(chunk_delta)
        zero[start:stop].copy_(chunk_zero)
    return packed, delta, zero


def fit_duquant(
    weight: torch.Tensor,
    activations: torch.Tensor,
    *,
    bits: int = 4,
    activation_bits: int = 4,
    block_size: int = 128,
    shared_rotation: bool = False,
    max_rotation_steps: int = 256,
    permutation_rounds: int = 1,
    alpha: float = 0.6,
    clip_ratio_weight: float = codec.DEFAULT_CLIP_RATIO_WEIGHT,
    clip_ratio_activation: float = codec.DEFAULT_CLIP_RATIO_ACTIVATION,
    rotation_seed: int = 0,
    smoothing: bool = True,
    layout_version: str = codec.LAYOUT_VERSION,
    objective: str = "max_abs",
    exchange_index: str = "channel",
) -> DuQuantResult:
    """Fit a projection. An empty calibration matrix uses identity transforms."""

    weight = _validate_finite_2d(weight, "weight")
    activations = _validate_2d(
        activations, "activations", columns=int(weight.shape[1]), allow_empty_rows=True
    )
    bits = codec.validate_bits(bits)
    activation_bits = codec.validate_activation_bits(activation_bits)
    block_size = codec.validate_block_size(block_size)
    max_rotation_steps = _validate_nonnegative_int(max_rotation_steps, "max_rotation_steps")
    if isinstance(permutation_rounds, bool) or not isinstance(permutation_rounds, int):
        raise ValueError("DuQuant permutation_rounds must be 0 or 1.")
    if permutation_rounds not in (0, 1):
        raise ValueError("DuQuant permutation_rounds must be 0 or 1.")
    if permutation_rounds and max_rotation_steps == 0:
        raise ValueError("DuQuant permutation_rounds requires max_rotation_steps > 0.")
    if not isinstance(smoothing, bool):
        raise TypeError("DuQuant smoothing must be a bool.")
    if not isinstance(shared_rotation, bool):
        raise TypeError("DuQuant shared_rotation must be a bool.")
    rotation_seed = _validate_nonnegative_int(rotation_seed, "rotation_seed")
    if layout_version != codec.LAYOUT_VERSION:
        raise ValueError(f"DuQuant layout_version must be {codec.LAYOUT_VERSION!r}, got {layout_version!r}.")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("DuQuant alpha must be finite and in [0, 1].")
    clip_ratio_weight = codec.validate_clip_ratio(clip_ratio_weight, "clip_ratio_weight")
    clip_ratio_activation = codec.validate_clip_ratio(clip_ratio_activation, "clip_ratio_activation")
    if objective not in ("max_abs", "range"):
        raise ValueError("DuQuant objective must be 'max_abs' or 'range'.")
    if exchange_index not in ("channel", "token"):
        raise ValueError("DuQuant exchange_index must be 'channel' or 'token'.")

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    rotation_enabled = max_rotation_steps > 0
    if rotation_enabled:
        codec.validate_block_size(block_size, in_features)
    else:
        codec.validate_block_size(block_size)
    device = weight.device
    with fp32_epilogue_context(device.type):
        has_calibration = int(activations.shape[0]) > 0
        act_rows = int(activations.shape[0])
        rows_per_chunk = _rows_per_chunk(in_features)
        # Stage raw activations on the weight device and validate finiteness
        # there, so CPU calibration rows avoid a full-size CPU finite scan.
        act_scaled = torch.empty((act_rows, in_features), dtype=torch.float32, device=device)
        for start in range(0, act_rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, act_rows)
            chunk = act_scaled[start:stop]
            chunk.copy_(activations[start:stop].detach())
            if not bool(torch.isfinite(chunk).all()):
                raise ValueError("DuQuant activations must contain only finite values.")

        if smoothing and has_calibration:
            smooth_fp16 = _compute_smoothing_scale_validated(weight.detach(), act_scaled, alpha)
        else:
            smooth_fp16 = torch.ones(in_features, dtype=torch.float16, device=device)
        smooth = smooth_fp16.to(torch.float32)

        # Scale the staged plane in place so no temporary FP32 plane is held
        # beside the activation operand.
        for start in range(0, act_rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, act_rows)
            act_scaled[start:stop].div_(smooth.unsqueeze(0))

        rotations: Optional[torch.Tensor] = None
        rotation_stage_1: Optional[torch.Tensor] = None
        rotation_stage_2: Optional[torch.Tensor] = None
        weight_rotations: Optional[torch.Tensor] = None
        if rotation_enabled and has_calibration:
            rotation_stage_1_fp16 = _fit_rotations(
                act_scaled,
                block_size,
                max_steps=max_rotation_steps,
                seed=rotation_seed,
                shared_rotation=shared_rotation,
                objective=objective,
                exchange_index=exchange_index,
            )
            rotation_stage_1 = rotation_stage_1_fp16.to(torch.float32)
            _apply_block_rotation_inplace(act_scaled, rotation_stage_1, block_size)

        if permutation_rounds and has_calibration:
            channel_peaks = _column_max_abs(act_scaled, device)
            perm = build_zigzag_permutation(channel_peaks, block_size)
            perm_long = perm.long()
            _permute_columns_inplace(act_scaled, perm_long)
        else:
            perm = torch.arange(in_features, dtype=torch.int32, device=device)

        if rotation_enabled and has_calibration:
            if permutation_rounds:
                rotation_stage_2_fp16 = _fit_rotations(
                    act_scaled,
                    block_size,
                    max_steps=max_rotation_steps,
                    seed=rotation_seed,
                    shared_rotation=shared_rotation,
                    objective=objective,
                    exchange_index=exchange_index,
                )
                rotation_stage_2 = rotation_stage_2_fp16.to(torch.float32)
                _apply_block_rotation_inplace(act_scaled, rotation_stage_2, block_size)
                weight_rotations = torch.stack((rotation_stage_1, rotation_stage_2), dim=0)
                rotations = torch.stack((rotation_stage_1_fp16, rotation_stage_2_fp16), dim=0)
            else:
                weight_rotations = rotation_stage_1.unsqueeze(0)
                rotations = rotation_stage_1_fp16.unsqueeze(0)
        else:
            shape = codec.rotation_shape(
                in_features,
                block_size,
                rotation=rotation_enabled,
                permutation=bool(permutation_rounds),
                shared_rotation=shared_rotation,
            )
            if rotation_enabled:
                # The checkpoint loader gets the shape from the configured stages.
                identity = torch.eye(block_size, dtype=torch.float16, device=device)
                rotations = identity.expand(shape).contiguous()
            else:
                rotations = torch.empty(shape, dtype=torch.float16, device=device)

        if not _all_finite_rows(act_scaled):
            raise ValueError("DuQuant transform produced non-finite values.")
        del act_scaled
        if weight_rotations is not None:
            codes, delta, zero = _encode_weight_transformed_chunks(
                weight,
                smooth,
                weight_rotations,
                perm,
                rotation_enabled=True,
                permutation_enabled=bool(permutation_rounds and has_calibration),
                block_size=block_size,
                clip_ratio=clip_ratio_weight,
            )
        else:
            codes, delta, zero = _encode_weight_transformed_chunks(
                weight,
                smooth,
                torch.empty((0, 1, block_size, block_size), dtype=torch.float32, device=device),
                perm,
                rotation_enabled=False,
                permutation_enabled=False,
                block_size=block_size,
                clip_ratio=clip_ratio_weight,
            )
        if perm.dtype != torch.int32:
            perm = perm.to(torch.int32)
        if smooth_fp16.dtype != torch.float16:
            smooth_fp16 = smooth_fp16.to(torch.float16)
        if rotations.dtype != torch.float16:
            rotations = rotations.to(torch.float16)
        result = DuQuantResult(
            codes=codes,
            delta=delta,
            zero=zero,
            smooth_scale=smooth_fp16,
            perm=perm,
            rotations=rotations,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            activation_bits=activation_bits,
            block_size=block_size,
            shared_rotation=shared_rotation,
            layout_version=layout_version,
            alpha=alpha,
            clip_ratio_weight=clip_ratio_weight,
            clip_ratio_activation=clip_ratio_activation,
            max_rotation_steps=max_rotation_steps,
            permutation_rounds=permutation_rounds,
            rotation_seed=rotation_seed,
            smoothing=smoothing and has_calibration,
            bias=None,
        )
        # Calibration diagnostics.  Bound the output-error sample so large
        # calibration sets stay cheap.
        sample_rows = min(act_rows, 128)
        x_sample = activations[:sample_rows].detach().to(device=device, dtype=torch.float32)
        y_ref = _linear_rows_weight_t(x_sample, weight)
        y_hat = duquant_forward(x_sample, result)
        denominator = float((y_ref**2).sum().item())
        numerator = float(((y_hat - y_ref) ** 2).sum().item())
        relative_error = numerator / denominator if denominator > 0 else float("inf")
        weight_mse = _weight_mse(result, weight)
        result.stats.update(
            {
                "calibration_rows": act_rows,
                "relative_output_error": relative_error,
                "weight_mse": weight_mse,
                "loss": relative_error if math.isfinite(relative_error) else 0.0,
            }
        )
    return result


def duquant_forward(
    x: torch.Tensor,
    result: DuQuantResult,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference full-tensor forward through one packed DuQuant projection."""

    if not isinstance(x, torch.Tensor) or x.ndim < 1:
        raise ValueError("DuQuant forward input must be a tensor.")
    if int(x.shape[-1]) != result.in_features:
        raise ValueError(f"DuQuant forward input width {x.shape[-1]} does not match in_features {result.in_features}.")
    original_shape = x.shape
    rows = 1
    for dimension in original_shape[:-1]:
        rows *= int(dimension)
    if rows == 0:
        return torch.empty((*original_shape[:-1], result.out_features), dtype=x.dtype, device=x.device)
    work = _transform_activation_rows(
        x,
        result.smooth_scale,
        result.rotations,
        result.perm,
        bool(result.permutation_rounds),
        result.block_size,
        result.clip_ratio_activation,
    )
    device = work.device
    codes = result.codes.to(device=device)
    delta = result.delta.to(device=device)
    zero = result.zero.to(device=device)
    codec.validate_tensors(
        codes,
        delta,
        zero,
        in_features=result.in_features,
        out_features=result.out_features,
    )
    out = torch.empty((rows, result.out_features), dtype=torch.float32, device=device)
    effective_bias = bias if bias is not None else result.bias
    bias_f = (
        effective_bias.to(device=device, dtype=torch.float32) if effective_bias is not None else None
    )
    rows_per_tile = max(1, _CHUNK_VALUES // max(1, result.in_features))
    with fp32_epilogue_context(device.type):
        for start in range(0, result.out_features, rows_per_tile):
            stop = min(start + rows_per_tile, result.out_features)
            weight = codec._decode_weight_trusted(
                codes[start:stop],
                delta[start:stop],
                zero[start:stop],
                in_features=result.in_features,
            )
            tile = torch.nn.functional.linear(work, weight)
            if bias_f is not None:
                tile.add_(bias_f[start:stop])
            out[:, start:stop].copy_(tile)
            del weight, tile
    del work, codes, delta, zero
    return out.reshape(*original_shape[:-1], result.out_features).to(x.dtype)


def duquant_effective_weight(result: DuQuantResult, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Undo the stored transforms and return the model-frame decoded weight."""

    codec.validate_tensors(
        result.codes,
        result.delta,
        result.zero,
        in_features=result.in_features,
        out_features=result.out_features,
    )
    weight = torch.empty(
        (result.out_features, result.in_features),
        dtype=dtype,
        device=result.codes.device,
    )
    for start, stop, chunk in _iter_effective_weight_chunks(
        result.codes,
        result.delta,
        result.zero,
        result.rotations,
        result.perm,
        result.smooth_scale,
        in_features=result.in_features,
        out_features=result.out_features,
        block_size=result.block_size,
        permutation_rounds=bool(result.permutation_rounds),
    ):
        weight[start:stop].copy_(chunk.to(dtype=dtype))
        del chunk
    return weight


class DuQuant:
    """DuQuant calibration task for one ``nn.Linear`` / ``Conv1D`` layer."""

    needs_module_output = False
    MAX_CALIBRATION_ROWS = 2048

    def __init__(self, module: nn.Module, qcfg: Optional[Any] = None):
        if qcfg is None:
            from .config import DuQuantConfig

            qcfg = DuQuantConfig()
        self.qcfg = qcfg
        if isinstance(module, NamedModule):
            self.module = module.module
            self.name = module.name
        else:
            self.module = module
            self.name = getattr(module, "name", module.__class__.__name__)
        self._validate_module(self.module)
        weight = self.module.weight
        if isinstance(self.module, Conv1D):
            self.rows, self.columns = int(weight.shape[1]), int(weight.shape[0])
        else:
            self.rows, self.columns = int(weight.shape[0]), int(weight.shape[1])
        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.total_rows_seen = 0
        self._sample_stride = 1
        self.lock = threading.Lock()
        self._rows = torch.empty((0, self.columns), dtype=torch.float32, device="cpu")
        self._ignored_row_weights = False

    @staticmethod
    def _validate_module(module: nn.Module) -> None:
        if not isinstance(module, (nn.Linear, Conv1D)):
            raise ValueError(
                "DuQuant supports only `nn.Linear` and `gptqmodel_torch.conv1d.Conv1D` "
                f"layers, got `{module.__class__.__name__}`."
            )

    def free(self) -> None:
        with self.lock:
            self._rows = torch.empty((0, self.columns), dtype=torch.float32, device="cpu")
            self.total_rows_seen = 0
            self.nsamples = 0
            self._sample_stride = 1
            self._ignored_row_weights = False

    @torch.no_grad()
    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ) -> None:
        del out, batch_index
        if not isinstance(inp, torch.Tensor) or inp.dim() == 0:
            raise ValueError("DuQuant.add_batch expects an input with at least one dimension.")
        if int(inp.shape[-1]) != self.columns:
            raise ValueError(f"DuQuant.add_batch expected {self.columns} input features, got {inp.shape[-1]}.")
        rows = inp.reshape(-1, self.columns).detach()
        if not _all_finite_rows(rows):
            raise ValueError("DuQuant.add_batch input contains non-finite values.")
        if row_weights is not None and not bool(torch.isfinite(row_weights).all()):
            raise ValueError("DuQuant.add_batch row_weights must be finite.")
        with self.lock:
            seen = self.total_rows_seen
            self.total_rows_seen += rows.shape[0]
            self.fwd_counter += 1
            if row_weights is not None:
                self._ignored_row_weights = True
            # Use the smallest power-of-two stride that fits the global row
            # count. Existing samples remain a prefix of the new grid.
            intervals = max(0, self.total_rows_seen - 1) // self.MAX_CALIBRATION_ROWS
            stride = 1 << intervals.bit_length()
            retained = self._rows[::stride // self._sample_stride]
            self._sample_stride = stride
            selected = rows[(-seen) % stride :: stride]
            new_rows = selected.to(device="cpu").to(dtype=torch.float32)
            self._rows = torch.cat((retained, new_rows), dim=0)
            self.nsamples = int(self._rows.shape[0])

    def _layer_weight(self) -> torch.Tensor:
        weight = self.module.weight.detach()
        if isinstance(self.module, Conv1D):
            weight = weight.t()
        return weight

    @torch.no_grad()
    def quantize(self) -> Tuple[DuQuantResult, float, float]:
        start = time.time()
        weight = self._layer_weight()
        with self.lock:
            # Keep the sampled rows on CPU; fit_duquant validates and stages
            # them in bounded chunks on the weight device.
            rows = self._rows
        result = fit_duquant(
            weight,
            rows,
            bits=int(self.qcfg.bits),
            activation_bits=int(self.qcfg.activation_bits),
            block_size=int(self.qcfg.block_size),
            shared_rotation=bool(self.qcfg.shared_rotation),
            max_rotation_steps=int(self.qcfg.max_rotation_steps),
            permutation_rounds=int(self.qcfg.permutation_rounds),
            alpha=float(self.qcfg.alpha),
            clip_ratio_weight=float(self.qcfg.clip_ratio_weight),
            clip_ratio_activation=float(self.qcfg.clip_ratio_activation),
            rotation_seed=int(self.qcfg.rotation_seed),
            smoothing=bool(self.qcfg.smoothing),
            layout_version=str(self.qcfg.layout_version),
        )
        if rows.shape[0] == 0:
            result.stats["fallback"] = "no_calibration_rows"
        if self._ignored_row_weights:
            result.stats["row_weights"] = "ignored_uniform"
        result.stats["nsamples"] = int(self.total_rows_seen)
        duration = time.time() - start
        result.stats["duration"] = float(duration)
        loss = float(result.stats.get("loss", 0.0))
        return result, duration, loss


__all__ = [
    "DuQuant",
    "DuQuantResult",
    "RotationSearchResult",
    "apply_block_rotation",
    "build_zigzag_permutation",
    "compute_smoothing_scale",
    "duquant_effective_weight",
    "duquant_forward",
    "fit_duquant",
    "rotation_score",
    "search_rotation",
]
