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


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"DuQuant {name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"DuQuant {name} must be a non-negative integer, got {value!r}.")
    return int(value)


def _validate_finite_2d(
    tensor: torch.Tensor, name: str, columns: Optional[int] = None, *, allow_empty_rows: bool = False
):
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        raise ValueError(f"DuQuant {name} must be a two-dimensional tensor.")
    if tensor.shape[1] == 0 or (tensor.shape[0] == 0 and not allow_empty_rows):
        raise ValueError(f"DuQuant {name} must be non-empty.")
    if not tensor.is_floating_point():
        raise ValueError(f"DuQuant {name} must be floating point.")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"DuQuant {name} must contain only finite values.")
    if columns is not None and int(tensor.shape[1]) != int(columns):
        raise ValueError(f"DuQuant {name} has {tensor.shape[1]} input features, expected {columns}.")
    return tensor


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
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)):
        raise ValueError("DuQuant alpha must be a finite number.")
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("DuQuant alpha must be in [0, 1].")
    device = weight.device
    work_weight = weight.to(torch.float32)
    work_act = activations.to(device=device, dtype=torch.float32)
    channel_act = work_act.abs().max(dim=0).values
    channel_weight = work_weight.abs().max(dim=0).values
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
    activations = _validate_finite_2d(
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
        work_weight = weight.detach().to(device=device, dtype=torch.float32)
        work_act = activations.detach().to(device=device, dtype=torch.float32)

        has_calibration = work_act.shape[0] > 0
        if smoothing and has_calibration:
            smooth_fp16 = compute_smoothing_scale(work_weight, work_act, alpha=alpha)
        else:
            smooth_fp16 = torch.ones(in_features, dtype=torch.float16, device=device)
        smooth = smooth_fp16.to(torch.float32)
        weight_scaled = work_weight * smooth.unsqueeze(0)
        act_scaled = work_act / smooth.unsqueeze(0)

        rotations: Optional[torch.Tensor] = None
        rotation_stage_1: Optional[torch.Tensor] = None
        rotation_stage_2: Optional[torch.Tensor] = None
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
            act_scaled = apply_block_rotation(act_scaled, rotation_stage_1, block_size)
            weight_scaled = apply_block_rotation(weight_scaled, rotation_stage_1, block_size)

        if permutation_rounds and has_calibration:
            channel_peaks = act_scaled.abs().max(dim=0).values
            perm = build_zigzag_permutation(channel_peaks, block_size)
            act_scaled = act_scaled[:, perm.long()]
            weight_scaled = weight_scaled[:, perm.long()]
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
                act_scaled = apply_block_rotation(act_scaled, rotation_stage_2, block_size)
                weight_scaled = apply_block_rotation(weight_scaled, rotation_stage_2, block_size)
                rotations = torch.stack((rotation_stage_1_fp16, rotation_stage_2_fp16), dim=0)
            else:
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

        if not bool(torch.isfinite(weight_scaled).all()) or not bool(torch.isfinite(act_scaled).all()):
            raise ValueError("DuQuant transform produced non-finite values.")
        codes, delta, zero = codec.encode_weight(weight_scaled, clip_ratio=clip_ratio_weight)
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
        sample_rows = min(int(work_act.shape[0]), 128)
        y_ref = work_act[:sample_rows] @ work_weight.T
        y_hat = duquant_forward(work_act[:sample_rows], result)
        denominator = float((y_ref**2).sum().item())
        numerator = float(((y_hat - y_ref) ** 2).sum().item())
        relative_error = numerator / denominator if denominator > 0 else float("inf")
        effective = duquant_effective_weight(result)
        weight_mse = float(torch.mean((effective - work_weight) ** 2).item())
        result.stats.update(
            {
                "calibration_rows": int(work_act.shape[0]),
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
    work = x.reshape(rows, result.in_features).to(torch.float32)
    if rows == 0:
        return torch.empty((*original_shape[:-1], result.out_features), dtype=x.dtype, device=x.device)
    if not bool(torch.isfinite(work).all()):
        raise ValueError("DuQuant forward input must be finite.")
    scale = result.smooth_scale.to(device=work.device, dtype=torch.float32)
    work = work / scale.unsqueeze(0)
    rotations = result.rotations.to(device=work.device, dtype=torch.float32)
    if rotations.shape[0] >= 1:
        work = apply_block_rotation(work, rotations[0], result.block_size)
    if result.permutation_rounds:
        work = work[:, result.perm.to(device=work.device).long()]
    if rotations.shape[0] >= 2:
        work = apply_block_rotation(work, rotations[1], result.block_size)
    codes, delta, zero = codec.quantize_activation(work, clip_ratio=result.clip_ratio_activation)
    work = codec.dequantize_activation(codes, delta, zero)
    weight = codec.decode_weight(
        result.codes.to(device=work.device),
        result.delta.to(device=work.device),
        result.zero.to(device=work.device),
        in_features=result.in_features,
    )
    with fp32_epilogue_context(work.device.type):
        out = work @ weight.T
    del weight
    effective_bias = bias if bias is not None else result.bias
    if effective_bias is not None:
        out = out + effective_bias.to(device=out.device, dtype=torch.float32)
    return out.reshape(*original_shape[:-1], result.out_features).to(x.dtype)


def duquant_effective_weight(result: DuQuantResult, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Undo the stored transforms and return the model-frame decoded weight."""

    device = result.codes.device
    weight = codec.decode_weight(result.codes, result.delta, result.zero, in_features=result.in_features)
    rotations = result.rotations.to(device=device, dtype=torch.float32)
    if rotations.shape[0] >= 2:
        weight = apply_block_rotation(weight, rotations[1].transpose(-1, -2), result.block_size)
    if result.permutation_rounds:
        inverse = torch.argsort(result.perm.to(device=device), stable=True)
        weight = weight[:, inverse.long()]
    if rotations.shape[0] >= 1:
        weight = apply_block_rotation(weight, rotations[0].transpose(-1, -2), result.block_size)
    scale = result.smooth_scale.to(device=device, dtype=torch.float32).unsqueeze(0)
    return (weight / scale).to(dtype)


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
        if not bool(torch.isfinite(inp).all()):
            raise ValueError("DuQuant.add_batch input contains non-finite values.")
        if row_weights is not None and not bool(torch.isfinite(row_weights).all()):
            raise ValueError("DuQuant.add_batch row_weights must be finite.")
        rows = inp.reshape(-1, self.columns).detach()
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
            new_rows = rows[(-seen) % stride :: stride].to(device="cpu", dtype=torch.float32)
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
        weight = self._layer_weight().to(device=self.dev, dtype=torch.float32).contiguous()
        with self.lock:
            rows = self._rows.to(device=self.dev)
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
