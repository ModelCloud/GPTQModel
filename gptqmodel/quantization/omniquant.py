# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room OmniQuant math and block trainer helpers.

The algorithm follows arXiv:2308.13137v3 (OmniQuant): block-wise learnable
weight clipping (LWC) and equivalent linear transformations (LET) are learned
against the clean block output, then folded and quantized on the GPTQ affine
grid. This module is a self-contained PyTorch implementation of that math.
"""

from __future__ import annotations

import copy
import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _checkpoint

from .quantizer import finite_grid_steps


_MIN_SCALE = 1e-5
_MAX_SCALE = 1e4
_LET_FLOOR = 1e-2
_LWC_INIT_LOGIT = 4.0
# Bound the transient fake-quant working set to one row tile.  Every fake
# quant operation is per-row-group, so row tiling preserves bitwise results.
_FAKE_QUANT_TILE_ELEMENTS = 4 * 1024 * 1024


@dataclass
class FakeQuantResult:
    quantized: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    low_factor: torch.Tensor
    up_factor: torch.Tensor


def _validate_finite_tensor(name: str, value: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a tensor")
    tensor = value.detach().to(dtype=torch.float32) if not value.requires_grad else value.to(dtype=torch.float32)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")
    return tensor


def _expand_factor(
    value: Any,
    shape: Tuple[int, int],
    name: str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if value is None:
        return torch.ones(shape, dtype=dtype, device="cpu")
    if not torch.is_tensor(value):
        tensor = torch.as_tensor(value, dtype=dtype)
    else:
        tensor = value.to(dtype=dtype)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains non-finite values")
    if bool((tensor < 0).any()) or bool((tensor > 1).any()):
        raise ValueError(f"{name} must lie in [0, 1]")
    try:
        expanded = tensor.expand(shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} shape {tuple(tensor.shape)} cannot broadcast to {shape}") from exc
    return expanded.clone()


def _group_min_max(weight: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    out_features, in_features = weight.shape
    if group_size == -1 or group_size >= in_features:
        return (
            weight.amin(dim=1, keepdim=True),
            weight.amax(dim=1, keepdim=True),
        )
    full = in_features // group_size
    remainder = in_features % group_size
    mins = []
    maxs = []
    if full:
        chunk = weight[:, : full * group_size].reshape(out_features, full, group_size)
        mins.append(chunk.amin(dim=2))
        maxs.append(chunk.amax(dim=2))
    if remainder:
        tail = weight[:, full * group_size :]
        mins.append(tail.amin(dim=1, keepdim=True))
        maxs.append(tail.amax(dim=1, keepdim=True))
    return torch.cat(mins, dim=1), torch.cat(maxs, dim=1)


def _expand_group_values(
    values: torch.Tensor,
    in_features: int,
    group_size: int,
) -> torch.Tensor:
    """Broadcast one value per group across its columns without index_select."""

    out_features = values.shape[0]
    if group_size == -1 or group_size >= in_features:
        return values.expand(out_features, in_features)
    full = in_features // group_size
    remainder = in_features % group_size
    full_part = values[:, :full, None].expand(out_features, full, group_size).reshape(
        out_features, full * group_size
    )
    if remainder == 0:
        return full_part
    tail_part = values[:, full : full + 1].expand(out_features, remainder)
    return torch.cat((full_part, tail_part), dim=1)


def _fake_quant_rows(
    work: torch.Tensor,
    bits: int,
    group_size: int,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    learn: bool,
    replay_dtype: Optional[torch.dtype],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fake-quantize one contiguous output-row tile of ``work``."""

    raw_min, raw_max = _group_min_max(work, group_size)
    low_raw = beta * raw_min
    high_raw = gamma * raw_max
    low = torch.minimum(low_raw, torch.zeros_like(low_raw))
    high = torch.maximum(high_raw, torch.zeros_like(high_raw))
    maxq = float((1 << bits) - 1)
    scale = (high - low) / maxq
    scale = torch.clamp(scale, min=_MIN_SCALE, max=_MAX_SCALE)
    zero = torch.round(torch.clamp(-low / scale, min=-_MAX_SCALE, max=_MAX_SCALE))
    zero = torch.clamp(zero, min=0.0, max=maxq)

    scale_col = _expand_group_values(scale, work.shape[1], group_size)
    zero_col = _expand_group_values(zero, work.shape[1], group_size)

    scaled = work / scale_col
    rounded = torch.round(scaled)
    if learn:
        # Straight-through estimator: forward uses the rounded code, while the
        # gradient flows through the continuous ``scaled`` value.
        rounded = scaled + (rounded - scaled).detach()
    if replay_dtype == torch.float16:
        with torch.no_grad():
            # Bound the product on both grids: half precision can round the
            # stored scale up even when the original replay step fits.
            stored_scale = scale.to(torch.float16).to(scale.dtype)
            limit = finite_grid_steps(torch.maximum(scale, stored_scale), torch.finfo(torch.float16).max)
            limit = _expand_group_values(limit, work.shape[1], group_size)
        rounded = torch.clamp(rounded, min=-limit, max=limit)
    codes = torch.clamp(rounded + zero_col, min=0.0, max=maxq)
    quantized = scale_col * (codes - zero_col)
    return quantized, scale, zero


def fake_quant_weight(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    low_factor: Any = None,
    up_factor: Any = None,
    learn: bool = False,
    replay_dtype: Optional[torch.dtype] = None,
) -> FakeQuantResult:
    """Quantize ``weight`` [out, in] on the GPTQ affine grid.

    ``low_factor`` and ``up_factor`` are per-group clipping ratios in [0, 1]
    for the group minimum and maximum. A ``None`` factor means no clipping
    (ratio 1.0). To keep zero points inside the GPTQ code domain, each
    interval is extended to include zero before computing the step and zero
    point (scheme A). This equals the paper's Eq. 2 for groups straddling
    zero; one-sided groups include the origin instead of producing a
    signed/out-of-range zero point. For FP16 replay, bound the selected
    code on both the learned grid and the serialized FP16 grid.
    """

    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError(f"bits must be an integer in [2, 8], got {bits!r}")
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"group_size must be an integer, got {group_size!r}")
    if group_size == 0 or group_size < -1:
        raise ValueError(f"group_size must be -1 or positive, got {group_size!r}")
    if not torch.is_tensor(weight) or weight.ndim != 2:
        raise ValueError("weight must be a 2-D tensor")

    work_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    out_features, in_features = weight.shape
    tile_rows = max(1, _FAKE_QUANT_TILE_ELEMENTS // max(1, in_features))
    # Validate in bounded row tiles so a full-size boolean mask is never built.
    for start in range(0, out_features, tile_rows):
        if not torch.isfinite(weight[start : start + tile_rows]).all():
            raise ValueError("weight contains non-finite values")
    if in_features == 0 or out_features == 0:
        raise ValueError("weight dimensions must be positive")

    groups = 1 if (group_size == -1 or group_size >= in_features) else ((in_features + group_size - 1) // group_size)
    beta = _expand_factor(low_factor, (out_features, groups), "low_factor", dtype=work_dtype).to(
        device=weight.device, dtype=work_dtype
    )
    gamma = _expand_factor(up_factor, (out_features, groups), "up_factor", dtype=work_dtype).to(
        device=weight.device, dtype=work_dtype
    )

    quantized = torch.empty(weight.shape, dtype=work_dtype, device=weight.device)
    scales = torch.empty((out_features, groups), dtype=work_dtype, device=weight.device)
    zeros = torch.empty((out_features, groups), dtype=work_dtype, device=weight.device)
    use_checkpoint = torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (weight, beta, gamma))
    for start in range(0, out_features, tile_rows):
        end = min(out_features, start + tile_rows)
        tile_weight = weight[start:end]
        if tile_weight.dtype != work_dtype:
            tile_weight = tile_weight.to(dtype=work_dtype)
        tile_beta = beta[start:end]
        tile_gamma = gamma[start:end]
        if use_checkpoint:
            tile_quantized, tile_scales, tile_zeros = _checkpoint(
                _fake_quant_rows,
                tile_weight,
                bits,
                group_size,
                tile_beta,
                tile_gamma,
                learn,
                replay_dtype,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            tile_quantized, tile_scales, tile_zeros = _fake_quant_rows(
                tile_weight,
                bits,
                group_size,
                tile_beta,
                tile_gamma,
                learn,
                replay_dtype,
            )
        quantized[start:end] = tile_quantized
        scales[start:end] = tile_scales
        zeros[start:end] = tile_zeros

    return FakeQuantResult(
        quantized=quantized,
        scales=scales,
        zeros=zeros,
        low_factor=beta,
        up_factor=gamma,
    )


def initialize_let_scales(
    activation_peaks: torch.Tensor,
    weight_peaks: torch.Tensor,
    *,
    alpha: float = 0.5,
    min_scale: float = _MIN_SCALE,
) -> torch.Tensor:
    """Initialize LET channel scales from activation and weight peaks."""

    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError(f"alpha must be a finite number in [0, 1], got {alpha!r}")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be a finite number in [0, 1], got {alpha!r}")
    if min_scale <= 0 or not math.isfinite(float(min_scale)):
        raise ValueError("min_scale must be finite and positive")
    act = _validate_finite_tensor("activation_peaks", activation_peaks)
    wgt = _validate_finite_tensor("weight_peaks", weight_peaks)
    if act.ndim != 1 or wgt.ndim != 1 or act.shape != wgt.shape:
        raise ValueError(
            f"activation_peaks and weight_peaks must be matching 1-D vectors, "
            f"got {tuple(act.shape)} and {tuple(wgt.shape)}"
        )
    if bool((act < 0).any()) or bool((wgt < 0).any()):
        raise ValueError("peaks must be non-negative")
    floor = float(min_scale)
    a = torch.clamp(act.float(), min=floor)
    b = torch.clamp(wgt.float(), min=floor)
    scale = torch.pow(a, alpha) / torch.pow(b, 1.0 - alpha)
    return torch.clamp(scale, min=floor)


def stabilize_let_scale(scale: torch.Tensor, *, floor: float = _LET_FLOOR) -> torch.Tensor:
    """Push tiny scales to ``±floor`` and exact zero to ``+floor``."""

    if not torch.is_tensor(scale):
        raise TypeError("scale must be a tensor")
    if not torch.isfinite(scale).all():
        raise ValueError("scale contains non-finite values")
    if floor <= 0 or not math.isfinite(float(floor)):
        raise ValueError("floor must be finite and positive")
    work = scale.to(dtype=torch.float32)
    floor_t = float(floor)
    sign = torch.where(work >= 0, torch.ones_like(work), -torch.ones_like(work))
    pushed = torch.where(work.abs() < floor_t, sign * floor_t, work)
    return torch.where(work == 0, torch.full_like(work, floor_t), pushed)


def _ste_stabilize_let_scale(scale: torch.Tensor, *, floor: float = _LET_FLOOR) -> torch.Tensor:
    """Truncate tiny scales in the forward pass while passing gradients through."""

    stable = stabilize_let_scale(scale.detach(), floor=floor).to(device=scale.device, dtype=scale.dtype)
    return scale + (stable - scale).detach()


def expand_kv_scale(scale: torch.Tensor, *, num_kv_heads: int, num_heads: int) -> torch.Tensor:
    """Repeat a value-head channel scale across grouped-query attention heads."""

    if num_kv_heads <= 0 or num_heads <= 0 or num_heads % num_kv_heads:
        raise ValueError(f"invalid head counts: num_heads={num_heads}, num_kv_heads={num_kv_heads}")
    if not torch.is_tensor(scale) or scale.ndim != 1:
        raise ValueError("scale must be a 1-D tensor")
    head_dim = scale.numel() // num_kv_heads
    if head_dim * num_kv_heads != scale.numel():
        raise ValueError(f"scale length {scale.numel()} is not divisible by num_kv_heads={num_kv_heads}")
    repeat = num_heads // num_kv_heads
    if repeat == 1:
        return scale
    grouped = scale.reshape(num_kv_heads, head_dim)
    return grouped.repeat_interleave(repeat, dim=0).reshape(-1)


def _fresh_float32_copy(tensor: torch.Tensor, device: Optional[torch.device] = None) -> torch.Tensor:
    """Return a private float32 tensor, avoiding a second copy on cast."""

    detached = tensor.detach()
    target_device = detached.device if device is None else torch.device(device)
    if detached.dtype != torch.float32 or detached.device != target_device:
        return detached.to(device=target_device, dtype=torch.float32)
    return detached.clone()


def fold_linear_parameters(
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    input_scale: Optional[torch.Tensor] = None,
    input_scale_expansion: Optional[Tuple[int, int]] = None,
    output_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply LET input/output channel scales to one linear layer."""

    work = weight.to(dtype=torch.float32)
    if work is weight:
        work = work.clone()
    bias_work = None
    if bias is not None:
        bias_work = bias.to(dtype=torch.float32)
        if bias_work is bias:
            bias_work = bias_work.clone()
    if output_scale is not None:
        scale = output_scale.to(device=weight.device, dtype=torch.float32)
        work.div_(scale[:, None])
        if bias_work is not None:
            bias_work.div_(scale)
    if input_scale is not None:
        scale = input_scale.to(device=weight.device, dtype=torch.float32)
        if input_scale_expansion is not None:
            num_kv_heads, num_heads = input_scale_expansion
            scale = expand_kv_scale(scale, num_kv_heads=num_kv_heads, num_heads=num_heads)
        work.mul_(scale[None, :])
    return work, bias_work


def checked_let_parameter(name: str, value: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Validate the actual replay dtype after LET scaling."""
    stored = value.to(device=target.device, dtype=target.dtype)
    if not torch.isfinite(stored).all():
        raise ValueError(f"OmniQuant LET produced non-finite {name} in {target.dtype}")
    return stored


def fold_let_scales(
    block: nn.Module,
    *,
    norm_groups: Mapping[str, Sequence[str]],
    v_out: Tuple[str, str],
    let_scales: Mapping[str, torch.Tensor],
    v_scale_expansion: Optional[Tuple[int, int]] = None,
    include_linear_weights: bool = True,
    include_linear_biases: bool = True,
) -> None:
    """Fold LET channel scales into a live decoder block in place."""

    if not let_scales:
        return

    # Resolve every target and its ordered transforms before touching the live
    # block. Only 1-D scale vectors are retained; full weight planes are
    # recomputed one target at a time below so validation stays atomic without
    # accumulating large linear scratch.
    def _build_plan() -> Tuple[Dict[Tuple[int, str], Dict[str, Any]], List[Tuple[int, str]]]:
        plan: Dict[Tuple[int, str], Dict[str, Any]] = {}
        order: List[Tuple[int, str]] = []

        def _add_op(
            module: nn.Module,
            name: str,
            kind: str,
            scale: torch.Tensor,
        ) -> None:
            key = (id(module), name)
            entry = plan.get(key)
            if entry is None:
                entry = {"module": module, "name": name, "operations": []}
                plan[key] = entry
                order.append(key)
            entry["operations"].append((kind, scale))

        for norm_path, linear_paths in norm_groups.items():
            scale = let_scales.get(str(norm_path))
            if scale is None:
                continue
            norm = block.get_submodule(str(norm_path))
            norm_weight = getattr(norm, "weight", None)
            if norm_weight is None:
                raise ValueError(f"norm `{norm_path}` has no weight")
            scale_t = scale.detach().to(device=norm_weight.device, dtype=torch.float32)
            _add_op(norm, "weight", "div", scale_t)
            if getattr(norm, "bias", None) is not None:
                _add_op(norm, "bias", "div", scale_t)
            if include_linear_weights:
                for path in linear_paths:
                    linear = block.get_submodule(str(path))
                    weight = linear.weight
                    scale_l = scale.detach().to(
                        device=weight.device, dtype=torch.float32
                    )
                    _add_op(linear, "weight", "mul_cols", scale_l)

        v_path, out_path = (str(v_out[0]), str(v_out[1]))
        scale = let_scales.get(v_path)
        if scale is not None:
            v_linear = block.get_submodule(v_path)
            v_weight = v_linear.weight
            scale_v = scale.detach().to(
                device=v_weight.device, dtype=torch.float32
            )
            if include_linear_weights:
                _add_op(v_linear, "weight", "div_rows", scale_v)
            v_bias = getattr(v_linear, "bias", None)
            if v_bias is not None and include_linear_biases:
                _add_op(v_linear, "bias", "div", scale_v)
            if include_linear_weights:
                out_linear = block.get_submodule(out_path)
                out_weight = out_linear.weight
                scale_o = scale.detach().to(
                    device=out_weight.device, dtype=torch.float32
                )
                if v_scale_expansion is not None:
                    num_kv_heads, num_heads = v_scale_expansion
                    scale_o = expand_kv_scale(
                        scale_o, num_kv_heads=num_kv_heads, num_heads=num_heads
                    )
                _add_op(out_linear, "weight", "mul_cols", scale_o)

        return plan, order

    def _apply_operations(
        module: nn.Module,
        name: str,
        operations: Sequence[Tuple[str, torch.Tensor]],
    ) -> torch.Tensor:
        current = getattr(module, name, None)
        if current is None:
            raise ValueError(f"LET fold target `{name}` has no parameter")
        for kind, scale_t in operations:
            work = _fresh_float32_copy(current)
            if kind == "div":
                work.div_(scale_t)
            elif kind == "div_rows":
                work.div_(scale_t[:, None])
            elif kind == "mul_cols":
                work.mul_(scale_t[None, :])
            else:
                raise ValueError(f"unknown LET fold operation: {kind}")
            current = checked_let_parameter(
                name, work.to(dtype=current.dtype), current
            )
            del work
        return current

    with torch.no_grad():
        plan, order = _build_plan()

        # Validate every target in its storage dtype before committing any
        # replacement. Large transformed planes are discarded per target.
        for key in order:
            entry = plan[key]
            value = _apply_operations(
                entry["module"], entry["name"], entry["operations"]
            )
            del value

        for key in order:
            entry = plan[key]
            module = entry["module"]
            name = entry["name"]
            old = getattr(module, name, None)
            if old is None:
                continue
            requires_grad = bool(getattr(old, "requires_grad", False))
            del old
            value = _apply_operations(module, name, entry["operations"])
            setattr(module, name, nn.Parameter(value, requires_grad=requires_grad))
            del value


def _clone_block(block: nn.Module, device: torch.device) -> nn.Module:
    with torch.inference_mode(False):
        target_device = torch.device(device)
        # Materialize each floating tensor directly in its float32 working
        # form and feed it to deepcopy through the memo, so the source-dtype
        # copy is never allocated beside the converted copy.
        memo: Dict[int, Any] = {}
        for module in block.modules():
            for name, parameter in list(module._parameters.items()):
                if parameter is None:
                    continue
                if parameter.is_floating_point():
                    memo[id(parameter)] = nn.Parameter(
                        _fresh_float32_copy(parameter, target_device),
                        requires_grad=False,
                    )
                else:
                    memo[id(parameter)] = nn.Parameter(parameter.detach().clone(), requires_grad=False)
            for name, buffer in list(module._buffers.items()):
                if buffer is None:
                    continue
                if buffer.is_floating_point():
                    memo[id(buffer)] = _fresh_float32_copy(buffer, target_device)
                else:
                    memo[id(buffer)] = buffer.detach().clone()
        return copy.deepcopy(block, memo)


def _module_device(module: nn.Module) -> torch.device:
    for parameter in module.parameters():
        return parameter.device
    for buffer in module.buffers():
        return buffer.device
    return torch.device("cpu")


def _first_tensor(value: Any) -> Optional[torch.Tensor]:
    if torch.is_tensor(value):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_tensor(item)
            if found is not None:
                return found
        return None
    if isinstance(value, dict):
        for item in value.values():
            found = _first_tensor(item)
            if found is not None:
                return found
    return None


def _set_submodule(root: nn.Module, path: str, replacement: nn.Module) -> None:
    if "." in path:
        parent_path, leaf = path.rsplit(".", 1)
        parent = root.get_submodule(parent_path)
    else:
        parent, leaf = root, path
    setattr(parent, leaf, replacement)


class _OmniNorm(nn.Module):
    """Wraps a norm and divides its output by the LET channel scale."""

    def __init__(self, norm: nn.Module, scale_param: torch.Tensor):
        super().__init__()
        self.norm = norm
        # A tuple avoids registering the shared scale as a child parameter.
        self._scale_refs = (scale_param,)

    def forward(self, x):
        out = self.norm(x)
        scale = _ste_stabilize_let_scale(self._scale_refs[0]).to(device=out.device, dtype=out.dtype)
        return out / scale


class _OmniLinear(nn.Module):
    """Linear projection with trainable LWC and optional LET scaling."""

    def __init__(
        self,
        linear: nn.Linear,
        *,
        bits: int,
        group_size: int,
        replay_dtype: torch.dtype,
        input_scale_ref: Optional[torch.Tensor] = None,
        input_scale_expand: Optional[Tuple[int, int]] = None,
        output_scale_ref: Optional[torch.Tensor] = None,
        low_raw_ref: Optional[torch.Tensor] = None,
        up_raw_ref: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.replay_dtype = replay_dtype
        # The cloned block owns these tensors, so the buffer can reuse the
        # clone's storage instead of allocating a second full copy.
        weight = linear.weight.detach().to(dtype=torch.float32)
        self.register_buffer("weight", weight)
        bias = getattr(linear, "bias", None)
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias.detach().to(dtype=torch.float32))
        self._input_scale_refs = ((input_scale_ref, input_scale_expand),) if input_scale_ref is not None else ()
        self._output_scale_refs = (output_scale_ref,) if output_scale_ref is not None else ()
        self._lwc_refs = ((low_raw_ref, up_raw_ref),) if low_raw_ref is not None and up_raw_ref is not None else ()

    def _weight_bias(self):
        if not self._output_scale_refs and not self._input_scale_refs:
            # No LET channel scales: quantize the owned float32 buffer
            # directly instead of cloning a folded-weight plane.
            return self.weight, self.bias
        weight = self.weight
        bias = self.bias
        if self._output_scale_refs:
            scale = _ste_stabilize_let_scale(self._output_scale_refs[0]).to(
                device=weight.device, dtype=torch.float32
            )
            # Out-of-place scaling saves the owned base weight and the
            # one-dimensional scale instead of an in-place full-weight clone.
            weight = weight / scale[:, None]
            if bias is not None:
                bias = bias.to(dtype=torch.float32) / scale
        if self._input_scale_refs:
            input_scale, input_expansion = self._input_scale_refs[0]
            scale = _ste_stabilize_let_scale(input_scale).to(
                device=self.weight.device, dtype=torch.float32
            )
            if input_expansion is not None:
                num_kv_heads, num_heads = input_expansion
                scale = expand_kv_scale(
                    scale, num_kv_heads=num_kv_heads, num_heads=num_heads
                )
            weight = weight * scale[None, :]
        return weight, bias

    def forward(self, x):
        weight, bias = self._weight_bias()
        low = up = None
        if self._lwc_refs:
            low_raw, up_raw = self._lwc_refs[0]
            low = torch.sigmoid(low_raw)
            up = torch.sigmoid(up_raw)
        result = fake_quant_weight(
            weight,
            bits=self.bits,
            group_size=self.group_size,
            low_factor=low,
            up_factor=up,
            learn=True,
            replay_dtype=self.replay_dtype,
        )
        return F.linear(x, result.quantized, bias)


class OmniQuantBlockTrainer:
    """Trains LWC/LET on a float copy of one decoder block."""

    def __init__(
        self,
        block: nn.Module,
        *,
        targets: Mapping[str, Mapping[str, Any]],
        norm_groups: Mapping[str, Sequence[str]],
        v_out: Tuple[str, str],
        lwc: bool,
        let: bool,
        alpha: float,
        group_size: int,
        activation_peaks: Optional[Mapping[str, torch.Tensor]] = None,
        weight_peaks: Optional[Mapping[str, torch.Tensor]] = None,
        initial_scales: Optional[Mapping[str, torch.Tensor]] = None,
        v_scale_expansion: Optional[Tuple[int, int]] = None,
        device: Optional[torch.device] = None,
    ):
        if device is None:
            device = _module_device(block)
        self.device = torch.device(device)
        self.lwc = bool(lwc)
        self.let = bool(let)
        self.alpha = float(alpha)
        self.group_size = int(group_size)
        self.targets = dict(targets)
        self.norm_groups = {str(path): tuple(str(p) for p in group) for path, group in norm_groups.items()}
        self.v_path, self.out_path = (str(v_out[0]), str(v_out[1]))
        self.activation_peaks = dict(activation_peaks or {})
        self.weight_peaks = dict(weight_peaks or {})
        self.initial_scales = dict(initial_scales or {})
        self.v_scale_expansion = v_scale_expansion

        self.block = _clone_block(block, self.device)
        self._params: Dict[str, torch.nn.Parameter] = {}
        self._let_param_keys: List[str] = []
        self._lwc_param_keys: List[str] = []
        self._lwc_targets: Dict[str, Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
        self._v_scale_key: Optional[str] = None
        self._build_trainable_block(block)
        self.final_loss: float = 0.0

    def _register_param(self, key: str, tensor: torch.Tensor, *, lr_kind: str) -> torch.nn.Parameter:
        param = nn.Parameter(tensor.detach().to(device=self.device, dtype=torch.float32).clone())
        self._params[key] = param
        if lr_kind == "let":
            self._let_param_keys.append(key)
        else:
            self._lwc_param_keys.append(key)
        return param

    def _initial_scale(self, key: str, anchor_path: Optional[str], length: int) -> torch.Tensor:
        explicit = self.initial_scales.get(key)
        if explicit is not None:
            scale = explicit.to(device=self.device, dtype=torch.float32)
            if scale.ndim != 1 or scale.numel() != length:
                raise ValueError(f"initial scale for `{key}` has shape {tuple(scale.shape)}, expected ({length},)")
            return stabilize_let_scale(scale)
        if anchor_path is not None:
            act = self.activation_peaks.get(anchor_path)
            wgt = self.weight_peaks.get(anchor_path)
            if act is not None and wgt is not None:
                scale = initialize_let_scales(act, wgt, alpha=self.alpha)
                if scale.numel() == length:
                    return stabilize_let_scale(scale)
                if key == self.v_path and self.v_scale_expansion is not None and scale.numel() % length == 0:
                    num_kv_heads, num_heads = self.v_scale_expansion
                    repeat = num_heads // num_kv_heads
                    head_dim = length // num_kv_heads
                    if head_dim * num_kv_heads == length and scale.numel() == num_heads * head_dim:
                        reduced = scale.reshape(num_heads, head_dim)
                        reduced = reduced.reshape(num_kv_heads, repeat, head_dim).mean(dim=1)
                        return stabilize_let_scale(reduced.reshape(length))
        return torch.ones(length, dtype=torch.float32, device=self.device)

    def _anchor_for_group(self, group: Tuple[str, ...]) -> str:
        # The reference recipe uses the first projection of a shared group
        # (q for q/k/v, up/gate for MLP); use the first path whose peaks exist.
        for path in group:
            if path in self.activation_peaks and path in self.weight_peaks:
                return path
        return group[0]

    def _build_trainable_block(self, source: nn.Module) -> None:
        original_targets = {}
        for path, spec in self.targets.items():
            linear = self.block.get_submodule(path)
            if not isinstance(linear, nn.Linear):
                raise ValueError(f"OmniQuant target `{path}` is {type(linear).__name__}, expected Linear")
            original_targets[path] = linear

        input_scales: Dict[str, Tuple[torch.Tensor, Optional[Tuple[int, int]]]] = {}
        output_scales: Dict[str, torch.Tensor] = {}

        if self.let:
            for norm_path, linear_paths in self.norm_groups.items():
                norm = self.block.get_submodule(norm_path)
                norm_weight = getattr(norm, "weight", None)
                if norm_weight is None or norm_weight.ndim != 1:
                    raise ValueError(f"OmniQuant norm `{norm_path}` must have a 1-D weight")
                length = int(norm_weight.numel())
                anchor = self._anchor_for_group(tuple(linear_paths))
                scale = self._initial_scale(norm_path, anchor, length)
                param = self._register_param(f"let:{norm_path}", scale, lr_kind="let")
                for path in linear_paths:
                    if path not in original_targets:
                        raise ValueError(f"OmniQuant norm group `{norm_path}` references unquantized linear `{path}`")
                    linear = original_targets[path]
                    if linear.in_features != length:
                        raise ValueError(
                            f"OmniQuant norm `{norm_path}` width {length} != `{path}` in_features {linear.in_features}"
                        )
                    input_scales[path] = (param, None)
                _set_submodule(self.block, norm_path, _OmniNorm(norm, param))

            v_linear = original_targets[self.v_path]
            out_linear = original_targets[self.out_path]
            v_width = v_linear.out_features
            out_width = out_linear.in_features
            if v_width != out_width and self.v_scale_expansion is None:
                raise ValueError(
                    f"OmniQuant v->out width mismatch ({v_width} vs {out_width}) without a head expansion"
                )
            v_anchor = self.out_path if self.out_path in self.activation_peaks else None
            v_scale = self._initial_scale(self.v_path, v_anchor, v_width)
            v_param = self._register_param(f"let:{self.v_path}", v_scale, lr_kind="let")
            self._v_scale_key = f"let:{self.v_path}"
            output_scales[self.v_path] = v_param
            input_scales[self.out_path] = (v_param, self.v_scale_expansion)

        for path, spec in self.targets.items():
            linear = original_targets[path]
            low_ref = up_ref = None
            if self.lwc:
                gsize = int(spec.get("group_size", self.group_size))
                groups = 1 if gsize == -1 or gsize >= linear.in_features else (linear.in_features + gsize - 1) // gsize
                shape = (linear.out_features, groups)
                low_ref = self._register_param(
                    f"lwc:{path}:low",
                    torch.full(shape, _LWC_INIT_LOGIT, dtype=torch.float32),
                    lr_kind="lwc",
                )
                up_ref = self._register_param(
                    f"lwc:{path}:up",
                    torch.full(shape, _LWC_INIT_LOGIT, dtype=torch.float32),
                    lr_kind="lwc",
                )
                self._lwc_targets[path] = (low_ref, up_ref)
            scale_in = input_scales.get(path)
            scale_out = output_scales.get(path)
            replacement = _OmniLinear(
                linear,
                bits=int(spec.get("bits", 4)),
                group_size=int(spec.get("group_size", self.group_size)),
                replay_dtype=source.get_submodule(path).weight.dtype,
                input_scale_ref=scale_in[0] if scale_in is not None else None,
                input_scale_expand=scale_in[1] if scale_in is not None else None,
                output_scale_ref=scale_out if scale_out is not None else None,
                low_raw_ref=low_ref,
                up_raw_ref=up_ref,
            )
            _set_submodule(self.block, path, replacement)

        self.block.to(device=self.device, dtype=torch.float32).eval()
        self.block.requires_grad_(False)

    def _parameters_for(self, kind: str) -> List[torch.nn.Parameter]:
        keys = self._let_param_keys if kind == "let" else self._lwc_param_keys
        return [self._params[key] for key in keys]

    def _let_scale_for(self, key: str) -> torch.Tensor:
        return self._params[key]

    def _lwc_factor_for(self, path: str) -> Tuple[torch.Tensor, torch.Tensor]:
        low_ref, up_ref = self._lwc_targets[path]
        return (
            torch.sigmoid(low_ref).detach().to(device="cpu"),
            torch.sigmoid(up_ref).detach().to(device="cpu"),
        )

    @staticmethod
    def _accepted_kwargs(module: nn.Module, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        try:
            parameters = inspect.signature(module.forward).parameters
        except (TypeError, ValueError):
            return dict(kwargs)
        if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
            return dict(kwargs)
        return {key: value for key, value in kwargs.items() if key in parameters}

    @staticmethod
    def _valid_token_mask(
        attention_masks: Any,
        batch_index: int,
        target: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if attention_masks is None:
            return None
        keep = None
        keep_for_batch = getattr(attention_masks, "keep_for_batch", None)
        if callable(keep_for_batch):
            keep = keep_for_batch(attention_masks, batch_index)
        else:
            try:
                if isinstance(attention_masks, (list, tuple)) and batch_index < len(attention_masks):
                    item = attention_masks[batch_index]
                    if torch.is_tensor(item) and item.dtype == torch.bool:
                        keep = item
            except TypeError:
                keep = None
        if torch.is_tensor(keep) and tuple(keep.shape) == tuple(target.shape[:-1]):
            return keep
        return None

    @staticmethod
    def _batch_loss(
        produced: torch.Tensor,
        target: torch.Tensor,
        keep: Optional[torch.Tensor],
    ) -> torch.Tensor:
        diff = produced.to(dtype=torch.float32) - target.to(dtype=torch.float32)
        if keep is not None:
            keep = keep.to(device=diff.device, dtype=torch.bool)
            if tuple(keep.shape) == tuple(diff.shape[:-1]):
                diff = diff[keep]
            else:
                keep = None
        if diff.numel() == 0:
            raise RuntimeError("OmniQuant loss has no valid tokens")
        return diff.square().mean()

    def _replay_kwargs(
        self,
        *,
        replay_kwargs: Optional[Callable],
        captured: Optional[Dict[str, Any]],
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        layer_input: Sequence[torch.Tensor],
    ) -> Dict[str, Any]:
        if replay_kwargs is not None:
            return self._accepted_kwargs(
                self.block,
                replay_kwargs(
                    self.block,
                    list(layer_input),
                    captured or {},
                    attention_mask,
                    position_ids,
                ),
            )
        kwargs: Dict[str, Any] = {"use_cache": False}
        for key, value in (captured or {}).items():
            if key == "cache":
                continue
            if key in ("attention_mask", "position_ids", "use_cache"):
                continue
            if torch.is_tensor(value):
                kwargs[key] = value.to(device=self.device)
            elif isinstance(value, tuple):
                kwargs[key] = tuple(item.to(device=self.device) if torch.is_tensor(item) else item for item in value)
            else:
                kwargs[key] = value
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask.to(device=self.device)
        if position_ids is not None:
            kwargs["position_ids"] = position_ids.to(device=self.device)
        return self._accepted_kwargs(self.block, kwargs)

    def train(
        self,
        *,
        inputs: Sequence[Sequence[torch.Tensor]],
        outputs: Sequence[Any],
        layer_kwargs: Optional[Sequence[Dict[str, Any]]] = None,
        attention_masks: Optional[Any] = None,
        position_ids: Optional[Sequence[Any]] = None,
        replay_kwargs: Optional[Callable] = None,
        epochs: int = 1,
        lwc_lr: float = 5e-3,
        let_lr: float = 1e-2,
        weight_decay: float = 0.0,
    ) -> float:
        if not inputs or not outputs:
            raise ValueError("OmniQuant trainer needs calibration inputs and targets")
        if len(inputs) != len(outputs):
            raise ValueError("OmniQuant trainer inputs and outputs must align")
        epochs = int(epochs)
        if epochs < 0:
            raise ValueError("epochs must be non-negative")
        if epochs == 0 or (not self.lwc and not self.let):
            self.final_loss = 0.0
            return self.final_loss

        param_groups = []
        let_params = self._parameters_for("let")
        lwc_params = self._parameters_for("lwc")
        if let_params:
            param_groups.append({"params": let_params, "lr": float(let_lr)})
        if lwc_params:
            param_groups.append({"params": lwc_params, "lr": float(lwc_lr)})
        if not param_groups:
            self.final_loss = 0.0
            return self.final_loss
        optimizer = torch.optim.AdamW(param_groups, lr=float(let_lr), weight_decay=float(weight_decay))

        kwargs_list = list(layer_kwargs or [])
        positions = list(position_ids or [])
        last_epoch_loss = 0.0
        with torch.inference_mode(False), torch.enable_grad():
            for epoch in range(epochs):
                epoch_loss = 0.0
                count = 0
                for index in range(len(inputs)):
                    batch = inputs[index]
                    values = [
                        tensor.detach().to(device=self.device, dtype=torch.float32)
                        if torch.is_tensor(tensor) and tensor.is_floating_point()
                        else tensor
                        for tensor in batch
                    ]
                    target = _first_tensor(outputs[index])
                    if target is None:
                        raise RuntimeError("OmniQuant trainer target has no tensor")
                    target = target.detach().to(device=self.device, dtype=torch.float32)
                    captured = kwargs_list[index] if index < len(kwargs_list) else {}
                    mask = None
                    if attention_masks is not None:
                        try:
                            mask = attention_masks[index]
                        except (IndexError, KeyError, TypeError):
                            mask = None
                    pos = positions[index] if index < len(positions) else None
                    kwargs = self._replay_kwargs(
                        replay_kwargs=replay_kwargs,
                        captured=captured,
                        attention_mask=mask,
                        position_ids=pos,
                        layer_input=values,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    produced = self.block(*values, **kwargs)
                    produced = _first_tensor(produced)
                    if produced is None:
                        raise RuntimeError("OmniQuant block produced no tensor")
                    if produced.shape != target.shape:
                        raise RuntimeError(
                            f"OmniQuant block output shape {tuple(produced.shape)} "
                            f"does not match target {tuple(target.shape)}"
                        )
                    keep = self._valid_token_mask(attention_masks, index, target)
                    loss = self._batch_loss(produced, target, keep)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += float(loss.detach().cpu())
                    count += 1
                last_epoch_loss = epoch_loss / max(count, 1)

        with torch.no_grad():
            for key in self._let_param_keys:
                param = self._params[key]
                param.copy_(stabilize_let_scale(param))
        self.final_loss = float(last_epoch_loss)
        return self.final_loss

    @property
    def let_scales(self) -> Dict[str, torch.Tensor]:
        if not self.let:
            return {}
        scales = {}
        for key in self._let_param_keys:
            name = key.split(":", 1)[1]
            scales[name] = self._params[key].detach().clone()
        return scales

    @property
    def lwc_factors(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        if not self.lwc:
            return {}
        return {path: self._lwc_factor_for(path) for path in self._lwc_targets}


__all__ = [
    "FakeQuantResult",
    "OmniQuantBlockTrainer",
    "expand_kv_scale",
    "fake_quant_weight",
    "fold_linear_parameters",
    "fold_let_scales",
    "initialize_let_scales",
    "stabilize_let_scale",
]
