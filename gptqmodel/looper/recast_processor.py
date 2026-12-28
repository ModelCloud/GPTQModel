# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ReCast processor: block-level weight shaping and fixed-grid quantization.

The processor reuses the GPTQ activation capture for each projection, shapes
the current block together with the fixed-code scale/zero grids of the recent
prefix layers, and then encodes every projection on the selected ReCast grid
with either RTN or fixed-grid GPTQ rounding.
"""

from __future__ import annotations

import copy
import inspect
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear.recast import ReCastLinear
from ..quantization import FORMAT, METHOD
from ..quantization.config import QuantizeConfig
from ..quantization.recast import (
    ReCastBlockOptimizer,
    ReCastPrefixLinear,
    finalize_recast_quantization,
    initialize_recast_grid,
    recast_clip_ratios,
    recast_grid_penalty,
    recast_token_loss,
)
from ..utils.backend import BACKEND
from ..utils.logger import log_time_block, setup_logger
from ..utils.torch import CPU
from .gptq_processor import GPTQProcessor
from .input_cache import CapturedAttentionMasks
from .loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
)


log = setup_logger()

_REPLAY_KWARG_BLOCKLIST = frozenset({"cache", "past_key_values", "past_key_value"})
_REPLAY_MANAGED_KWARGS = frozenset({"attention_mask", "position_ids", "use_cache"})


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


def _move_value(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value if value.device == device else value.to(device=device)
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_move_value(item, device) for item in value]
        return type(value)(moved) if isinstance(value, tuple) else moved
    return value


def _clone_to(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone().to(device=device)
    if isinstance(value, dict):
        return {key: _clone_to(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_clone_to(item, device) for item in value]
        return type(value)(moved) if isinstance(value, tuple) else moved
    return value


def _fresh_value(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _fresh_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_fresh_value(item) for item in value]
        return type(value)(moved) if isinstance(value, tuple) else moved
    return value


def _accepts_keyword(module: nn.Module, keyword: str) -> bool:
    try:
        parameters = inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return True
    if keyword in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _module_device(module: nn.Module) -> torch.device:
    for parameter in module.parameters():
        return parameter.device
    for buffer in module.buffers():
        return buffer.device
    return torch.device("cpu")


class ReCastProcessor(GPTQProcessor):
    """Block-shaped ReCast quantization with fixed-grid RTN/GPTQ encoding."""

    task_cls = None
    linear_cls = ReCastLinear
    method = METHOD.RECAST
    format = FORMAT.RECAST

    heavy_finalize = True
    offloads_finalized_modules = False
    supports_attention_sink_weight = False
    checkpoint_subset_boundaries = False

    calibration_dataset_owner = "ReCastProcessor"

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            subset_early_stop=True,
            capture_layer_context=False,
        ),
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
        checkpointing=CheckpointSupport.UNSUPPORTED,
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration,
        forward: Optional[ForwardConfig] = None,
        calculate_w_wq_diff: bool = False,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
            calculate_w_wq_diff=calculate_w_wq_diff,
        )
        del kwargs
        self._recast_lock = threading.Lock()
        self._recast_clean_inputs: Optional[List[List[torch.Tensor]]] = None
        self._recast_noisy_input_by_layer: Dict[int, List[List[torch.Tensor]]] = {}
        self._recast_pristine: Dict[int, nn.Module] = {}
        self._recast_layer_state: Dict[int, Dict[str, Any]] = {}
        self._recast_shaped: Dict[str, Dict[str, Any]] = {}
        self._recast_results_by_layer: Dict[
            int, Dict[str, Tuple[str, Any]]
        ] = {}
        self._recast_model: Optional[BaseQModel] = None

    # ------------------------------------------------------------------ metadata
    @classmethod
    def name(cls) -> str:
        return "recast"

    def uses_grouped_optimization(self) -> bool:
        return True

    def needs_pristine_layer_clone(self) -> bool:
        return True

    def capture_layer_forward_context_during_subset(self) -> bool:
        return False

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("ReCastProcessor's calibration_dataset cannot be modified")

    # ------------------------------------------------------------------ clean stream
    def receive_input_cache(self, input_cache):
        super().receive_input_cache(input_cache)
        self._recast_clean_inputs = input_cache.layer_inputs

    def clean_group_layer_inputs(self, *, layer_index: int, layer_inputs):
        del layer_index
        return self._recast_clean_inputs or layer_inputs

    def receive_clean_layer_inputs(self, *, layer_index: int, layer_inputs):
        del layer_index
        self._recast_clean_inputs = layer_inputs

    def receive_pristine_layer_module(self, *, layer_index: int, layer_module):
        with self._recast_lock:
            self._recast_pristine[layer_index] = layer_module
            # Only the active prefix window needs pristine float layers.
            keep = max(1, int(getattr(self.qcfg, "prefix_width", 0)) + 1)
            while len(self._recast_pristine) > keep:
                oldest = min(self._recast_pristine)
                self._recast_pristine.pop(oldest, None)

    def receive_layer_forward_context(
        self,
        *,
        layer_index: int,
        layer_inputs,
        layer_input_kwargs,
        layer_outputs,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
        layer_module=None,
        position_ids=None,
        attention_masks=None,
    ):
        if subset_index is not None:
            return
        with self._recast_lock:
            self._recast_noisy_input_by_layer[layer_index] = list(layer_inputs)
            self._recast_layer_state[layer_index] = {
                "inputs": layer_inputs,
                "kwargs": layer_input_kwargs,
                "targets": layer_outputs,
                "layer": layer_module,
                "position_ids": position_ids,
                "attention_masks": attention_masks,
            }
        try:
            if int(getattr(self.qcfg, "steps", 0)) > 0:
                try:
                    with torch.inference_mode(False), torch.enable_grad():
                        self._shape_layer(layer_index)
                except Exception as exc:  # noqa: BLE001 - shaping must not abort quantization
                    log.warn(
                        "ReCast: block shaping for layer %s failed (%s: %s); "
                        "falling back to per-module grid initialization.",
                        layer_index,
                        type(exc).__name__,
                        exc,
                    )
                    self._drop_shaped_layer(layer_index)
        finally:
            self._prune_prefix_window(layer_index)
            with self._recast_lock:
                state = self._recast_layer_state.get(layer_index)
                if state is not None:
                    state.pop("targets", None)
                    state.pop("inputs", None)
                    state.pop("layer", None)

    def _prune_prefix_window(self, layer_index: int) -> None:
        width = max(0, int(getattr(self.qcfg, "prefix_width", 0)))
        threshold = layer_index - width + 1
        with self._recast_lock:
            for table in (
                self._recast_pristine,
                self._recast_layer_state,
                self._recast_noisy_input_by_layer,
                self._recast_results_by_layer,
            ):
                for key in [key for key in table if key < threshold]:
                    table.pop(key, None)

    # ------------------------------------------------------------------ block shaping
    def _drop_shaped_layer(self, layer_index: int) -> None:
        prefix = f"model.layers.{layer_index}."
        with self._recast_lock:
            for name in list(self._recast_shaped):
                if name.startswith(prefix):
                    self._recast_shaped.pop(name, None)

    def _layer_targets(self, layer_index: int) -> List[Tuple[str, Any]]:
        targets = []
        for task in list(self.tasks.values()):
            named = getattr(task, "_named_module", None)
            if named is None or named.layer_index != layer_index:
                continue
            targets.append((named.name, named))
        return targets

    @staticmethod
    def _clone_for_autograd(block: nn.Module, device: torch.device) -> nn.Module:
        with torch.inference_mode(False):
            clone = copy.deepcopy(block)
            for module in clone.modules():
                for name, parameter in list(module._parameters.items()):
                    if parameter is None:
                        continue
                    if parameter.is_floating_point():
                        module._parameters[name] = nn.Parameter(
                            parameter.detach().to(device=device, dtype=torch.float32).clone(),
                            requires_grad=False,
                        )
                    else:
                        module._parameters[name] = nn.Parameter(
                            parameter.detach().clone(), requires_grad=False
                        )
                for name, buffer in list(module._buffers.items()):
                    if buffer is None:
                        continue
                    if buffer.is_floating_point():
                        module._buffers[name] = buffer.detach().to(
                            device=device, dtype=torch.float32
                        ).clone()
                    else:
                        module._buffers[name] = buffer.detach().clone()
        return clone

    @staticmethod
    def _replay_kwargs(
        *,
        block: nn.Module,
        captured: Dict[str, Any],
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        device: torch.device,
    ) -> Dict[str, Any]:
        additional: Dict[str, Any] = {"use_cache": False}
        for key, value in (captured or {}).items():
            if key in _REPLAY_KWARG_BLOCKLIST or key in _REPLAY_MANAGED_KWARGS:
                continue
            additional[key] = _clone_to(value, device)
        if attention_mask is not None:
            additional["attention_mask"] = _clone_to(attention_mask, device)
        if position_ids is not None:
            additional["position_ids"] = _clone_to(position_ids, device)
        return {
            key: value for key, value in additional.items()
            if _accepts_keyword(block, key)
        }

    @staticmethod
    def _collect_input_energies(
        block: nn.Module,
        targets: List[Tuple[str, Any]],
        batches: List[Any],
        layer_kwargs: List[Dict[str, Any]],
        attention_masks: List[Any],
        position_ids: List[Any],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Collect ``sum_t x_tj**2 / T`` for each target over all rows."""

        capture_block = ReCastProcessor._clone_for_autograd(block, device)
        energies: Dict[str, torch.Tensor] = {}
        handles = []
        current_keep = [None]

        def _make_hook(name: str):
            def hook(_module, inp):
                if not inp:
                    return
                tensor = inp[0]
                if not torch.is_tensor(tensor) or tensor.ndim < 2:
                    return
                rows = tensor.reshape(-1, tensor.shape[-1]).float()
                keep = current_keep[0]
                if (
                    torch.is_tensor(keep)
                    and keep.numel() == rows.shape[0]
                ):
                    rows = rows[keep.reshape(-1).to(device=rows.device, dtype=torch.bool)]
                energy = rows.square().sum(dim=0)
                previous = energies.get(name)
                energies[name] = energy if previous is None else previous + energy

            return hook

        for local_name, _ in targets:
            try:
                child = capture_block.get_submodule(local_name)
            except AttributeError:
                continue
            handles.append(
                child.register_forward_pre_hook(_make_hook(local_name))
            )
        total_rows = 0
        try:
            with torch.no_grad():
                for index, batch in enumerate(batches):
                    if not batch:
                        continue
                    moved = _move_value(batch, device)
                    row_counts = [
                        int(item.numel() // item.shape[-1])
                        for item in moved
                        if torch.is_tensor(item) and item.ndim >= 2
                    ]
                    keep = (
                        CapturedAttentionMasks.keep_for_batch(
                            attention_masks, index
                        )
                        if attention_masks is not None
                        else None
                    )
                    current_keep[0] = keep
                    if torch.is_tensor(keep):
                        total_rows += int(keep.sum().item())
                    elif row_counts:
                        total_rows += row_counts[0]
                    kwargs = ReCastProcessor._replay_kwargs(
                        block=capture_block,
                        captured=(
                            layer_kwargs[index]
                            if index < len(layer_kwargs)
                            else {}
                        ),
                        attention_mask=(
                            attention_masks[index]
                            if index < len(attention_masks)
                            else None
                        ),
                        position_ids=(
                            position_ids[index]
                            if index < len(position_ids)
                            else None
                        ),
                        device=device,
                    )
                    capture_block(*moved, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        if total_rows <= 0:
            return {}
        divisor = float(total_rows)
        return {
            name: energy / divisor for name, energy in energies.items()
        }

    def _shape_layer(self, layer_index: int) -> None:
        qcfg = self.qcfg
        pristine = self._recast_pristine.get(layer_index)
        state = self._recast_layer_state.get(layer_index)
        if pristine is None or state is None:
            return
        targets = self._layer_targets(layer_index)
        if not targets:
            return
        inputs = state.get("inputs") or []
        kwargs_list = state.get("kwargs") or []
        outputs = state.get("targets") or []
        if not inputs or not outputs:
            return
        device = _module_device(pristine)
        micro_batch = max(1, min(int(qcfg.micro_batch), len(inputs)))
        bits = int(qcfg.bits)
        group_size = int(qcfg.group_size)
        mode = str(getattr(qcfg, "recast_mode", None) or "signed")
        prefix_width = max(0, int(getattr(qcfg, "prefix_width", 0)))
        clip_ratios = recast_clip_ratios(
            qcfg.clip_min, qcfg.clip_max, qcfg.clip_step
        )

        # Collect the pristine current-layer input moments per projection.
        energies = self._collect_input_energies(
            pristine,
            targets,
            inputs,
            kwargs_list,
            state.get("attention_masks") or [],
            state.get("position_ids") or [],
            device,
        )

        # Build the differentiable current block with trainable float weights.
        current_block = self._clone_for_autograd(pristine, device)
        current_params: List[torch.Tensor] = []
        current_specs: List[Dict[str, Any]] = []
        for local_name, named in targets:
            try:
                child = current_block.get_submodule(local_name)
            except AttributeError:
                continue
            source = getattr(named.module, "weight", None)
            if source is None:
                continue
            weight = source.detach().to(device=device, dtype=torch.float32).clone()
            child.weight = nn.Parameter(weight, requires_grad=True)
            current_params.append(child.weight)
            h = energies.get(local_name)
            if h is None:
                h = torch.ones(weight.shape[1], dtype=torch.float32, device=device)
            else:
                h = h.to(device=device, dtype=torch.float32)
            grid = initialize_recast_grid(
                weight.detach(),
                h,
                bits=bits,
                group_size=group_size,
                mode=mode,
                clip_ratios=clip_ratios,
            )
            scales = grid.scales.to(dtype=torch.float32).clone().requires_grad_(True)
            if mode == "asymmetric":
                zeros = grid.zeros.to(dtype=torch.float32).clone().requires_grad_(True)
            else:
                zeros = grid.zeros.to(dtype=torch.float32).clone()
            current_params.append(scales)
            if zeros.requires_grad:
                current_params.append(zeros)
            current_specs.append(
                {
                    "local_name": local_name,
                    "full_name": named.full_name,
                    "weight": child.weight,
                    "scales": scales,
                    "zeros": zeros,
                    "h": h,
                }
            )

        # Build prefix layer wrappers with trainable scale/zero grids.
        prefix_blocks = []
        prefix_params: List[torch.Tensor] = []
        prefix_specs: List[Dict[str, Any]] = []
        if prefix_width > 0:
            start = max(0, layer_index - prefix_width)
            for index in range(start, layer_index):
                layer_pristine = self._recast_pristine.get(index)
                results = self._recast_results_by_layer.get(index) or {}
                if layer_pristine is None or not results:
                    continue
                block = self._clone_for_autograd(layer_pristine, device)
                for local_name, (full_name, result) in results.items():
                    try:
                        child = block.get_submodule(local_name)
                    except AttributeError:
                        continue
                    bias = getattr(child, "bias", None)
                    prefix = ReCastPrefixLinear(
                        result.codes.to(device=device),
                        result.scales.to(device=device, dtype=torch.float32),
                        None
                        if result.zeros is None
                        else result.zeros.to(device=device, dtype=torch.float32),
                        in_features=int(result.in_features),
                        out_features=int(result.out_features),
                        bits=int(result.bits),
                        group_size=int(result.group_size),
                        mode=str(result.mode),
                        bias=None
                        if bias is None
                        else bias.detach().to(device=device, dtype=torch.float32),
                        work_dtype=torch.float32,
                    )
                    parent = block
                    if "." in local_name:
                        parent = block.get_submodule(local_name.rpartition(".")[0])
                    setattr(parent, local_name.rpartition(".")[2], prefix)
                    prefix_params.append(prefix.scales)
                    if prefix.zeros is not None:
                        prefix_params.append(prefix.zeros)
                    prefix_specs.append(
                        {
                            "layer_index": index,
                            "local_name": local_name,
                            "full_name": full_name,
                            "module": prefix,
                            "result": result,
                            "sign": torch.where(
                                prefix.scales.detach() < 0,
                                -torch.ones_like(prefix.scales),
                                torch.ones_like(prefix.scales),
                            ),
                        }
                    )
                prefix_blocks.append((index, block))

        # Student starts from the cached quantized-chain input at the first
        # layer in the prefix window (or the current layer when w = 0).
        start_index = prefix_blocks[0][0] if prefix_blocks else layer_index
        start_inputs = self._recast_noisy_input_by_layer.get(start_index) or inputs
        if not start_inputs:
            raise RuntimeError("ReCast student stream has no cached inputs.")

        params = current_params + prefix_params
        optimizer = ReCastBlockOptimizer(
            params,
            steps=int(qcfg.steps),
            lr=float(qcfg.learning_rate),
        )
        token_floor = float(qcfg.token_floor)
        step_counter = [0]

        def loss_fn(penalty_weight: float) -> torch.Tensor:
            loss_sum = torch.zeros((), dtype=torch.float32, device=device)
            token_total = 0
            start = (step_counter[0] * micro_batch) % len(start_inputs)
            step_counter[0] += 1
            selected = [
                (start + offset) % len(start_inputs) for offset in range(micro_batch)
            ]
            for source_index in selected:
                target_raw = (
                    _first_tensor(outputs[source_index])
                    if source_index < len(outputs)
                    else None
                )
                if target_raw is None:
                    raise RuntimeError(
                        "ReCast pristine replay produced no output tensor."
                    )
                # Pristine replay outputs may carry inference-mode flags; clone
                # them outside inference mode so autograd can retain them.
                target = _fresh_value(_move_value(target_raw, device))
                values = [
                    _fresh_value(tensor).to(device=device, dtype=torch.float32)
                    if torch.is_tensor(tensor) and tensor.is_floating_point()
                    else _fresh_value(tensor)
                    for tensor in start_inputs[source_index]
                ]
                for index_layer, block in prefix_blocks:
                    layer_state = self._recast_layer_state.get(index_layer) or {}
                    captured = layer_state.get("kwargs") or []
                    masks = layer_state.get("attention_masks") or []
                    positions = layer_state.get("position_ids") or []
                    kwargs = self._replay_kwargs(
                        block=block,
                        captured=(
                            captured[source_index]
                            if source_index < len(captured)
                            else {}
                        ),
                        attention_mask=(
                            masks[source_index]
                            if source_index < len(masks)
                            else None
                        ),
                        position_ids=(
                            positions[source_index]
                            if source_index < len(positions)
                            else None
                        ),
                        device=device,
                    )
                    out = block(*values, **kwargs)
                    out_tensor = _first_tensor(out)
                    if out_tensor is None:
                        raise RuntimeError(
                            "ReCast prefix replay produced no output tensor."
                        )
                    values = [out_tensor]
                kwargs = self._replay_kwargs(
                    block=current_block,
                    captured=(
                        kwargs_list[source_index]
                        if source_index < len(kwargs_list)
                        else {}
                    ),
                    attention_mask=(
                        state.get("attention_masks")[source_index]
                        if state.get("attention_masks")
                        and source_index < len(state["attention_masks"])
                        else None
                    ),
                    position_ids=(
                        state.get("position_ids")[source_index]
                        if state.get("position_ids")
                        and source_index < len(state["position_ids"])
                        else None
                    ),
                    device=device,
                )
                out = current_block(*values, **kwargs)
                produced = _first_tensor(out)
                if produced is None:
                    raise RuntimeError("ReCast shaped block produced no tensor output.")
                if produced.shape != target.shape:
                    raise RuntimeError(
                        "ReCast shaped block output does not match its clean target."
                    )
                attention_masks = state.get("attention_masks")
                keep = (
                    CapturedAttentionMasks.keep_for_batch(
                        attention_masks, source_index
                    )
                    if attention_masks is not None
                    else None
                )
                keep_mask = (
                    keep
                    if torch.is_tensor(keep)
                    and tuple(keep.shape) == tuple(target.shape[:-1])
                    else None
                )
                batch_tokens = (
                    int(keep_mask.sum().item())
                    if keep_mask is not None
                    else int(target.numel() // target.shape[-1])
                )
                if batch_tokens <= 0:
                    continue
                loss_sum = loss_sum + recast_token_loss(
                    produced,
                    target,
                    keep_mask=keep_mask,
                    token_floor=token_floor,
                ) * float(batch_tokens)
                token_total += batch_tokens
            if token_total <= 0:
                raise RuntimeError("ReCast shaping batch has no valid tokens.")
            total_loss = loss_sum / float(token_total)

            penalty_sum = torch.zeros((), dtype=torch.float32, device=device)
            penalty_count = 0
            for spec in current_specs:
                zeros = spec["zeros"]
                penalty = recast_grid_penalty(
                    spec["weight"],
                    spec["scales"],
                    zeros if mode == "asymmetric" else zeros,
                    spec["h"],
                    bits=bits,
                    group_size=group_size,
                    mode=mode,
                )
                if penalty is not None:
                    penalty_sum = penalty_sum + penalty
                    penalty_count += 1
            if penalty_count:
                penalty_sum = penalty_sum / float(penalty_count)
            return total_loss + float(penalty_weight) * penalty_sum

        def project(step_index: int, penalty_weight: float) -> None:
            del step_index, penalty_weight
            with torch.no_grad():
                for spec in current_specs:
                    spec["scales"].clamp_(min=1e-6)
                    if mode == "asymmetric":
                        spec["zeros"].clamp_(min=0.0, max=float((1 << bits) - 1))
                    elif mode == "signed":
                        z0 = float(1 << (bits - 1))
                        spec["zeros"].copy_(
                            torch.where(
                                (spec["zeros"] - (z0 - 1.0)).abs()
                                <= (spec["zeros"] - z0).abs(),
                                torch.full_like(spec["zeros"], z0 - 1.0),
                                torch.full_like(spec["zeros"], z0),
                            )
                        )
                    else:
                        spec["zeros"].fill_(1.0)
                for spec in prefix_specs:
                    module = spec["module"]
                    with torch.no_grad():
                        if mode == "signed":
                            sign = spec.get("sign")
                            if sign is None:
                                sign = torch.where(
                                    module.scales < 0,
                                    -torch.ones_like(module.scales),
                                    torch.ones_like(module.scales),
                                )
                                spec["sign"] = sign
                            module.scales.copy_(
                                sign * module.scales.abs().clamp_min(1e-6)
                            )
                        else:
                            module.scales.clamp_(min=1e-6)
                        if module.zeros is not None:
                            module.zeros.clamp_(min=0.0, max=float((1 << int(module.bits)) - 1))

        with torch.inference_mode(False), torch.enable_grad():
            optimizer.run(loss_fn, project=project)

        # Publish shaped grids for the current layer's process() pass.
        with self._recast_lock:
            for spec in current_specs:
                scales_fp16 = spec["scales"].detach().to(dtype=torch.float16)
                zeros_fp16 = spec["zeros"].detach().to(dtype=torch.float16)
                valid = bool(torch.isfinite(scales_fp16).all()) and bool(
                    (scales_fp16 != 0).all()
                )
                valid = valid and bool(torch.isfinite(zeros_fp16).all())
                if mode == "asymmetric":
                    max_code = float((1 << bits) - 1)
                    valid = valid and bool(
                        ((zeros_fp16 >= 0) & (zeros_fp16 <= max_code)).all()
                    )
                if not valid:
                    continue
                self._recast_shaped[spec["full_name"]] = {
                    "weight": spec["weight"].detach().to(device=CPU, dtype=torch.float32).clone(),
                    "scales": spec["scales"].detach().to(device=CPU, dtype=torch.float32).clone(),
                    "zeros": spec["zeros"].detach().to(device=CPU, dtype=torch.float32).clone(),
                }

        # Rescale the already packed prefix layers and their stored grids.
        for spec in prefix_specs:
            module = spec["module"]
            result = spec["result"]
            old_scales = result.scales
            old_zeros = result.zeros
            scales_fp16 = module.scales.detach().to(dtype=torch.float16)
            zeros_fp16 = (
                None
                if module.zeros is None
                else module.zeros.detach().to(dtype=torch.float16)
            )
            valid = bool(torch.isfinite(scales_fp16).all()) and bool(
                (scales_fp16 != 0).all()
            )
            if zeros_fp16 is not None:
                valid = valid and bool(torch.isfinite(zeros_fp16).all())
                if mode == "asymmetric":
                    max_code = float((1 << bits) - 1)
                    valid = valid and bool(
                        ((zeros_fp16 >= 0) & (zeros_fp16 <= max_code)).all()
                    )
            if not valid:
                with torch.no_grad():
                    module.scales.copy_(
                        old_scales.to(
                            device=module.scales.device, dtype=torch.float32
                        )
                    )
                    if module.zeros is not None and old_zeros is not None:
                        module.zeros.copy_(
                            old_zeros.to(
                                device=module.zeros.device, dtype=torch.float32
                            )
                        )
                continue
            with torch.no_grad():
                module.scales.copy_(scales_fp16.to(module.scales.device))
                if zeros_fp16 is not None:
                    module.zeros.copy_(zeros_fp16.to(module.zeros.device))
            result.scales = scales_fp16.cpu()
            if zeros_fp16 is not None:
                result.zeros = zeros_fp16.cpu()
            if self._recast_model is not None:
                try:
                    packed = self._recast_model.model.get_submodule(spec["full_name"])
                except AttributeError:
                    packed = None
                if isinstance(packed, ReCastLinear):
                    with torch.no_grad():
                        packed.recast_scales.copy_(scales_fp16.to(packed.recast_scales.device))
                        if zeros_fp16 is not None and packed.recast_zeros is not None:
                            packed.recast_zeros.copy_(zeros_fp16.to(packed.recast_zeros.device))

        # Refresh the current layer inputs by replaying the rounded prefix
        # through the calibration batches and updating the stage list in place.
        if prefix_blocks and isinstance(inputs, list):
            refreshed = []
            with torch.no_grad():
                for index in range(len(inputs)):
                    source_index = index if index < len(start_inputs) else 0
                    values = [
                        _fresh_value(tensor).to(device=device, dtype=torch.float32)
                        if torch.is_tensor(tensor) and tensor.is_floating_point()
                        else _fresh_value(tensor)
                        for tensor in start_inputs[source_index]
                    ]
                    for index_layer, block in prefix_blocks:
                        layer_state = self._recast_layer_state.get(index_layer) or {}
                        captured = layer_state.get("kwargs") or []
                        masks = layer_state.get("attention_masks") or []
                        positions = layer_state.get("position_ids") or []
                        kwargs = self._replay_kwargs(
                            block=block,
                            captured=(
                                captured[index] if index < len(captured) else {}
                            ),
                            attention_mask=(
                                masks[index] if index < len(masks) else None
                            ),
                            position_ids=(
                                positions[index]
                                if index < len(positions)
                                else None
                            ),
                            device=device,
                        )
                        out = _first_tensor(block(*values, **kwargs))
                        if out is None:
                            raise RuntimeError(
                                "ReCast prefix refresh produced no output tensor."
                            )
                        values = [out]
                    refreshed_value = values[0]
                    original = inputs[index]
                    if isinstance(original, (list, tuple)):
                        template = original[0]
                        updated = list(original)
                        updated[0] = refreshed_value.to(
                            device=template.device, dtype=template.dtype
                        )
                        refreshed.append(
                            tuple(updated)
                            if isinstance(original, tuple)
                            else updated
                        )
                    else:
                        refreshed.append(
                            refreshed_value.to(
                                device=original.device, dtype=original.dtype
                            )
                        )
            inputs[:] = refreshed
            self._recast_noisy_input_by_layer[layer_index] = list(inputs)

    # ------------------------------------------------------------------ process
    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        super().preprocess(module, fallback=fallback, **kwargs)

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        del device, subset, previous_subset, subset_index, subset_total
        self.draw_progress(f"Quantizing {module.name} in layer")
        task = self.tasks[module.name]
        start = time.time()
        qcfg = task.qcfg
        weight_module = getattr(task, "module", module.module)
        weight = task.clone_module(device=getattr(weight_module.weight, "device", None))
        bits = int(qcfg.bits)
        group_size = int(qcfg.group_size)
        mode = str(getattr(qcfg, "recast_mode", None) or getattr(module, "state", {}).get("recast_mode", "signed"))
        device_weight = weight.device
        try:
            hessian = task.finalize_hessian(target_device=device_weight)
            nsamples = max(1, int(task.nsamples))
        except Exception:
            hessian = None
            nsamples = 1
        shaped = self._recast_shaped.pop(module.full_name, None)
        if shaped is not None:
            work_weight = shaped["weight"].to(device=device_weight, dtype=torch.float32)
            scales = shaped["scales"].to(device=device_weight, dtype=torch.float32)
            zeros = shaped["zeros"].to(device=device_weight, dtype=torch.float32)
        else:
            if hessian is not None and hessian.ndim == 2:
                h = torch.diagonal(hessian).detach().to(device=device_weight, dtype=torch.float32) / float(nsamples)
            else:
                h = torch.ones(
                    weight.shape[1], dtype=torch.float32, device=device_weight
                )
            grid = initialize_recast_grid(
                weight,
                h,
                bits=bits,
                group_size=group_size,
                mode=mode,
                clip_ratios=recast_clip_ratios(
                    qcfg.clip_min, qcfg.clip_max, qcfg.clip_step
                ),
            )
            work_weight = weight
            scales = grid.scales
            zeros = grid.zeros
        quantizer = str(getattr(qcfg, "quantizer", "gptq"))
        hessian_for_solver = None
        if quantizer == "gptq":
            if hessian is not None and hessian.ndim == 2 and hessian.shape[-1] == weight.shape[1]:
                hessian_for_solver = hessian.detach().to(device=device_weight, dtype=torch.float32)
            else:
                quantizer = "rtn"
        damp_percent = getattr(qcfg, "damp_percent", 0.01)
        damping = 0.01 if damp_percent is None else float(damp_percent)
        result = finalize_recast_quantization(
            work_weight,
            scales,
            zeros if mode == "asymmetric" else zeros,
            bits=bits,
            group_size=group_size,
            mode=mode,
            quantizer=quantizer,
            hessian=hessian_for_solver,
            damping=damping,
            work_dtype=torch.float32,
        )
        result.scales = result.scales.detach().to(device=CPU, dtype=torch.float16).clone()
        result.codes = result.codes.detach().to(device=CPU).clone()
        if result.zeros is not None:
            result.zeros = result.zeros.detach().to(device=CPU, dtype=torch.float16).clone()
        replay_weight = result.quantized_weight
        result.quantized_weight = None
        with self._recast_lock:
            self._recast_results_by_layer.setdefault(module.layer_index, {})[
                module.name
            ] = (module.full_name, result)
            self._recast_shaped.pop(module.full_name, None)
        module.state["recast_result"] = result
        duration = time.time() - start
        try:
            task.free()
        except Exception:
            pass
        original_weight = getattr(module.module, "weight", None)
        if original_weight is not None:
            module.module.weight.data = replay_weight.to(
                device=original_weight.device, dtype=original_weight.dtype
            )
        self.record_stat_row(
            module,
            loss=0.0,
            nsamples=nsamples,
            damp=f"{damping:.5f}",
            duration=duration,
        )

    # ------------------------------------------------------------------ finalize
    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        self._recast_model = model
        with self.lock:
            result = module.state.pop("recast_result", None)
        if result is None:
            raise RuntimeError(
                f"ReCastProcessor: module `{module.full_name}` reached finalization without a result."
            )
        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = getattr(kernel, "SUPPORTS_BACKENDS", [BACKEND.RECAST_TORCH])[0]
        init_kwargs = dict(self.qcfg.quant_linear_init_kwargs())
        init_kwargs["recast_mode"] = result.mode
        init_kwargs["ternary"] = result.mode == "ternary"
        qmodule = self.build_quant_module(
            module,
            model,
            kernel,
            backend=backend,
            init_kwargs=init_kwargs,
            dtype=module.module_dtype,
        )
        if qmodule is None:
            raise RuntimeError(
                f"ReCastProcessor: module `{module.full_name}` resolved to an excluded "
                "quant config but still reached packing."
            )
        with log_time_block(
            "module.pack", logger=log, module_name=module.full_name
        ):
            qmodule.pack(linear=layers[module.full_name], recast_result=result)
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        from ..looper.checkpoint_modules import is_packed_module

        model._quantized_no_module = not any(
            is_packed_module(child) for child in model.model.modules()
        )
        model.quantize_config.method = METHOD.RECAST
        model.quantize_config.format = FORMAT.RECAST
        self._recast_model = None
        # Skip GPTQProcessor.finalize, which rewrites the method to GPTQ.
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    def clear_cache_data(self):
        # Preserve the prefix window state across the layer replay boundary.
        super().clear_cache_data()

    def release_run_workspace(self):
        with self._recast_lock:
            self._recast_shaped.clear()
            self._recast_noisy_input_by_layer.clear()
        super().release_run_workspace()

    def release_failed_run(self):
        with self._recast_lock:
            self._recast_shaped.clear()
            self._recast_pristine.clear()
            self._recast_layer_state.clear()
            self._recast_results_by_layer.clear()
            self._recast_noisy_input_by_layer.clear()
            self._recast_model = None
        super().release_failed_run()

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return bool(task is not None and getattr(task, "fwd_counter", 0) > 0)


__all__ = ["ReCastProcessor"]
