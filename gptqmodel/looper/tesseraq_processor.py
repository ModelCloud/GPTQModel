# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""TesseraQ block-reconstruction quantization processor.

Each decoder block is replayed once with its pristine float weights to capture
the clean block output, then optimized on an FP32 training copy against that
output.  Student inputs follow the quantized prefix when ``quant_out`` is
enabled, and the clean prefix otherwise.  Only the current block is trained;
no training tensors or dense reconstructions survive into inference.
"""

from __future__ import annotations

import copy
import inspect
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..looper.input_cache import CapturedAttnMasks
from ..looper.loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..quantization.config import (
    FORMAT,
    METHOD,
    QuantizeConfig,
    quant_bits_width,
)
from ..quantization.gptq import native_correction_precision
from ..quantization.tesseraq import (
    TesseraQGrid,
    TesseraQResult,
    TesseraQState,
    _contiguous_group_layout,
    _select_hardening_inplace_unchecked,
    _soft_dequant_unchecked,
    build_grid,
    finalize,
    initialize_state,
)
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import pack_module
from .gptq_processor import GPTQProcessor
from .loop_processor import LoopProcessor


log = setup_logger()

_REPLAY_KWARG_BLOCKLIST = frozenset({"cache"})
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
        target_dtype = torch.float32 if value.is_floating_point() else value.dtype
        # Backward may save masks, rotary embeddings and other captured
        # operands even though they do not require gradients themselves.
        return value.to(device=device, dtype=target_dtype, copy=value.is_inference())
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_move_value(item, device) for item in value]
        return type(value)(moved) if isinstance(value, tuple) else moved
    return value


def _fresh_value(value: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if torch.is_tensor(value):
        target_dtype = dtype if value.is_floating_point() else value.dtype
        if value.device == device and value.dtype == target_dtype and not value.is_inference():
            # Ordinary calibration tensors can be saved for backward as
            # detached constants; only inference tensors and dtype/device
            # conversions need a fresh allocation.
            return value.detach()
        return value.detach().to(device=device, dtype=target_dtype, copy=True)
    if isinstance(value, dict):
        return {key: _fresh_value(item, device, dtype) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_fresh_value(item, device, dtype) for item in value]
        return type(value)(moved) if isinstance(value, tuple) else moved
    return value


def _accepts_keyword(module: nn.Module, keyword: str) -> bool:
    try:
        parameters = inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return True
    if keyword in parameters:
        return True
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


def _module_device(module: nn.Module) -> torch.device:
    for parameter in module.parameters():
        return parameter.device
    for buffer in module.buffers():
        return buffer.device
    return torch.device("cpu")


class _TesseraQLinear(nn.Module):
    """FP32 fake-quant linear used only inside a block training copy."""

    def __init__(
        self,
        source: nn.Linear,
        grid: TesseraQGrid,
        state: TesseraQState,
        activation: str,
        use_scale_factor: bool,
        source_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        if source_weight is None:
            # Standalone wrapper use only reads the source weight; the
            # processor always supplies its owned FP32 training buffer.
            self.source_weight = source.weight.detach().to(dtype=torch.float32)
        else:
            self.source_weight = source_weight
        bias = getattr(source, "bias", None)
        self.bias = None if bias is None else bias.detach().to(dtype=torch.float32, copy=True)
        self.in_features = int(source.in_features)
        self.out_features = int(source.out_features)
        self.grid = grid
        self.state = state
        self.activation = activation
        self.use_scale_factor = use_scale_factor
        self.use_fixed_weight = False
        self._group_layout = _contiguous_group_layout(grid, self.in_features)

    def soft_weight(self) -> torch.Tensor:
        return _soft_dequant_unchecked(
            self.source_weight,
            self.grid,
            self.state,
            self.activation,
            self.use_scale_factor,
            layout=self._group_layout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with native_correction_precision(self.source_weight.device):
            work = x.to(dtype=torch.float32)
            weight = self.source_weight if self.use_fixed_weight else self.soft_weight()
            return F.linear(work, weight, self.bias)


class _TesseraQTask:
    """Per-module bookkeeping created during ``preprocess``."""

    def __init__(
        self,
        *,
        named_module: NamedModule,
        bits: int,
        group_size: int,
    ):
        self.named_module = named_module
        self.bits = bits
        self.group_size = group_size
        self.fwd_counter = 0


class TesseraQProcessor(GPTQProcessor):
    """Block-level TesseraQ optimization with GPTQ-compatible packing."""

    task_cls = None
    linear_cls = None
    method = METHOD.TESSERAQ
    format = FORMAT.GPTQ

    heavy_finalize = True
    offloads_finalized_modules = False
    supports_attn_sink_weight = False
    checkpoint_subset_boundaries = False
    preprocess_receives_loop_fallback = True

    calibration_dataset_owner = "TesseraQProcessor"

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            subset_early_stop=True,
            activation_capture=False,
            capture_layer_context=False,
        ),
        calibration=CalibrationTypes.NOT_REQUIRED,
        checkpointing=CheckpointSupport.UNSUPPORTED,
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration,
        forward: Optional[ForwardConfig] = None,
        calculate_w_wq_diff: bool = False,
    ):
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
            calculate_w_wq_diff=calculate_w_wq_diff,
        )
        self._tesseraq_lock = threading.Lock()
        self._clean_inputs: Optional[List[List[torch.Tensor]]] = None
        self._selected_clean_inputs: Optional[Tuple[int, List[List[torch.Tensor]]]] = None
        self._pristine_layer: Optional[nn.Module] = None
        self._pristine_layer_index: Optional[int] = None
        self._layer_results: Dict[str, TesseraQResult] = {}

    # ------------------------------------------------------------------ metadata
    @classmethod
    def name(cls) -> str:
        return "tesseraq"

    def uses_grouped_optimization(self) -> bool:
        return True

    def needs_pristine_layer_clone(self) -> bool:
        return True

    def capture_layer_forward_context_during_subset(self) -> bool:
        return False

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("TesseraQProcessor's calibration_dataset cannot be modified")

    # ----------------------------------------------------------- clean/noisy stream
    def receive_input_cache(self, input_cache):
        super().receive_input_cache(input_cache)
        self._clean_inputs = input_cache.layer_inputs

    def clean_group_layer_inputs(self, *, layer_index: int, layer_inputs):
        with self._tesseraq_lock:
            clean_inputs = self._clean_inputs or layer_inputs
            self._selected_clean_inputs = (layer_index, clean_inputs)
        return clean_inputs

    def receive_clean_layer_inputs(self, *, layer_index: int, layer_inputs):
        with self._tesseraq_lock:
            self._clean_inputs = layer_inputs
            if self._pristine_layer_index != layer_index:
                self._selected_clean_inputs = None

    def receive_pristine_layer_module(self, *, layer_index: int, layer_module):
        with self._tesseraq_lock:
            self._pristine_layer = layer_module
            self._pristine_layer_index = layer_index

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
        with self._tesseraq_lock:
            pristine = self._pristine_layer
            pristine_index = self._pristine_layer_index
            clean_selection = self._selected_clean_inputs
            self._selected_clean_inputs = None
        if pristine is None or pristine_index != layer_index:
            raise RuntimeError(f"TesseraQProcessor: missing pristine layer module for layer {layer_index}.")
        # The stage bypasses the clean stream selector at a branch start
        # and uses that branch's captured inputs for the pristine replay.
        clean_inputs = layer_inputs
        if clean_selection is not None and clean_selection[0] == layer_index:
            clean_inputs = clean_selection[1]
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            native_correction_precision(_module_device(pristine)),
        ):
            self._optimize_layer(
                layer_index=layer_index,
                pristine=pristine,
                noisy_inputs=layer_inputs,
                clean_inputs=clean_inputs,
                layer_kwargs=layer_input_kwargs,
                targets=layer_outputs,
                layer_module=layer_module,
                position_ids=position_ids,
                attention_masks=attention_masks,
            )
        with self._tesseraq_lock:
            self._pristine_layer = None
            self._pristine_layer_index = None

    # ----------------------------------------------------------- block training
    def _layer_tasks(self, layer_index: int) -> List[_TesseraQTask]:
        return [task for task in list(self.tasks.values()) if task.named_module.layer_index == layer_index]

    @staticmethod
    def _clone_for_training(block: nn.Module, device: torch.device) -> nn.Module:
        with torch.inference_mode(False):
            clone = copy.deepcopy(block)
            for module in clone.modules():
                for name, parameter in list(module._parameters.items()):
                    if parameter is None:
                        continue
                    if parameter.is_floating_point():
                        module._parameters[name] = nn.Parameter(
                            parameter.detach().to(device=device, dtype=torch.float32),
                            requires_grad=False,
                        )
                    else:
                        module._parameters[name] = nn.Parameter(parameter.detach(), requires_grad=False)
                for name, buffer in list(module._buffers.items()):
                    if buffer is None:
                        continue
                    if buffer.is_floating_point():
                        module._buffers[name] = buffer.detach().to(device=device, dtype=torch.float32)
                    else:
                        module._buffers[name] = buffer.detach()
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
            additional[key] = _move_value(value, device)
        if attention_mask is not None:
            additional["attention_mask"] = _move_value(attention_mask, device)
        if position_ids is not None:
            additional["position_ids"] = _move_value(position_ids, device)
        return {key: value for key, value in additional.items() if _accepts_keyword(block, key)}

    def _collect_live_columns(
        self,
        block: nn.Module,
        target_paths: List[str],
        batches: List[Any],
        kwargs_list: List[Dict[str, Any]],
        attention_masks: Optional[List[Any]],
        position_ids: Optional[List[Any]],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Record columns observed in the dense FP32 student replay."""

        live_columns: Dict[str, torch.Tensor] = {}
        handles = []
        current_keep = None

        def make_hook(name: str):
            def hook(_module, inp):
                if not inp or not torch.is_tensor(inp[0]) or inp[0].ndim < 1:
                    return
                tensor = inp[0]
                rows = tensor.reshape(-1, tensor.shape[-1])
                if torch.is_tensor(current_keep) and current_keep.numel() == rows.shape[0]:
                    rows = rows[current_keep.reshape(-1).to(device=rows.device, dtype=torch.bool)]
                observed = rows.any(dim=0)
                previous = live_columns.get(name)
                live_columns[name] = observed if previous is None else previous | observed

            return hook

        try:
            for local_name in target_paths:
                child = block.get_submodule(local_name)
                handles.append(child.register_forward_pre_hook(make_hook(local_name)))
            with torch.no_grad():
                for index, batch in enumerate(batches):
                    if not batch:
                        continue
                    current_keep = CapturedAttnMasks.keep_for_batch(attention_masks, index)
                    values = [_fresh_value(item, device, torch.float32) for item in batch]
                    kwargs = self._replay_kwargs(
                        block=block,
                        captured=kwargs_list[index] if index < len(kwargs_list) else {},
                        attention_mask=attention_masks[index] if attention_masks is not None else None,
                        position_ids=position_ids[index] if position_ids is not None else None,
                        device=device,
                    )
                    block(*values, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
        return live_columns

    def _build_training_block(
        self,
        *,
        clone: nn.Module,
        tasks: List[_TesseraQTask],
        device: torch.device,
        qcfg: QuantizeConfig,
        live_columns: Dict[str, torch.Tensor],
    ) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        activation = str(qcfg.rounding_activation)
        optimize_scale = bool(qcfg.optimize_scale)
        scale_floor = float(qcfg.scale_floor)
        for task in tasks:
            local_name = task.named_module.name
            try:
                child = clone.get_submodule(local_name)
            except AttributeError as exc:
                raise RuntimeError(
                    f"TesseraQProcessor: layer target `{local_name}` is missing from the training copy."
                ) from exc
            if not isinstance(child, nn.Linear):
                raise ValueError(
                    f"TesseraQProcessor: target `{task.named_module.full_name}` must be an "
                    f"nn.Linear, got {type(child).__name__}."
                )
            source_weight = child.weight.detach().to(device=device, dtype=torch.float32)
            expected_shape = tuple(task.named_module.module.weight.shape)
            if tuple(source_weight.shape) != expected_shape:
                raise RuntimeError(
                    f"TesseraQProcessor: weight shape mismatch for `{task.named_module.full_name}`: "
                    f"{tuple(source_weight.shape)} vs {expected_shape}."
                )
            observed = live_columns.get(local_name)
            dead_columns = None
            # A projection with no observed inputs keeps its weight-range grid.
            if observed is not None and bool(observed.any()) and not bool(observed.all()):
                dead_columns = ~observed
                source_weight.masked_fill_(dead_columns.unsqueeze(0), 0.0)
            grid = build_grid(
                source_weight,
                bits=int(task.bits),
                group_size=int(task.group_size),
                scale_floor=scale_floor,
                dead_columns=dead_columns,
            )
            state = initialize_state(source_weight, grid, activation=activation)
            wrapper = _TesseraQLinear(
                child,
                grid,
                state,
                activation=activation,
                use_scale_factor=optimize_scale,
                source_weight=source_weight,
            )
            parent = clone
            if "." in local_name:
                parent = clone.get_submodule(local_name.rpartition(".")[0])
            setattr(parent, local_name.rpartition(".")[2], wrapper)
            specs.append(
                {
                    "task": task,
                    "local_name": local_name,
                    "dead_columns": dead_columns,
                    "wrapper": wrapper,
                    "grid": grid,
                    "state": state,
                }
            )
        return specs

    @staticmethod
    def _token_squared_errors(
        produced: torch.Tensor,
        target: torch.Tensor,
        keep_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if produced.shape != target.shape:
            raise RuntimeError(
                "TesseraQ student output does not match its pristine target: "
                f"{tuple(produced.shape)} vs {tuple(target.shape)}."
            )
        residual = produced.to(torch.float32) - target.to(torch.float32)
        if (
            torch.is_tensor(keep_mask)
            and keep_mask.dtype == torch.bool
            and tuple(keep_mask.shape) == tuple(residual.shape[:-1])
        ):
            # Backward cannot save the inference-mode mask captured by the looper.
            keep_mask = keep_mask.to(device=residual.device, copy=keep_mask.is_inference())
            # Select before squaring so backward never multiplies a masked NaN by zero.
            residual = residual[keep_mask]
        return residual.square_().sum(dim=-1)

    @staticmethod
    def _batch_has_valid_tokens(targets, masks, batch_index: int) -> bool:
        target_raw = _first_tensor(targets[batch_index])
        if target_raw is None:
            return True
        keep_mask = CapturedAttnMasks.keep_for_batch(masks, batch_index)
        if (
            torch.is_tensor(keep_mask)
            and keep_mask.dtype == torch.bool
            and tuple(keep_mask.shape) == tuple(target_raw.shape[:-1])
        ):
            return bool(keep_mask.any())
        if target_raw.ndim == 0:
            return False
        return math.prod(target_raw.shape[:-1]) > 0

    def _replay_batch(
        self,
        *,
        block: nn.Module,
        inputs,
        kwargs_list,
        targets,
        masks,
        positions,
        device: torch.device,
        batch_index: int,
    ) -> torch.Tensor:
        values = [_fresh_value(value, device, torch.float32) for value in inputs[batch_index]]
        kwargs = self._replay_kwargs(
            block=block,
            captured=kwargs_list[batch_index] if batch_index < len(kwargs_list) else {},
            attention_mask=masks[batch_index] if masks is not None else None,
            position_ids=positions[batch_index] if positions is not None else None,
            device=device,
        )
        produced = _first_tensor(block(*values, **kwargs))
        if produced is None:
            raise RuntimeError("TesseraQ student block produced no tensor output.")
        target_raw = _first_tensor(targets[batch_index])
        if target_raw is None:
            raise RuntimeError("TesseraQ pristine replay produced no target tensor.")
        target = _fresh_value(target_raw, device, torch.float32)
        keep_mask = CapturedAttnMasks.keep_for_batch(masks, batch_index)
        return self._token_squared_errors(produced, target, keep_mask)

    @torch.no_grad()
    def _evaluate_block_loss(
        self,
        *,
        block: nn.Module,
        inputs,
        kwargs_list,
        targets,
        masks,
        positions,
        device: torch.device,
        layer_index: int,
    ) -> float:
        losses = []
        counts = []
        for batch_index in range(len(inputs)):
            errors = self._replay_batch(
                block=block,
                inputs=inputs,
                kwargs_list=kwargs_list,
                targets=targets,
                masks=masks,
                positions=positions,
                device=device,
                batch_index=batch_index,
            )
            if errors.numel():
                losses.append(errors.mean())
                counts.append(errors.numel())
        if not counts:
            raise RuntimeError(f"TesseraQProcessor: layer {layer_index} evaluation has no valid tokens.")
        loss_values = torch.stack(losses).cpu().tolist()
        if not all(math.isfinite(value) for value in loss_values):
            raise RuntimeError(f"TesseraQProcessor: non-finite block loss at layer {layer_index}.")
        total_error = math.fsum(value * count for value, count in zip(loss_values, counts, strict=True))
        return total_error / sum(counts)

    def _optimize_layer(
        self,
        *,
        layer_index: int,
        pristine: nn.Module,
        noisy_inputs,
        clean_inputs,
        layer_kwargs,
        targets,
        layer_module,
        position_ids,
        attention_masks,
    ) -> None:
        qcfg = self.qcfg
        tasks = self._layer_tasks(layer_index)
        if not tasks:
            return
        if not noisy_inputs or not clean_inputs or not targets:
            raise RuntimeError(f"TesseraQProcessor: layer {layer_index} has no captured block context.")
        device = _module_device(pristine)
        inputs = noisy_inputs if bool(qcfg.quant_out) else clean_inputs
        if not inputs:
            raise RuntimeError(f"TesseraQProcessor: layer {layer_index} has no student inputs.")
        if len(inputs) != len(targets):
            raise RuntimeError(
                f"TesseraQProcessor: layer {layer_index} has mismatched input/target batch counts "
                f"({len(inputs)} vs {len(targets)})."
            )
        kwargs_list = layer_kwargs or [{} for _ in inputs]
        masks = attention_masks
        positions = position_ids
        if masks is not None and len(masks) != len(inputs):
            masks = None
        if positions is not None and len(positions) != len(inputs):
            positions = None

        block = self._clone_for_training(pristine, device)
        live_columns = self._collect_live_columns(
            block,
            [task.named_module.name for task in tasks],
            inputs,
            kwargs_list,
            masks,
            positions,
            device,
        )
        specs = self._build_training_block(
            clone=block,
            tasks=tasks,
            device=device,
            qcfg=qcfg,
            live_columns=live_columns,
        )
        thresholds = tuple(float(v) for v in qcfg.thresholds)
        direction = str(qcfg.harden_direction)
        activation = str(qcfg.rounding_activation)
        optimize_scale = bool(qcfg.optimize_scale)
        iterations = int(qcfg.iterations)
        batch_size = int(qcfg.batch_size)
        lr = float(qcfg.learning_rate)
        scale_lr = float(qcfg.scale_learning_rate)
        scale_wd = float(qcfg.scale_weight_decay)
        seed = int(qcfg.seed)
        generator = torch.Generator(device="cpu")
        generator.manual_seed((seed + layer_index) % (2**63 - 1))

        try:
            # Reuse each projection's FP32 weight buffer for diagnostic replay.
            # Materialize the initial soft weights once for all evaluation batches.
            with torch.no_grad():
                for spec in specs:
                    wrapper = spec["wrapper"]
                    # Adopt the freshly materialized FP32 plane instead of
                    # copying it into the previous source buffer and holding
                    # both planes at once.
                    wrapper.source_weight = wrapper.soft_weight()
                    wrapper.use_fixed_weight = True
            loss_before = self._evaluate_block_loss(
                block=block,
                inputs=inputs,
                kwargs_list=kwargs_list,
                targets=targets,
                masks=masks,
                positions=positions,
                device=device,
                layer_index=layer_index,
            )
            with torch.no_grad():
                for spec in specs:
                    wrapper = spec["wrapper"]
                    wrapper.source_weight.copy_(pristine.get_submodule(spec["local_name"]).weight)
                    if spec["dead_columns"] is not None:
                        wrapper.source_weight.masked_fill_(spec["dead_columns"].unsqueeze(0), 0.0)
                    wrapper.use_fixed_weight = False

            for threshold in thresholds:
                for spec in specs:
                    state = _select_hardening_inplace_unchecked(
                        spec["state"],
                        threshold,
                        direction,
                        activation,
                    )
                    spec["state"] = state
                    spec["wrapper"].state = state
                    state.nu.requires_grad_(True)
                    if optimize_scale:
                        state.v.requires_grad_(True)

                nu_params = [spec["state"].nu for spec in specs]
                groups = [
                    {
                        "params": nu_params,
                        "lr": lr,
                        "weight_decay": 0.0,
                    }
                ]
                if optimize_scale:
                    groups.append(
                        {
                            "params": [spec["state"].v for spec in specs],
                            "lr": scale_lr,
                            "weight_decay": scale_wd,
                        }
                    )
                optimizer = torch.optim.Adam(groups)
                for _ in range(iterations):
                    optimizer.zero_grad(set_to_none=True)
                    count = min(batch_size, len(inputs))
                    selected = torch.randperm(len(inputs), generator=generator)[:count].tolist()
                    valid_batches = sum(
                        1 for source_index in selected if self._batch_has_valid_tokens(targets, masks, source_index)
                    )
                    if valid_batches == 0:
                        raise RuntimeError(
                            f"TesseraQProcessor: layer {layer_index} training batch has no valid tokens."
                        )
                    did_backward = False
                    for source_index in selected:
                        errors = self._replay_batch(
                            block=block,
                            inputs=inputs,
                            kwargs_list=kwargs_list,
                            targets=targets,
                            masks=masks,
                            positions=positions,
                            device=device,
                            batch_index=source_index,
                        )
                        if errors.numel() == 0:
                            continue
                        batch_loss = errors.mean()
                        if not bool(torch.isfinite(batch_loss).all()):
                            raise RuntimeError(f"TesseraQProcessor: non-finite block loss at layer {layer_index}.")
                        if not batch_loss.requires_grad:
                            continue
                        (batch_loss / float(valid_batches)).backward()
                        did_backward = True
                    # A routed block can bypass every trainable projection
                    # in a sampled batch. That batch has zero solver gradient.
                    if not did_backward:
                        continue
                    for spec in specs:
                        state = spec["state"]
                        if state.nu.grad is not None and state.hard_mask.any():
                            state.nu.grad.masked_fill_(state.hard_mask, 0.0)
                    optimizer.step()
                    with torch.no_grad():
                        for spec in specs:
                            state = spec["state"]
                            if state.hard_mask.any():
                                signed = torch.where(
                                    state.hard_code > 0,
                                    torch.ones_like(state.nu),
                                    -torch.ones_like(state.nu),
                                )
                                state.nu.copy_(torch.where(state.hard_mask, signed, state.nu))
                del optimizer

            results: Dict[str, TesseraQResult] = {}
            with torch.no_grad():
                for spec in specs:
                    wrapper = spec["wrapper"]
                    result = finalize(
                        wrapper.source_weight,
                        spec["grid"],
                        spec["state"],
                        activation=activation,
                        use_scale_factor=optimize_scale,
                        scale_dtype=torch.float16,
                    )
                    # The finalized reconstruction is already an owned FP32
                    # plane; reuse it as the replay weight instead of copying
                    # it beside the previous source plane.
                    wrapper.source_weight = result.dequantized
                    wrapper.use_fixed_weight = True
                    # Offload each result before finalizing the next projection.
                    results[spec["task"].named_module.full_name] = TesseraQResult(
                        codes=result.codes.to(device="cpu", copy=True),
                        scales=result.scales.to(device="cpu", copy=True),
                        zeros=result.zeros.to(device="cpu", copy=True),
                        g_idx=result.g_idx.to(device="cpu", copy=True),
                        dequantized=wrapper.source_weight.to(device="cpu", copy=True),
                    )
                    del result
            loss_after = self._evaluate_block_loss(
                block=block,
                inputs=inputs,
                kwargs_list=kwargs_list,
                targets=targets,
                masks=masks,
                positions=positions,
                device=device,
                layer_index=layer_index,
            )

            for result in results.values():
                result.loss_before = loss_before
                result.loss_after = loss_after
            with self._tesseraq_lock:
                self._layer_results.update(results)
        finally:
            del block, specs

    # ----------------------------------------------------------- per-module process
    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        bind_resolved_module_config(module, resolved_cfg)
        bits = quant_bits_width(resolved_cfg.get("bits", self.qcfg.bits))
        configured_group = int(resolved_cfg.get("group_size", self.qcfg.group_size))
        weight = getattr(module.module, "weight", None)
        if weight is None or weight.ndim != 2:
            raise ValueError(
                f"TesseraQProcessor requires 2-D linear weights; `{module.full_name}` has "
                f"{getattr(weight, 'shape', None)}."
            )
        group_size = int(weight.shape[1]) if configured_group == -1 else configured_group
        if group_size <= 0:
            raise ValueError(f"TesseraQProcessor invalid group_size {configured_group} for `{module.full_name}`.")
        self.tasks[module.name] = _TesseraQTask(
            named_module=module,
            bits=bits,
            group_size=group_size,
        )

    def begin_shared_input_capture(self, model, subset_names, is_lm_head_module=False):
        """TesseraQ optimizes whole blocks and does not share per-module Hessians."""
        del model, subset_names, is_lm_head_module
        return {}

    def end_shared_input_capture(self, subset_names):
        del subset_names
        return None

    def pre_process_fwd_hook(self, name: str):
        def _mark_seen(_module, _inp, _out):
            task = self.tasks.get(name)
            if task is not None:
                task.fwd_counter += 1
            return None

        return _mark_seen

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return task is not None and task.fwd_counter > 0

    def prune_uncovered_module(self, module: NamedModule) -> None:
        super().prune_uncovered_module(module)
        with self._tesseraq_lock:
            self._layer_results.pop(module.full_name, None)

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
        start = time.time()
        with self._tesseraq_lock:
            result = self._layer_results.pop(module.full_name, None)
        if result is None:
            raise RuntimeError(
                f"TesseraQProcessor module `{module.full_name}` reached process without a block result."
            )
        weight = getattr(module.module, "weight", None)
        if weight is None:
            raise RuntimeError(f"TesseraQProcessor module `{module.full_name}` has no weight parameter.")
        replay_weight = result.dequantized.to(dtype=weight.dtype)
        if weight.dtype == torch.float16 and not bool(torch.isfinite(replay_weight).all()):
            raise ValueError(
                f"TesseraQProcessor: `{module.full_name}` reconstruction overflows "
                f"the replay weight dtype {weight.dtype}."
            )
        replay_weight = replay_weight.to(device=weight.device)
        with self._tesseraq_lock:
            module.state["pack_codes"] = result.codes
            module.state["pack_scales"] = result.scales
            module.state["pack_zeros"] = result.zeros
            module.state["pack_g_idx"] = result.g_idx
        weight.data = replay_weight
        self.tasks.pop(module.name, None)
        duration = time.time() - start
        nsamples = max(1, int(getattr(self, "total_calibration_tokens", 0) or 0))
        self.record_stat_row(
            module,
            loss=float(result.loss_after),
            nsamples=nsamples,
            damp="0.00000",
            duration=duration,
        )
        del result, replay_weight

    # ----------------------------------------------------------- packing / finalize
    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        with self.lock:
            codes = module.state.pop("pack_codes", None)
            scales = module.state.pop("pack_scales", None)
            zeros = module.state.pop("pack_zeros", None)
            g_idx = module.state.pop("pack_g_idx", None)
        if any(value is None for value in (codes, scales, zeros, g_idx)):
            raise RuntimeError(
                f"TesseraQProcessor: module `{module.full_name}` reached packing without "
                "explicit codes/scales/zeros/g_idx."
            )
        qmodule = self.build_quant_module(module, model, model.qlinear_kernel)
        if qmodule is None:
            return
        packed_layer = model.model.get_submodule(module.full_name)
        with log_time_block("module.pack", logger=log, module_name=module.full_name):
            pack_module(
                module=qmodule,
                layer=packed_layer,
                name=module.full_name,
                scales=scales,
                zeros=zeros,
                g_idx=g_idx,
                codes=codes,
                quantization=self.qcfg,
                device=module.state.get("quant_device"),
            )
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        model.quantized = True
        from ..looper.checkpoint_modules import is_packed_module

        model._quantized_no_module = not any(is_packed_module(child) for child in model.model.modules())
        model.quantize_config.method = METHOD.TESSERAQ
        LoopProcessor.finalize(self, model=model, **kwargs)

    def _release_run_data(self):
        with self._tesseraq_lock:
            self._clean_inputs = None
            self._selected_clean_inputs = None
            self._pristine_layer = None
            self._pristine_layer_index = None
            self._layer_results.clear()
        super()._release_run_data()


__all__ = ["TesseraQProcessor"]
