# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-wise FlatQuant processor.

Each decoder block is optimized against its clean teacher output using a
temporary float32 copy. Every projection learns a Kronecker-factored affine
input transform, an optional per-channel scaling, and learnable weight and
activation clipping thresholds. Standard decoder layouts share the input
transform across q/k/v and across gate/up. The learned transform is folded into
the transformed weight and packed with the ``flatquant-v1`` layout, while the
live block is replayed through temporary packed projections so the next layer
observes the quantized prefix.
"""

from __future__ import annotations

import inspect
import threading
import time
from types import MethodType
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.hooked_linear import StopForward
from ..nn_modules.qlinear.flatquant import FlatQuantLinear
from ..quantization import FORMAT, METHOD
from ..quantization.config import QuantizeConfig
from ..quantization.flatquant import (
    FlatQuantBlockTrainer,
    FlatQuantQuantResult,
    FlatQuantTargetSpec,
)
from ..utils.backend import BACKEND
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from ..utils.torch import CPU
from .gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from .input_cache import CapturedAttnMasks
from .loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
    bind_resolved_module_config,
)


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


def _activation_tiles(rows: torch.Tensor, limit: int):
    """Flatten bounded tiles in logical row order, even for transposed batches."""
    columns = rows.shape[-1]
    if rows.ndim == 2 or rows.is_contiguous():
        yield from rows.view(-1, columns).split(max(1, limit // columns))
    elif rows.numel() <= limit:
        yield rows.reshape(-1, columns)
    else:
        per_batch = rows[0].numel()
        if per_batch > limit:
            for batch in rows:
                yield from _activation_tiles(batch, limit)
        else:
            for tile in rows.split(limit // per_batch):
                yield tile.reshape(-1, columns)


def _move_value(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        moved = value if value.device == device else value.to(device=device)
        if moved.is_inference():
            moved = moved.clone()
        return moved
    if isinstance(value, dict):
        return {key: _move_value(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_move_value(item, device) for item in value]
        return type(value)(moved) if isinstance(value, tuple) else moved
    return value


def _clone_to(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.detach().to(device=device, copy=True)
    if isinstance(value, dict):
        return {key: _clone_to(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        moved = [_clone_to(item, device) for item in value]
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


class FlatQuantProcessor(GPTQProcessor):
    """Block-wise FlatQuant quantization with packed replay."""

    task_cls = None
    linear_cls = FlatQuantLinear
    method = METHOD.FLATQUANT
    format = FORMAT.FLATQUANT

    heavy_finalize = True
    offloads_finalized_modules = False
    reuses_native_capture = False
    supports_attn_sink_weight = False
    checkpoint_subset_boundaries = False

    calibration_dataset_owner = "FlatQuantProcessor"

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
        gptq_model=None,
        model=None,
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
        self.gptq_model = gptq_model
        self.model = model
        self._fq_lock = threading.Lock()
        self._fq_clean_inputs: Optional[List[List[torch.Tensor]]] = None
        self._fq_clean_layer_inputs: Dict[int, List[List[torch.Tensor]]] = {}
        self._fq_pristine: Dict[int, nn.Module] = {}
        self._fq_layer_state: Dict[int, Dict[str, Any]] = {}
        self._fq_results: Dict[str, FlatQuantQuantResult] = {}

    @classmethod
    def name(cls) -> str:
        return "flatquant"

    def uses_grouped_optimization(self) -> bool:
        return True

    def needs_pristine_layer_clone(self) -> bool:
        return True

    def capture_layer_forward_context_during_subset(self) -> bool:
        return False

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("FlatQuantProcessor's calibration_dataset cannot be modified")

    # ------------------------------------------------------------------ clean stream
    def receive_input_cache(self, input_cache):
        super().receive_input_cache(input_cache)
        self._fq_clean_inputs = input_cache.layer_inputs

    def clean_group_layer_inputs(self, *, layer_index: int, layer_inputs):
        chosen = self._fq_clean_inputs if self._fq_clean_inputs is not None else layer_inputs
        self._fq_clean_layer_inputs[layer_index] = chosen
        return chosen

    def receive_clean_layer_inputs(self, *, layer_index: int, layer_inputs):
        del layer_index
        self._fq_clean_inputs = layer_inputs

    def receive_pristine_layer_module(self, *, layer_index: int, layer_module):
        with self._fq_lock:
            self._fq_pristine = {layer_index: layer_module}

    # ------------------------------------------------------------------ replay helpers
    def _replay_kwargs(
        self,
        *,
        block: nn.Module,
        layer_input: List[torch.Tensor],
        captured: Dict[str, Any],
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        device: torch.device,
        clone: bool = True,
    ) -> Dict[str, Any]:
        prepare = _clone_to if clone else _move_value
        additional: Dict[str, Any] = {"use_cache": False}
        for key, value in (captured or {}).items():
            if key in _REPLAY_KWARG_BLOCKLIST or key in _REPLAY_MANAGED_KWARGS:
                continue
            additional[key] = prepare(value, device)
        if attention_mask is not None:
            additional["attention_mask"] = prepare(attention_mask, device)
        if position_ids is not None:
            additional["position_ids"] = prepare(position_ids, device)
        prepare_kwargs = getattr(self.gptq_model, "prepare_layer_replay_kwargs", None)
        if callable(prepare_kwargs):
            additional = prepare_kwargs(
                layer=block,
                layer_input=layer_input,
                additional_inputs=additional,
                target_device=device,
            )
        return {key: value for key, value in additional.items() if _accepts_keyword(block, key)}

    # ------------------------------------------------------------------ capture
    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        del kwargs
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        if resolved_cfg.excluded:
            return
        qcfg_clone = clone_gptq_config_for_module(
            self.qcfg,
            module.full_name,
            fallback=fallback,
            resolved_cfg=resolved_cfg,
        )
        if qcfg_clone is None:
            return
        bind_resolved_module_config(module, resolved_cfg)
        if not isinstance(module.module, nn.Linear):
            raise ValueError(
                f"FlatQuantProcessor: `{module.full_name}` is "
                f"{type(module.module).__name__}, but only Linear projections are supported."
            )
        self.qcfg_dynamic = qcfg_clone
        self.tasks[module.name] = {
            "module": module,
            "qcfg": qcfg_clone,
            "fwd_counter": 0,
        }

    def is_skipped(self, module: NamedModule) -> bool:
        return self.tasks.get(module.name, None) is None

    def has_captured_input_ids(self, name: str) -> bool:
        task = self.tasks.get(name)
        return bool(task is not None and task.get("fwd_counter", 0) > 0)

    def pre_process_fwd_hook(self, name: str) -> callable:
        def hook(module, inp, out):
            del module, inp, out
            task = self.tasks.get(name)
            if task is not None:
                task["fwd_counter"] = int(task.get("fwd_counter", 0)) + 1

        return hook

    def _shared_input_task_enabled(self, task: Any) -> bool:
        return False

    # ------------------------------------------------------------------ block work
    def _layer_targets(self, layer_index: int):
        targets = []
        for task in list(self.tasks.values()):
            named = task.get("module")
            if named is None or named.layer_index != layer_index:
                continue
            targets.append((named, task, named.name))
        return targets

    @staticmethod
    def _transform_group(
        relative_name: str,
        roles: Tuple[str, ...],
        *,
        share_qkv: bool,
        share_gate_up: bool,
    ) -> str:
        if len(roles) == 1:
            role = roles[0]
            parent = relative_name.rpartition(".")[0]
            if share_qkv and role in ("q", "k", "v"):
                return f"{parent}:attn_input"
            if share_gate_up and role in ("gate", "up"):
                return f"{parent}:mlp_input"
        return relative_name

    def _collect_activation_peaks(
        self,
        *,
        pristine: nn.Module,
        anchor_paths: List[str],
        clean_inputs: List[List[torch.Tensor]],
        batch_kwargs: List[Dict[str, Any]],
        attention_masks,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        peaks: Dict[str, torch.Tensor] = {}
        handles = []
        current_keep = [None]
        tile_elements = 1 << 20

        def _make_hook(path: str):
            def hook(_module, inp):
                if not inp or not torch.is_tensor(inp[0]):
                    return
                rows = inp[0].detach()
                if rows.ndim < 2:
                    return
                columns = int(rows.shape[-1])
                if columns <= 0:
                    return
                row_count = rows.numel() // columns
                keep = current_keep[0]
                keep_mask = None
                if torch.is_tensor(keep) and keep.numel() == row_count:
                    keep_mask = keep.reshape(-1).to(device=rows.device, dtype=torch.bool)
                peak = None
                offset = 0
                for chunk in _activation_tiles(rows, tile_elements):
                    if keep_mask is not None:
                        stop = offset + chunk.shape[0]
                        chunk = chunk[keep_mask[offset:stop]]
                        offset = stop
                    if chunk.numel() == 0:
                        continue
                    chunk_peak = chunk.float().abs().amax(dim=0)
                    peak = chunk_peak if peak is None else torch.maximum(peak, chunk_peak)
                if peak is None:
                    return
                previous = peaks.get(path)
                peaks[path] = peak if previous is None else torch.maximum(previous, peak)

            return hook

        for path in anchor_paths:
            child = pristine.get_submodule(path)
            handles.append(child.register_forward_pre_hook(_make_hook(path)))
        try:
            with torch.no_grad():
                for index, batch in enumerate(clean_inputs):
                    # A decoder may update its arguments in place during the peak scan.
                    values = _clone_to(batch, device)
                    current_keep[0] = (
                        CapturedAttnMasks.keep_for_batch(attention_masks, index)
                        if attention_masks is not None
                        else None
                    )
                    kwargs = batch_kwargs[index] if index < len(batch_kwargs) else {}
                    pristine(*values, **_clone_to(kwargs, device))
                    del values
        finally:
            for handle in handles:
                handle.remove()
        return peaks

    def _weight_peaks(
        self,
        *,
        pristine: nn.Module,
        anchor_paths: List[str],
    ) -> Dict[str, torch.Tensor]:
        peaks: Dict[str, torch.Tensor] = {}
        tile_elements = 1 << 20
        for path in anchor_paths:
            linear = pristine.get_submodule(path)
            weight = getattr(linear, "weight", None)
            if weight is None:
                raise RuntimeError(f"FlatQuantProcessor: anchor projection `{path}` has no weight.")
            detached = weight.detach()
            rows, columns = int(detached.shape[0]), int(detached.shape[1])
            rows_per_chunk = max(1, tile_elements // max(1, columns))
            peak = None
            for start in range(0, rows, rows_per_chunk):
                stop = min(start + rows_per_chunk, rows)
                chunk_peak = detached[start:stop].float().abs().amax(dim=0)
                peak = chunk_peak if peak is None else torch.maximum(peak, chunk_peak)
            if peak is None:
                peak = torch.zeros(columns, dtype=torch.float32, device=detached.device)
            peaks[path] = peak
        return peaks

    def _normalize_targets(self, outputs: List[Any]) -> List[torch.Tensor]:
        result = []
        for item in outputs:
            tensor = _first_tensor(item)
            if tensor is None:
                raise RuntimeError("FlatQuantProcessor: teacher output batch has no tensor.")
            result.append(tensor.detach())
        return result

    def _optimize_and_prepare_layer(self, layer_index: int) -> None:
        pristine = self._fq_pristine.get(layer_index)
        state = self._fq_layer_state.get(layer_index)
        if pristine is None or state is None:
            return
        targets = self._layer_targets(layer_index)
        if not targets:
            return
        inputs = state.get("inputs") or []
        targets_clean = self._normalize_targets(state.get("targets") or [])
        if not inputs or not targets_clean:
            raise RuntimeError(
                f"FlatQuantProcessor: layer {layer_index} has no calibration inputs or teacher outputs."
            )
        clean_inputs = self._fq_clean_layer_inputs.get(layer_index)
        if clean_inputs is None:
            clean_inputs = inputs
        device = _module_device(pristine)

        target_specs: List[FlatQuantTargetSpec] = []
        by_name: Dict[str, Tuple[NamedModule, Dict[str, Any], str]] = {}
        anchor_paths: List[str] = []
        for named, task, relative_name in targets:
            qcfg = task["qcfg"]
            linear = pristine.get_submodule(relative_name)
            in_features = int(getattr(linear, "in_features", 0))
            if in_features <= 0:
                raise RuntimeError(f"FlatQuantProcessor: `{relative_name}` has no in_features.")
            roles = tuple(named.state.get("projection_roles", ()) or ())
            group = self._transform_group(
                relative_name,
                roles,
                share_qkv=bool(getattr(qcfg, "share_qkv", True)),
                share_gate_up=bool(getattr(qcfg, "share_gate_up", True)),
            )
            spec = FlatQuantTargetSpec(
                name=relative_name,
                bits=int(qcfg.bits),
                a_bits=int(qcfg.a_bits),
                group_size=int(qcfg.group_size),
                transform_group=group,
            )
            target_specs.append(spec)
            by_name[relative_name] = (named, task, relative_name)
            anchor_paths.append(relative_name)

        qcfg = by_name[anchor_paths[0]][1]["qcfg"]
        batch_kwargs = []
        for index, batch in enumerate(clean_inputs):
            values = [_move_value(tensor, device) for tensor in batch]
            batch_kwargs.append(
                self._replay_kwargs(
                    block=pristine,
                    layer_input=values,
                    captured=((state.get("kwargs") or [])[index] if index < len(state.get("kwargs") or []) else {}),
                    attention_mask=(
                        state["attention_masks"][index]
                        if state.get("attention_masks") is not None and index < len(state["attention_masks"])
                        else None
                    ),
                    position_ids=(
                        state["position_ids"][index]
                        if state.get("position_ids") is not None and index < len(state["position_ids"])
                        else None
                    ),
                    device=device,
                    clone=False,
                )
            )

        diag_init = str(getattr(qcfg, "diag_init", "smoothquant"))
        activation_peaks = {}
        weight_peaks = {}
        if diag_init == "smoothquant":
            activation_peaks = self._collect_activation_peaks(
                pristine=pristine,
                anchor_paths=anchor_paths,
                clean_inputs=clean_inputs,
                batch_kwargs=batch_kwargs,
                attention_masks=state.get("attention_masks"),
                device=device,
            )
            weight_peaks = self._weight_peaks(pristine=pristine, anchor_paths=anchor_paths)

        trainer = FlatQuantBlockTrainer(
            pristine,
            target_specs,
            device=device,
            seed=int(getattr(qcfg, "seed", 0)),
            transform_init=str(getattr(qcfg, "transform_init", "random")),
            clip_init_logit=float(getattr(qcfg, "clip_init_logit", 4.0)),
            diag_init=diag_init,
            diag_alpha=float(getattr(qcfg, "alpha", 0.3)),
            activation_peaks=activation_peaks,
            weight_peaks=weight_peaks,
            lwc=bool(getattr(qcfg, "lwc", True)),
            lac=bool(getattr(qcfg, "lac", True)),
        )
        train_start = time.perf_counter()
        trained = trainer.train(
            inputs=clean_inputs,
            targets=targets_clean,
            batch_kwargs=batch_kwargs,
            epochs=int(getattr(qcfg, "epochs", 15)),
            lr=float(getattr(qcfg, "lr", 5e-3)),
            clip_lr=float(getattr(qcfg, "clip_lr", 5e-2)),
            weight_decay=float(getattr(qcfg, "weight_decay", 0.0)),
            micro_batch=int(getattr(qcfg, "micro_batch", 4)),
            warmup_steps=int(getattr(qcfg, "warmup_steps", 0)),
        )
        train_seconds = time.perf_counter() - train_start
        del trainer

        live_layer = state.get("layer")
        if live_layer is None:
            raise RuntimeError(f"FlatQuantProcessor: layer {layer_index} has no live module.")

        prepared: Dict[str, FlatQuantQuantResult] = {}
        for spec in target_specs:
            relative_name = spec.name
            result = trained.pop(relative_name)
            named, task, _ = by_name[relative_name]
            source = pristine.get_submodule(relative_name)
            source_bias = getattr(source, "bias", None)
            bias = None
            if source_bias is not None:
                bias = source_bias.detach().to(dtype=torch.float32, device=CPU).clone()
            stats = dict(result.stats)
            stats["nsamples"] = int(len(clean_inputs))
            stats["duration"] = train_seconds
            prepared[relative_name] = FlatQuantQuantResult(
                codes=result.codes,
                scales=result.scales,
                left=result.left,
                right=result.right,
                diag=result.diag,
                act_clip=result.act_clip,
                bias=bias,
                in_features=source.in_features,
                out_features=source.out_features,
                bits=int(spec.bits),
                a_bits=int(spec.a_bits),
                group_size=int(spec.group_size),
                stats=stats,
            )
            del result

        for relative_name, result in prepared.items():
            named, task, _ = by_name[relative_name]
            self._fq_results[named.full_name] = result
            self._install_replay(
                named,
                result,
                dtype=module_dtype(named),
                pack_dtype=task["qcfg"].pack_dtype,
            )

    # ------------------------------------------------------------------ replay patch
    @staticmethod
    def _packed_replay_forward(linear, x: torch.Tensor) -> torch.Tensor:
        replay = linear._fq_replay
        original_device = x.device
        x = safe_move_to(x, replay.fq_codes.device)
        output = replay(x)
        hook = getattr(linear, "forward_hook", None)
        if hook is not None:
            hook(linear, (x,), output)
            if getattr(linear, "forward_hook_last", False):
                raise StopForward("Forwarding stopped")
        return safe_move_to(output, original_device)

    def _install_replay(self, module: NamedModule, result: FlatQuantQuantResult, *, dtype, pack_dtype):
        live = module.module
        replay = self.linear_cls(
            bits=result.bits,
            in_features=result.in_features,
            out_features=result.out_features,
            bias=live.bias is not None,
            group_size=result.group_size,
            desc_act=False,
            sym=True,
            a_bits=result.a_bits,
            pack_dtype=pack_dtype,
            dtype=dtype,
            backend=BACKEND.FLATQUANT_TORCH,
            format=FORMAT.FLATQUANT,
        )
        replay = replay.to(live.weight.device)
        replay.pack(linear=live, flatquant_result=result)
        module.state["fq_original_forward"] = live.__dict__.get("forward")
        live._fq_replay = replay
        live.forward = MethodType(self._packed_replay_forward, live)

    @staticmethod
    def _remove_replay(module: NamedModule) -> None:
        if "fq_original_forward" not in module.state:
            return
        live = module.module
        original = module.state.pop("fq_original_forward")
        if original is None:
            live.__dict__.pop("forward", None)
        else:
            live.forward = original
        if hasattr(live, "_fq_replay"):
            del live._fq_replay

    # ------------------------------------------------------------------ layer hooks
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
        del subset_total
        if subset_index is not None:
            return
        with self._fq_lock:
            self._fq_layer_state[layer_index] = {
                "inputs": layer_inputs,
                "kwargs": layer_input_kwargs,
                "targets": layer_outputs,
                "layer": layer_module,
                "position_ids": position_ids,
                "attention_masks": attention_masks,
            }
        try:
            with torch.inference_mode(False), torch.enable_grad():
                self._optimize_and_prepare_layer(layer_index)
        finally:
            with self._fq_lock:
                self._fq_layer_state.pop(layer_index, None)
                self._fq_pristine.pop(layer_index, None)
                self._fq_clean_layer_inputs.pop(layer_index, None)

    def prepare_layer_post_quantize(
        self,
        *,
        model: BaseQModel,
        layer_module: torch.nn.Module,
        layer_index: int,
        processed_modules: Dict[str, NamedModule],
        is_lm_head_module: bool,
    ) -> None:
        del model, layer_module, layer_index, is_lm_head_module
        for module in processed_modules.values():
            if isinstance(module, NamedModule):
                self._remove_replay(module)

    def prune_uncovered_module(self, module: NamedModule) -> None:
        self._remove_replay(module)
        with self._fq_lock:
            self._fq_results.pop(module.full_name, None)
        super().prune_uncovered_module(module)

    # ------------------------------------------------------------------ process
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
        with self._fq_lock:
            result = self._fq_results.pop(module.full_name, None)
        if result is None:
            raise RuntimeError(
                f"FlatQuantProcessor: module `{module.full_name}` reached process() without a prepared block result."
            )
        weight = getattr(module.module, "weight", None)
        if weight is None:
            raise RuntimeError(f"FlatQuantProcessor: module `{module.full_name}` has no weight.")
        if self.calculate_w_wq_diff:
            effective_weight = module.module._fq_replay.effective_weight().to(device=CPU)
            with self.lock:
                module.state["w_wq_diff"] = weight.detach().to(dtype=torch.float32, device=CPU) - effective_weight
                module.state["wq"] = effective_weight.to(dtype=weight.dtype, copy=True)
        with self.lock:
            module.state["flatquant_result"] = result
        self.record_stat_row(
            module,
            loss=float(result.stats.get("loss", 0.0)),
            nsamples=int(result.stats.get("nsamples", 1)),
            damp="0.00000",
            duration=float(result.stats.get("duration", 0.0)),
        )

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        with self.lock:
            result = module.state.pop("flatquant_result", None)
            if self.calculate_w_wq_diff:
                module.state.pop("w_wq_diff", None)
                module.state.pop("wq", None)
            module.state.pop("w", None)
        if result is None:
            raise RuntimeError(f"FlatQuantProcessor: module `{module.full_name}` has no packed result.")
        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = kernel.CONSTRAINTS.backends[0]
        qmodule = self.build_quant_module(
            module,
            model,
            kernel,
            backend=backend,
            init_kwargs=self.qcfg.quant_linear_init_kwargs(),
            dtype=module.module_dtype,
        )
        if qmodule is None:
            raise RuntimeError(
                f"FlatQuantProcessor: module `{module.full_name}` resolved to an "
                "excluded quant config but still reached packing."
            )
        qmodule.pack(
            linear=layers[module.full_name],
            flatquant_result=result,
        )
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        from ..looper.checkpoint_modules import is_packed_module

        model.quantized = True
        model._quantized_no_module = not any(is_packed_module(child) for child in model.model.modules())
        model.quantize_config.method = METHOD.FLATQUANT
        model.quantize_config.format = FORMAT.FLATQUANT
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    def _release_run_data(self):
        with self._fq_lock:
            for task in getattr(self, "tasks", {}).values():
                self._remove_replay(task["module"])
            self._fq_clean_inputs = None
            self._fq_clean_layer_inputs.clear()
            self._fq_pristine.clear()
            self._fq_layer_state.clear()
            self._fq_results.clear()
        super()._release_run_data()


def module_dtype(module: NamedModule):
    return getattr(module, "module_dtype", torch.float32)


__all__ = ["FlatQuantProcessor", "FlatQuantQuantResult"]
