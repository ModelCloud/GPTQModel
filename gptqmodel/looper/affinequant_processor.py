# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-wise AffineQuant processor.

Each decoder block is optimized against its clean teacher output using a
temporary float32 copy.  Every linear projection learns an invertible input
affine transform (with a banded gradual mask), an optional input shift and
optional learnable clipping factors.  The learned transform is then encoded
with the ``affinequant-v1`` packed layout, and the live block is replayed
through temporary packed projections so the next layer sees the quantized
stream.
"""

from __future__ import annotations

import inspect
import threading
import time
from dataclasses import dataclass, field
from types import MethodType
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.hooked_linear import StopForward
from ..nn_modules.qlinear.affinequant import AffineQuantLinear
from ..quantization import FORMAT, METHOD
from ..quantization.affinequant import (
    AffineQuantBlockTrainer,
    AffineQuantTargetResult,
    AffineQuantTargetSpec,
    fold_bias,
)
from ..quantization.affinequant_codec import (
    AFFINEQUANT_LAYOUT_VERSION,
    encode_weight,
)
from ..quantization.config import QuantizeConfig
from ..utils.backend import BACKEND
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from ..utils.torch import CPU
from .gptq_processor import GPTQProcessor, clone_gptq_config_for_module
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


@dataclass
class AffineQuantQuantResult:
    """Packed payload and metadata for one AffineQuant projection."""

    codes: torch.Tensor
    scales: torch.Tensor
    zeros: Optional[torch.Tensor]
    inverse: torch.Tensor
    shift: torch.Tensor
    bias: Optional[torch.Tensor]
    decoded_weight: torch.Tensor
    effective_weight: torch.Tensor
    in_features: int
    out_features: int
    bits: int
    group_size: int
    sym: bool
    layout_version: str = AFFINEQUANT_LAYOUT_VERSION
    stats: Dict[str, Any] = field(default_factory=dict)


class AffineQuantProcessor(GPTQProcessor):
    """Block-wise AffineQuant quantization with packed replay."""

    task_cls = None
    linear_cls = AffineQuantLinear
    method = METHOD.AFFINEQUANT
    format = FORMAT.AFFINEQUANT

    heavy_finalize = True
    offloads_finalized_modules = False
    reuses_native_capture = False
    supports_attn_sink_weight = False
    checkpoint_subset_boundaries = False

    calibration_dataset_owner = "AffineQuantProcessor"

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
        self._aq_lock = threading.Lock()
        self._aq_clean_inputs: Optional[List[List[torch.Tensor]]] = None
        self._aq_clean_layer_inputs: Dict[int, List[List[torch.Tensor]]] = {}
        self._aq_pristine: Dict[int, nn.Module] = {}
        self._aq_layer_state: Dict[int, Dict[str, Any]] = {}
        self._aq_results: Dict[str, AffineQuantQuantResult] = {}

    @classmethod
    def name(cls) -> str:
        return "affinequant"

    def uses_grouped_optimization(self) -> bool:
        return True

    def needs_pristine_layer_clone(self) -> bool:
        return True

    def capture_layer_forward_context_during_subset(self) -> bool:
        return False

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError("AffineQuantProcessor's calibration_dataset cannot be modified")

    # ------------------------------------------------------------------ clean stream
    def receive_input_cache(self, input_cache):
        super().receive_input_cache(input_cache)
        self._aq_clean_inputs = input_cache.layer_inputs

    def clean_group_layer_inputs(self, *, layer_index: int, layer_inputs):
        chosen = self._aq_clean_inputs if self._aq_clean_inputs is not None else layer_inputs
        self._aq_clean_layer_inputs[layer_index] = chosen
        return chosen

    def receive_clean_layer_inputs(self, *, layer_index: int, layer_inputs):
        del layer_index
        self._aq_clean_inputs = layer_inputs

    def receive_pristine_layer_module(self, *, layer_index: int, layer_module):
        with self._aq_lock:
            self._aq_pristine = {layer_index: layer_module}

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
        prepare = getattr(self.gptq_model, "prepare_layer_replay_kwargs", None)
        if callable(prepare):
            additional = prepare(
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
                f"AffineQuantProcessor: `{module.full_name}` is "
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

    def _collect_activation_peaks(
        self,
        *,
        pristine: nn.Module,
        anchor_paths: List[str],
        clean_inputs: List[List[torch.Tensor]],
        layer_kwargs: List[Dict[str, Any]],
        attention_masks,
        position_ids,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        peaks: Dict[str, torch.Tensor] = {}
        handles = []

        def _make_hook(path: str):
            def hook(_module, inp):
                if not inp or not torch.is_tensor(inp[0]):
                    return
                rows = inp[0].detach()
                if rows.ndim < 2:
                    return
                rows = rows.reshape(-1, rows.shape[-1]).float()
                if rows.numel() == 0:
                    return
                peak = rows.abs().amax(dim=0)
                previous = peaks.get(path)
                peaks[path] = peak if previous is None else torch.maximum(previous, peak)

            return hook

        for path in anchor_paths:
            child = pristine.get_submodule(path)
            handles.append(child.register_forward_pre_hook(_make_hook(path)))
        try:
            with torch.no_grad():
                for index, batch in enumerate(clean_inputs):
                    values = [_clone_to(tensor, device) for tensor in batch]
                    kwargs = self._replay_kwargs(
                        block=pristine,
                        layer_input=values,
                        captured=(layer_kwargs[index] if index < len(layer_kwargs) else {}),
                        attention_mask=(
                            attention_masks[index]
                            if attention_masks is not None and index < len(attention_masks)
                            else None
                        ),
                        position_ids=(
                            position_ids[index] if position_ids is not None and index < len(position_ids) else None
                        ),
                        device=device,
                    )
                    pristine(*values, **kwargs)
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
        for path in anchor_paths:
            linear = pristine.get_submodule(path)
            weight = getattr(linear, "weight", None)
            if weight is None:
                raise RuntimeError(f"AffineQuantProcessor: anchor projection `{path}` has no weight.")
            peaks[path] = weight.detach().float().abs().amax(dim=0)
        return peaks

    def _mask_block_size(self, relative_name: str, in_features: int, qcfg) -> Optional[int]:
        configured = getattr(qcfg, "mask_block_size", None)
        if configured is not None:
            return int(configured) if int(configured) > 0 else None
        leaf = relative_name.rsplit(".", 1)[-1]
        if leaf not in ("o_proj", "out_proj"):
            return None
        model_config = getattr(getattr(self.gptq_model, "model", None), "config", None)
        head_dim = getattr(model_config, "head_dim", None)
        if head_dim:
            head_dim = int(head_dim)
            if head_dim <= 0 or in_features % head_dim:
                return None
            return head_dim
        hidden = getattr(model_config, "hidden_size", None)
        heads = getattr(model_config, "num_attention_heads", None)
        if not hidden or not heads or int(heads) <= 0 or int(hidden) % int(heads):
            return None
        head_dim = int(hidden) // int(heads)
        if head_dim <= 0 or in_features % head_dim:
            return None
        return head_dim

    def _normalize_targets(self, outputs: List[Any]) -> List[torch.Tensor]:
        result = []
        for item in outputs:
            tensor = _first_tensor(item)
            if tensor is None:
                raise RuntimeError("AffineQuantProcessor: teacher output batch has no tensor.")
            result.append(tensor.detach())
        return result

    def _optimize_and_prepare_layer(self, layer_index: int) -> None:
        pristine = self._aq_pristine.get(layer_index)
        state = self._aq_layer_state.get(layer_index)
        if pristine is None or state is None:
            return
        targets = self._layer_targets(layer_index)
        if not targets:
            return
        inputs = state.get("inputs") or []
        targets_clean = self._normalize_targets(state.get("targets") or [])
        if not inputs or not targets_clean:
            raise RuntimeError(
                f"AffineQuantProcessor: layer {layer_index} has no calibration inputs or teacher outputs."
            )
        clean_inputs = self._aq_clean_layer_inputs.get(layer_index)
        if clean_inputs is None:
            clean_inputs = inputs
        clean_inputs = [[_clone_to(tensor, tensor.device) for tensor in batch] for batch in clean_inputs]
        device = _module_device(pristine)

        target_specs: List[AffineQuantTargetSpec] = []
        by_name: Dict[str, Tuple[NamedModule, Dict[str, Any], str]] = {}
        anchor_paths: List[str] = []
        for named, task, relative_name in targets:
            qcfg = task["qcfg"]
            linear = pristine.get_submodule(relative_name)
            in_features = int(getattr(linear, "in_features", 0))
            if in_features <= 0:
                raise RuntimeError(f"AffineQuantProcessor: `{relative_name}` has no in_features.")
            spec = AffineQuantTargetSpec(
                name=relative_name,
                bits=int(qcfg.bits),
                group_size=int(qcfg.group_size),
                sym=bool(qcfg.sym),
                use_matrix=bool(getattr(qcfg, "use_matrix", True)),
                use_shift=bool(getattr(qcfg, "use_shift", True)),
                lwc=bool(getattr(qcfg, "lwc", True)),
                mask_block_size=self._mask_block_size(relative_name, in_features, qcfg),
            )
            target_specs.append(spec)
            by_name[relative_name] = (named, task, relative_name)
            anchor_paths.append(relative_name)

        activation_peaks = self._collect_activation_peaks(
            pristine=pristine,
            anchor_paths=anchor_paths,
            clean_inputs=clean_inputs,
            layer_kwargs=state.get("kwargs") or [],
            attention_masks=state.get("attention_masks"),
            position_ids=state.get("position_ids"),
            device=device,
        )
        weight_peaks = self._weight_peaks(
            pristine=pristine,
            anchor_paths=anchor_paths,
        )
        qcfg = by_name[anchor_paths[0]][1]["qcfg"]

        batch_kwargs = []
        for index, batch in enumerate(inputs):
            values = [_clone_to(tensor, device) for tensor in batch]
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
                )
            )

        trainer = AffineQuantBlockTrainer(
            pristine,
            target_specs,
            activation_peaks=activation_peaks,
            weight_peaks=weight_peaks,
            alpha=float(getattr(qcfg, "alpha", 0.5)),
            stability_factor=float(getattr(qcfg, "stability_factor", 1.0)),
        )
        train_start = time.perf_counter()
        trained = trainer.train(
            inputs=inputs,
            targets=targets_clean,
            clean_inputs=clean_inputs,
            clean_targets=targets_clean,
            batch_kwargs=batch_kwargs,
            epochs=int(getattr(qcfg, "epochs", 10)),
            aug_loss=bool(getattr(qcfg, "aug_loss", False)),
            micro_batch=int(getattr(qcfg, "micro_batch", 2)),
            let_lr=float(getattr(qcfg, "let_lr", 5e-3)),
            lwc_lr=float(getattr(qcfg, "lwc_lr", 1e-2)),
            weight_decay=float(getattr(qcfg, "weight_decay", 0.0)),
        )
        train_seconds = time.perf_counter() - train_start

        live_layer = state.get("layer")
        if live_layer is None:
            raise RuntimeError(f"AffineQuantProcessor: layer {layer_index} has no live module.")

        prepared: Dict[str, AffineQuantQuantResult] = {}
        for spec in target_specs:
            named, task, relative_name = by_name[spec.name]
            result: AffineQuantTargetResult = trained[relative_name]
            grid = encode_weight(
                result.transformed_weight,
                bits=spec.bits,
                group_size=spec.group_size,
                sym=spec.sym,
            )
            inverse_fp16 = result.inverse.to(torch.float16)
            shift_fp16 = result.shift.to(torch.float16)
            inverse = inverse_fp16.to(torch.float32)
            shift = shift_fp16.to(torch.float32)
            decoded = grid.decoded.to(torch.float32)
            effective = (decoded @ inverse.T).to(torch.float32)
            source = pristine.get_submodule(relative_name)
            source_weight = source.weight.detach().to(torch.float32)
            source_bias = getattr(source, "bias", None)
            if source_bias is not None:
                source_bias = source_bias.detach().to(torch.float32)
            if source_bias is not None or bool(torch.count_nonzero(shift).item()):
                folded_bias = fold_bias(source_bias, source_weight, shift)
            else:
                folded_bias = None
            stats = dict(result.stats)
            stats["nsamples"] = int(len(inputs))
            stats["duration"] = train_seconds
            stats["payload_bytes"] = int(
                grid.codes.numel()
                + grid.scales.numel() * 2
                + (0 if grid.zeros_packed is None else grid.zeros_packed.numel())
                + inverse.numel() * 2
                + result.shift.numel() * 2
                + (0 if folded_bias is None else folded_bias.numel() * 4)
            )
            prepared[relative_name] = AffineQuantQuantResult(
                codes=grid.codes,
                scales=grid.scales,
                zeros=grid.zeros_packed,
                inverse=inverse,
                shift=shift,
                bias=folded_bias,
                decoded_weight=decoded,
                effective_weight=effective,
                in_features=int(decoded.shape[1]),
                out_features=int(decoded.shape[0]),
                bits=int(spec.bits),
                group_size=int(spec.group_size),
                sym=bool(spec.sym),
                stats=stats,
            )

        for relative_name, result in prepared.items():
            named, task, _ = by_name[relative_name]
            self._aq_results[named.full_name] = result
            self._install_replay(
                named,
                result,
                dtype=module_dtype(named),
                pack_dtype=task["qcfg"].pack_dtype,
            )

    # ------------------------------------------------------------------ replay patch
    @staticmethod
    def _packed_replay_forward(linear, x: torch.Tensor) -> torch.Tensor:
        replay = linear._aq_replay
        original_device = x.device
        x = safe_move_to(x, replay.aq_codes.device)
        output = replay(x)
        hook = getattr(linear, "forward_hook", None)
        if hook is not None:
            hook(linear, (x,), output)
            if getattr(linear, "forward_hook_last", False):
                raise StopForward("Forwarding stopped")
        return safe_move_to(output, original_device)

    def _install_replay(self, module: NamedModule, result: AffineQuantQuantResult, *, dtype, pack_dtype):
        live = module.module
        replay = self.linear_cls(
            bits=result.bits,
            in_features=result.in_features,
            out_features=result.out_features,
            bias=result.bias is not None,
            group_size=result.group_size,
            desc_act=False,
            sym=result.sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            backend=BACKEND.AFFINEQUANT_TORCH,
            format=FORMAT.AFFINEQUANT,
        )
        replay.pack(linear=live, affinequant_result=result)
        replay = replay.to(live.weight.device)
        module.state["aq_original_forward"] = live.__dict__.get("forward")
        live._aq_replay = replay
        live.forward = MethodType(self._packed_replay_forward, live)

    @staticmethod
    def _remove_replay(module: NamedModule) -> None:
        if "aq_original_forward" not in module.state:
            return
        live = module.module
        original = module.state.pop("aq_original_forward")
        if original is None:
            live.__dict__.pop("forward", None)
        else:
            live.forward = original
        if hasattr(live, "_aq_replay"):
            del live._aq_replay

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
        with self._aq_lock:
            self._aq_layer_state[layer_index] = {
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
            with self._aq_lock:
                self._aq_layer_state.pop(layer_index, None)
                self._aq_pristine.pop(layer_index, None)
                self._aq_clean_layer_inputs.pop(layer_index, None)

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
        with self._aq_lock:
            result = self._aq_results.pop(module.full_name, None)
        if result is None:
            raise RuntimeError(
                f"AffineQuantProcessor: module `{module.full_name}` reached process() without a prepared block result."
            )
        weight = getattr(module.module, "weight", None)
        if weight is None:
            raise RuntimeError(f"AffineQuantProcessor: module `{module.full_name}` has no weight.")
        if self.calculate_w_wq_diff:
            with self.lock:
                module.state["w_wq_diff"] = weight.detach().to(
                    dtype=torch.float32, device=CPU
                ) - result.effective_weight.detach().to(dtype=torch.float32, device=CPU)
                module.state["wq"] = result.effective_weight.detach().to(dtype=weight.dtype, device=CPU).clone()
        with self.lock:
            module.state["affinequant_result"] = result
        self.record_stat_row(
            module,
            loss=float(result.stats.get("loss", 0.0)),
            nsamples=int(result.stats.get("nsamples", 1)),
            damp="0.00000",
            duration=float(result.stats.get("duration", 0.0)),
        )
        module.weight.data = result.effective_weight.to(device=weight.device, dtype=weight.dtype)

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        del kwargs
        with self.lock:
            result = module.state.pop("affinequant_result", None)
            if self.calculate_w_wq_diff:
                module.state.pop("w_wq_diff", None)
                module.state.pop("wq", None)
            module.state.pop("w", None)
        if result is None:
            raise RuntimeError(f"AffineQuantProcessor: module `{module.full_name}` has no packed result.")
        layers = {module.full_name: model.model.get_submodule(module.full_name)}
        kernel = getattr(model, "qlinear_kernel", None) or self.linear_cls
        backend = getattr(kernel, "SUPPORTS_BACKENDS", [BACKEND.AFFINEQUANT_TORCH])[0]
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
                f"AffineQuantProcessor: module `{module.full_name}` resolved to an "
                "excluded quant config but still reached packing."
            )
        qmodule.pack(
            linear=layers[module.full_name],
            affinequant_result=result,
        )
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        from ..looper.checkpoint_modules import is_packed_module

        model.quantized = True
        model._quantized_no_module = not any(is_packed_module(child) for child in model.model.modules())
        model.quantize_config.method = METHOD.AFFINEQUANT
        model.quantize_config.format = FORMAT.AFFINEQUANT
        super(GPTQProcessor, self).finalize(model=model, **kwargs)

    def _release_run_data(self):
        with self._aq_lock:
            self._aq_clean_inputs = None
            self._aq_clean_layer_inputs.clear()
            self._aq_pristine.clear()
            self._aq_layer_state.clear()
            self._aq_results.clear()
        super()._release_run_data()


def module_dtype(module: NamedModule):
    return getattr(module, "module_dtype", torch.float32)


__all__ = ["AffineQuantProcessor", "AffineQuantQuantResult"]
