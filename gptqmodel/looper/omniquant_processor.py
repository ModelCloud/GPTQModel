# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-wise OmniQuant processor.

Each decoder block is optimized against its clean, unquantized teacher output
using a temporary float32 copy. Learnable weight clipping (LWC) grids and
equivalent linear transformations (LET) are then folded into the live block,
quantized on the standard GPTQ affine grid, and packed by the ordinary GPTQ
finalizer.
"""

from __future__ import annotations

import inspect
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..looper.named_module import NamedModule
from ..models.module_plan import _model_module_plan
from ..quantization import FORMAT, METHOD
from ..quantization.config import QuantizeConfig
from ..quantization.omniquant import (
    OmniQuantBlockTrainer,
    checked_let_parameter,
    fake_quant_weight,
    fold_let_scales,
    fold_linear_parameters,
)
from ..utils.logger import setup_logger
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
_SUPPORTED_ROLES = ("q", "k", "v", "o", "gate", "up", "down")
# Bound the per-chunk reduction working set for peak statistics.  Large
# dim-0 reductions can allocate a device reduction workspace proportional to
# the input plane; chunking rows keeps that workspace small and bounded.
_PEAK_CHUNK_ROWS = 512


def _column_abs_peak(
    rows: torch.Tensor,
    *,
    keep: Optional[torch.Tensor] = None,
    chunk_rows: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Reduce ``rows`` [N, C] to the per-column maximum absolute value."""

    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if chunk_rows is None:
        chunk_rows = _PEAK_CHUNK_ROWS
    columns = rows.shape[-1]
    if columns == 0 or rows.shape[0] == 0:
        return None
    chunk_rows = max(1, int(chunk_rows))
    max_columns = None
    min_columns = None
    floating = rows.dtype.is_floating_point or rows.dtype.is_complex
    for start in range(0, rows.shape[0], chunk_rows):
        tile = rows[start : start + chunk_rows]
        if keep is not None:
            tile = tile[keep[start : start + chunk_rows]]
        if tile.numel() == 0:
            continue
        if floating:
            hi = tile.amax(dim=0)
            lo = tile.amin(dim=0)
            max_columns = hi if max_columns is None else torch.maximum(max_columns, hi)
            min_columns = lo if min_columns is None else torch.minimum(min_columns, lo)
        else:
            hi = tile.abs().amax(dim=0)
            max_columns = hi if max_columns is None else torch.maximum(max_columns, hi)
    if max_columns is None:
        return None
    if floating:
        return torch.maximum(max_columns, -min_columns).abs().float()
    return max_columns.float()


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
        detached = value.detach()
        if detached.device == device:
            return detached.clone()
        return detached.to(device=device, copy=True)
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


class OmniQuantProcessor(GPTQProcessor):
    """Block-wise OmniQuant with GPTQ-compatible packing."""

    task_cls = None
    linear_cls = None
    method = METHOD.OMNIQUANT
    format = FORMAT.GPTQ

    heavy_finalize = True
    offloads_finalized_modules = False
    reuses_native_capture = False
    supports_attn_sink_weight = False
    checkpoint_subset_boundaries = False
    calibration_dataset_owner = "OmniQuantProcessor"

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
        self._omni_lock = threading.Lock()
        self._omni_clean_inputs: Optional[List[List[torch.Tensor]]] = None
        self._omni_clean_layer_inputs: Dict[int, List[List[torch.Tensor]]] = {}
        self._omni_pristine: Dict[int, nn.Module] = {}
        self._omni_layer_state: Dict[int, Dict[str, Any]] = {}
        self._omni_results: Dict[str, Dict[str, Any]] = {}
        self._omni_fold_meta: Dict[int, Dict[str, Any]] = {}

    @classmethod
    def name(cls) -> str:
        return "omniquant"

    def uses_grouped_optimization(self) -> bool:
        return True

    def needs_pristine_layer_clone(self) -> bool:
        return True

    def capture_layer_forward_context_during_subset(self) -> bool:
        return False

    def set_calibration_dataset(self, calibration_dataset):
        raise NotImplementedError(
            "OmniQuantProcessor's calibration_dataset cannot be modified"
        )

    # ------------------------------------------------------------------ clean stream
    def receive_input_cache(self, input_cache):
        super().receive_input_cache(input_cache)
        self._omni_clean_inputs = input_cache.layer_inputs

    def clean_group_layer_inputs(self, *, layer_index: int, layer_inputs):
        chosen = (
            self._omni_clean_inputs
            if self._omni_clean_inputs is not None
            else layer_inputs
        )
        self._omni_clean_layer_inputs[layer_index] = chosen
        return chosen

    def receive_clean_layer_inputs(self, *, layer_index: int, layer_inputs):
        del layer_index
        self._omni_clean_inputs = layer_inputs

    def receive_pristine_layer_module(self, *, layer_index: int, layer_module):
        with self._omni_lock:
            self._omni_pristine = {layer_index: layer_module}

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
        return {
            key: value
            for key, value in additional.items()
            if _accepts_keyword(block, key)
        }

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

        roles = tuple(module.state.get("projection_roles", ()) or ())
        if len(roles) != 1 or roles[0] not in _SUPPORTED_ROLES:
            raise ValueError(
                f"OmniQuantProcessor: `{module.full_name}` must declare exactly one "
                f"supported projection role; got {roles!r}."
            )
        if not isinstance(module.module, nn.Linear):
            raise ValueError(
                f"OmniQuantProcessor: `{module.full_name}` is "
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

    def pre_process_fwd_hook(self, name: str) -> Callable:
        def hook(module, inp, out):
            del module, inp, out
            task = self.tasks.get(name)
            if task is not None:
                task["fwd_counter"] = int(task.get("fwd_counter", 0)) + 1

        return hook

    def _shared_input_task_enabled(self, task: Any) -> bool:
        # OmniQuant captures whole-block clean/noisy context, not Hessians.
        return False

    # ------------------------------------------------------------------ block work
    def _layer_targets(
        self, layer_index: int
    ) -> List[Tuple[NamedModule, Dict[str, Any], str, Tuple[str, ...]]]:
        targets = []
        for task in list(self.tasks.values()):
            named = task.get("module")
            if named is None or named.layer_index != layer_index:
                continue
            roles = tuple(named.state.get("projection_roles", ()) or ())
            if len(roles) != 1:
                raise RuntimeError(
                    f"OmniQuantProcessor: `{named.full_name}` has ambiguous roles {roles!r}."
                )
            targets.append((named, task, named.name, roles))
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
        current_keep = [None]

        def _make_hook(path: str):
            def hook(_module, inp):
                if not inp or not torch.is_tensor(inp[0]):
                    return
                rows = inp[0].detach()
                if rows.ndim < 2:
                    return
                rows = rows.reshape(-1, rows.shape[-1])
                keep = current_keep[0]
                if torch.is_tensor(keep) and keep.numel() == rows.shape[0]:
                    keep = keep.reshape(-1).to(device=rows.device, dtype=torch.bool)
                else:
                    keep = None
                peak = _column_abs_peak(rows, keep=keep)
                if peak is None:
                    return
                previous = peaks.get(path)
                peaks[path] = (
                    peak if previous is None else torch.maximum(previous, peak)
                )

            return hook

        for path in anchor_paths:
            child = pristine.get_submodule(path)
            handles.append(child.register_forward_pre_hook(_make_hook(path)))
        try:
            with torch.no_grad():
                for index, batch in enumerate(clean_inputs):
                    values = [
                        _clone_to(tensor, device)
                        for tensor in batch
                    ]
                    current_keep[0] = (
                        CapturedAttnMasks.keep_for_batch(attention_masks, index)
                        if attention_masks is not None
                        else None
                    )
                    kwargs = self._replay_kwargs(
                        block=pristine,
                        layer_input=values,
                        captured=(
                            layer_kwargs[index]
                            if index < len(layer_kwargs)
                            else {}
                        ),
                        attention_mask=(
                            attention_masks[index]
                            if attention_masks is not None
                            and index < len(attention_masks)
                            else None
                        ),
                        position_ids=(
                            position_ids[index]
                            if position_ids is not None
                            and index < len(position_ids)
                            else None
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
                raise RuntimeError(
                    f"OmniQuantProcessor: anchor projection `{path}` has no weight."
                )
            peaks[path] = _column_abs_peak(weight.detach())
        return peaks

    def _optimize_and_prepare_layer(self, layer_index: int) -> None:
        pristine = self._omni_pristine.get(layer_index)
        state = self._omni_layer_state.get(layer_index)
        if pristine is None or state is None:
            return
        targets = self._layer_targets(layer_index)
        if not targets:
            return
        inputs = state.get("inputs") or []
        targets_clean = state.get("targets") or []
        if not inputs or not targets_clean:
            raise RuntimeError(
                f"OmniQuantProcessor: layer {layer_index} has no calibration "
                "inputs or teacher outputs."
            )

        plan = _model_module_plan(self.gptq_model)
        if plan is None:
            raise RuntimeError("OmniQuantProcessor: model has no module plan.")
        norm_paths = tuple(plan.flagged("norm"))
        if len(norm_paths) != 2:
            raise RuntimeError(
                f"OmniQuantProcessor: expected two decoder norms, found {norm_paths!r}."
            )

        by_role: Dict[str, Tuple[NamedModule, Dict[str, Any], str]] = {}
        for named, task, relative_name, roles in targets:
            role = roles[0]
            if role in by_role:
                raise RuntimeError(
                    f"OmniQuantProcessor: duplicate projection role `{role}` in layer "
                    f"{layer_index}."
                )
            by_role[role] = (named, task, relative_name)
        missing = [role for role in _SUPPORTED_ROLES if role not in by_role]
        if missing:
            raise RuntimeError(
                f"OmniQuantProcessor: layer {layer_index} is missing required "
                f"projection roles {missing!r}."
            )

        q = by_role["q"][2]
        k = by_role["k"][2]
        v = by_role["v"][2]
        out = by_role["o"][2]
        gate = by_role["gate"][2]
        up = by_role["up"][2]
        norm_groups = {
            norm_paths[0]: (q, k, v),
            norm_paths[1]: (gate, up),
        }
        v_out = (v, out)
        anchors = [q, up, out]

        model_config = getattr(getattr(self.gptq_model, "model", None), "config", None)
        num_heads = getattr(model_config, "num_attention_heads", None)
        num_kv_heads = getattr(model_config, "num_key_value_heads", None) or num_heads
        v_linear = pristine.get_submodule(v)
        out_linear = pristine.get_submodule(out)
        v_scale_expansion = None
        if v_linear.out_features != out_linear.in_features:
            if not num_heads or not num_kv_heads:
                raise RuntimeError(
                    "OmniQuantProcessor: grouped-query v->out scaling requires "
                    "`num_attention_heads` and `num_key_value_heads` on the model config."
                )
            v_scale_expansion = (int(num_kv_heads), int(num_heads))

        qcfg = by_role["q"][1]["qcfg"]
        group_size = int(qcfg.group_size)
        device = _module_device(pristine)

        clean_inputs = self._omni_clean_layer_inputs.get(layer_index)
        if clean_inputs is None:
            clean_inputs = inputs
        kwargs_list = state.get("kwargs") or []
        masks = state.get("attention_masks")
        positions = state.get("position_ids")

        activation_peaks = {}
        weight_peaks = {}
        if bool(getattr(qcfg, "let", True)):
            activation_peaks = self._collect_activation_peaks(
                pristine=pristine,
                anchor_paths=anchors,
                clean_inputs=clean_inputs,
                layer_kwargs=kwargs_list,
                attention_masks=masks,
                position_ids=positions,
                device=device,
            )
            weight_peaks = self._weight_peaks(
                pristine=pristine,
                anchor_paths=anchors,
            )

        target_specs = {
            relative_name: {
                "bits": int(task["qcfg"].bits),
                "group_size": int(task["qcfg"].group_size),
            }
            for _, task, relative_name, _ in targets
        }
        trainer = OmniQuantBlockTrainer(
            pristine,
            targets=target_specs,
            norm_groups=norm_groups,
            v_out=v_out,
            lwc=bool(getattr(qcfg, "lwc", True)),
            let=bool(getattr(qcfg, "let", True)),
            alpha=float(getattr(qcfg, "alpha", 0.5)),
            group_size=group_size,
            activation_peaks=activation_peaks,
            weight_peaks=weight_peaks,
            v_scale_expansion=v_scale_expansion,
            device=device,
        )
        loss = trainer.train(
            inputs=inputs,
            outputs=targets_clean,
            layer_kwargs=kwargs_list,
            attention_masks=masks,
            position_ids=positions,
            replay_kwargs=lambda block, layer_input, captured, mask, pos: (
                self._replay_kwargs(
                    block=block,
                    layer_input=layer_input,
                    captured=captured,
                    attention_mask=mask,
                    position_ids=pos,
                    device=device,
                )
            ),
            epochs=int(getattr(qcfg, "epochs", 20)),
            lwc_lr=float(getattr(qcfg, "lwc_lr", 5e-3)),
            let_lr=float(getattr(qcfg, "let_lr", 1e-2)),
            weight_decay=float(getattr(qcfg, "weight_decay", 0.0)),
        )

        let_scales = trainer.let_scales if bool(getattr(qcfg, "let", True)) else {}
        lwc_factors = trainer.lwc_factors
        # The trainer owns a full float32 copy of the block. Its learned
        # factors and scales are independent copies, so release the training
        # block before the per-projection folded and packed planes are built.
        del trainer
        live_layer = state.get("layer")
        if live_layer is None:
            raise RuntimeError(
                f"OmniQuantProcessor: layer {layer_index} has no live module."
            )
        # The clean targets and calibration inputs are no longer needed after
        # training; drop the captured buffers before full-plane results are
        # materialized for every projection.
        state.clear()
        del inputs, targets_clean, kwargs_list, masks, positions

        # Map each projection to its LET input/output channel scales. The
        # folded weights are computed from the pristine source so the live
        # layer can stay untouched until its subset is processed.
        input_scales: Dict[str, Tuple[torch.Tensor, Optional[Tuple[int, int]]]] = {}
        output_scales: Dict[str, torch.Tensor] = {}
        for norm_path, linear_paths in norm_groups.items():
            scale = let_scales.get(norm_path)
            if scale is None:
                continue
            for path in linear_paths:
                input_scales[path] = (scale, None)
        v_scale = let_scales.get(v)
        if v_scale is not None:
            input_scales[out] = (v_scale, v_scale_expansion)
            output_scales[v] = v_scale

        results: Dict[str, Dict[str, Any]] = {}
        duration = 0.0
        for named, task, relative_name, _ in targets:
            module_qcfg = task["qcfg"]
            source = pristine.get_submodule(relative_name)
            weight = getattr(source, "weight", None)
            if weight is None:
                raise RuntimeError(
                    f"OmniQuantProcessor: `{named.full_name}` has no weight."
                )
            source_bias = getattr(source, "bias", None)
            input_scale = None
            input_expansion = None
            if relative_name in input_scales:
                input_scale, input_expansion = input_scales[relative_name]
            folded, folded_bias = fold_linear_parameters(
                weight.detach(),
                None if source_bias is None else source_bias.detach(),
                input_scale=input_scale,
                input_scale_expansion=input_expansion,
                output_scale=output_scales.get(relative_name),
            )
            low, up = lwc_factors.get(relative_name, (None, None))
            if not bool(getattr(module_qcfg, "lwc", True)):
                low = None
                up = None
            start = time.perf_counter()
            result = fake_quant_weight(
                folded,
                bits=int(module_qcfg.bits),
                group_size=int(module_qcfg.group_size),
                low_factor=low,
                up_factor=up,
                learn=False,
                replay_dtype=weight.dtype,
            )
            duration = time.perf_counter() - start
            group_size_mod = int(module_qcfg.group_size)
            in_features = folded.shape[1]
            if group_size_mod == -1:
                g_idx = torch.zeros(in_features, dtype=torch.int32)
            else:
                g_idx = (
                    torch.arange(in_features, dtype=torch.int32) // group_size_mod
                )
            # ``fake_quant_weight`` returns freshly allocated planes. Convert
            # them directly to their destination device/dtype instead of
            # cloning a second full plane after ``to``.
            replay_weight = result.quantized.detach()
            if (
                replay_weight.device != weight.device
                or replay_weight.dtype != weight.dtype
            ):
                replay_weight = replay_weight.to(
                    device=weight.device, dtype=weight.dtype
                )
            pack_wq = result.quantized.detach()
            if pack_wq.device.type != "cpu" or pack_wq.dtype != torch.float32:
                pack_wq = pack_wq.to(device="cpu", dtype=torch.float32)
            q_scales = result.scales.detach()
            if q_scales.device.type != "cpu" or q_scales.dtype != torch.float32:
                q_scales = q_scales.to(device="cpu", dtype=torch.float32)
            q_zeros = result.zeros.detach()
            if q_zeros.device.type != "cpu" or q_zeros.dtype != torch.float32:
                q_zeros = q_zeros.to(device="cpu", dtype=torch.float32)
            replay_bias = (
                None
                if folded_bias is None
                else checked_let_parameter(
                    f"{named.full_name}.bias", folded_bias.detach(), source_bias
                )
            )
            results[named.full_name] = {
                "module": named,
                "replay_weight": replay_weight,
                "replay_bias": replay_bias,
                # Hand off the exact affine reconstruction. The GPTQ packer
                # otherwise rounds after adding the zero point, which changes
                # ties when the zero point is odd.
                "pack_wq": pack_wq,
                "q_scales": q_scales,
                "q_zeros": q_zeros,
                "q_g_idx": g_idx,
                "loss": float(loss) if loss is not None else 0.0,
                "duration": duration,
            }
            del folded, folded_bias, result

        with self._omni_lock:
            self._omni_fold_meta[id(live_layer)] = {
                "norm_groups": norm_groups,
                "v_out": v_out,
                "let_scales": let_scales,
                "v_scale_expansion": v_scale_expansion,
            }
            self._omni_results.update(results)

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
        with self._omni_lock:
            self._omni_layer_state[layer_index] = {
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
            with self._omni_lock:
                self._omni_layer_state.pop(layer_index, None)
                self._omni_pristine.pop(layer_index, None)
                self._omni_clean_layer_inputs.pop(layer_index, None)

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
        with self._omni_lock:
            result = self._omni_results.pop(module.full_name, None)
        if result is None:
            raise RuntimeError(
                f"OmniQuantProcessor: module `{module.full_name}` reached process() "
                "without a prepared block result."
            )
        weight = getattr(module.module, "weight", None)
        if weight is None:
            raise RuntimeError(
                f"OmniQuantProcessor: module `{module.full_name}` has no weight."
            )
        # Replace the parameter instead of assigning ``.data``: restored
        # AUTO_NF12 source weights are inference tensors, and an in-place
        # ``.data`` assignment outside inference mode leaves a version-less
        # tensor that the replay forward cannot use.
        module.module.weight = nn.Parameter(
            result["replay_weight"].to(device=weight.device, dtype=weight.dtype),
            requires_grad=weight.requires_grad,
        )
        bias = getattr(module.module, "bias", None)
        replay_bias = result.get("replay_bias")
        if bias is not None and replay_bias is not None:
            module.module.bias = nn.Parameter(
                replay_bias.to(device=bias.device, dtype=bias.dtype),
                requires_grad=bias.requires_grad,
            )
        with self.lock:
            module.state.update(
                {
                    "q_scales": result["q_scales"],
                    "q_zeros": result["q_zeros"],
                    "q_g_idx": result["q_g_idx"],
                    "pack_wq": result["pack_wq"],
                }
            )
        self.record_stat_row(
            module,
            loss=result["loss"],
            nsamples=1,
            damp="0.00000",
            duration=result["duration"],
        )

    def refine_layer_before_replay(self, layer, processed, replay):
        super().refine_layer_before_replay(layer, processed, replay)
        with self._omni_lock:
            meta = self._omni_fold_meta.pop(id(layer), None)
        if meta is None:
            return
        try:
            fold_let_scales(
                layer,
                norm_groups=meta["norm_groups"],
                v_out=meta["v_out"],
                let_scales=meta["let_scales"],
                v_scale_expansion=meta["v_scale_expansion"],
                include_linear_weights=False,
                include_linear_biases=False,
            )
        except BaseException:
            # The live layer is still untouched after a rejected fold, so keep
            # the pending fold metadata available to the next replay attempt.
            with self._omni_lock:
                self._omni_fold_meta.setdefault(id(layer), meta)
            raise

    def _release_run_data(self):
        with self._omni_lock:
            self._omni_clean_inputs = None
            self._omni_clean_layer_inputs.clear()
            self._omni_pristine.clear()
            self._omni_layer_state.clear()
            self._omni_results.clear()
            self._omni_fold_meta.clear()
        super()._release_run_data()


__all__ = ["OmniQuantProcessor"]
