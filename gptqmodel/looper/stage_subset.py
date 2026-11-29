# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Subset-level planning and execution for forward replay and quantization.

This module is intentionally split into two responsibilities:
- `build_subset_plan()` / `build_layer_subset_plans()` decide what should happen
- `run_subset_stage()` / `_run_single_subset_pass()` execute that decision

The goal is to keep planning branches out of the hot execution path so replay,
MoE chunking, coverage handling, and device routing are easier to reason about.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Tuple

import pcre
import torch

from .. import DEBUG_ON, DEVICE_THREAD_POOL
from ..looper.loop_processor import (
    CalibrationTypes,
    LoopProcessor,
    prepare_layer_runtime_weights_for_forward,
)
from ..looper.named_module import NamedModule
from ..models._const import META
from ..models.module_plan import _model_module_plan
from ..quantization.config import (
    ExpertsRoutingBypass,
    GcMode,
    VramStrategy,
    _dynamic_lock_for,
    normalize_bypass_batch_size,
)
from ..utils.device import get_device
from ..utils.device_telemetry import emit_device_telemetry
from ..utils.logger import setup_logger
from ..utils.looper_helpers import normalize_device_like, select_forward_devices
from ..utils.python import has_gil_control, has_gil_disabled
from ..utils.torch import torch_empty_cache, torch_sync
from .processor_fusion import compose_forward_hooks


if TYPE_CHECKING:  # pragma: no cover - typing only
    from .module_looper import ModuleLooper


ForwardMode = Literal["parallel", "serial"]
# Catch every BaseException so worker result collection drains all submitted
# futures before propagating the first error, including custom abort signals.
_WORKER_FAILURES = (BaseException,)


@dataclass
class CalibrationCoveragePolicy:
    """Describe how calibration coverage gaps are handled for one subset.

    Some quantizers need every module to observe routed calibration traffic.
    When a MoE expert never fires, we either keep it alive because fallback is
    enabled, or prune it from quantization and record a dynamic exclusion.
    """

    # Whether the processor should validate that calibration reached each module.
    validate_input_coverage: bool
    # Whether uncovered modules are allowed to remain because fallback can take over.
    fallback_enabled: bool
    # Whether uncovered modules are removed from the quantization worklist.
    prune_uncovered_modules: bool
    # Whether uncovered modules should be recorded in qcfg.dynamic.
    record_dynamic_exclusions: bool


@dataclass
class SubsetPlan:
    """Freeze all subset execution decisions before forward or quant work begins.

    The plan answers:
    - which modules belong to this subset
    - whether forward runs at all
    - whether the layer needs a post-process replay
    - whether forward is serial or parallel
    - how MoE groups are arranged for scheduling
    - which modules are pinned to specific forward devices
    - how uncovered calibration modules are handled
    """

    modules: Dict[str, NamedModule]
    subset_index: int
    subset_total: int
    execute_forward: bool
    replay_after_process: bool
    forward_mode: ForwardMode
    batch_count: int
    forward_row_counts: List[int]
    forward_total_rows: int
    moe_groups: Dict[str, List[str]]
    forward_device_map: Dict[str, torch.device]
    calibration_coverage_policy: CalibrationCoveragePolicy
    module_chunks: List[Dict[str, NamedModule]]
    ordered_module_names: List[str] = field(default_factory=list)
    restore_forward_device_overrides: bool = True

    def __post_init__(self) -> None:
        """Freeze an explicit ordered module list for forward replay decisions."""

        if not self.ordered_module_names:
            self.ordered_module_names = list(self.modules.keys())

    @property
    def subset_forward_serial(self) -> bool:
        """Whether the forward executor should stay on one device."""

        return self.forward_mode == "serial"

    @property
    def need_forward_outputs(self) -> bool:
        """Whether this subset consumes forward outputs before process()."""

        return self.execute_forward and not self.replay_after_process

    @property
    def batching_enabled(self) -> bool:
        """Whether the subset will execute as multiple forward/quant chunks."""

        return len(self.module_chunks) > 1

    @property
    def preserve_module_devices(self) -> bool:
        """Whether per-module forward device overrides are active."""

        return bool(self.forward_device_map)

    def for_modules(self, modules: Dict[str, NamedModule]) -> "SubsetPlan":
        """Reuse the same execution policy for one chunk or replay-only subset."""

        ordered_names = [name for name in self.ordered_module_names if name in modules]
        return replace(
            self,
            modules=modules,
            ordered_module_names=ordered_names,
            module_chunks=[modules],
        )


@dataclass
class SubsetStageResult:
    """Returns processed modules plus the updated layer input cache for a subset."""

    processed_subset: Dict[str, NamedModule]
    layer_inputs: List[List[torch.Tensor]]
    plan: Optional[SubsetPlan]


def _collect_worker_results(futures, prior_error: Optional[BaseException] = None):
    """Resolve every submitted worker before propagating the first error."""

    results = []
    worker_error = None
    for future in futures:
        try:
            results.append(future.result())
        except _WORKER_FAILURES as exc:
            if worker_error is None:
                worker_error = exc

    if prior_error is not None:
        raise prior_error
    if worker_error is not None:
        raise worker_error
    return results


def _record_dynamic_exclusion(qcfg, full_name: str) -> None:
    """Record one runtime-pruned module under the config's dynamic lock.

    The uncovered-MoE prune path mutates the same tracked mapping that the
    previous layer's async finalizers may be iterating under GIL=0. Every other
    writer in ``quantization.config`` serializes through
    ``_dynamic_lock_for``; this path must do the same.
    """

    if qcfg.dynamic is None:
        qcfg.dynamic = {}
    with _dynamic_lock_for(qcfg.dynamic):
        pattern = f"-:{pcre.escape(full_name)}"
        if pattern not in qcfg.dynamic:
            qcfg.dynamic[pattern] = {}
            runtime_exclusions = getattr(
                qcfg,
                "_runtime_dynamic_exclusions",
                None,
            )
            if runtime_exclusions is None:
                runtime_exclusions = set()
                setattr(
                    qcfg,
                    "_runtime_dynamic_exclusions",
                    runtime_exclusions,
                )
            runtime_exclusions.add(pattern)


def _resolve_cache_flush_device(
    cur_layer_device: Optional[torch.device],
    used_devices,
) -> Optional[torch.device]:
    """Keep cache flush local unless the preceding work fanned out across devices."""

    current = normalize_device_like(cur_layer_device)
    if current is None:
        return None

    accelerator_devices = set()
    for device in used_devices:
        normalized = normalize_device_like(device)
        if normalized is None or normalized.type == "cpu":
            continue
        accelerator_devices.add(str(normalized))

    if not accelerator_devices:
        return current
    if accelerator_devices == {str(current)}:
        return current
    return None


def _resolve_forward_flush_device(
    plan: SubsetPlan,
    cur_layer_device: Optional[torch.device],
) -> Optional[torch.device]:
    used_devices = list(plan.forward_device_map.values())

    if not plan.subset_forward_serial:
        selected_devices = select_forward_devices(cur_layer_device)
        active_forward_devices = {
            str(normalize_device_like(device))
            for device in selected_devices
            if normalize_device_like(device) is not None
            and normalize_device_like(device).type != "cpu"
        }
        if len(active_forward_devices) > 1:
            used_devices.extend(selected_devices)

    return _resolve_cache_flush_device(cur_layer_device, used_devices)


def _resolve_quant_flush_device(
    cur_layer_device: Optional[torch.device],
    quant_target_devices: Dict[str, torch.device],
) -> Optional[torch.device]:
    return _resolve_cache_flush_device(cur_layer_device, quant_target_devices.values())


def _resolve_subset_calibration_coverage_policy(
    processor: LoopProcessor,
    fallback,
) -> CalibrationCoveragePolicy:
    """Resolve how this subset handles modules that never receive calibration traffic."""

    lifecycle = getattr(processor, "lifecycle", None)
    validate_input_coverage = (
        lifecycle is not None
        and lifecycle.calibration is CalibrationTypes.EACH_MODULE_NEEDS_INPUT
    )
    fallback_enabled = fallback is not None
    prune_uncovered_modules = validate_input_coverage and not fallback_enabled

    return CalibrationCoveragePolicy(
        validate_input_coverage=validate_input_coverage,
        fallback_enabled=fallback_enabled,
        prune_uncovered_modules=prune_uncovered_modules,
        record_dynamic_exclusions=prune_uncovered_modules,
    )


def _collect_subset_forward_progress(
    looper: "ModuleLooper",
    processor: LoopProcessor,
    layer_inputs: List[List[torch.Tensor]],
    *,
    execute_forward: bool,
) -> Tuple[int, List[int], int]:
    """Normalize batch and row progress for the subset's forward execution."""

    if not execute_forward:
        return 0, [], 1

    batch_count = looper._resolve_batch_total(
        getattr(processor, "num_batches", None),
        layer_inputs,
    )
    forward_row_counts = list(looper._collect_row_counts(layer_inputs))
    if not forward_row_counts and batch_count > 0:
        forward_row_counts = [1] * batch_count
    if len(forward_row_counts) > batch_count:
        forward_row_counts = forward_row_counts[:batch_count]

    forward_total_rows = sum(forward_row_counts) if forward_row_counts else batch_count
    forward_total_rows = max(forward_total_rows, 1)

    if len(forward_row_counts) < batch_count:
        forward_row_counts.extend([1] * (batch_count - len(forward_row_counts)))

    return batch_count, forward_row_counts, forward_total_rows


def _resolve_forward_baseline_devices(
    subset: Dict[str, NamedModule],
    full,
) -> Dict[str, torch.device]:
    """Capture the baseline device for each layer module before subset execution mutates it."""

    candidates: Dict[str, object] = {}
    if full:
        candidates.update(full)
    for name, named_module in subset.items():
        candidates.setdefault(name, named_module)

    baseline: Dict[str, torch.device] = {}
    fallback_device: Optional[torch.device] = None
    for name, module_ref in candidates.items():
        actual_module = (
            module_ref.module if isinstance(module_ref, NamedModule) else module_ref
        )
        try:
            device = get_device(actual_module)
        except Exception:
            device = None
        if device is not None and device != META and fallback_device is None:
            fallback_device = device
        baseline[name] = device

    if fallback_device is None:
        return {}

    resolved: Dict[str, torch.device] = {}
    for name, device in baseline.items():
        if device is None or device == META:
            device = fallback_device
        if device is not None and device != META:
            resolved[name] = device

    return resolved


def _collect_layer_candidate_names(
    subset: Dict[str, NamedModule],
    full,
) -> List[str]:
    """Return the stable layer module order used for device planning."""

    names: List[str] = list(subset.keys())
    if full is None:
        return names

    for candidate in full.keys():
        if candidate not in subset:
            names.append(candidate)
    return names


def _collect_assignable_moe_group_keys(
    moe_groups: Dict[str, List[str]],
    plan,
) -> List[str]:
    """Return expert families that should stay co-located on one device."""

    assignable_group_keys: List[str] = []
    for group_key, module_names in moe_groups.items():
        if plan is None:
            assignable_group_keys.append(group_key)
            continue
        roles = {role for name in module_names for role in plan.roles(name)}
        if {"gate", "up"}.issubset(roles):
            assignable_group_keys.append(group_key)
    return assignable_group_keys


def _normalize_planning_module_name(module_name: str) -> str:
    """Strip model-tree annotations so planning blocks map back to live module names."""

    return module_name.split(":", 1)[0]


def _collect_dense_groups(
    layer_candidate_names: List[str],
    layer_moe_group_key_by_name: Dict[str, Optional[str]],
    planning_layer_modules: Optional[List[List[str]]],
) -> Dict[str, List[str]]:
    """Collect dense modules into model-tree-defined calculation groups."""

    remaining_dense_names = [
        module_name
        for module_name in layer_candidate_names
        if layer_moe_group_key_by_name.get(module_name) is None
    ]
    if not remaining_dense_names:
        return {}

    dense_groups: Dict[str, List[str]] = {}
    remaining_dense_set = set(remaining_dense_names)

    if planning_layer_modules:
        # Reuse the model-tree execution blocks for dense placement so the
        # planner follows the same grouping definitions users already maintain.
        for block_index, block in enumerate(planning_layer_modules):
            block_dense_names: List[str] = []
            block_seen = set()
            for block_entry in block:
                module_name = _normalize_planning_module_name(block_entry)
                if module_name in block_seen:
                    continue
                block_seen.add(module_name)
                if module_name not in remaining_dense_set:
                    continue
                if layer_moe_group_key_by_name.get(module_name) is not None:
                    continue
                block_dense_names.append(module_name)

            if block_dense_names:
                dense_groups[f"planning:{block_index}"] = block_dense_names
                for module_name in block_dense_names:
                    remaining_dense_set.discard(module_name)

    for module_name in remaining_dense_names:
        if module_name not in remaining_dense_set:
            continue
        dense_groups[module_name] = [module_name]
        remaining_dense_set.discard(module_name)

    return dense_groups


def build_subset_plan(
    looper: "ModuleLooper",
    *,
    processor: LoopProcessor,
    subset: Dict[str, NamedModule],
    subset_index: int,
    subset_total: int,
    full,
    fallback,
    layer_inputs: List[List[torch.Tensor]],
    planning_layer_modules: Optional[List[List[str]]] = None,
) -> SubsetPlan:
    """Plan subset execution before any hooks, forwards, or quant work begin.

    The returned plan is the single source of truth for:
    - whether this subset runs forward at all
    - whether replay happens later in the layer stage
    - whether forward stays serial or can fan out
    - whether modules are chunked for staged MoE execution
    - how uncovered calibration modules are handled
    """

    forward = processor.forward
    calibration_coverage_policy = _resolve_subset_calibration_coverage_policy(
        processor, fallback
    )

    moe_groups: Dict[str, List[str]] = {}
    forward_device_map: Dict[str, torch.device] = {}
    subset_forward_serial = False
    restore_forward_device_overrides = True

    layer_candidate_names = _collect_layer_candidate_names(subset=subset, full=full)
    subset_moe_group_key_by_name: Dict[str, Optional[str]] = {
        name: looper._extract_moe_group_key(name) for name in subset
    }
    layer_moe_group_key_by_name: Dict[str, Optional[str]] = {
        name: looper._extract_moe_group_key(name) for name in layer_candidate_names
    }
    subset_moe_module_names = [
        name
        for name, group_key in subset_moe_group_key_by_name.items()
        if group_key is not None
    ]
    layer_moe_module_names = [
        name
        for name, group_key in layer_moe_group_key_by_name.items()
        if group_key is not None
    ]
    is_moe_subset = len(subset_moe_module_names) >= looper._moe_subset_threshold
    layer_has_moe = len(layer_moe_module_names) >= looper._moe_subset_threshold
    moe_modules_set = set(subset_moe_module_names)

    if layer_has_moe:
        for module_name in layer_candidate_names:
            # Group experts across the full MoE family so device placement is
            # consistent even when the current subset only contains one slice.
            group_key = layer_moe_group_key_by_name[module_name]
            if group_key is None:
                continue
            moe_groups.setdefault(group_key, []).append(module_name)
    dense_groups = _collect_dense_groups(
        layer_candidate_names,
        layer_moe_group_key_by_name,
        planning_layer_modules,
    )

    for name, named_module in subset.items():
        setattr(named_module, "moe_enabled", name in moe_modules_set)

    dense_strategy_active = bool(
        getattr(looper, "_dense_vram_strategy_explicit", False)
    )
    moe_strategy_active = bool(
        getattr(looper, "_moe_vram_strategy_explicit", False)
    ) and bool(moe_groups)

    if dense_strategy_active or moe_strategy_active:
        dense_devices = [
            dev
            for dev in getattr(looper, "_dense_quant_devices", [])
            if dev is not None and getattr(dev, "type", None) != "cpu"
        ] or list(getattr(looper, "_dense_quant_devices", []))
        moe_devices = [
            dev
            for dev in getattr(looper, "_moe_quant_devices", [])
            if dev is not None and getattr(dev, "type", None) != "cpu"
        ] or list(getattr(looper, "_moe_quant_devices", []))

        if dense_strategy_active and dense_groups and dense_devices:
            dense_group_keys = list(dense_groups.keys())
            if (
                looper._dense_vram_strategy == VramStrategy.BALANCED
                and len(dense_devices) > 1
            ):
                for group_index, group_key in enumerate(dense_group_keys):
                    target_device = dense_devices[group_index % len(dense_devices)]
                    for module_name in dense_groups[group_key]:
                        forward_device_map[module_name] = target_device
            else:
                target_device = dense_devices[0]
                for group_key in dense_group_keys:
                    for module_name in dense_groups[group_key]:
                        forward_device_map[module_name] = target_device

        if moe_strategy_active and moe_groups and moe_devices:
            assignable_group_keys = _collect_assignable_moe_group_keys(
                moe_groups,
                _model_module_plan(looper.gptq_model),
            )
            if assignable_group_keys:
                if (
                    looper._moe_vram_strategy == VramStrategy.BALANCED
                    and len(moe_devices) > 1
                ):
                    for group_index, group_key in enumerate(assignable_group_keys):
                        target_device = moe_devices[group_index % len(moe_devices)]
                        for module_name in moe_groups[group_key]:
                            forward_device_map[module_name] = target_device
                else:
                    target_device = moe_devices[0]
                    for group_key in assignable_group_keys:
                        for module_name in moe_groups[group_key]:
                            forward_device_map[module_name] = target_device

    # A model may keep selected leaf modules on CPU even while replaying their layer on GPU.
    placement_override = getattr(looper.gptq_model, "forward_device_for_module", None)
    placement_override_active = getattr(looper.gptq_model, "has_forward_device_overrides", None)
    placement_override_active = (
        callable(placement_override)
        and callable(placement_override_active)
        and placement_override_active()
    )

    if moe_strategy_active and moe_groups and moe_devices:
        for module_name, named_module in subset.items():
            preferred_device = forward_device_map.get(module_name)
            distributed_device = normalize_device_like(
                named_module.state.get("distributed_quant_device")
            )
            if distributed_device is not None:
                if distributed_device not in moe_devices:
                    raise ValueError(
                        "Distributed expert quantization assigned "
                        f"{module_name} to {distributed_device}, outside the "
                        f"configured MoE device pool {moe_devices}."
                    )
                preferred_device = distributed_device
                forward_device_map[module_name] = distributed_device
            if preferred_device is not None:
                named_module.state["preferred_quant_device"] = preferred_device

    if forward_device_map or placement_override_active:
        # Start from each leaf's current device so an excluded tensor is never
        # moved implicitly with its parent layer.
        baseline_devices = _resolve_forward_baseline_devices(
            subset=subset,
            full=full,
        )
        for module_name, baseline_device in baseline_devices.items():
            forward_device_map.setdefault(module_name, baseline_device)

        if placement_override_active:
            for module_name, planned_device in list(forward_device_map.items()):
                module_ref = subset.get(module_name)
                if module_ref is None and full is not None:
                    module_ref = full.get(module_name)
                actual_module = module_ref.module if isinstance(module_ref, NamedModule) else module_ref
                if actual_module is not None:
                    forward_device_map[module_name] = placement_override(actual_module, planned_device)

        for module_name, named_module in subset.items():
            preferred_device = forward_device_map.get(module_name)
            if preferred_device is not None:
                named_module.state["preferred_quant_device"] = preferred_device

        restore_forward_device_overrides = False
        subset_forward_serial = True

    auto_forward_data_parallel = getattr(
        looper.gptq_model.quantize_config,
        "auto_forward_data_parallel",
        True,
    )
    subset_forward_serial = subset_forward_serial or not auto_forward_data_parallel

    # Forward progress is normalized here so the executor and any later replay
    # reuse the same batch and row accounting instead of recomputing it.
    execute_forward = forward.required
    batch_count, forward_row_counts, forward_total_rows = (
        _collect_subset_forward_progress(
            looper,
            processor,
            layer_inputs,
            execute_forward=execute_forward,
        )
    )

    # ExpertsRoutingBypass is the only routing mode that exposes a deterministic
    # module chunk size for staged MoE execution.
    moe_routing = looper.gptq_model.quantize_config.moe
    batch_size = None
    if moe_routing is not None and isinstance(moe_routing.routing, ExpertsRoutingBypass):
        # Re-validate here: the attribute can be assigned after construction, and
        # an invalid value would otherwise fall through the `batch_size > 0` guard
        # below and silently quantize every expert in one chunk.
        batch_size = normalize_bypass_batch_size(moe_routing.routing.batch_size)

    module_chunks = [subset]
    if is_moe_subset and batch_size is not None and batch_size > 0 and execute_forward:
        sorted_module_names = sorted(subset.keys())
        module_chunks = [
            {
                name: subset[name]
                for name in sorted_module_names[start : start + batch_size]
            }
            for start in range(0, len(sorted_module_names), batch_size)
        ]

    return SubsetPlan(
        modules=subset,
        ordered_module_names=list(subset.keys()),
        subset_index=subset_index,
        subset_total=subset_total,
        execute_forward=execute_forward,
        replay_after_process=execute_forward
        and forward.replay_after_process,
        forward_mode="serial" if subset_forward_serial else "parallel",
        batch_count=batch_count,
        forward_row_counts=forward_row_counts,
        forward_total_rows=forward_total_rows,
        moe_groups=moe_groups,
        forward_device_map=forward_device_map,
        calibration_coverage_policy=calibration_coverage_policy,
        module_chunks=module_chunks,
        restore_forward_device_overrides=restore_forward_device_overrides,
    )


def build_layer_subset_plans(
    looper: "ModuleLooper",
    *,
    processor: LoopProcessor,
    module: torch.nn.Module,
    layer_modules: List[List[str]],
    planning_layer_modules: Optional[List[List[str]]],
    layer_inputs: List[List[torch.Tensor]],
    full,
    is_lm_head_module: bool,
    layer_index: int,
    layers_prefix: Optional[str],
    fallback,
    embedding_module_name: Optional[str] = None,
    inline_processors: tuple = (),
) -> List[SubsetPlan]:
    """Build every subset plan for one processor before layer execution starts."""

    # Concurrent tree branches may declare different quantizable leaves.  Use
    # the branch that owns this layer instead of the flat union so a text layer
    # is never asked to resolve a vision-only leaf (and vice versa).
    branch_layer_modules = looper.layer_modules_for_prefix(layers_prefix, planning=False)
    if branch_layer_modules is not None:
        layer_modules = branch_layer_modules
    branch_planning_modules = looper.layer_modules_for_prefix(layers_prefix, planning=True)
    if branch_planning_modules is not None:
        planning_layer_modules = branch_planning_modules

    forward = processor.forward
    if embedding_module_name is not None:
        module_name_groups = [[embedding_module_name]]
    else:
        module_name_groups = [[looper.gptq_model.lm_head]] if is_lm_head_module else layer_modules

    if forward.all_modules_in_single_pass:
        # Native-style processors consume one merged replay over the whole layer.
        # Build one plan up front so the layer stage does not keep re-deriving
        # merged subset state while it is also coordinating execution.
        module_name_groups = [sum(module_name_groups, [])]

    subsets: List[Dict[str, NamedModule]] = []
    for names in module_name_groups:
        create_kwargs = {"layer_module": module}
        if inline_processors:
            # Only pass the fusion handoff when a consumer is actually fused, so
            # a duck-typed looper that predates processor fusion keeps working.
            create_kwargs["inline_processors"] = inline_processors
        subset = looper.create_named_modules(
            module,
            full,
            is_lm_head_module,
            layer_index,
            layers_prefix,
            names,
            processor,
            fallback,
            **create_kwargs,
        )
        # Skip empty subsets caused by per-layer structure differences or dynamic
        # exclusions so execution only sees real work.
        if subset:
            subsets.append(subset)

    # Lazy packed checkpoints can leave forward-only (`:!`) linear leaves on
    # META because no quantization subset preprocesses them. Wrap only those
    # lazy passthrough leaves so the forward device boundary can attach the
    # active decoder plan and materialize them without changing ordinary eager
    # model behavior.
    for name, candidate in list(full.items()):
        if isinstance(candidate, NamedModule):
            continue
        try:
            candidate_device = get_device(candidate)
        except Exception:
            continue
        if candidate_device != META:
            continue
        full_name = (
            looper.gptq_model.lm_head
            if is_lm_head_module
            else f"{layers_prefix}.{name}"
        )
        full[name] = NamedModule(
            candidate,
            name=name,
            full_name=full_name,
            layer_index=layer_index,
        )

    subset_total = len(subsets)
    return [
        build_subset_plan(
            looper,
            processor=processor,
            subset=subset,
            subset_index=index,
            subset_total=subset_total,
            full=full,
            fallback=fallback,
            layer_inputs=layer_inputs,
            planning_layer_modules=planning_layer_modules,
        )
        for index, subset in enumerate(subsets)
    ]


def _emit_moe_parallel_quant_subset_telemetry(
    *,
    plan: SubsetPlan,
    quant_target_devices: Dict[str, torch.device],
    futures_count: int,
    layer_index: int,
) -> None:
    """Capture the worker fan-out used for one MoE quant subset when telemetry is enabled."""

    if not plan.moe_groups or futures_count <= 0:
        return

    unique_devices = sorted(
        {str(device) for device in quant_target_devices.values() if device is not None}
    )
    thread_pool_workers: Dict[str, int] = {}
    thread_pool_total_workers: Optional[int] = None
    thread_pool_total_inflight: Optional[int] = None

    collect_snapshot = getattr(DEVICE_THREAD_POOL, "_collect_state_snapshot", None)
    if callable(collect_snapshot):
        try:
            snapshot = collect_snapshot()
        except Exception:
            snapshot = None
        if isinstance(snapshot, dict):
            workers = snapshot.get("workers") or {}
            thread_pool_workers = {
                device_name: int(workers.get(device_name, 0))
                for device_name in unique_devices
            }
            total_workers = snapshot.get("total_workers")
            total_inflight = snapshot.get("total_inflight")
            if total_workers is not None:
                thread_pool_total_workers = int(total_workers)
            if total_inflight is not None:
                thread_pool_total_inflight = int(total_inflight)

    total_parallel_workers = sum(thread_pool_workers.values())
    emit_device_telemetry(
        "moe_parallel_quant_subset",
        layer_index=layer_index,
        subset_index=plan.subset_index + 1,
        subset_total=plan.subset_total,
        module_count=len(plan.modules),
        moe_group_count=len(plan.moe_groups),
        submitted_tasks=futures_count,
        quant_devices=unique_devices,
        thread_pool_workers=thread_pool_workers,
        thread_pool_total_workers=thread_pool_total_workers,
        thread_pool_total_inflight=thread_pool_total_inflight,
        python_gil_env=os.environ.get("PYTHON_GIL"),
        python_gil_controllable=has_gil_control(),
        python_gil_disabled=has_gil_disabled(),
        free_threaded_parallel_quant_eligible=bool(
            has_gil_disabled() and futures_count > 1
        ),
        free_threaded_parallel_quant_active=bool(
            total_parallel_workers > 1 and futures_count > 1
        ),
    )


def _emit_shared_input_hessian_dedup_telemetry(
    *,
    telemetry: Optional[Dict[str, object]],
    layer_index: int,
    subset_index: int,
    subset_total: int,
    logger,
) -> None:
    """Report whether one subset's planned Hessian input dedup was fully realized."""

    if not telemetry or telemetry.get("expected_followers", 0) <= 0:
        return

    fields = {
        "lifecycle_stage": "forward_capture_complete",
        "layer_index": layer_index,
        "subset_index": subset_index + 1,
        "subset_total": subset_total,
        **telemetry,
    }
    emit_device_telemetry("hessian_input_collection_dedup", **fields)

    log_method = logger.info if telemetry["status"] == "verified" else logger.warning
    log_method(
        "HessianInputDedup: lifecycle=%s layer=%s subset=%s/%s expected=%s adopted=%s "
        "leaders=%s cumulative=%s status=%s",
        fields["lifecycle_stage"],
        layer_index,
        subset_index + 1,
        subset_total,
        telemetry["expected_followers"],
        telemetry["adopted_followers"],
        telemetry["leader_count"],
        telemetry["cumulative_adopted_followers"],
        telemetry["status"],
    )


def _run_single_subset_pass(
    looper: "ModuleLooper",
    processor: LoopProcessor,
    module: torch.nn.Module,
    plan: SubsetPlan,
    layer_inputs: List[List[torch.Tensor]],
    layer_input_kwargs: List[Dict[str, torch.Tensor]],
    position_ids: List[torch.Tensor],
    attention_masks: List[torch.Tensor],
    cur_layer_device: torch.device,
    is_lm_head_module: bool,
    layer_descriptor: str,
    layer_title: str,
    layer_index: int,
    full,
    fallback,
    shared_kv_cache_dict: Dict[Tuple[int, int], Any],
    pb,
    logger,
    is_awq_processor: bool,
    region_timer=None,
    previous_processed_subset: Optional[Dict[str, NamedModule]] = None,
    subset_event_cb: Optional[Callable[..., None]] = None,
    return_outputs: bool = False,
    disable_moe_hooks: bool = False,
    execute_forward: Optional[bool] = None,
    inline_processors: tuple = (),
) -> Tuple[Dict[str, NamedModule], Optional[List[List[torch.Tensor]]], bool]:
    """Execute forward and quantization for a specific subset/chunk.

    This function assumes planning is already done. Apart from the optional
    `execute_forward` override used by replay-only and quant-only paths, it
    should consume the plan rather than re-derive execution mode.
    """

    # Pull frequently used plan fields into locals so the execution flow below
    # reads linearly without re-deriving policy from processor state.
    subset = plan.modules
    subset_names = plan.ordered_module_names or list(subset.keys())
    subset_index = plan.subset_index
    subset_total = plan.subset_total
    forward = processor.forward
    calibration_coverage_policy = plan.calibration_coverage_policy
    forward_row_counts = plan.forward_row_counts
    batch_count = plan.batch_count
    forward_device_map = plan.forward_device_map
    execute_forward = (
        plan.execute_forward if execute_forward is None else execute_forward
    )
    capture_restored = False
    restore_capture = getattr(
        processor, "restore_subset_capture_frontier", None
    )
    if (
        execute_forward
        and not plan.need_forward_outputs
        and not forward.capture_layer_context
        and callable(restore_capture)
    ):
        capture_restored = bool(
            restore_capture(
                layer_index=layer_index,
                subset_index=subset_index,
                subset_total=subset_total,
                subset=subset,
            )
        )
        if capture_restored:
            execute_forward = False
    if execute_forward and not capture_restored:
        restore_capture_batches = getattr(
            processor, "restore_subset_capture_batches", None
        )
        if callable(restore_capture_batches):
            restore_capture_batches(
                layer_index=layer_index,
                subset_index=subset_index,
                subset_total=subset_total,
                expected_batches=batch_count,
                subset=subset,
            )

    handle = []

    if execute_forward:
        looper._prepare_layer_direct_state_for_forward(
            module,
            cur_layer_device,
            projection_modules=full,
            module_path=layer_descriptor,
        )
        for named_module in subset.values():
            if isinstance(named_module, NamedModule):
                looper._prepare_named_module_for_forward(
                    named_module=named_module,
                    fallback_device=cur_layer_device,
                )
                # Keep the NamedModule in the layer inventory even after
                # AUTO_NF12 swapped the live module for a packed wrapper.
                # `prepare_layer_runtime_weights_for_forward` can only reach a
                # processor's deferred replay state (EXL3's META placeholder,
                # issue #4063) through the wrapper; a raw module in `full` is
                # skipped and the next layer forward copies out of META.
                # `_prepare_layer_direct_state_for_forward` already unwraps
                # `.module`, so exclusion still targets the live tree module.
        # The layer forward executes every module, not only this subset.
        # Projections packed by an earlier subset still hold the processor's
        # META placeholder, so refresh the whole inventory before running.
        prepare_layer_runtime_weights_for_forward(
            processors=getattr(looper, "processors", ()),
            full=full,
            fallback_device=cur_layer_device,
        )

    # Determine MoE block name for hook selection
    moe_block_name = None
    moe_block = None
    if looper.gptq_model and hasattr(looper.gptq_model, 'moe_lifecycle_hooks'):
        hooks = looper.gptq_model.moe_lifecycle_hooks
        if hooks is not None:
            moe_block = hooks.get_moe_block_for_subset(
                module,
                looper.gptq_model,
                current_subset=subset,
            )
            if moe_block is not None:
                # Get the full name/path of the MoE block
                for mod_name, mod in module.named_modules():
                    if mod is moe_block:
                        moe_block_name = mod_name
                        break

    # Capture a model-declared pointwise MoE root even when routing override
    # executes every expert through the ordinary model forward (the lifecycle
    # bypass hook is not active in that mode).
    if execute_forward and moe_block is not None and moe_block_name is not None:
        processor.register_moe_root_capture_hook(moe_block, moe_block_name, handle)

    # AWQ's routed-expert gate/up scaling group reads the shared pre-router
    # input of the declared MoE root. Resolve that root from the module plan so
    # a definition without routing-lifecycle hooks still captures it: the root
    # input is a plain pre-forward hook and does not need routing control.
    # Without this, the root task stays empty and `awq_get_modules_for_scaling`
    # silently drops the whole group (#4697).
    if execute_forward and is_awq_processor:
        registered_roots = {id(moe_block)} if moe_block is not None else set()
        module_plan = _model_module_plan(looper.gptq_model)
        if module_plan is not None and any(module_plan.is_expert(name) for name in full):
            for spec in module_plan.moe_roots():
                template = spec.template
                # Only a layer-level root is addressable from this hook. A
                # nested root keeps its existing fallback feature because the
                # group builder reads a layer-level root feature.
                if "." in template or "#" in template or "{" in template:
                    continue
                try:
                    root = module.get_submodule(template)
                except AttributeError:
                    continue
                if id(root) in registered_roots:
                    continue
                registered_roots.add(id(root))
                processor.register_moe_root_capture_hook(root, template, handle)

    shared_input_leaders: Dict[str, str] = {}
    if execute_forward:
        # Explicit `:in=<tag>` groups collect the Hessian once (leader) and copy it
        # to followers after the forward, so follower hooks become no-ops.
        shared_input_leaders = processor.begin_shared_input_capture(
            looper.gptq_model,
            subset_names,
            is_lm_head_module=is_lm_head_module,
        )
        if shared_input_leaders and DEBUG_ON and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "StageSubset: layer=%s subset=%s/%s sharing Hessian capture for %s",
                layer_index,
                subset_index + 1,
                subset_total,
                shared_input_leaders,
            )

    # A subset's declared order need not match the order the model calls the
    # modules: Falcon-H1's MLP runs `up_proj` before `gate_proj`, and
    # bailing_hybrid's hybrid attention runs `b_proj` before `g_proj`. Stopping
    # on the declared-last member therefore starved its siblings of every
    # calibration sample (#4679). Stop only once every hooked member of the
    # subset has fired at least once.
    pending_members = None
    if execute_forward and (
        forward.replay_after_process or forward.subset_early_stop
    ):
        pending_members = _SubsetEarlyStopState(subset_names)
        # The pending set and the stop flag describe one forward pass, not the
        # whole subset stage. The member that completes the subset keeps
        # ``forward_hook_last`` set until the stage ends, and the set stays
        # empty, so from the second calibration batch on the first member to
        # fire stopped the forward and every sibling lost that batch (#4738).
        # Refill both at the start of each batch: the layer module is forwarded
        # once per batch before any of its subset members.
        #
        # ``run_parallel`` forwards one replica per device on its own worker
        # thread. The replicas are deep copies, but a deep copy keeps this
        # closure and the modules it captures, so one shared pending set lets
        # one replica drain another's and flip the stop flag on a module the
        # other replica is still forwarding (#4904). Keep the pending set in
        # thread-local storage, and clear the flag on the member of the
        # replica that is about to forward, not on the subset's original.
        def _reset_subset_early_stop(_module, _inputs):
            pending_members.reset()
            for member_name in subset_names:
                member = _subset_member_for_replica(
                    _module, subset[member_name], member_name
                )
                member.forward_hook_last = False

        handle.append(module.register_forward_pre_hook(_reset_subset_early_stop))

    if execute_forward:
        for idx, name in enumerate(subset_names):
            m = subset[name]
            # Register the forward hook that captures activations for quantization.
            # The member that completes the subset optionally flips a flag so
            # processors can trigger once-per-subset logic after the forward pass.
            hook_source = getattr(m, "full_name", None)
            if hook_source is None:
                hook_source = getattr(m, "name", name)
            if hook_source is None:
                hook_source = str(name)

            # Determine if this module is part of MoE block (needs pre-hook to avoid StopForward)
            is_moe_module = moe_block_name and name.startswith(moe_block_name + ".")

            # Fused consumers observe this same forward pass. Their hooks are
            # composed into the producer's hook because HookedLinear raises the
            # early-stop exception from inside forward(), before ordinary
            # post-forward hooks run.
            original_hook = compose_forward_hooks(
                processor,
                processor.pre_process_fwd_hook(name),
                m,
                name,
                inline_processors,
            )

            # #3859 composes the producer hook once for both registration
            # paths; main wraps it with the subset early-stop marker in each.
            # Keep one composition and one wrap (#4904 semantics preserved).
            if pending_members is not None:
                original_hook = _mark_subset_member(original_hook, name, pending_members)

            if hasattr(subset[name], "forward_hook"):
                # Use pre-hook for MoE modules to fire before StopForward
                if is_moe_module:
                    subset[name].forward_hook = looper._masked_pre_hook_wrapper(
                        processor, original_hook, hook_source
                    )
                else:
                    subset[name].forward_hook = looper._masked_hook_wrapper(
                        processor, original_hook, hook_source
                    )
            else:
                # Use pre-hook registration for MoE modules
                if is_moe_module:
                    handle.append(
                        subset[name].register_forward_hook(
                            looper._masked_pre_hook_wrapper(
                                processor, original_hook, hook_source
                            )
                        )
                    )
                else:
                    handle.append(
                        subset[name].register_forward_hook(
                            looper._masked_hook_wrapper(
                                processor, original_hook, hook_source
                            )
                        )
                    )

    if DEBUG_ON and logger.isEnabledFor(logging.DEBUG):
        if is_awq_processor:
            logger.debug(
                "StageSubset[awq]: layer=%s subset=%s/%s processor=%s registering hooks for %s modules",
                layer_index,
                subset_index + 1,
                subset_total,
                getattr(processor, "name", type(processor).__name__),
                len(subset),
            )
        else:
            logger.debug(
                "StageSubset: layer=%s subset=%s/%s processor=%s registering hooks for %s modules",
                layer_index,
                subset_index + 1,
                subset_total,
                getattr(processor, "name", type(processor).__name__),
                len(subset),
            )

    def _release_capture_hooks() -> None:
        """Detach this subset's hooks and clear its inline hook state.

        Safe to call twice: a removed ``RemovableHandle`` is inert and the
        inline attributes are already ``None``/``False``. Every exit path uses
        it, including a cancellation or a forward failure, so the model never
        keeps a capture closure that retains the processor state or raises
        ``StopForward`` on the next ordinary forward (#4470).
        """

        for hook in handle:
            hook.remove()
        handle.clear()
        if execute_forward:
            for name in subset_names:
                if hasattr(subset[name], "forward_hook"):
                    subset[name].forward_hook = None
                    subset[name].forward_hook_last = False

    capture_layer_forward_context = (
        execute_forward and forward.capture_layer_context
    )
    if capture_layer_forward_context:
        subset_capture_override = getattr(
            processor, "capture_layer_forward_context_during_subset", None
        )
        if callable(subset_capture_override):
            capture_layer_forward_context = bool(subset_capture_override())
    need_outputs = execute_forward and (
        plan.need_forward_outputs or capture_layer_forward_context
    )
    fwd_start = None
    forward_source = f"{layer_descriptor}:subset{subset_index + 1}/{subset_total}"
    if execute_forward:
        try:
            install_affinity_hooks = getattr(processor, "install_moe_affinity_hooks", None)
            if callable(install_affinity_hooks):
                install_affinity_hooks(module, subset, handle, model=looper.gptq_model)
            if subset_event_cb:
                subset_event_cb(
                    stage="forward_start",
                    layer_idx=layer_index,
                    subset_index=subset_index,
                    subset_total=subset_total,
                    module_names=subset_names,
                    processor=getattr(processor, "name", type(processor).__name__),
                )
        except BaseException:
            _release_capture_hooks()
            raise

        fwd_start = time.perf_counter()
        reuse_kv = bool(getattr(module, "reuse_kv", False))
        forward_msg = (
            "Forward: "
            f"Layer=`{layer_descriptor}`, subset={subset_index + 1}/{subset_total}, "
            f"batches={batch_count}"
        )
        forward_pb = (
            logger.pb(range(plan.forward_total_rows))
            .manual()
            .set(show_left_steps=False)
        )
        forward_pb.title(forward_msg).subtitle(
            f"Row 0/{plan.forward_total_rows}"
        ).draw()

    previous_forward_devices: Dict[str, torch.device] = {}
    preserve_devices = plan.preserve_module_devices
    if execute_forward and forward_device_map:
        try:
            previous_forward_devices = looper._apply_forward_device_overrides(
                subset,
                forward_device_map,
                fallback_modules=full,
            )
        except BaseException:
            # Device placement runs after the hooks are installed and before the
            # guarded forward, so release them here as well (#4470).
            _release_capture_hooks()
            raise

    forward_outputs = None
    if execute_forward:
        capture_context_factory = getattr(
            processor,
            "subset_forward_capture_context",
            None,
        )
        try:
            # Build the capture context inside the guarded region so a failing
            # factory cannot strand the installed hooks (#4470).
            capture_context = (
                capture_context_factory(layer_module=module, subset=subset)
                if callable(capture_context_factory)
                else nullcontext()
            )
            # MoE lifecycle hooks need to know which subset is currently active.
            # Replay-only passes can disable that when they only need outputs.
            if disable_moe_hooks:
                looper._current_subset = None
            else:
                looper._current_subset = subset
            begin_scale_probe = getattr(processor, "begin_activation_scale_probe", None)
            end_scale_probe = getattr(processor, "end_activation_scale_probe", None)
            probing_scales = bool(
                getattr(getattr(processor, "qcfg", None), "activation_mode", None) == "w4a_nvfp4"
                and callable(begin_scale_probe)
                and begin_scale_probe(subset, layer=module)
            )
            if probing_scales:
                try:
                    looper._run_forward_batches(
                        module=module,
                        processor=processor,
                        current_subset=None if disable_moe_hooks else subset,
                        ordered_module_names=subset_names,
                        layer_inputs=layer_inputs,
                        layer_input_kwargs=layer_input_kwargs,
                        position_ids=position_ids,
                        attention_masks=attention_masks,
                        cur_layer_device=cur_layer_device,
                        is_lm_head_module=is_lm_head_module,
                        shared_kv_cache_dict={},
                        layer_index=layer_index,
                        need_outputs=False,
                        reuse_kv=False,
                        progress_pb=None,
                        progress_title=f"{forward_msg} (NVFP4 scale probe)",
                        progress_stage="NVFP4 scale probe",
                        progress_rows_per_batch=forward_row_counts,
                        progress_total_rows=plan.forward_total_rows,
                        force_serial=plan.subset_forward_serial,
                        preserve_module_devices=preserve_devices,
                    )
                finally:
                    end_scale_probe(subset, layer=module)
            with capture_context:
                forward_outputs = looper._run_forward_batches(
                    module=module,
                    processor=processor,
                    current_subset=None if disable_moe_hooks else subset,
                    ordered_module_names=subset_names,
                    layer_inputs=layer_inputs,
                    layer_input_kwargs=layer_input_kwargs,
                    position_ids=position_ids,
                    attention_masks=attention_masks,
                    cur_layer_device=cur_layer_device,
                    is_lm_head_module=is_lm_head_module,
                    shared_kv_cache_dict=shared_kv_cache_dict,
                    layer_index=layer_index,
                    need_outputs=need_outputs,
                    reuse_kv=reuse_kv,
                    progress_pb=forward_pb,
                    progress_title=forward_msg,
                    progress_stage="Forward",
                    progress_rows_per_batch=forward_row_counts,
                    progress_total_rows=plan.forward_total_rows,
                    force_serial=plan.subset_forward_serial,
                    preserve_module_devices=preserve_devices,
                )
        except BaseException:
            # A cancellation (StopMainLoop/StopForward) or a forward failure
            # unwinds before the success-path cleanup below, so release the
            # capture hooks here as well (#4470).
            _release_capture_hooks()
            raise
        finally:
            if forward_device_map and plan.restore_forward_device_overrides:
                looper._restore_forward_device_overrides(
                    subset,
                    previous_forward_devices,
                    fallback_modules=full,
                )
            if forward_pb is not None:
                forward_pb.close()

        plan_zero_recovery = getattr(
            processor, "plan_subset_zero_route_recovery", None
        )
        zero_recovery_tasks = (
            plan_zero_recovery(subset=subset, layer_module=module)
            if callable(plan_zero_recovery)
            else ()
        )
        if zero_recovery_tasks:
            recovery_context_factory = getattr(
                looper.gptq_model, "zero_route_recovery_context", None
            )
            if not callable(recovery_context_factory):
                raise RuntimeError(
                    "EXL3 route-coverage top-up is enabled but the model has no "
                    "direct-expert recovery implementation"
                )
            recovery_msg = (
                "Zero-route recovery: "
                f"Layer=`{layer_descriptor}`, subset={subset_index + 1}/{subset_total}, "
                f"modules={len(zero_recovery_tasks)}, batches={batch_count}"
            )
            recovery_pb = (
                logger.pb(range(plan.forward_total_rows))
                .manual()
                .set(show_left_steps=False)
            )
            recovery_pb.title(recovery_msg).subtitle(
                f"Row 0/{plan.forward_total_rows}"
            ).draw()
            if subset_event_cb:
                subset_event_cb(
                    stage="zero_route_recovery_start",
                    layer_idx=layer_index,
                    subset_index=subset_index,
                    subset_total=subset_total,
                    module_names=list(zero_recovery_tasks),
                    processor=getattr(
                        processor, "name", type(processor).__name__
                    ),
                )
            try:
                with recovery_context_factory(
                    looper=looper,
                    processor=processor,
                    layer_module=module,
                    subset=subset,
                    task_names=zero_recovery_tasks,
                ) as replay_required:
                    if replay_required is not False:
                        looper._run_forward_batches(
                            module=module,
                            processor=processor,
                            current_subset=subset,
                            ordered_module_names=subset_names,
                            layer_inputs=layer_inputs,
                            layer_input_kwargs=layer_input_kwargs,
                            position_ids=position_ids,
                            attention_masks=attention_masks,
                            cur_layer_device=cur_layer_device,
                            is_lm_head_module=is_lm_head_module,
                            shared_kv_cache_dict=shared_kv_cache_dict,
                            layer_index=layer_index,
                            need_outputs=False,
                            reuse_kv=reuse_kv,
                            progress_pb=recovery_pb,
                            progress_title=recovery_msg,
                            progress_stage="Zero-route recovery",
                            progress_rows_per_batch=forward_row_counts,
                            progress_total_rows=plan.forward_total_rows,
                            force_serial=True,
                            preserve_module_devices=preserve_devices,
                            apply_moe_config=False,
                        )
                finish_zero_recovery = getattr(
                    processor, "finish_subset_zero_route_recovery", None
                )
                if not callable(finish_zero_recovery):
                    raise RuntimeError(
                        "EXL3 route-coverage top-up lost its completion validator"
                    )
                finish_zero_recovery(
                    subset=subset,
                    task_names=zero_recovery_tasks,
                )
            finally:
                recovery_pb.close()
            if subset_event_cb:
                subset_event_cb(
                    stage="zero_route_recovery_end",
                    layer_idx=layer_index,
                    subset_index=subset_index,
                    subset_total=subset_total,
                    module_names=list(zero_recovery_tasks),
                    processor=getattr(
                        processor, "name", type(processor).__name__
                    ),
                )

    # The capture hooks are still installed here. A cancellation in this
    # window (the documented `forward_end` stop point, a failing
    # `receive_layer_*`, Ctrl-C) used to unwind past the success-path
    # release below, leaving the in-flight layer's hooks and
    # `forward_hook_last` set so every later forward raised StopForward
    # (#5009). Release them on that path too.
    try:
        returned_outputs = None
        if execute_forward and capture_layer_forward_context:
            processor.receive_layer_forward_context(
                layer_index=layer_index,
                layer_inputs=layer_inputs,
                layer_input_kwargs=layer_input_kwargs,
                layer_outputs=forward_outputs,
                subset_index=subset_index,
                subset_total=subset_total,
                layer_module=module,
            )

        if execute_forward and plan.need_forward_outputs:
            # For pre-process consumers, the next stage needs the forward outputs
            # immediately rather than after the later layer replay step.
            processor.receive_layer_inputs(forward_outputs)
            if return_outputs:
                returned_outputs = processor.inputs_cache.layer_inputs
            del forward_outputs

        if execute_forward and subset_event_cb:
            subset_event_cb(
                stage="forward_end",
                layer_idx=layer_index,
                subset_index=subset_index,
                subset_total=subset_total,
                module_names=subset_names,
                processor=getattr(processor, "name", type(processor).__name__),
            )

        fwd_time = (time.perf_counter() - fwd_start) if fwd_start is not None else 0.0
        processor.set_fwd_time(fwd_time)
        if region_timer is not None:
            region_timer.record(
                "pre_quant_forward",
                fwd_time,
                source=forward_source,
            )
    except BaseException:
        _release_capture_hooks()
        raise

    # Detach temporary hooks to avoid leaking state into future passes.
    _release_capture_hooks()

    if execute_forward:
        # Followers adopt the leader's finalized Hessian before coverage checks and
        # before any worker may quantize (and mutate/free) the leader's copy.
        dedup_telemetry = processor.end_shared_input_capture(subset_names)
        _emit_shared_input_hessian_dedup_telemetry(
            telemetry=dedup_telemetry,
            layer_index=layer_index,
            subset_index=subset_index,
            subset_total=subset_total,
            logger=logger,
        )

    if execute_forward and not capture_restored:
        commit_capture = getattr(
            processor, "commit_subset_capture_frontier", None
        )
        if callable(commit_capture):
            commit_capture(
                layer_index=layer_index,
                subset_index=subset_index,
                subset_total=subset_total,
                subset=subset,
            )

    validate_capture_readiness = getattr(
        processor, "validate_subset_capture_readiness", None
    )
    if callable(validate_capture_readiness):
        validate_capture_readiness(subset=subset, layer_module=module)

    forward_flush_device = _resolve_forward_flush_device(plan, cur_layer_device)
    if looper.gptq_model.quantize_config.gc_mode == GcMode.ON_STAGE_END:
        torch_empty_cache(device=forward_flush_device, sync=True)
    moe_skip_modules = []
    if calibration_coverage_policy.validate_input_coverage:
        # Coverage validation is a policy decision captured by the plan.
        # The executor only applies that policy; it does not decide when the
        # processor should tolerate or prune never-invoked modules.
        for name in subset_names:
            # Skip MoE experts that never fired; they likely lacked calibration
            # traffic and would produce invalid statistics.
            if not processor.has_captured_input_ids(name):
                # only log for moe if `fallback` is not enabled
                if not calibration_coverage_policy.fallback_enabled:
                    logger.error(
                        f"`{name}` was not invoked, if it is a MoE module, it may lack sufficient calibration data routed to it. "
                        f"Please enable and use `fallback` config option."
                    )
                moe_skip_modules.append(name)

        if calibration_coverage_policy.prune_uncovered_modules:
            for name in moe_skip_modules:
                skipped_module = subset.pop(name)
                # The processor owns every per-module record created in
                # `preprocess` (GPTQ tasks, AWQ layer state); a record left
                # behind keeps waiting for a module that will never be processed.
                processor.prune_uncovered_module(skipped_module)

                # AUTO_NF12 stores the calibration source in `nf12_*` buffers
                # and only the quant-source step restores the dense module.
                # A pruned module never reaches that step below, so restore it
                # here; otherwise the packed source survives into `save()` and
                # the writer's NF12 ownership check aborts the export. Modules
                # without a deferred source are already dense and stay as-is.
                if (
                    skipped_module.state.get("auto_dtype_cast_source_spec") is not None
                    or isinstance(
                        skipped_module.state.get("quant_source_module"), torch.nn.Module
                    )
                ):
                    looper._prepare_named_module_for_quantization(
                        processor=processor,
                        named_module=skipped_module,
                        fallback_device=cur_layer_device,
                    )
                    skipped_module.state.pop("auto_dtype_cast_was_applied", False)

                # No calibration data was routed to these MoE expert modules.
                # We skip quantization them and record them in `qcfg.dynamic` as dynamically excluded modules.
                if calibration_coverage_policy.record_dynamic_exclusions:
                    _record_dynamic_exclusion(
                        processor.qcfg, skipped_module.full_name
                    )

    quant_target_devices: Dict[str, torch.device] = {}
    active_subset_names = [name for name in subset_names if name in subset]
    for name in active_subset_names:
        named_module = subset[name]
        # Ensure each module has a matching processor task before sending it to
        # the worker pool; otherwise freeze it on the current device.
        task_map = getattr(processor, "tasks", None)
        has_task = bool(task_map and task_map.get(name) is not None)

        if has_task:
            module_before_prepare = named_module.module
            target_device = looper._prepare_named_module_for_quantization(
                processor=processor,
                named_module=named_module,
                fallback_device=cur_layer_device,
            )
            # Module materialization may replace the wrapped module. Fused
            # consumers must rebind placement, but this runs after the
            # calibration forward, so re-running preprocess would discard the
            # statistics they just accumulated.
            if named_module.module is not module_before_prepare:
                for inline in inline_processors:
                    if inline is processor:
                        continue
                    inline.on_inline_source_replaced(named_module)

            # Keep the inventory entry as the NamedModule. Replacing it with
            # the restored raw quant source made every AUTO_NF12 projection
            # invisible to `prepare_layer_runtime_weights_for_forward`, which
            # left EXL3's deferred replay weight on META for the next layer
            # forward (issue #4063).
            named_module.state.pop("auto_dtype_cast_was_applied", False)
        else:
            target_device = get_device(named_module.module)
            if target_device == META:
                target_device = cur_layer_device
            setattr(named_module, "target_device", target_device)
            setattr(named_module.module, "target_device", target_device)

        quant_target_devices[name] = target_device

    quant_flush_device = _resolve_quant_flush_device(
        cur_layer_device, quant_target_devices
    )

    processed_subset: Dict[str, NamedModule] = {}
    futures = []

    if subset_event_cb:
        subset_event_cb(
            stage="quant_start",
            layer_idx=layer_index,
            subset_index=subset_index,
            subset_total=subset_total,
            module_names=active_subset_names,
            processor=getattr(processor, "name", type(processor).__name__),
        )

    @torch.inference_mode()
    def _process_on_worker(
        proc: LoopProcessor,
        nm: NamedModule,
        expected_device: torch.device,
        subset_ref: Dict[str, NamedModule],
        previous_subset_ref: Optional[Dict[str, NamedModule]],
        subset_idx: int,
        subset_total_count: int,
    ):
        """Runs `processor.process()` for one module on the device worker pool."""

        module_label = getattr(nm, "full_name", getattr(nm, "name", repr(nm)))
        proc_name = proc.name() if hasattr(proc, "name") else type(proc).__name__
        module_ref = nm.module if isinstance(nm, NamedModule) else nm
        module_weight = getattr(module_ref, "weight", None)
        if module_weight is not None and expected_device is not None:
            target_device = (
                expected_device
                if isinstance(expected_device, torch.device)
                else torch.device(expected_device)
            )
            actual_device = get_device(module_weight)
            assert actual_device == META or actual_device == target_device, (
                f"Device mismatch for '{module_label}' process task: "
                f"module weight on {actual_device}, thread target {target_device}."
            )

        timer = getattr(looper.gptq_model, "quant_region_timer", None)
        start = time.perf_counter() if timer else None
        try:
            if DEBUG_ON and logger.isEnabledFor(logging.DEBUG):
                if is_awq_processor:
                    logger.debug(
                        "StageSubsetWorker[awq]: layer=%s subset=%s/%s module=%s previous_subset=%s",
                        getattr(nm, "layer_index", None),
                        subset_idx + 1,
                        subset_total_count,
                        module_label,
                        bool(previous_subset_ref),
                    )
                else:
                    logger.debug(
                        "StageSubsetWorker: processor=%s layer=%s subset=%s/%s module=%s running on %s (previous_subset=%s)",
                        proc_name,
                        getattr(nm, "layer_index", None),
                        subset_idx + 1,
                        subset_total_count,
                        module_label,
                        expected_device,
                        bool(previous_subset_ref),
                    )
            proc.process(
                module=nm,
                subset=subset_ref,
                previous_subset=previous_subset_ref,
                subset_index=subset_idx,
                subset_total=subset_total_count,
            )
        finally:
            if timer is not None and start is not None:
                timer.record(
                    "process_quant",
                    time.perf_counter() - start,
                    source=module_label,
                )
        return nm.name, nm

    submission_error = None
    try:
        for name in active_subset_names:
            named_module = subset[name]
            # Launch processing for every module in the subset; tasks may run in
            # parallel as allowed by the device thread pool.
            tgt_dev = quant_target_devices.get(name, cur_layer_device)
            futures.append(
                DEVICE_THREAD_POOL.submit(
                    tgt_dev,
                    _process_on_worker,
                    processor,
                    named_module,
                    tgt_dev,
                    subset,
                    previous_processed_subset,
                    subset_index,
                    subset_total,
                )
            )
        _emit_moe_parallel_quant_subset_telemetry(
            plan=plan,
            quant_target_devices=quant_target_devices,
            futures_count=len(futures),
            layer_index=layer_index,
        )
    except _WORKER_FAILURES as exc:
        submission_error = exc

    for name, named_module in _collect_worker_results(
        futures, prior_error=submission_error
    ):
        # Collect results in submission order so the final subset map preserves
        # deterministic iteration for downstream consumers.
        if isinstance(named_module, NamedModule) and named_module.state.get(
            "capture_only"
        ):
            # Capture-only modules should not be finalized or offloaded.
            continue
        processed_subset[name] = named_module
    if looper.gptq_model.quantize_config.gc_mode == GcMode.ON_STAGE_END:
        torch_empty_cache(device=quant_flush_device, sync=True)
    else:
        torch_sync()

    if subset_event_cb:
        subset_event_cb(
            stage="quant_complete",
            layer_idx=layer_index,
            subset_index=subset_index,
            subset_total=subset_total,
            module_names=active_subset_names,
            processor=getattr(processor, "name", type(processor).__name__),
        )

    used_data_parallel = False
    if execute_forward and forward_flush_device is None:
        used_data_parallel = True
    if quant_target_devices and quant_flush_device is None:
        used_data_parallel = True

    return processed_subset, returned_outputs, used_data_parallel


class _SubsetEarlyStopState:
    """Per-thread pending-member set for the subset early-stop handshake.

    ``ForwardExecutor.run_parallel`` forwards the replicas of one layer
    concurrently, each on a device-dedicated worker thread. A single set
    shared by every replica lets one replica drain the other's pending members
    and stop its forward early (#4904). ``threading.local`` gives every worker
    its own set; the layer pre-hook rebuilds it once per batch on the replica
    that is about to run.
    """

    def __init__(self, member_names):
        self._members = tuple(member_names)
        self._local = threading.local()

    def _pending(self):
        pending = getattr(self._local, "pending", None)
        if pending is None:
            pending = set(self._members)
            self._local.pending = pending
        return pending

    def reset(self):
        self._local.pending = set(self._members)

    def discard(self, member_name):
        pending = self._pending()
        pending.discard(member_name)
        return not pending


def _subset_member_for_replica(layer_module, named_module, member_name):
    """Resolve a subset member on the replica that is forwarding the layer.

    ``run_parallel`` deep-copies the layer for each device. The subset dict
    keeps the original members, so clearing their flags would leave a replica's
    flag set from the previous batch (#4904). Member names are layer-relative,
    so the same path on the executing replica names its copy. Fall back to the
    original member for subsets whose keys are not relative paths.
    """

    try:
        member = layer_module.get_submodule(member_name)
    except (AttributeError, TypeError):
        return named_module
    return member if isinstance(member, torch.nn.Module) else named_module


def _mark_subset_member(hook, member_name, pending):
    """Mark one subset member as captured and stop once the subset is complete.

    ``HookedLinear`` raises ``StopForward`` after its hook when
    ``forward_hook_last`` is set, so flipping the flag from inside the hook of
    the member that actually completes the subset keeps the stop correct
    whatever order the model calls the modules in (#4679).
    """

    def marked(_module, inputs, output):
        hook(_module, inputs, output)
        if pending.discard(member_name):
            # Flag the module that actually ran. A data-parallel replica is a
            # deep copy, so flagging the subset's original module stops a
            # different replica mid-forward (#4904).
            _module.forward_hook_last = True

    return marked


def run_subset_stage(
    looper: "ModuleLooper",
    *,
    plan: SubsetPlan,
    processor: LoopProcessor,
    module: torch.nn.Module,
    layer_inputs: List[List[torch.Tensor]],
    layer_input_kwargs: List[Dict[str, torch.Tensor]],
    position_ids: List[torch.Tensor],
    attention_masks: List[torch.Tensor],
    cur_layer_device: torch.device,
    is_lm_head_module: bool,
    layer_descriptor: str,
    layer_title: str,
    layer_index: int,
    full,
    fallback: bool,
    shared_kv_cache_dict: Dict[Tuple[int, int], Any],
    pb,
    log=None,
    region_timer=None,
    previous_processed_subset: Optional[Dict[str, NamedModule]] = None,
    subset_event_cb: Optional[Callable[..., None]] = None,
    inline_processors: tuple = (),
) -> SubsetStageResult:
    """Process one subset using a precomputed plan.

    The stage has three execution shapes:
    - chunked MoE execution driven by `plan.module_chunks`
    - one forward + quant pass for normal subsets
    - quant-only execution for processors that do not need forward replay
    """
    logger = log or setup_logger()

    processor_name = (
        processor.name() if hasattr(processor, "name") else type(processor).__name__
    )
    processor_name_lower = processor_name.lower()
    is_awq_processor = processor_name_lower.startswith("awq")

    def emit_subset_event(stage: str) -> None:
        """Emits a normalized subset lifecycle callback when one is registered."""

        if subset_event_cb is None:
            return
        subset_event_cb(
            stage=stage,
            layer_idx=layer_index,
            subset_index=plan.subset_index,
            subset_total=plan.subset_total,
            module_names=plan.ordered_module_names,
            processor=processor_name,
        )

    if DEBUG_ON and logger.isEnabledFor(logging.DEBUG):
        if is_awq_processor:
            logger.debug(
                "StageSubset[awq]: layer=%s subset=%s/%s modules=%s sample=%s",
                layer_index,
                plan.subset_index + 1,
                plan.subset_total,
                len(plan.modules),
                plan.ordered_module_names[:8],
            )
        else:
            logger.debug(
                "StageSubset: layer=%s subset=%s/%s processor=%s created %s modules (sample=%s)",
                layer_index,
                plan.subset_index + 1,
                plan.subset_total,
                processor_name,
                len(plan.modules),
                plan.ordered_module_names[:8],
            )
    processed_results = {}

    # Keep the helper callsite compact while still passing the fully resolved
    # execution context into every chunk or single-pass invocation.
    common_args = {
        "looper": looper,
        "processor": processor,
        "inline_processors": inline_processors,
        "module": module,
        "layer_inputs": layer_inputs,
        "layer_input_kwargs": layer_input_kwargs,
        "position_ids": position_ids,
        "attention_masks": attention_masks,
        "cur_layer_device": cur_layer_device,
        "is_lm_head_module": is_lm_head_module,
        "layer_descriptor": layer_descriptor,
        "layer_title": layer_title,
        "layer_index": layer_index,
        "full": full,
        "fallback": fallback,
        "shared_kv_cache_dict": shared_kv_cache_dict,
        "pb": pb,
        "logger": logger,
        "is_awq_processor": is_awq_processor,
        "region_timer": region_timer,
        "previous_processed_subset": previous_processed_subset,
    }

    # Once a plan exists, subset execution is just a dispatch over the plan's
    # shape rather than another round of subset analysis.
    if plan.batching_enabled:
        if DEBUG_ON and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "MoE Expert Batching Enabled: Processing %s modules in %s batches.",
                len(plan.modules),
                len(plan.module_chunks),
            )

        # Create progress bar for MOE chunks
        moe_chunk_pb = logger.pb(range(len(plan.module_chunks))).manual()
        moe_chunk_pb.title("MoE Chunk")

        for chunk_idx in moe_chunk_pb:
            chunk_plan = plan.for_modules(plan.module_chunks[chunk_idx])

            moe_chunk_pb.subtitle(f"({len(chunk_plan.modules)} modules)").draw()
            if DEBUG_ON and logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Processing MoE Chunk %s/%s (%s modules)...",
                    chunk_idx + 1,
                    len(plan.module_chunks),
                    len(chunk_plan.modules),
                )

            chunk_result, _, chunk_used_data_parallel = _run_single_subset_pass(
                **common_args,
                plan=chunk_plan,
                subset_event_cb=None,
                return_outputs=False,
            )
            processed_results.update(chunk_result)

            # Force cleanup between chunks
            if looper.gptq_model.quantize_config.gc_mode == GcMode.ON_STAGE_END:
                flush_device = None if chunk_used_data_parallel else cur_layer_device
                torch_empty_cache(device=flush_device)

        # Close MOE chunks progress bar
        moe_chunk_pb.close()

        # Chunked execution does not produce a single coherent next-layer input
        # stream while chunks are being processed. When replay is not deferred
        # to the layer stage, the subset stage must do one final replay here to
        # rebuild the real layer outputs.
        if not plan.replay_after_process:
            replay_plan = plan.for_modules({})
            _, new_layer_inputs, _ = _run_single_subset_pass(
                **common_args,
                plan=replay_plan,  # Empty modules prevent quant hooks during replay.
                subset_event_cb=None,
                return_outputs=True,
                disable_moe_hooks=True,
            )
            if new_layer_inputs is not None:
                layer_inputs = new_layer_inputs

    elif plan.execute_forward:
        # Single pass
        processed_results, new_layer_inputs, _ = _run_single_subset_pass(
            **common_args,
            plan=plan,
            subset_event_cb=subset_event_cb,
            return_outputs=True,
        )
        if new_layer_inputs is not None:
            layer_inputs = new_layer_inputs
    else:
        # No forward required; still run process() for each module.
        if DEBUG_ON:
            logger.debug(
                "StageSubset: processor=%s layer=%s subset=%s/%s skipping forward (forward.required=False)",
                processor_name,
                layer_index,
                plan.subset_index + 1,
                plan.subset_total,
            )
        emit_subset_event("forward_start")
        emit_subset_event("forward_end")
        processed_results, _, _ = _run_single_subset_pass(
            **common_args,
            plan=plan,
            subset_event_cb=subset_event_cb,
            return_outputs=False,
            execute_forward=False,
        )

    return SubsetStageResult(
        processed_subset=processed_results,
        layer_inputs=layer_inputs,
        plan=plan,
    )
