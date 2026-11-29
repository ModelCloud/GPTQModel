# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Layer-level orchestration for subset execution, replay, and finalization.

For each processor and layer, this stage:
- builds all subset plans up front
- executes subsets using those plans
- replays forward once when the processor needs post-process outputs
- finalizes processed modules after the processor pipeline completes
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from concurrent.futures import as_completed
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch
from defuser.modeling.replace_modules import materialize_model

from .. import DEBUG_ON, DEVICE_THREAD_POOL
from ..looper.named_module import NamedModule
from ..nn_modules.converter import MODULE_CONVERTER_MAP
from ..nn_modules.hooked_linear import replace_module_with_hooked_legacy
from ..quantization.config import GcMode, QuantizeEmbed
from ..utils.device import get_device, get_device_new
from ..utils.device_telemetry import capture_device_telemetry
from ..utils.host_memory import malloc_trim as trim_host_heap
from ..utils.logger import live_renderables_suppressed, log_time_block, setup_logger
from ..utils.looper_helpers import (
    find_last_quantized_layer_index,
    normalize_device_like,
)
from ..utils.model import find_modules, get_layer_name, get_module
from ..utils.offload import offload_to_disk
from ..utils.torch import CPU, torch_empty_cache, torch_sync
from .extension import LoopPlan, LoopStep
from .input_cache import TensorLifetimeDiagnostic
from .loop_processor import prepare_layer_runtime_weights_for_forward
from .processor_fusion import ExecutionStage
from .stage_subset import SubsetPlan, build_layer_subset_plans, run_subset_stage


if TYPE_CHECKING:  # pragma: no cover - type hints only
    from .module_looper import ModuleLooper


# Distinguishes "planner supplied no extent" from a resolved ``None`` (no
# trailing excluded layers), so the stage can consume the planner's decision.
_UNRESOLVED_LAYER_EXTENT = object()


def _step_progress_index(
    step: LoopStep,
    *,
    layer_count: int,
    layer_index_offset: int,
) -> int:
    """Map one planned execution step onto the stage's progress index.

    The plan owns step identity; the progress index only drives display and
    the existing layer-local bookkeeping.
    """
    if step.kind == "input_embeddings":
        return 0
    if step.kind in {"output_embeddings", "lm_head"}:
        return layer_count + layer_index_offset
    return step.index + layer_index_offset


def _branch_replay_cache(
    branch_caches: Optional[Dict[int, object]],
    layer_index: int,
) -> tuple[Optional[object], bool]:
    """Resolve the concurrent-branch cache that owns ``layer_index``.

    ``InputCache.branch_first_layer_inputs`` maps each branch's first flat
    decoder-layer index to the cache captured by that branch's own calibration
    forward.  A layer belongs to the branch with the largest first index that is
    still ``<= layer_index``; that branch's replay kwargs, masks and positions
    are valid for every one of its layers.  Only the branch's first layer also
    restarts from the captured ``layer_inputs`` -- later layers consume the
    previous layer's output.

    Returns ``(cache, starts_branch)``.  ``(None, False)`` is the historical
    single-stack path, where the top-level cache already is the only branch.
    """

    if not branch_caches:
        return None, False
    owner: Optional[int] = None
    for first_index in sorted(branch_caches):
        if first_index > layer_index:
            break
        owner = first_index
    if owner is None:
        return None, False
    return branch_caches[owner], owner == layer_index


def _log_cuda_memory_diagnostics(log, layer_index) -> None:
    """One line per visible CUDA device: allocator-active vs allocator-reserved bytes.

    Diagnostic for layer-over-layer GPU memory growth: `nvidia-smi`/process RSS
    only show *reserved* memory (what the CUDA caching allocator has claimed
    from the driver and is holding, whether or not anything is using it right
    now), not what is actually *active* (live tensors). If `active` stays flat
    while `reserved` keeps climbing layer over layer, the cause is allocator
    fragmentation/churn, not a genuine reference-counting leak of some tensor
    nobody is freeing. If both climb together, that points back to a real leak.
    """
    if not torch.cuda.is_available():
        return
    try:
        for idx in range(torch.cuda.device_count()):
            stats = torch.cuda.memory_stats(idx)
            active = stats.get("active_bytes.all.current", 0) / (1024 ** 3)
            reserved = stats.get("reserved_bytes.all.current", 0) / (1024 ** 3)
            retries = stats.get("num_alloc_retries", 0)
            log.info(
                "MemDiag: layer=%s cuda:%s active=%.2fGiB reserved=%.2fGiB gap=%.2fGiB alloc_retries=%s",
                layer_index,
                idx,
                active,
                reserved,
                reserved - active,
                retries,
            )
    except Exception as exc:  # pragma: no cover - diagnostics must never break the run
        log.debug("MemDiag: failed to collect CUDA memory stats: %s", exc)


def _should_drain_finalize_futures_synchronously(
    looper: "ModuleLooper",
    *,
    finalize_tasks,
) -> bool:
    """Decide whether one layer must finish finalization before the next begins.

    Paro layer/group optimization holds substantially more live CUDA state
    than the weight-only paths. Letting its finalizers overlap the next layer
    can visibly ratchet active VRAM upward from layer N to N+1, so Paro
    always drains per-layer finalizers synchronously.

    Any multi-accelerator quantization flow can overlap layer N finalizers with
    layer N+1 materialization/replay if we keep the default async drain. That
    saves some wall time, but it also broadens the lifetime of device-resident
    weights, activations, and packing state across layer boundaries. In
    practice, the overlap is not worth the allocator pressure risk, so
    multi-device runs drain per-layer finalizers synchronously.

    """
    if (
        looper.gptq_model.quantize_config.wait_for_submodule_finalizers
        or getattr(
            looper.gptq_model, "quantization_layer_boundary_checkpoint", None
        )
        is not None
    ):
        return True

    # W4A finalization creates the packed GPTQ module that post-init later
    # expands into its reusable hardware operand.  Do not overlap those
    # allocations with the next layer's Hessians and activation replay cache;
    # on unified-memory devices that overlap can exceed the process cgroup even
    # though either lifecycle phase fits on its own.
    if looper.gptq_model.quantize_config.activation_mode in {"w4afp8", "w4a_nvfp4"}:
        return True

    quant_devices = getattr(looper, "_quant_devices", None) or []
    active_accelerators = {
        (device.type, device.index)
        for device_like in quant_devices
        if (device := normalize_device_like(device_like)) is not None and device.type != "cpu"
    }
    if len(active_accelerators) > 1:
        return True
    return any(getattr(process, "heavy_finalize", False) for process, *_ in finalize_tasks)


def _should_empty_cache_after_sync_finalize(
    looper: "ModuleLooper",
    *,
    finalize_tasks,
) -> bool:
    """Release CUDA cache after memory-heavy synchronous finalization.

    Disk offload correctly moves finalized modules out of the live model path,
    but CUDA's allocator can still hold onto the just-freed pools across layer
    boundaries. That shows up as a steady nvidia-smi climb even though the
    previous layer no longer needs those weights on device. A cache release at
    the synchronous boundary keeps layer-scope memory flat without changing the
    quantization objective.

    W4A calibration also replays the complete calibration corpus after each
    layer. On unified-memory CUDA devices, retaining those released allocator
    blocks causes the process cgroup charge to ratchet upward once per layer.
    W4A therefore always releases the allocator cache at its already
    synchronous layer boundary.
    """
    if looper.gptq_model.quantize_config.activation_mode in {"w4afp8", "w4a_nvfp4"}:
        return True
    if not getattr(looper.gptq_model.quantize_config, "offload_to_disk", False):
        return False
    return any(getattr(process, "heavy_finalize", False) for process, *_ in finalize_tasks)


def _trim_host_heap_after_layer() -> None:
    """Return freed host pages to the OS at a layer boundary.

    AWQ's token-row feature packing and CPU pack path allocate many short-lived
    host buffers per layer. glibc keeps the freed pages in its arenas, so a
    large MoE AWQ run retains several GiB even after the packed model is gone
    (issue #4990). Trimming once per layer keeps the heap flat. The helper is a
    silent no-op where glibc ``malloc_trim`` is unavailable, so it cannot break
    quantization on musl/macOS/Windows.
    """

    trim_host_heap()


def _processor_needs_pristine_group_clone(processor) -> bool:
    """Whether grouped capture needs a dedicated pristine layer clone for this processor."""
    needs_clone = getattr(processor, "needs_pristine_layer_clone", None)
    if callable(needs_clone):
        return bool(needs_clone())
    uses_grouped_optimization = getattr(processor, "uses_grouped_optimization", None)
    return callable(uses_grouped_optimization) and bool(uses_grouped_optimization())


def _is_token_embedding_module(monitor: torch.nn.Module) -> bool:
    """Whether an endpoint gathers rows by token id instead of projecting floats.

    ``AUTO_NF12`` and other packed embedding storage wrap the table instead of
    subclassing ``nn.Embedding``, so check the table metadata as well.
    """

    if isinstance(monitor, torch.nn.Embedding):
        return True
    return getattr(monitor, "num_embeddings", None) is not None


def _collect_layer_forward_progress(
    looper: "ModuleLooper",
    *,
    processor,
    layer_inputs: List[List[torch.Tensor]],
) -> tuple[int, List[int], int]:
    """Compute replay progress metadata for a whole-layer lifecycle forward.

    Subset-driven replay normally reuses progress data that was already planned
    inside :class:`SubsetPlan`. When an entire layer is dynamically excluded,
    no subset plan exists, but the layer stage may still need one untouched
    forward pass so the next layer receives the correct activations.

    This helper mirrors the subset planner's batch/row normalization so the
    fallback layer replay uses the same progress accounting contract:
    - `batch_count`: number of cached calibration batches to replay
    - `forward_row_counts`: per-batch row counts for progress updates
    - `forward_total_rows`: normalized total rows shown by the replay progress
    """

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


def _collect_hook_skip_modules(planning_layer_modules: List[List[str]]) -> set[str]:
    """Collect module paths flagged as non-quantized in module-tree planning blocks."""

    skip_modules: set[str] = set()
    for block in planning_layer_modules:
        for module_name in block:
            if ":!" in module_name:
                path = module_name.split(":", 1)[0]
                if path:
                    skip_modules.add(path)
    return skip_modules


def _resolve_live_endpoint_module(
    looper: "ModuleLooper",
    *,
    is_input_embeddings: bool,
    is_output_embeddings: bool,
    is_lm_head: bool,
) -> Optional[torch.nn.Module]:
    """Return the endpoint module currently installed in the model tree.

    AUTO_NF12 and deferred dense-source materialization both replace the
    endpoint object itself rather than one of its children. A local reference
    captured before that swap points at a detached module that direct-state
    materialization can no longer resolve by identity.
    """

    gptq_model = looper.gptq_model
    if is_input_embeddings:
        return gptq_model.get_input_embeddings()
    if is_output_embeddings:
        return gptq_model.get_output_embeddings()
    if is_lm_head:
        return get_module(gptq_model.model, key=gptq_model.lm_head)
    return None


def _replay_layer_outputs(
    looper: "ModuleLooper",
    *,
    module: torch.nn.Module,
    processor,
    layer_inputs: List[List[torch.Tensor]],
    layer_input_kwargs: List[Dict[str, torch.Tensor]],
    position_ids: List[torch.Tensor],
    attention_masks: List[torch.Tensor],
    cur_layer_device: torch.device,
    is_lm_head_module: bool,
    shared_kv_cache_dict: Dict[Tuple[int, int], Any],
    layer_index: int,
    layer_descriptor: str,
    full,
    log,
    region_timer,
    replay_plan: Optional[SubsetPlan] = None,
    force_serial: Optional[bool] = None,
    consume_inputs: Optional[bool] = None,
) -> List[List[torch.Tensor]]:
    """Replay one layer forward to materialize outputs for the next layer.

    ``consume_inputs`` releases each cached batch as soon as its output exists.
    It defaults to the processor's ``forward.replay_after_process`` policy:
    that replay feeds ``receive_layer_inputs``, so it is the last reader of the
    activations. A replay into a separate pristine/clean cache must pass
    ``False`` because its inputs may alias the live layer cache.

    ``force_serial`` overrides data-parallel forward dispatch. Resume replay
    passes this: running several batches through torch's dynamo-instrumented
    eval-frame hook from multiple free-threading workers at once has been
    observed to livelock (every worker spins inside the frame-evaluation
    shim, 0% GPU util, no forward progress). Serial execution avoids the
    concurrent entry entirely; the cost is bounded to the handful of already-
    quantized layers being fast-forwarded, not the run's main quant loop.
    """

    if consume_inputs is None:
        consume_inputs = bool(
            getattr(getattr(processor, "forward", None), "replay_after_process", False)
        )

    if replay_plan is None:
        replay_batch_count, replay_row_counts, replay_total_rows = _collect_layer_forward_progress(
            looper,
            processor=processor,
            layer_inputs=layer_inputs,
        )
        replay_source = f"{layer_descriptor}:untouched"
        replay_modules = None
        replay_forward_device_map: Dict[str, torch.device] = {}
        replay_force_serial = False
        replay_preserve_module_devices = False
    else:
        replay_batch_count = replay_plan.batch_count
        replay_row_counts = replay_plan.forward_row_counts
        replay_total_rows = replay_plan.forward_total_rows
        replay_source = (
            f"{layer_descriptor}:subset"
            f"{replay_plan.subset_index + 1}/{replay_plan.subset_total}"
        )
        replay_modules = replay_plan.modules
        replay_forward_device_map = replay_plan.forward_device_map
        replay_force_serial = replay_plan.subset_forward_serial
        replay_preserve_module_devices = replay_plan.preserve_module_devices

    if force_serial is not None:
        replay_force_serial = bool(force_serial)

    replay_msg = (
        "Forward replay "
        f"(layer=`{layer_descriptor}`, batches={replay_batch_count}, rows={replay_total_rows})"
    )
    replay_pb = (
        log.pb(range(replay_total_rows))
           .manual()
           .set(show_left_steps=False)
    )
    replay_pb.title(replay_msg).subtitle(
        f"Forward replay Row 0/{replay_total_rows}"
    ).draw()

    # Replay runs the whole layer after the last subset's process() call, so
    # every projection packed in this layer must be back in dense form even
    # though only the final subset was prepared by its subset stage.
    prepare_layer_runtime_weights_for_forward(
        processors=getattr(looper, "processors", ()),
        full=full,
        fallback_device=cur_layer_device,
    )

    replay_prev_devices: Dict[str, torch.device] = {}
    if replay_modules is not None and replay_forward_device_map:
        replay_prev_devices = looper._apply_forward_device_overrides(
            replay_modules,
            replay_forward_device_map,
            fallback_modules=full,
        )

    replay_start = time.perf_counter()
    try:
        looper._current_subset = None
        layer_outputs = looper._run_forward_batches(
            module=module,
            processor=processor,
            layer_inputs=layer_inputs,
            layer_input_kwargs=layer_input_kwargs,
            position_ids=position_ids,
            attention_masks=attention_masks,
            cur_layer_device=cur_layer_device,
            is_lm_head_module=is_lm_head_module,
            shared_kv_cache_dict=shared_kv_cache_dict,
            layer_index=layer_index,
            need_outputs=True,
            reuse_kv=getattr(module, "reuse_kv", False),
            progress_pb=replay_pb,
            progress_title=replay_msg,
            progress_stage="Forward replay",
            progress_rows_per_batch=replay_row_counts,
            progress_total_rows=replay_total_rows,
            force_serial=replay_force_serial,
            preserve_module_devices=replay_preserve_module_devices,
            # Replay should emit next-layer activations under the model's native router.
            # And reduce the execution time of `forward()`.
            apply_moe_config=False,
            consume_inputs=consume_inputs,
        )
    finally:
        if (
            replay_modules is not None
            and replay_forward_device_map
            and (replay_plan is None or replay_plan.restore_forward_device_overrides)
        ):
            looper._restore_forward_device_overrides(
                replay_modules,
                replay_prev_devices,
                fallback_modules=full,
            )
        replay_pb.close()

    if region_timer is not None:
        region_timer.record(
            "post_quant_forward",
            time.perf_counter() - replay_start,
            source=replay_source,
        )

    return layer_outputs


def _capture_pristine_group_context(
    looper: "ModuleLooper",
    *,
    processor,
    module: torch.nn.Module,
    pristine_module: Optional[torch.nn.Module],
    subset_plans: List[SubsetPlan],
    layer_inputs: List[List[torch.Tensor]],
    layer_input_kwargs: List[Dict[str, torch.Tensor]],
    position_ids: List[torch.Tensor],
    attention_masks: List[torch.Tensor],
    cur_layer_device: torch.device,
    is_lm_head_module: bool,
    is_embeddings_module: bool = False,
    is_input_embeddings_module: bool = False,
    shared_kv_cache_dict: Dict[Tuple[int, int], Any],
    layer_index: int,
    layer_descriptor: str,
    full,
    log,
    region_timer,
    starts_branch: bool = False,
) -> None:
    """Capture clean grouped targets while the main layer cache keeps the noisy stream.

    Embedding endpoints are replayed with their own forward contract: the input
    embedding consumes token ids, and every endpoint (input, output, lm_head)
    rejects decoder-only kwargs such as ``position_ids``. The main subset replay
    already passes ``is_lm_head_module=True`` for those stages; the pristine
    replay has to follow the same convention or an ``AutoNF12Embedding`` raises
    ``TypeError`` before it can produce the clean target.
    """
    uses_grouped_optimization = getattr(processor, "uses_grouped_optimization", None)
    if not callable(uses_grouped_optimization) or not uses_grouped_optimization():
        return
    # A token-id embedding has no float activation block to differentiate, so
    # a grouped clean-target replay cannot produce statistics for it. The
    # input endpoint also starts the clean stream: its pristine output is
    # already the captured first-decoder-layer input. Leave both to the normal
    # (GPTQ) quantization path instead of forwarding decoder kwargs to a
    # module whose ``forward`` only accepts ids.
    if is_input_embeddings_module or (
        is_embeddings_module
        and not is_lm_head_module
        and _is_token_embedding_module(module)
    ):
        return
    clean_layer_inputs = layer_inputs
    resolve_clean_inputs = getattr(processor, "clean_group_layer_inputs", None)
    if callable(resolve_clean_inputs) and not starts_branch:
        clean_layer_inputs = resolve_clean_inputs(
            layer_index=layer_index,
            layer_inputs=layer_inputs,
        )
    if (
        (is_lm_head_module or is_embeddings_module)
        and clean_layer_inputs is not layer_inputs
    ):
        clean_layer_inputs = looper.gptq_model.lm_head_pre_quantize_generate_hook(
            [list(batch) for batch in clean_layer_inputs]
        )
    capture_pristine_layer_module = getattr(processor, "receive_pristine_layer_module", None)
    if subset_plans and callable(capture_pristine_layer_module):
        capture_pristine_layer_module(
            layer_index=layer_index,
            layer_module=pristine_module if pristine_module is not None else module,
        )

    pristine_replay_module = pristine_module if pristine_module is not None else module
    pristine_outputs = _replay_layer_outputs(
        looper,
        module=pristine_replay_module,
        processor=processor,
        layer_inputs=clean_layer_inputs,
        layer_input_kwargs=layer_input_kwargs,
        position_ids=position_ids,
        attention_masks=attention_masks,
        cur_layer_device=cur_layer_device,
        # Every embedding endpoint uses its own forward contract; only decoder
        # blocks accept the cached position ids and attention kwargs.
        is_lm_head_module=is_lm_head_module or is_embeddings_module,
        shared_kv_cache_dict=shared_kv_cache_dict,
        layer_index=layer_index,
        layer_descriptor=layer_descriptor,
        full=full,
        log=log,
        region_timer=region_timer,
        replay_plan=None,
        consume_inputs=False,
    )
    receive_clean_layer_inputs = getattr(processor, "receive_clean_layer_inputs", None)
    if callable(receive_clean_layer_inputs):
        receive_clean_layer_inputs(
            layer_index=layer_index,
            layer_inputs=pristine_outputs,
        )
    if subset_plans:
        processor.receive_layer_forward_context(
            layer_index=layer_index,
            layer_inputs=layer_inputs,
            layer_input_kwargs=layer_input_kwargs,
            layer_outputs=pristine_outputs,
            subset_index=None,
            subset_total=len(subset_plans),
            layer_module=module,
            position_ids=position_ids,
            attention_masks=attention_masks,
        )


def run_layer_stage(
    looper: 'ModuleLooper',
    *,
    layers: List[torch.nn.Module],
    layer_modules: List[List[str]],
    planning_layer_modules: List[List[str]],
    layer_names: Optional[List[str]],
    fallback,
    shared_kv_cache_dict: Dict[Tuple[int, int], Any],
    pb,
    layer_count: int,
    region_timer,
    finalize_progress_cls,
    start_layer_index: int = 0,
    embed_quant_mode: Optional[QuantizeEmbed] = None,
    embed_only: Optional[bool] = None,
    last_quantized_layer_index: object = _UNRESOLVED_LAYER_EXTENT,
    plan: Optional[LoopPlan] = None,
    cursor: int = 0,
    logger=None,
) -> None:
    """Execute the main per-layer quantization loop.

    When ``plan`` is supplied, its steps (from ``cursor``) are the authority
    for which units run and which step objects observers receive. Without a
    plan, the stage falls back to iterating the progress bar and recomputing
    the stopping layer, which keeps direct callers and older tests working.
    """
    if plan is not None and (type(cursor) is not int or not 0 <= cursor <= len(plan.steps)):
        raise ValueError("execution cursor is outside the plan")
    planned_steps = None if plan is None else plan.steps[cursor:]

    # Trailing layers whose tracked modules are all dynamically excluded never
    # need another forward or finalize pass, so the loop can stop once the
    # final eligible layer has been processed.
    if planned_steps is None and last_quantized_layer_index is _UNRESOLVED_LAYER_EXTENT:
        last_quantized_layer_index = find_last_quantized_layer_index(
            looper.gptq_model.quantize_config,
            layer_modules=layer_modules,
            layer_names=layer_names,
            layer_count=layer_count,
        )

    log = logger or setup_logger()
    durable_progress_logs = live_renderables_suppressed()
    hook_skip_modules = _collect_hook_skip_modules(planning_layer_modules)
    quant_input_embeddings = embed_quant_mode in (QuantizeEmbed.INPUT, QuantizeEmbed.BOTH)
    quant_output_embeddings = embed_quant_mode in (QuantizeEmbed.OUTPUT, QuantizeEmbed.BOTH)
    input_embeddings_name = getattr(looper, "input_embeddings_name", None)
    output_embeddings_name = getattr(looper, "output_embeddings_name", None)
    requant_endpoint_names = {
        name
        for enabled, name in (
            (quant_input_embeddings, input_embeddings_name),
            (quant_output_embeddings, output_embeddings_name),
        )
        if enabled and name
    }
    layer_index_offset = 1 if quant_input_embeddings else 0

    extensions = getattr(looper, "extensions", None)
    if planned_steps is None:
        execution_steps = ((layer_index, None) for layer_index in pb)
    else:
        execution_steps = (
            (
                _step_progress_index(
                    step,
                    layer_count=layer_count,
                    layer_index_offset=layer_index_offset,
                ),
                step,
            )
            for step in planned_steps
        )
    last_planned_step = planned_steps[-1] if planned_steps else None

    for progress_index, planned_step in execution_steps:
        layer_index = progress_index
        if planned_steps is not None:
            pb.current_iter_step = progress_index + 1
        elif layer_index < getattr(looper, "start_step", 0):
            continue
        boundary_futures = []
        # Iterate over every transformer layer (plus lm_head when enabled) as
        # progress-bar controlled units of work.
        if looper._check_loop_stop():
            break
        is_input_embeddings_module = quant_input_embeddings and progress_index == 0
        model_layer_index = progress_index - layer_index_offset
        is_output_embeddings_module = quant_output_embeddings and model_layer_index >= layer_count
        is_lm_head_module = (
            not is_output_embeddings_module
            and looper.gptq_model.quantize_config.lm_head
            and model_layer_index >= layer_count
        )
        is_embeddings_module = (
            is_input_embeddings_module or is_output_embeddings_module or is_lm_head_module
        )
        layer_boundary_checkpoint = getattr(
            looper.gptq_model,
            "quantization_layer_boundary_checkpoint",
            None,
        )

        if not is_embeddings_module and model_layer_index < start_layer_index:
            if durable_progress_logs:
                log.info(
                    "StageLayer: restored layer=%s from durable boundary index",
                    model_layer_index,
                )
            continue

        if (
            planned_steps is None
            and embed_quant_mode is None
            and not is_embeddings_module
            and last_quantized_layer_index is not None
            and model_layer_index > last_quantized_layer_index
        ):
            # The remaining layers are fully skipped by dynamic config, so
            # avoid entering another layer-level quantization cycle.
            log.debug(
                "StageLayer: early stop at layer=%s, last_quantized_layer=%s",
                model_layer_index,
                last_quantized_layer_index,
            )
            pb.close()
            break

        catchup_processor = None
        is_catchup_layer = False
        if not is_embeddings_module and layer_boundary_checkpoint is not None:
            catchup_query = getattr(
                layer_boundary_checkpoint, "is_catchup_layer", None
            )
            is_catchup_layer = callable(catchup_query) and bool(
                catchup_query(model_layer_index)
            )
            if is_catchup_layer:
                prepare_catchup = getattr(
                    layer_boundary_checkpoint, "prepare_catchup_layer", None
                )
                if not callable(prepare_catchup):
                    raise TypeError(
                        "quantization layer-boundary catch-up has no "
                        "prepare_catchup_layer() method"
                    )
                catchup_processor = prepare_catchup(
                    model=looper.gptq_model,
                    processors=looper.processors,
                    layer_index=model_layer_index,
                )

        if is_input_embeddings_module:
            layer_title = "Quantizing input embeddings"
            module = looper.gptq_model.get_input_embeddings()
            pristine_group_module = None
            layer_name = ""
        elif is_output_embeddings_module:
            layer_title = "Quantizing output embeddings"
            module = looper.gptq_model.get_output_embeddings()
            pristine_group_module = None
            layer_name = ""
        elif is_lm_head_module:
            layer_title = "Quantizing lm_head"
            module = get_module(looper.gptq_model.model, key=looper.gptq_model.lm_head)
            pristine_group_module = None
            layer_name = ""
        else:
            layer_index = model_layer_index
            layer_title = f"Quantizing layer {layer_index} of {layer_count - 1}"
            module = layers[layer_index]
            pristine_group_module = None
            layer_name = get_layer_name(layer_names, layer_index)

        layer_hook_skip_modules = hook_skip_modules
        branch_planning_modules = looper.layer_modules_for_prefix(layer_name, planning=True)
        if branch_planning_modules is not None:
            layer_hook_skip_modules = _collect_hook_skip_modules(branch_planning_modules)

        pb.title(layer_title).subtitle("").draw()
        if durable_progress_logs:
            log.info(
                "StageLayer: start layer=%s/%s title=`%s`",
                layer_index if not is_embeddings_module else layer_title.replace("Quantizing ", ""),
                layer_count - 1 if not is_embeddings_module else layer_title.replace("Quantizing ", ""),
                layer_title,
            )
        # Emit diagnostics even when live progress logs are disabled.
        _log_cuda_memory_diagnostics(log, layer_index if not is_lm_head_module else "lm_head")

        should_quantize_layer = getattr(looper.gptq_model, "should_quantize_layer", None)
        if callable(should_quantize_layer) and not should_quantize_layer(
            module,
            layer_name,
            layer_index,
            looper.gptq_model.quantize_config,
        ):
            # Excluded layers have no bundles and remain skipped on resume.
            continue

        # Capture the layer's pre-stage home before any stage code can move
        # it. If the run is cancelled or fails mid-layer, the looper restores
        # this placement instead of leaving the layer pinned on the compute
        # device (issue #4546).
        inflight_home = get_device(module)
        if getattr(inflight_home, "type", None) == "meta":
            inflight_home = CPU
        # ``pre_quantize`` moves a CPU layer to the quantize device itself, so
        # track the current object before that call as well as after it.
        looper._track_inflight_layer(module, inflight_home)

        module = looper.gptq_model.pre_quantize(
            module, module_path=layer_name or None
        )
        looper._track_inflight_layer(module, inflight_home)

        embedding_module_name = None
        if is_input_embeddings_module:
            embedding_module_name = looper.gptq_model.get_input_embeddings_name()
            layer_descriptor = embedding_module_name
        elif is_output_embeddings_module:
            embedding_module_name = looper.gptq_model.get_output_embeddings_name()
            layer_descriptor = embedding_module_name
        elif is_lm_head_module:
            layer_descriptor = looper.gptq_model.lm_head
        else:
            model_type = looper.gptq_model.model.config.model_type
            if model_type in MODULE_CONVERTER_MAP:
                converter = MODULE_CONVERTER_MAP[model_type]
                module = converter(module, looper.gptq_model.model.config)
                looper._track_inflight_layer(module, inflight_home)

            needs_group_pristine = any(
                callable(getattr(processor, "uses_grouped_optimization", None)) and processor.uses_grouped_optimization()
                for processor in looper.processors
            )
            needs_pristine_group_clone = any(
                _processor_needs_pristine_group_clone(processor)
                for processor in looper.processors
            )
            if needs_group_pristine:
                pristine_group_module = copy.deepcopy(module) if needs_pristine_group_clone else None

            if is_catchup_layer:
                # Restored routed experts are already packed and therefore do
                # not appear in ``find_modules``.  Every remaining supported
                # leaf is native source state (attention, router, shared
                # expert, and so on) and must traverse the active FP8 decoder
                # before this layer can be replayed.
                catchup_layer_descriptor = layer_name or str(layer_index)
                for relative_name, native_module in find_modules(module).items():
                    full_name = (
                        f"{catchup_layer_descriptor}.{relative_name}"
                        if relative_name
                        else catchup_layer_descriptor
                    )
                    named_native = NamedModule(
                        native_module,
                        name=relative_name,
                        full_name=full_name,
                        layer_index=layer_index,
                    )
                    prepared_native = looper._prepare_named_module_for_forward(
                        named_module=named_native,
                        fallback_device=normalize_device_like(
                            looper.gptq_model.quantize_config.device
                        )
                        or CPU,
                    )
                    if not relative_name and prepared_native is not module:
                        module = prepared_native
                        looper._track_inflight_layer(module, inflight_home)

            replace_module_with_hooked_legacy(
                module,
                quant_lm_head=looper.gptq_model.quantize_config.lm_head,
                skip_module_paths=layer_hook_skip_modules,
            )

            layers[layer_index] = module

            if layer_name:
                layer_descriptor = layer_name
            else:
                layer_descriptor = str(layer_index)

        materialize_model(module)

        cur_layer_device = get_device(module)
        if getattr(cur_layer_device, "type", None) == "meta":
            # Lazy shell layers can stay meta until a later subset stage materializes them.
            cur_layer_device = normalize_device_like(looper.gptq_model.quantize_config.device) or CPU
        full = find_modules(
            module,
            name=embedding_module_name or (looper.gptq_model.lm_head if is_lm_head_module else ""),
        )

        if is_catchup_layer:
            # A legacy run can already have every projection in this layer
            # durably packed even though it predates activation boundaries.
            # Restore those exact checkpoint tensors, forward the packed layer
            # once, and promote the resulting activation boundary.  Rebuilding
            # Hessians here would be both wasteful and numerically unsafe.
            processor = catchup_processor
            processor.log_call_count = 0
            processor.collect_memory_info(layer_index)
            cache = processor.inputs_cache
            branch_caches = getattr(cache, "branch_first_layer_inputs", None)
            branch_cache, starts_branch = _branch_replay_cache(
                branch_caches, model_layer_index
            )
            if branch_cache is not None:
                # A catch-up replay of a later branch layer continues from the
                # restored boundary; only the branch's first layer restarts
                # from the captured inputs.  Every layer still takes its own
                # branch's masks, positions and replay kwargs.
                layer_inputs = (
                    branch_cache.layer_inputs if starts_branch else cache.layer_inputs
                )
                layer_input_kwargs = branch_cache.layer_input_kwargs
                position_ids = branch_cache.position_ids
                attention_masks = branch_cache.attention_masks
            else:
                layer_inputs = cache.layer_inputs
                layer_input_kwargs = cache.layer_input_kwargs
                position_ids = cache.position_ids
                attention_masks = cache.attention_masks
            looper._prepare_layer_direct_state_for_forward(
                module,
                cur_layer_device,
                projection_modules=full,
                module_path=layer_descriptor,
            )
            # Recovery must use the same forward topology as the original
            # capture.  In particular, DeepSeek's router can make different
            # low-bit decisions when a batch that was originally split over
            # two GPUs is replayed serially on one GPU.  Let ForwardExecutor
            # honor the run's immutable auto-forward-data-parallel policy.
            layer_outputs = _replay_layer_outputs(
                looper,
                module=module,
                processor=processor,
                layer_inputs=layer_inputs,
                layer_input_kwargs=layer_input_kwargs,
                position_ids=position_ids,
                attention_masks=attention_masks,
                cur_layer_device=cur_layer_device,
                is_lm_head_module=False,
                shared_kv_cache_dict=shared_kv_cache_dict,
                layer_index=layer_index,
                layer_descriptor=layer_descriptor,
                full=full,
                log=log,
                region_timer=region_timer,
                replay_plan=None,
                force_serial=False,
            )
            if not layer_outputs:
                raise RuntimeError(
                    f"packed catch-up produced no output for layer {layer_index}"
                )

            output_requirement = getattr(
                looper.gptq_model, "quantization_layer_output_required", None
            )
            if callable(output_requirement) and output_requirement(
                layer_index=layer_index,
                layer_name=layer_name,
                layer_count=layer_count,
            ):
                output_receiver = getattr(
                    looper.gptq_model,
                    "receive_quantization_layer_outputs",
                    None,
                )
                if not callable(output_receiver):
                    raise RuntimeError(
                        "model requested quantization layer outputs without a receiver"
                    )
                output_receiver(
                    layer_index=layer_index,
                    layer_name=layer_name,
                    layer_outputs=layer_outputs,
                    layer_input_kwargs=layer_input_kwargs,
                    position_ids=position_ids,
                    attention_masks=attention_masks,
                )

            # Native source state was materialized only to execute this one
            # recovery forward.  Rehome the complete materialized layer before
            # packed leaves become disk-backed META shells again.  The generic
            # ``post_quantize`` path is intentionally skipped: it is for float
            # layers and rejects valid disk-offloaded EXL3 buffers.
            module.to(device=CPU)
            finalize_catchup = getattr(
                layer_boundary_checkpoint, "finalize_catchup_layer", None
            )
            if not callable(finalize_catchup):
                raise TypeError(
                    "quantization layer-boundary catch-up has no "
                    "finalize_catchup_layer() method"
                )
            finalize_catchup(
                model=looper.gptq_model,
                processor=processor,
                layer_index=layer_index,
            )
            layers[layer_index] = module
            processor.clear_cache_data()
            processor.receive_layer_inputs(layer_outputs)
            torch_sync()
            looper._emit_layer_complete(
                layer_idx=layer_index,
                submodule_finalized=False,
                raise_in_place=True,
            )
            looper._emit_layer_complete(
                layer_idx=layer_index,
                submodule_finalized=True,
                raise_in_place=True,
            )
            commit_boundary = getattr(
                layer_boundary_checkpoint, "commit_layer", None
            )
            if not callable(commit_boundary):
                raise TypeError(
                    "quantization layer-boundary checkpoint has no commit_layer() method"
                )
            commit_boundary(
                model=looper.gptq_model,
                processor=processor,
                layer_index=layer_index,
                layer_name=layer_descriptor,
            )
            looper._clear_inflight_layer()
            if durable_progress_logs:
                log.info(
                    "StageLayer: packed catch-up boundary committed for layer=%s",
                    layer_index,
                )
            continue

        # ``ModuleLooper`` publishes the fusion plan; a duck-typed looper has
        # none, so every processor keeps its own stage exactly as before
        # processor fusion existed.
        execution_stages = getattr(looper, "execution_stages", None)
        if execution_stages is None:
            execution_stages = tuple(
                ExecutionStage(processor=processor) for processor in looper.processors
            )
        for p_index, stage in enumerate(execution_stages):
            processor = stage.processor
            inline_processors = stage.inline
            if looper.gptq_model.quantize_config.activation_mode in {"w4afp8", "w4a_nvfp4"}:
                from ..nn_modules.qlinear.w4a_llama_replay import set_w4a_replay_enabled

                set_w4a_replay_enabled(module, not getattr(processor, "native_capture", False))
            # Each processor contributes a quantization phase; walk them in
            # order so their caches and side effects line up with the pipeline.
            processor.log_call_count = 0  # reset
            processor.collect_memory_info(layer_index)
            # Read the replay policy once per processor so the layer stage uses
            # one forward config instead of a group of unrelated flags.
            forward = processor.forward

            branch_caches = getattr(
                processor.inputs_cache, "branch_first_layer_inputs", None
            )
            branch_cache, starts_branch = (
                _branch_replay_cache(branch_caches, model_layer_index)
                if not is_embeddings_module and not is_lm_head_module
                else (None, False)
            )
            if branch_cache is not None:
                # A concurrent module-tree branch owns every one of its layers.
                # Only its first layer restarts from the captured inputs
                # instead of the previous branch's final hidden state; later
                # layers consume the previous layer's output but must keep
                # replaying with this branch's masks, positions and kwargs.
                layer_inputs = (
                    branch_cache.layer_inputs
                    if starts_branch
                    else processor.inputs_cache.layer_inputs
                )
                layer_input_kwargs = branch_cache.layer_input_kwargs
                position_ids = branch_cache.position_ids
                attention_masks = branch_cache.attention_masks
            else:
                if is_input_embeddings_module:
                    layer_inputs = processor.inputs_cache.src_inputs
                else:
                    layer_inputs = processor.inputs_cache.layer_inputs
                layer_input_kwargs = processor.inputs_cache.layer_input_kwargs
                position_ids = processor.inputs_cache.position_ids
                attention_masks = processor.inputs_cache.attention_masks
            input_lifetime_diagnostic = getattr(
                layer_inputs, "lifetime_diagnostic", None
            )
            if not callable(input_lifetime_diagnostic):
                input_lifetime_diagnostic = TensorLifetimeDiagnostic(
                    layer_inputs
                ).lifetime_diagnostic
            if (is_output_embeddings_module or is_lm_head_module) and layer_inputs:
                layer_inputs = looper.gptq_model.lm_head_pre_quantize_generate_hook(layer_inputs)
            output_requirement = getattr(
                looper.gptq_model, "quantization_layer_output_required", None
            )
            model_output_required = (
                not is_lm_head_module
                and p_index == len(execution_stages) - 1
                and callable(output_requirement)
                and output_requirement(
                    layer_index=layer_index,
                    layer_name=layer_name,
                    layer_count=layer_count,
                )
            )
            boundary_output_required = (
                not is_lm_head_module
                and p_index == len(execution_stages) - 1
                and layer_boundary_checkpoint is not None
            )
            output_required = model_output_required or boundary_output_required

            processed_subset: Dict[str, NamedModule] = {}
            last_subset_plan: Optional[SubsetPlan] = None
            previous_subset_processed: Optional[Dict[str, NamedModule]] = None

            # Freeze all subset-level execution decisions before the processor
            # starts running this layer. The rest of the layer stage can then
            # iterate plans instead of repeatedly re-deriving replay, batching,
            # and device-routing state inside the execution loop.
            if embed_quant_mode is not None and embed_only is not False and not is_embeddings_module:
                # Module-replacement operations replay loaded decoder blocks only
                # to propagate calibration activations to the output endpoint.
                subset_plans = []
            else:
                subset_plans = build_layer_subset_plans(
                    looper,
                    processor=processor,
                    inline_processors=inline_processors,
                    module=module,
                    layer_modules=layer_modules,
                    planning_layer_modules=planning_layer_modules,
                    layer_inputs=layer_inputs,
                    full=full,
                    is_lm_head_module=is_lm_head_module,
                    layer_index=layer_index,
                    layers_prefix=layer_name,
                    fallback=fallback,
                    embedding_module_name=embedding_module_name,
                )
            if is_embeddings_module:
                # Subset planning may have swapped the live endpoint (input
                # embedding, output embedding, or lm_head) for the
                # auto-dtype-cast forward wrapper. That replacement swaps the
                # module object itself rather than one of its children, so the
                # local `module` still points at the detached dense source.
                # Re-read the endpoint from the model tree: direct-state
                # materialization resolves modules by identity inside that
                # tree and cannot find the replaced object
                # (`utils/structure.py:542`).
                live_endpoint = _resolve_live_endpoint_module(
                    looper,
                    is_input_embeddings=is_input_embeddings_module,
                    is_output_embeddings=is_output_embeddings_module,
                    is_lm_head=is_lm_head_module,
                )
                if live_endpoint is not None and live_endpoint is not module:
                    module = live_endpoint
                    looper._track_inflight_layer(module, inflight_home)
                    if is_lm_head_module:
                        full = find_modules(module, name=looper.gptq_model.lm_head)
                    cur_layer_device = get_device(module)
                    if getattr(cur_layer_device, "type", None) == "meta":
                        cur_layer_device = normalize_device_like(
                            looper.gptq_model.quantize_config.device
                        ) or CPU
            if durable_progress_logs:
                log.info(
                    "StageLayer: layer=%s processor=%s begin subsets=%s",
                    layer_index if not is_lm_head_module else "lm_head",
                    processor.name(),
                    len(subset_plans),
                )

            _capture_pristine_group_context(
                looper,
                processor=processor,
                module=module,
                pristine_module=pristine_group_module,
                subset_plans=subset_plans,
                layer_inputs=layer_inputs,
                layer_input_kwargs=layer_input_kwargs,
                position_ids=position_ids,
                attention_masks=attention_masks,
                cur_layer_device=cur_layer_device,
                is_lm_head_module=is_lm_head_module,
                is_embeddings_module=is_embeddings_module,
                is_input_embeddings_module=is_input_embeddings_module,
                shared_kv_cache_dict=shared_kv_cache_dict,
                layer_index=layer_index,
                layer_descriptor=layer_descriptor,
                full=full,
                log=log,
                region_timer=region_timer,
                starts_branch=starts_branch,
            )
            pristine_group_module = None

            is_last_module = (
                planned_step is last_planned_step
                if planned_step is not None
                else progress_index == len(pb) - 1
            )
            for subset_plan in subset_plans:
                # Process the layer in smaller subsets so attention groups or
                # MoE experts can be quantized independently within a layer.
                if DEBUG_ON and log.isEnabledFor(logging.DEBUG):
                    if getattr(processor, "uses_awq_layer_modules", False):
                        log.debug(
                            "StageLayer[%s]: layer=%s subset=%s/%s size=%s names=%s",
                            processor.name(),
                            layer_index,
                            subset_plan.subset_index + 1,
                            subset_plan.subset_total,
                            len(subset_plan.modules),
                            list(subset_plan.modules.keys())[:5],
                        )
                    else:
                        log.debug(
                            "StageLayer: layer=%s subset=%s/%s processor=%s size=%s names=%s",
                            layer_index,
                            subset_plan.subset_index + 1,
                            subset_plan.subset_total,
                            processor.name(),
                            len(subset_plan.modules),
                            list(subset_plan.modules.keys())[:8],
                        )
                subset_result = run_subset_stage(
                    looper=looper,
                    plan=subset_plan,
                    processor=processor,
                    inline_processors=inline_processors,
                    module=module,
                    layer_inputs=layer_inputs,
                    layer_input_kwargs=layer_input_kwargs,
                    position_ids=position_ids,
                    attention_masks=attention_masks,
                    cur_layer_device=cur_layer_device,
                    is_lm_head_module=is_embeddings_module,
                    layer_descriptor=layer_descriptor,
                    layer_title=layer_title,
                    layer_index=layer_index,
                    full=full,
                    fallback=fallback,
                    shared_kv_cache_dict=shared_kv_cache_dict,
                    pb=pb,
                    log=log,
                    region_timer=region_timer,
                    previous_processed_subset=previous_subset_processed,
                    subset_event_cb=looper._subset_event_dispatch,
                )

                layer_inputs = subset_result.layer_inputs
                processed_subset.update(subset_result.processed_subset)
                previous_subset_processed = subset_result.processed_subset
                if subset_result.plan is not None:
                    # The most recent subset plan defines the replay contract
                    # for the outputs that flow into the next layer.
                    last_subset_plan = subset_result.plan
                # Do not retain the result wrapper across decoder iterations.
                # Its layer_inputs member otherwise keeps the previous
                # activation generation alive until the next layer finishes
                # its first complete subset. The extracted local owns the
                # inputs for exactly as long as this layer still needs them.
                del subset_result
                if durable_progress_logs:
                    log.info(
                        "StageLayer: layer=%s processor=%s subset=%s/%s complete modules=%s",
                        layer_index if not is_lm_head_module else "lm_head",
                        processor.name(),
                        subset_plan.subset_index + 1,
                        subset_plan.subset_total,
                        len(subset_plan.modules),
                    )

            layer_outputs: List[List[torch.Tensor]] = []
            replay_plan = last_subset_plan

            if is_embeddings_module:
                # Quantization replaces the endpoint object a second time when
                # the deferred dense source is materialized for the quantizer
                # (`shell_module_materialize(role="quant_source")`). Re-read
                # the live endpoint before replay: the detached AUTO_NF12
                # wrapper has had its packed buffers released, so forwarding
                # it would either fail or run on empty storage.
                live_endpoint = _resolve_live_endpoint_module(
                    looper,
                    is_input_embeddings=is_input_embeddings_module,
                    is_output_embeddings=is_output_embeddings_module,
                    is_lm_head=is_lm_head_module,
                )
                if live_endpoint is not None and live_endpoint is not module:
                    module = live_endpoint
                    looper._track_inflight_layer(module, inflight_home)
                    cur_layer_device = get_device(module)
                    if getattr(cur_layer_device, "type", None) == "meta":
                        cur_layer_device = normalize_device_like(
                            looper.gptq_model.quantize_config.device
                        ) or CPU

            # A processor may need one layer-wide decision after all individual
            # modules have finished but before the only authoritative replay.
            # Inline EXL3 mixed-bitrate selection uses this boundary to replace
            # its highest-risk base-tier projections with the adjacent higher
            # tier before activations propagate into the next decoder layer.
            prepare_layer_replay = getattr(processor, "prepare_layer_replay", None)
            if callable(prepare_layer_replay):
                prepare_layer_replay(
                    model=looper.gptq_model,
                    layer_module=module,
                    layer_index=layer_index,
                    layer_count=layer_count,
                    processed_modules=processed_subset,
                    is_lm_head_module=is_lm_head_module,
                )

            # When dynamic exclusions remove every tracked module from a layer,
            # no subset stage runs, so nothing materializes that layer's
            # outputs. Processors that enable post-process forward replay
            # (`forward.replay_after_process`) still need one forward of the untouched
            # layer so the next layer receives the correct activations.
            replay_skipped_layer = (
                not is_last_module
                and not subset_plans
                and forward.required
                and forward.replay_after_process
            )

            if replay_skipped_layer:
                # A checkpoint-backed lazy layer normally materializes its
                # direct state and projections while executing a subset. A
                # fully excluded layer has no subset, but its untouched native
                # forward is still required to advance calibration inputs.
                # Restore every supported projection through the decoder-aware
                # forward role before ForwardExecutor tries to replicate it.
                looper._prepare_layer_direct_state_for_forward(
                    module,
                    cur_layer_device,
                    projection_modules=full,
                    module_path=layer_descriptor,
                )
                for relative_name, native_module in full.items():
                    if isinstance(native_module, NamedModule):
                        named_native = native_module
                    else:
                        full_name = (
                            f"{layer_descriptor}.{relative_name}"
                            if relative_name
                            else layer_descriptor
                        )
                        named_native = NamedModule(
                            native_module,
                            name=relative_name,
                            full_name=full_name,
                            layer_index=layer_index,
                        )
                    # This replay only exists to advance calibration inputs past
                    # an excluded layer, so its projections must stay in their
                    # native dense form. A fully excluded layer never reaches
                    # the `quant_source` role that restores a packed AUTO_NF12
                    # source, so casting here would leave `nf12_*` buffers in
                    # the model tree and serialize them in place of `weight`.
                    named_native.state["auto_dtype_cast_forward_disabled"] = True
                    prepared_native = looper._prepare_named_module_for_forward(
                        named_module=named_native,
                        fallback_device=cur_layer_device,
                    )
                    if not relative_name and prepared_native is not module:
                        module = prepared_native

            # Some processors consume outputs only after `process()` updates the
            # current layer. In that case, replay the layer once using the
            # metadata already computed by the final subset plan.
            replay_after_process = (
                replay_plan is not None
                and replay_plan.replay_after_process
                and (not is_last_module or output_required)
            )

            replay_for_output_consumer = (
                output_required
                and not replay_after_process
                and forward.required
            )

            if replay_skipped_layer or replay_after_process or replay_for_output_consumer:
                # Pass `replay_plan` through unconditionally: the helper uses
                # subset metadata when available and falls back to generic
                # untouched-layer replay when it is `None`.
                layer_outputs = _replay_layer_outputs(
                    looper,
                    module=module,
                    processor=processor,
                    layer_inputs=layer_inputs,
                    layer_input_kwargs=layer_input_kwargs,
                    position_ids=position_ids,
                    attention_masks=attention_masks,
                    cur_layer_device=cur_layer_device,
                    is_lm_head_module=is_embeddings_module,
                    shared_kv_cache_dict=shared_kv_cache_dict,
                    layer_index=layer_index,
                    layer_descriptor=layer_descriptor,
                    full=full,
                    log=log,
                    region_timer=region_timer,
                    replay_plan=replay_plan,
                )

            if model_output_required:
                if not layer_outputs:
                    raise RuntimeError(
                        "model-specific quantization layer output consumer received "
                        f"no replay output for layer {layer_index} ({layer_name})"
                    )
                output_receiver = getattr(
                    looper.gptq_model, "receive_quantization_layer_outputs", None
                )
                if not callable(output_receiver):
                    raise RuntimeError(
                        "model requested quantization layer outputs without a receiver"
                    )
                output_receiver(
                    layer_index=layer_index,
                    layer_name=layer_name,
                    layer_outputs=layer_outputs,
                    layer_input_kwargs=layer_input_kwargs,
                    position_ids=position_ids,
                    attention_masks=attention_masks,
                )

            # Finalize module after last stage
            if p_index == len(execution_stages) - 1:
                torch_sync()

                prepare_layer_post_quantize = getattr(
                    processor, "prepare_layer_post_quantize", None
                )
                if callable(prepare_layer_post_quantize):
                    prepare_layer_post_quantize(
                        model=looper.gptq_model,
                        layer_module=module,
                        layer_index=layer_index,
                        processed_modules=processed_subset,
                        is_lm_head_module=is_embeddings_module,
                    )

                if is_embeddings_module:
                    looper.gptq_model.post_quantize(module)
                else:
                    layers[layer_index] = looper.gptq_model.post_quantize(module)
                # The success path has returned the layer to CPU; a later
                # unrelated failure must not try to restore it again.
                looper._clear_inflight_layer()

                for finalized in processed_subset.values():
                    # Reset finalized modules to CPU to guarantee deterministic
                    # ownership before the next processor touches the layer.
                    if isinstance(finalized, NamedModule):
                        setattr(finalized, "target_device", CPU)
                        inner_module = getattr(finalized, "module", None)
                    else:
                        inner_module = finalized

                    if inner_module is not None and hasattr(inner_module, "target_device"):
                        setattr(inner_module, "target_device", CPU)

                if region_timer is not None:
                    region_timer.flush()

            if forward.replay_after_process:
                processor.clear_cache_data()
                processor.receive_layer_inputs(layer_outputs)
                layer_inputs = processor.inputs_cache.layer_inputs
                pb.title(layer_title).subtitle("").draw()

            if p_index == len(execution_stages) - 1:
                torch_sync()

                # Gather finalize tasks (can offload to disk); run them via the pool
                finalize_tasks = []

                for reverse_p in reversed(looper.processors):
                    # Collect finalize tasks in reverse to mirror the processor
                    # execution order and honor downstream dependencies.
                    for module in processed_subset.values():
                        actual_module = module.module if isinstance(module, NamedModule) else module

                        get_device_new(
                            actual_module,
                            recursive=True,
                            assert_mode=True,
                            expected=CPU,
                        )
                        with looper._quant_device_lock:
                            key = getattr(module, "full_name", getattr(module, "name", None))
                            if key is not None:
                                looper._module_device_map[key] = CPU

                        target_dev = CPU
                        module_label = getattr(module, "full_name", getattr(module, "name", ""))
                        layer_idx = getattr(module, "layer_index", None)
                        finalize_tasks.append((reverse_p, module, module_label, target_dev, layer_idx))

                finalize_count = len(finalize_tasks)
                finalize_futures = []
                finalize_pb = log.pb(range(finalize_count)).manual().set(show_left_steps=False)

                @torch.inference_mode()
                def _finalize_on_worker(process, module, idx, total, module_label, layer_idx):
                    """Runs processor finalization and optional disk offload for one module."""

                    resolved_label = module_label or getattr(module, "full_name", getattr(module, "name", ""))
                    start = time.perf_counter() if region_timer is not None else None
                    try:
                        with log_time_block(
                            "submodule_finalize",
                            logger=log,
                            module_name=resolved_label,
                        ):
                            process.submodule_finalize(module, looper.gptq_model)

                        # Disk offload (lifecycle TODO note preserved)
                        if getattr(process, "offloads_finalized_modules", False):
                            quant_config = getattr(looper.gptq_model, "quantize_config", None)
                            if quant_config and getattr(quant_config, "offload_to_disk", False):
                                offload_path = getattr(quant_config, "offload_to_disk_path", None)
                                if offload_path:
                                    module_full_name = getattr(module, "full_name", None)
                                    if module_full_name not in requant_endpoint_names:
                                        target_module = (
                                            looper.gptq_model.model.get_submodule(module_full_name)
                                            if module_full_name
                                            else module
                                        )
                                        offload_start = time.perf_counter() if region_timer is not None else None
                                        with log_time_block(
                                            "disk_offload",
                                            logger=log,
                                            module_name=resolved_label,
                                        ):
                                            offload_to_disk(
                                                model=looper.gptq_model.model,
                                                module=target_module,
                                                module_name=module_full_name,
                                                disk_path=offload_path,
                                                # The on-disk bundle is the only record a
                                                # resumed run can restore from, so never
                                                # skip it for small modules.
                                                force=True,
                                            )
                                        if region_timer is not None and offload_start is not None:
                                            region_timer.record(
                                                "submodule_finalize_offload",
                                                time.perf_counter() - offload_start,
                                                source=resolved_label,
                                            )
                                else:
                                    log.warning(
                                        "Skipping disk offload for %s: no offload path configured",
                                        module_label,
                                    )
                    finally:
                        if region_timer is not None and start is not None:
                            region_timer.record(
                                "submodule_finalize",
                                time.perf_counter() - start,
                                source=resolved_label,
                            )
                    process_name = process.name() if process is not None else "<processor>"
                    return finalize_progress_cls(module_label, process_name, layer_idx)

                    # pb.subtitle(
                    #     f"{process.name()}: layer:{layer_idx} Finalized {idx}/{total} {module_label}"
                    # ).draw()

                for index, (process, module, module_label, target_dev, layer_idx) in enumerate(finalize_tasks, start=1):
                    # Schedule finalize work on the device thread pool so CPU
                    # bound tasks do not stall the main orchestration loop.
                    future = DEVICE_THREAD_POOL.submit(
                        target_dev,
                        _finalize_on_worker,
                        process,
                        module,
                        index,
                        finalize_count,
                        module_label,
                        layer_idx,
                    )
                    finalize_futures.append((future, index, module_label, process, layer_idx))
                    boundary_futures.append(future)

                finalize_futures_snapshot = list(finalize_futures)

                looper._emit_layer_complete(
                    layer_idx=layer_index,
                    submodule_finalized=False,
                    raise_in_place=True,
                )

                # A layer is only a durable resume point when every finalize
                # task completed. The async branch has no checkpoint (see
                # ``_should_drain_finalize_futures_synchronously``), so it
                # cannot gate a boundary commit here.
                finalize_ok = True

                if finalize_futures_snapshot:
                    known_layers = sorted(
                        {
                            layer_idx
                            for _, _, _, _, layer_idx in finalize_futures_snapshot
                            if layer_idx is not None
                        }
                    )
                    includes_unknown = any(
                        layer_idx is None
                        for _, _, _, _, layer_idx in finalize_futures_snapshot
                    )

                    layer_heading = "Layer ?"
                    if known_layers:
                        sample_layers = ", ".join(str(idx) for idx in known_layers[:3])
                        if len(known_layers) > 3:
                            sample_layers += ", …"
                        suffix = ", ?" if includes_unknown else ""
                        prefix = "Layer" if len(known_layers) == 1 else "Layers"
                        layer_heading = f"{prefix} {sample_layers}{suffix}"
                    elif includes_unknown:
                        layer_heading = "Layer ?"

                    finalize_pb.title(
                        f"{layer_heading} Submodule finalize 0/{finalize_count}"
                    ).subtitle("Waiting for completions...").draw()

                def _drain_finalize_futures(
                    futures,
                    finalize_pb_local,
                    finalize_count_local,
                    layer_idx_for_callback,
                ):
                    """Consumes finalize futures, updating progress and surfacing errors.

                    Returns True only if every future completed successfully —
                    callers must not treat the layer as a durable resume point
                    otherwise (a failed future means some module was never
                    packed/offloaded even though the loop-stop is deferred).
                    """

                    completed_local = 0
                    try:
                        for future in as_completed(futures):
                            # Drain futures as they complete to surface errors
                            # quickly and keep the progress bar in sync.
                            try:
                                result = future.result()
                            except BaseException as exc:
                                log.exception("Submodule finalize task raised an exception")
                                looper._request_loop_stop(exc)
                                return False

                            if isinstance(result, finalize_progress_cls):
                                module_label = result.module_label
                                process_name = result.process_name
                                layer_idx = result.layer_idx
                            elif isinstance(result, tuple) and len(result) == 3:
                                module_label, process_name, layer_idx = result
                            else:
                                module_label = None
                                process_name = "<processor>"
                                layer_idx = None

                            layer_label = f"Layer {layer_idx}" if layer_idx is not None else "Layer ?"
                            display_module = module_label or "<unnamed>"
                            subtitle = f"{process_name}: {display_module}"

                            completed_local += 1
                            finalize_pb_local.next()
                            finalize_pb_local.title(
                                f"{layer_label} Finalize {completed_local}/{finalize_count_local}"
                            ).subtitle(subtitle).draw()
                    finally:
                        finalize_pb_local.close()
                        looper._emit_layer_complete(
                            layer_idx=layer_idx_for_callback,
                            submodule_finalized=True,
                            raise_in_place=False,
                        )
                        # Finalization (packing + disk offload) has released the
                        # layer's host temporaries; return them to the OS before
                        # the next layer allocates its own (#4990).
                        _trim_host_heap_after_layer()
                    return True

                if finalize_futures_snapshot:
                    drain_sync = _should_drain_finalize_futures_synchronously(
                        looper,
                        finalize_tasks=finalize_tasks,
                    )
                    if durable_progress_logs:
                        log.info(
                            "StageLayer: layer=%s finalize queued modules=%s mode=%s",
                            layer_index if not is_lm_head_module else "lm_head",
                            finalize_count,
                            "sync" if drain_sync else "async",
                        )
                    if drain_sync:
                        # Synchronous: wait for all finalization to complete before proceeding to next layer
                        # This ensures all packing and writing tasks are done
                        finalize_ok = _drain_finalize_futures(
                            [future for future, *_ in finalize_futures_snapshot],
                            finalize_pb,
                            finalize_count,
                            layer_index,
                        )
                        if looper.gptq_model.quantize_config.gc_mode == GcMode.ON_STAGE_END:
                            torch_empty_cache(device=cur_layer_device, sync=True)
                        elif _should_empty_cache_after_sync_finalize(
                            looper,
                            finalize_tasks=finalize_tasks,
                        ):
                            is_w4a = looper.gptq_model.quantize_config.activation_mode in {
                                "w4afp8",
                                "w4a_nvfp4",
                            }
                            torch_empty_cache(device=cur_layer_device, gc=is_w4a, sync=True)
                    else:
                        # Asynchronous (current/default behavior): drain in background thread
                        # This allows next layer to start while current layer finalizes
                        finalizer_thread = threading.Thread(
                            target=capture_device_telemetry(_drain_finalize_futures),
                            args=(
                                [future for future, *_ in finalize_futures_snapshot],
                                finalize_pb,
                                finalize_count,
                                layer_index,
                            ),
                            name="SubmoduleFinalizeWatcher",
                            daemon=True,
                        )
                        looper.register_dangling_thread(finalizer_thread)
                        finalizer_thread.start()
                else:
                    looper._emit_layer_complete(
                        layer_idx=layer_index,
                        submodule_finalized=True,
                        raise_in_place=True,
                    )
                    # No finalize tasks, but the layer's own capture/quantize
                    # temporaries were freed; trim at the same boundary.
                    _trim_host_heap_after_layer()
                    if durable_progress_logs:
                        log.info(
                            "StageLayer: layer=%s complete (no finalize tasks)",
                            layer_index if not is_lm_head_module else "lm_head",
                        )

                if (
                    layer_boundary_checkpoint is not None
                    and not is_embeddings_module
                    and not finalize_ok
                ):
                    # `_drain_finalize_futures` already requested the loop stop
                    # with the original failure. Do not publish a boundary that
                    # claims modules were packed/offloaded when they were not.
                    log.warning(
                        "StageLayer: layer=%s finalize incomplete; "
                        "skipping durable boundary commit",
                        layer_index,
                    )

                if (
                    layer_boundary_checkpoint is not None
                    and not is_embeddings_module
                    and finalize_ok
                ):
                    if callable(input_lifetime_diagnostic):
                        log.info(
                            "StageLayer: input lifetime diagnostic layer=%s result=%s",
                            layer_index,
                            input_lifetime_diagnostic(),
                        )
                    commit_boundary = getattr(
                        layer_boundary_checkpoint, "commit_layer", None
                    )
                    if not callable(commit_boundary):
                        raise TypeError(
                            "quantization layer-boundary checkpoint has no "
                            "commit_layer() method"
                        )
                    commit_boundary(
                        model=looper.gptq_model,
                        processor=processor,
                        layer_index=layer_index,
                        layer_name=layer_descriptor,
                    )
        if extensions:
            if planned_step is not None:
                # Publish the planner's own step object so observers and the
                # plan can never drift apart.
                extensions.publish(planned_step, boundary_futures)
            else:
                step_kind = (
                    "input_embeddings" if is_input_embeddings_module else
                    "output_embeddings" if is_output_embeddings_module else
                    "lm_head" if is_lm_head_module else "layer"
                )
                extensions.publish(
                    LoopStep(step_kind, model_layer_index, layer_name or step_kind),
                    boundary_futures,
                )

        if durable_progress_logs:
            log.info(
                "StageLayer: handoff complete for layer=%s",
                layer_index if not is_lm_head_module else "lm_head",
            )

        # `layer_index - 1`'s cached output (e.g. this model's DSA-style
        # indexer top-k indices or Hymba's cross-layer KV, threaded via
        # reuse_kv) is only ever read during layer_index's own
        # forward/quantize/replay work above, which has just finished. The
        # cache is keyed by (layer, batch), so evict every batch of that
        # layer -- otherwise shared_kv_cache_dict grows by one entry per
        # (layer, batch) for the whole run and is never reclaimed (harmless
        # per-entry, but unbounded over many layers).
        stale_layer = layer_index - 1
        for key in list(shared_kv_cache_dict):
            key_layer = key[0] if isinstance(key, tuple) and key else key
            if key_layer == stale_layer:
                shared_kv_cache_dict.pop(key, None)

    if planned_steps is not None:
        pb.close()
