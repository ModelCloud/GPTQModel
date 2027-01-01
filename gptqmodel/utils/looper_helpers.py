# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from __future__ import annotations

import copy
import threading
import time
from contextlib import contextmanager
from types import MethodType
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch.nn import parallel as torch_parallel

from .. import DEBUG_ON, DEVICE_THREAD_POOL
from ..nn_modules.hooked_linear import StopForward
from ..utils.attn_mask import is_compression_count_mask, normalize_seq_mask
from ..utils.device import get_device
from ..utils.inspect import get_supported_kwargs
from ..utils.logger import setup_logger
from ..utils.model import get_layer_name, nested_move_to
from ..utils.p2p import (
    P2P_NOT_APPLICABLE,
    broadcast_module_to_device,
    enable_for_devices,
    get_p2p_config,
    p2p_move_nested,
    safe_module_to,
    safe_move_to,
)
from ..utils.python import has_gil_disabled
from ..utils.safe import ThreadSafe
from ..utils.torch import CPU, HAS_NPU, accelerator_context_claimed, all_torch_devices, torch_sync
from ..weight_loader import AlignDevicesHook, CpuOffload, SequentialHook


_THREAD_SAFE_PARALLEL = ThreadSafe(torch_parallel)
_DEEPCOPY_LOCK = threading.Lock()
# Set once the torch/NCCL replication path fails. Repeating the attempt for
# every layer only re-raises the same NCCL error; the deepcopy fallback below is
# the correct path for the rest of the process.
_REPLICATE_DISABLED = False


def _rebind_copied_instance_methods(
    source: torch.nn.Module,
    replica: torch.nn.Module,
) -> None:
    """Rebind shallow-copied instance methods to the matching replica node."""

    source_modules = dict(source.named_modules())
    replica_modules = dict(replica.named_modules())
    if source_modules.keys() != replica_modules.keys():
        raise RuntimeError("replicated module topology changed while rebinding methods")
    for path, source_module in source_modules.items():
        replica_module = replica_modules[path]
        for attribute, value in tuple(vars(replica_module).items()):
            if isinstance(value, MethodType) and value.__self__ is source_module:
                setattr(
                    replica_module,
                    attribute,
                    MethodType(value.__func__, replica_module),
                )


def release_module_replicas(source: torch.nn.Module, replicas: Dict[torch.device, torch.nn.Module]) -> None:
    """Drop ``replicas`` and break the instance-method cycles they hold.

    ``clone_module_for_devices`` hands back ``source`` itself for the device it
    already occupies, and a copy for every other device. A copy carries the
    self-bound instance methods ``_rebind_copied_instance_methods`` rebuilt for
    it, and a method stored in ``vars(module)`` that is bound to ``module`` is a
    reference cycle: the replica and every device tensor it owns survive
    refcount release until a cyclic GC pass. Multi-GPU quantization of a MoE
    therefore accumulated dead layer replicas on the second device until it ran
    out of memory (#6158).

    ``source`` keeps its methods: it is the live model, not a discarded copy.
    """

    for replica in replicas.values():
        if replica is source:
            continue
        for sub in replica.modules():
            for attribute, value in tuple(vars(sub).items()):
                if isinstance(value, MethodType) and value.__self__ is sub:
                    delattr(sub, attribute)
    replicas.clear()


def torch_replicate(
    module: torch.nn.Module,
    devices: Sequence[torch.device | str | int],
    detach: bool = True,
):
    """Replicate a module across ``devices`` while coordinating device locks and syncs.

    Clones default to ``detach=True`` because quantization workflows operate in inference-only
    mode and do not need autograd edges.
    """
    normalized_devices: List[torch.device] = []
    for candidate in devices:
        normalized = normalize_device_like(candidate)
        if normalized is None:
            raise ValueError(f"Unsupported device spec: {candidate!r}")
        normalized_devices.append(normalized)

    lock_scope = normalized_devices or None

    with DEVICE_THREAD_POOL.lock(lock_scope):
        for dev in normalized_devices:
            if dev.type in {"cuda", "xpu", "mps", "npu"}:
                try:
                    torch_sync(dev)
                except Exception:
                    log.debug("torch_sync(%s) before replicate failed", dev, exc_info=True)
        return _THREAD_SAFE_PARALLEL.replicate(module, normalized_devices, detach=detach)


log = setup_logger()

# Tensors whose device-move failure has already been reported with a traceback.
# See `rehome_module_to_device`: without this, per-batch callers repeat the same
# failure for every batch of every layer.
_REPORTED_MOVE_FAILURES: set = set()


if TYPE_CHECKING:
    from ..looper.loop_processor import LoopProcessor
    from ..models._const import DEVICE
    from ..quantization.config import BaseQuantizeConfig


__all__ = [
    "device_ctx",
    "rehome_module_to_device",
    "clear_non_picklable_state",
    "select_forward_devices",
    "normalize_device_like",
    "move_module_to_device",
    "move_nested_to_device",
    "clone_module_for_devices",
    "release_module_replicas",
    "find_last_quantized_layer_index",
    "plan_layer_count",
    "forward_batch_worker",
]


def move_module_to_device(
    module: torch.nn.Module,
    device: torch.device | str,
    *,
    root_module: Optional[torch.nn.Module] = None,
    status=None,
) -> torch.nn.Module:
    """Move a module, preferring runtime peer copies over per-tensor moves.

    The regular ``move_to`` + ``rehome_module_to_device`` path issues one
    PyTorch copy per parameter/buffer. When the source and destination are both
    CUDA and P2P is enabled, the runtime peer-copy batch replaces those with
    one GIL-released enqueue per leaf.

    Throughput depends on leaf size. The peer path is used only for small
    leaves, where it measures 3-15% faster than ``Tensor.to``; larger leaves
    fall back to the regular move (see ``_PEER_COPY_MAX_AVG_LEAF_BYTES``). It is
    also preferred on free-threaded builds because it does not route through
    ``torch.nn.parallel.replicate``/``broadcast_coalesced``.
    """

    target = device if isinstance(device, torch.device) else torch.device(str(device))
    moved = False
    if isinstance(module, torch.nn.Module) and target.type == "cuda":
        try:
            moved = broadcast_module_to_device(module, target)
        except Exception:
            log.debug("P2P peer-copy module move failed; falling back", exc_info=True)
            moved = False

    if not moved:
        # ``move_to`` routes through the direction-aware helper, which stages an
        # unsupported/degraded direction through host memory instead of issuing
        # a direct peer copy that can segfault on ROCm.
        safe_module_to(module, target, status=status)

    # Realign dispatch hooks and catch any leaves the peer-copy path skipped.
    rehome_module_to_device(
        module,
        target,
        move_parameters=True,
        move_buffers=True,
        root_module=root_module,
    )
    return module


LAYER_TYPE_REPLAY_KWARGS_KEY = "_gptqmodel_layer_type_replay_kwargs"


def move_nested_to_device(value, device: torch.device | str):
    """Move a nested input structure, using runtime peer copies when possible."""

    moved = p2p_move_nested(value, device)
    if moved is not P2P_NOT_APPLICABLE:
        return moved
    return nested_move_to(value, device=device)


def move_replay_kwarg_to_device(key: str, value, device: torch.device):
    # The model selects the current attention type before transferring its payload.
    if key == LAYER_TYPE_REPLAY_KWARGS_KEY:
        return value
    return move_nested_to_device(value, device=device)


def find_last_quantized_layer_index(
    quantization: "BaseQuantizeConfig",
    *,
    layer_modules: List[List[str]],
    layer_names: Optional[List[str]],
    layer_count: int,
    layers: Optional[Sequence[torch.nn.Module]] = None,
) -> Optional[int]:
    """Return the final layer containing a live module eligible for quantization."""

    if quantization.lm_head or not layer_names:
        return None

    layer_module_names = {
        name.split("#", 1)[0]
        for module_group in layer_modules
        for name in module_group
        if name
    }
    if not layer_module_names:
        return None

    if layers is not None and not getattr(quantization, "dynamic", None):
        return layer_count - 1

    for candidate_layer_index in range(layer_count - 1, -1, -1):
        layer_name = get_layer_name(layer_names, candidate_layer_index)
        candidates = layer_module_names
        if layers is not None:
            module_names = {name for name, _ in layers[candidate_layer_index].named_modules()}
            candidates = layer_module_names & module_names
        if any(
            quantization.dynamic_get(layer_name=f"{layer_name}.{module_name}") is not False
            for module_name in candidates
        ):
            return candidate_layer_index

    return -1


def plan_layer_count(
    layer_count: int,
    last_quantized_layer_index: Optional[int],
    *,
    replay_all_layers: bool = False,
) -> int:
    """Return how many decoder layers the execution plan must cover.

    Trailing layers whose tracked modules are all dynamically excluded are
    skipped, so they need no plan entry. Modes that replay the whole decoder
    stack (for example input/output embedding requantization) still publish a
    boundary for every layer, so the plan has to include them.
    """

    if last_quantized_layer_index is None or replay_all_layers:
        return layer_count
    return max(0, last_quantized_layer_index + 1)


def _resolve_device_ctx_target(dev) -> Optional[torch.device]:
    """Resolve a device-like value without pinning an indexless family to device 0.

    ``device_ctx`` only needs to make the right device *current*. Collapsing an
    index-less family selector (``quantize_config.placement.device`` holds the family) to
    ``cuda:0`` would switch the thread's current device and create a primary
    context on GPU 0 even when the run excluded it (issue #4653).
    """

    if isinstance(dev, torch.device):
        return dev
    # The ``DEVICE`` enum is a ``str`` subclass; its family name is not a torch
    # device on its own (``DEVICE.ROCM``), so resolve through the runtime type.
    family_type = getattr(dev, "type", None)
    if family_type is not None and not isinstance(family_type, str):
        family_type = None
    if family_type is not None:
        return torch.device(family_type)
    try:
        return torch.device(str(dev))
    except (RuntimeError, TypeError, ValueError):
        return None


@contextmanager
def device_ctx(dev: Optional[torch.device | "DEVICE" | str]):
    """Temporarily set the thread-local device for CUDA/XPU backends."""
    if dev is None:
        yield
        return

    target = _resolve_device_ctx_target(dev)
    if target is None:
        raise ValueError("device_ctx received an invalid device")

    # An index-less family selector (``quantize_config.placement.device`` holds only the
    # family) used to be collapsed to ``<type>:0``. That silently created the
    # default device's primary context, which claimed a GPU the run excluded
    # (issue #4653). Keep the old "select device 0" behaviour when that device
    # is already in use, and leave the current device alone otherwise.
    if target.index is None:
        # ``torch.cuda.device(None)`` still selects the default device, so the
        # family selector keeps its historical device-0 meaning whenever that
        # device is already in use, and stays a no-op while it is untouched.
        if target.type == "cuda" and not accelerator_context_claimed("cuda", 0):
            yield
            return
        runtime = getattr(torch, target.type, None)
        device_scope = getattr(runtime, "device", None)
        if device_scope is None:
            yield
            return
        with device_scope(0):
            yield
        return

    if target.type == "cuda":
        with torch.cuda.device(target.index):
            yield
        return
    if target.type == "xpu" and hasattr(torch, "xpu"):
        with torch.xpu.device(target.index):  # type: ignore[attr-defined]
            yield
        return
    if target.type == "npu" and HAS_NPU:
        with torch.npu.device(target.index):  # type: ignore[attr-defined]
            yield
        return

    # cpu/mps/meta -> nothing special needed
    yield

_rehome_lock = threading.Lock()

def _realign_materialized_hooks(
    module: torch.nn.Module,
    device: torch.device,
    root_module: Optional[torch.nn.Module],
) -> None:
    """Retarget resident hooks only when their containing model is known."""
    if root_module is None or device.type == "meta":
        return
    if device.type == "cpu":
        device = CPU
    elif device.type == "mps" and device.index is None:
        device = torch.device("mps", 0)
    elif device.index is None and device.type in {"cuda", "xpu", "npu"}:
        try:
            index = torch.get_device_module(device).current_device()
        except (AssertionError, RuntimeError):
            return
        device = torch.device(device.type, index)
    hooks = []
    submodules = set(module.modules())
    offloaded_submodules = set()
    for sub in submodules:
        # PyTorch replicas share hook objects with their source module.
        if getattr(sub, "_is_replica", False):
            return
        pending = [getattr(sub, "_placement_hook", None)]
        while pending:
            hook = pending.pop()
            if isinstance(hook, SequentialHook):
                pending.extend(hook.hooks)
            elif isinstance(hook, CpuOffload) or (
                isinstance(hook, AlignDevicesHook) and hook.offload
            ):
                # The owner controls its descendants, but not resident parents.
                offloaded_submodules.update(sub.modules())
            elif isinstance(hook, AlignDevicesHook):
                if (
                    hook.execution_device is not None
                    and hook.execution_device != device
                ):
                    hooks.append((sub, hook))
    for sub in submodules - offloaded_submodules:
        for tensor in (*sub._parameters.values(), *sub._buffers.values()):
            if tensor is not None and tensor.device != device:
                return
    hooks = [hook for owner, hook in hooks if owner not in offloaded_submodules]
    if not hooks:
        return
    root_modules = list(root_module.modules())
    if module not in root_modules:
        return
    for ancestor in root_modules:
        if ancestor in submodules:
            continue
        pending = [getattr(ancestor, "_placement_hook", None)]
        while pending:
            hook = pending.pop()
            if isinstance(hook, SequentialHook):
                pending.extend(hook.hooks)
            elif isinstance(hook, CpuOffload) or (
                isinstance(hook, AlignDevicesHook) and hook.offload
            ):
                # Include every ownership path when modules have shared aliases.
                if any(child in submodules for child in ancestor.modules()):
                    return
    for hook in hooks:
        hook.execution_device = device


@torch.inference_mode()
def rehome_module_to_device(
    module: torch.nn.Module,
    device: torch.device,
    *,
    move_parameters: bool = False,
    move_buffers: bool = True,
    include_non_persistent_buffers: bool = True,
    only_mismatched: bool = True,
    root_module: Optional[torch.nn.Module] = None,
) -> None:
    """Move tensors, realigning hooks only with a complete containing model.

    Omit ``root_module`` when ancestry is unknown to preserve hook ownership.
    A standalone module may supply itself as the root.
    """
    # Log amplification guard. This runs under `_rehome_lock`, once per module,
    # and batch workers call it again for every batch, so a model whose tensors
    # cannot reach the target device would otherwise emit one full traceback
    # per tensor *per batch*. The failure traceback is emitted once per
    # ``(device, exception type)`` for the life of the process; every call then
    # reports only a count. Keying on the exception type (not the tensor) is
    # what keeps a 30-tensor model from emitting 30 identical tracebacks.
    failure_count = [0]

    def _record_failure(kind: str, name: str, sub: torch.nn.Module, exc: BaseException) -> None:
        failure_count[0] += 1
        key = (str(device), type(exc).__name__)
        if key in _REPORTED_MOVE_FAILURES:
            return
        _REPORTED_MOVE_FAILURES.add(key)
        log.warning(
            "failed to move %s %r of %s to %s",
            kind,
            name,
            type(sub).__name__,
            device,
            exc_info=True,
        )

    with _rehome_lock:
        for sub in module.modules():
            if move_buffers:
                np_set = getattr(sub, "_non_persistent_buffers_set", set())
                for name, buf in list(getattr(sub, "_buffers", {}).items()):
                    if buf is None or not isinstance(buf, torch.Tensor):
                        continue
                    if not include_non_persistent_buffers and name in np_set:
                        continue
                    if only_mismatched and buf.device == device:
                        continue
                    try:
                        sub._buffers[name] = safe_move_to(buf, device, non_blocking=True)
                    except Exception:
                        try:
                            sub._buffers[name] = safe_move_to(buf, device)
                        except Exception as exc:
                            # The buffer stays on its original device; that is a
                            # correctness problem, not a benign fallback.
                            _record_failure("buffer", name, sub, exc)

            if move_parameters:
                for pname, p in list(getattr(sub, "_parameters", {}).items()):
                    if p is None or not isinstance(p, torch.nn.Parameter):
                        continue
                    if only_mismatched and p.device == device:
                        continue
                    try:
                        with torch.no_grad():
                            new_p = torch.nn.Parameter(
                                safe_move_to(p.data, device, non_blocking=True),
                                requires_grad=p.requires_grad,
                            )
                        sub._parameters[pname] = new_p
                    except Exception:
                        try:
                            with torch.no_grad():
                                new_p = torch.nn.Parameter(
                                    safe_move_to(p.data, device),
                                    requires_grad=p.requires_grad,
                                )
                            sub._parameters[pname] = new_p
                        except Exception as exc:
                            _record_failure("parameter", pname, sub, exc)

        if failure_count[0]:
            log.warning(
                "%d tensor(s) could not be moved to %s; only the first failure per "
                "exception type is shown with its traceback.",
                failure_count[0],
                device,
            )

        if move_parameters:
            _realign_materialized_hooks(module, device, root_module)


def clear_non_picklable_state(module: torch.nn.Module) -> List[Tuple[str, int]]:
    """Placeholder hook that tracks visited modules; extended elsewhere as needed."""
    cleared: List[Tuple[str, int]] = []
    seen = set()

    def maybe_clear(obj: torch.nn.Module):
        if id(obj) in seen:
            return
        seen.add(id(obj))

    if isinstance(module, torch.nn.Module):
        for sub in module.modules():
            maybe_clear(sub)
    else:
        maybe_clear(module)

    return cleared


def _canonical_device(device: torch.device) -> torch.device:
    """Return a canonical form so indexless accelerators collapse to device:0."""
    if device.type in {"cuda", "xpu", "npu"}:
        index = device.index if device.index is not None else 0
        return torch.device(f"{device.type}:{index}")
    if device.type == "mps" and device.index is None:
        # torch reports an MPS tensor as ``mps:0``; keep the two spellings equal.
        return torch.device("mps", 0)
    return device


def select_forward_devices(base_device: Optional[torch.device]) -> List[torch.device]:
    if base_device is None:
        return [CPU]

    devices: List[torch.device] = []
    seen: set[tuple[str, int | None]] = set()

    def _add(device: torch.device) -> None:
        canonical = _canonical_device(device)
        key = (canonical.type, canonical.index)
        if key in seen:
            return
        seen.add(key)
        devices.append(canonical)

    _add(base_device)
    base_type = devices[0].type
    if base_type in {"cuda", "xpu", "mps", "npu"}:
        for dev in all_torch_devices():
            if dev.type == base_type:
                _add(dev)
    return devices


def normalize_device_like(device_like) -> Optional[torch.device]:
    if device_like is None:
        return None
    if isinstance(device_like, torch.device):
        device = device_like
    elif hasattr(device_like, "to_torch_device"):
        device = device_like.to_torch_device()
    else:
        device = torch.device(str(device_like))

    return _canonical_device(device)


def _module_is_resident_on(module: torch.nn.Module, device: torch.device) -> bool:
    """Return True when every parameter and buffer already lives on ``device``."""

    for sub in module.modules():
        for tensor in (*sub._parameters.values(), *sub._buffers.values()):
            if tensor is not None and tensor.device != device:
                return False
    return True


def clone_module_for_devices(
    module: torch.nn.Module,
    devices: List[torch.device],
    *,
    clear_state_fn=clear_non_picklable_state,
    root_module: Optional[torch.nn.Module] = None,
    progress_callback: Optional[Callable[[int, int, torch.device, str], None]] = None,
) -> Dict[torch.device, torch.nn.Module]:
    """Return one forwardable module per device.

    The device the module is already staged on gets the module itself, not a
    copy: the caller owns that instance for the duration of the forward and the
    serial path forwards the same object. Deep-copying it back onto the device
    it already occupies costs a full extra layer copy (and a layer's VRAM) for
    a replica the forward never needed.
    """

    clones: Dict[torch.device, torch.nn.Module] = {}
    if not devices:
        return clones

    module_label = getattr(module, "full_name", module.__class__.__name__)
    clone_timings: List[Tuple[str, float]] = []
    overall_start = time.perf_counter()

    total_targets = len(devices)

    def _notify(idx: int, device: torch.device, step: str) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(idx, total_targets, device, step)
        except Exception:
            if DEBUG_ON:
                log.debug(
                    "clone_module_for_devices: progress callback failed (device=%s, step=%s)",
                    device,
                    step,
                )

    def _record(name: str, start_ts: Optional[float]) -> None:
        if not DEBUG_ON or start_ts is None:
            return
        clone_timings.append((name, time.perf_counter() - start_ts))

    def _emit_clone_log(method: str) -> None:
        if not DEBUG_ON:
            return
        total_duration = (time.perf_counter() - overall_start) * 1000.0
        if clone_timings:
            timing_str = ", ".join(f"{step}={duration * 1000:.2f}ms" for step, duration in clone_timings)
            log.info(f"ModuleLooper: clone {module_label} via {method} in {total_duration:.2f}ms [{timing_str}]")
        else:
            log.info(f"ModuleLooper: clone {module_label} via {method} in {total_duration:.2f}ms")

    base_device = devices[0]
    device_type = base_device.type
    homogeneous_type = all(dev.type == device_type for dev in devices)

    peer_status = None
    if device_type == "cuda" and len(devices) > 1:
        # Best-effort peer enablement before any cross-device staging. The
        # helper caches its result and never raises in best-effort mode, so a
        # failed probe never blocks quantization.
        peer_status = enable_for_devices(devices)

    def backend_available(dev_type: str) -> bool:
        if dev_type == "cuda":
            return torch.cuda.is_available()
        if dev_type == "xpu" and hasattr(torch, "xpu"):
            return bool(getattr(torch.xpu, "is_available", lambda: False)())  # type: ignore[attr-defined]
        if dev_type == "mps":
            return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        return False

    def _prepare_module(target_device: torch.device, step_name: str) -> None:
        start_ts = time.perf_counter()
        # ``move_module_to_device`` is equivalent to ``module.to()`` plus
        # ``rehome_module_to_device()``, but routes small cross-GPU copies
        # through the runtime peer-copy path and stages unsupported directions
        # through host memory instead of issuing a crashing direct peer copy.
        move_module_to_device(
            module, target_device, root_module=root_module, status=peer_status
        )
        module.eval()
        clear_state_fn(module)
        setattr(module, "_gptqmodule_device_hint", target_device)
        _record(step_name, start_ts)

    global _REPLICATE_DISABLED

    asymmetric_topology = bool(peer_status is not None and peer_status.asymmetric_pairs())
    if asymmetric_topology and get_p2p_config().use_torch_replicate and not _REPLICATE_DISABLED:
        log.info(
            "Clone: skipping NCCL/torch replicate because the P2P topology is "
            "asymmetric; using deepcopy plus host-staged moves instead."
        )

    use_replicate = (
        get_p2p_config().use_torch_replicate
        # ``torch.nn.parallel.replicate`` funnels into
        # ``torch.cuda.comm.broadcast_coalesced``, which is unsafe on
        # free-threaded builds. Use the deepcopy + peer-copy path instead.
        and not has_gil_disabled()
        and not _REPLICATE_DISABLED
        and not asymmetric_topology
        and homogeneous_type
        and backend_available(device_type)
        and device_type != "cpu"
    )

    stage_device = base_device if base_device.type != "cpu" else CPU

    if use_replicate:
        try:
            _prepare_module(base_device, f"stage_{base_device}")
            _notify(0, base_device, "stage")

            replicate_start = time.perf_counter()
            replicas = torch_replicate(module, devices)
            _record("replicate", replicate_start)

            for idx, (dev, replica) in enumerate(zip(devices, replicas), start=1):
                _rebind_copied_instance_methods(module, replica)
                replica.eval()
                move_module_to_device(replica, dev, root_module=replica)
                clear_state_fn(replica)
                setattr(replica, "_gptqmodule_device_hint", dev)
                clones[dev] = replica
                _notify(idx, dev, "replica")

            _emit_clone_log("replicate")
            return clones
        except Exception as e:
            log.info(f"Clone: fast clone failed {e}")
            # Do not keep the failed fast path armed: the fallback below must
            # stage every replica deliberately instead of silently retrying a
            # direct cross-device deep copy that can crash on ROCm.
            _REPLICATE_DISABLED = True
            use_replicate = False
            clone_timings.append(("replicate_failed", 0.0))
            if stage_device != base_device:
                _prepare_module(stage_device, f"stage_{stage_device}")

    if len(devices) == 1 and devices[0].type == "cpu":
        _prepare_module(CPU, "stage_cpu")
        _notify(0, CPU, "stage")
        clones[devices[0]] = module
        _notify(1, devices[0], "reuse")
        _emit_clone_log("reuse")
        return clones

    if not use_replicate:
        _prepare_module(stage_device, f"stage_{stage_device}")
        _notify(0, stage_device, "stage")

    for idx, dev in enumerate(devices, start=1):
        if _module_is_resident_on(module, dev):
            # Already staged here by `_prepare_module` (or the caller): this
            # device's replica is the module itself.
            setattr(module, "_gptqmodule_device_hint", dev)
            clones[dev] = module
            _notify(idx, dev, "reuse")
            continue
        start_ts = time.perf_counter()
        with _DEEPCOPY_LOCK:
            replica = copy.deepcopy(module)
        _rebind_copied_instance_methods(module, replica)
        replica.eval()
        move_module_to_device(replica, dev, root_module=replica)
        clear_state_fn(replica)
        setattr(replica, "_gptqmodule_device_hint", dev)
        clones[dev] = replica
        _record(str(dev), start_ts)
        _notify(idx, dev, "clone")

    _emit_clone_log("deepcopy")
    return clones


def copy_capture_example(example):
    """Give device movers mutable containers without copying source tensors."""
    return {
        key: value.copy() if isinstance(value, list) else value
        for key, value in example.items()
    }


def normalize_replay_keep_mask(attention_mask, layer_input):
    if attention_mask is None:
        return None
    seq_len = layer_input[0].shape[1] if layer_input and layer_input[0].ndim >= 2 else None
    if is_compression_count_mask(attention_mask, seq_len):
        return normalize_seq_mask(attention_mask, seq_len=seq_len, allow_compression_counts=True)
    return normalize_seq_mask(attention_mask, seq_len=seq_len)


def replay_keep_mask(keep_mask, attention_mask, layer_input, device):
    """Reuse the compact capture mask when replay retains its token grid."""

    if torch.is_tensor(keep_mask) and layer_input and keep_mask.shape == layer_input[0].shape[:2]:
        return move_nested_to_device(keep_mask, device=device)
    return normalize_replay_keep_mask(attention_mask, layer_input)


def bind_processor_masks(processor, mask, padding_mask=None):
    """Publish the active calibration/padding masks and their derived flags.

    ``mask`` is the calibration row mask every statistic uses; ``padding_mask``
    is the attention padding alone. The per-sample emptiness and padding-presence
    flags are derived once here so each forward hook does not synchronize the
    same batch mask to the host. Routed experts read padding presence from the
    padding-only mask, because the calibration mask can additionally exclude
    real attention-sink tokens (#5777).
    """

    mask_tls = getattr(processor, "_mask_tls", None)
    if mask_tls is None:
        mask_tls = threading.local()
        setattr(processor, "_mask_tls", mask_tls)
    mask_tls.value = mask
    mask_tls.padding_value = padding_mask
    # ``mask`` is [batch, seq] on the execution device. Derive the per-sample
    # emptiness and fully-kept flags once per batch; every module's forward
    # hook would otherwise synchronize once per sample.  A single row-count
    # reduction yields both flags without materializing a masked activation.
    mask_counts = None
    if torch.is_tensor(mask) and mask.ndim == 2:
        seq_len = int(mask.shape[1])
        mask_counts = mask.sum(dim=1).tolist()
        mask_tls.sample_has_tokens = [count > 0 for count in mask_counts]
        mask_tls.sample_all_kept = [count == seq_len for count in mask_counts]
        mask_tls.all_kept = all(count == seq_len for count in mask_counts)
    else:
        mask_tls.sample_has_tokens = None
        mask_tls.sample_all_kept = None
        mask_tls.all_kept = None
    # Routed-expert hooks need to know whether this batch contains padding
    # before they scan a `[routed_rows, H]` activation for all-zero rows.
    if torch.is_tensor(padding_mask) and padding_mask.ndim == 2:
        if mask_counts is not None and padding_mask is mask:
            mask_tls.mask_has_padding = not all(count == int(mask.shape[1]) for count in mask_counts)
        else:
            mask_tls.mask_has_padding = not bool(padding_mask.all())
    elif padding_mask is None and torch.is_tensor(mask):
        # Only sink tokens are masked; there is no padding to scan for.
        mask_tls.mask_has_padding = False
    else:
        mask_tls.mask_has_padding = None


@torch.inference_mode()
def forward_batch_worker(
    module: torch.nn.Module,
    processor: "LoopProcessor",
    batch_index: int,
    layer_input: List[torch.Tensor],
    layer_input_kwargs: Dict[str, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    *,
    gptq_model=None,
    support_batch_quantize: bool,
    is_lm_head_module: bool,
    need_output: bool,
    reuse_kv: bool,
    prev_kv,
    write_shared_kv_cache: bool = False,
    captured_keep_mask: Optional[torch.Tensor] = None,
):
    processor._set_current_batch_index(batch_index)
    module_device = getattr(module, "_gptqmodule_device_hint", None) or get_device(module)
    # Staging already moved this replica onto `module_device` and realigned its
    # hooks. The rehome below takes a process-wide lock and walks every
    # parameter and buffer, so only pay for it when the replica is not fully
    # resident (for example after a caller moved a tensor out from under it).
    if not _module_is_resident_on(module, module_device):
        rehome_module_to_device(
            module,
            module_device,
            move_parameters=True,
            move_buffers=True,
            root_module=getattr(gptq_model, "model", None),
        )

    # Replica preparation may enqueue non-blocking parameter or buffer copies.
    torch_sync(device=module_device)
    inputs = move_nested_to_device(layer_input, device=module_device)

    attn_tensor = None
    if attention_mask is not None:
        attn_tensor = move_nested_to_device(attention_mask, device=module_device)

    additional_inputs: Dict[str, torch.Tensor] = {}
    accepts_var_kw, allowed_kwargs = get_supported_kwargs(module.forward)
    supports_attention_mask = accepts_var_kw or allowed_kwargs is None or "attention_mask" in allowed_kwargs
    if supports_attention_mask:
        # Some layers, such as ChatGLM blocks, still require the kwarg even
        # when the effective mask is `None`.
        # Dataset batching eligibility does not change a captured layer's mask.
        additional_inputs["attention_mask"] = attn_tensor

    if position_ids is not None:
        additional_inputs["position_ids"] = move_nested_to_device(position_ids, device=module_device)

    for key, value in layer_input_kwargs.items():
        additional_inputs[key] = move_replay_kwarg_to_device(key, value, module_device)

    keep_mask = replay_keep_mask(captured_keep_mask, attn_tensor, inputs, module_device)

    if reuse_kv and prev_kv is not None:
        additional_inputs["kv_last_layer"] = move_nested_to_device(prev_kv, device=module_device)

    # TODO: some models does not honor generate config.use_cache property so we are forced to hack this to false
    additional_inputs["use_cache"] = False
    if gptq_model is not None:
        additional_inputs = gptq_model.prepare_layer_replay_kwargs(
            layer=module,
            layer_input=inputs,
            additional_inputs=additional_inputs,
            target_device=module_device,
        )
        keep_mask = gptq_model.prepare_layer_replay_keep_mask(
            layer=module,
            layer_input=inputs,
            additional_inputs=additional_inputs,
            keep_mask=keep_mask,
            target_device=module_device,
        )

    calibration_keep_mask = processor.calibration_keep_mask(
        keep_mask,
        batch_index=batch_index,
        layer_input=inputs,
    )

    bind_processor_masks(processor, calibration_keep_mask, padding_mask=keep_mask)

    module_output = None
    kv_next = None
    try:
        if is_lm_head_module:
            module_output = module(*inputs)
        else:
            module_output = module(*inputs, **additional_inputs)
    except StopForward:
        module_output = None
    finally:
        bind_processor_masks(processor, None)
        processor._set_current_batch_index(None)

    if (reuse_kv or write_shared_kv_cache) and module_output is not None and isinstance(module_output, tuple) and len(module_output) > 0:
        kv_next = module_output[-1]

    if gptq_model is not None and module_output is not None:
        update_replay_kwargs = getattr(gptq_model, "update_layer_replay_kwargs_from_output", None)
        if callable(update_replay_kwargs):
            update_replay_kwargs(
                layer=module,
                layer_output=module_output,
                layer_input_kwargs=layer_input_kwargs,
                target_device=module_device,
            )

    result_output = None
    if need_output and module_output is not None:
        # Replay only consumes the hidden-state tensor that feeds the next
        # layer.
        result_output = module_output[0] if isinstance(module_output, tuple) else module_output

    # A worker future must not resolve until its accelerator work is complete.
    # Balanced calibration keeps outputs on-device, so there is no blocking
    # device-to-host copy to provide this fence before GC or replica teardown.
    torch_sync(device=module_device)

    # Promptly release VRAM to reduce peak memory usage.
    del inputs
    del attn_tensor
    del additional_inputs
    del keep_mask
    if module_output is not None:
        del module_output
    return batch_index, result_output, kv_next
