# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# Based on original gptq algorithm and code from https://github.com/IST-DASLab/gptq

import contextlib
import math
import threading
import time
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import Future
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.conv import _ConvNd

from gptqmodel_torch.layout import is_transformers_conv1d
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, native_supported
from gptqmodel_torch.linalg._gpu_vector_norm import range_safe_vector_norm_rows

from .._alloc_conf import large_hessian_alloc_hint
from ..looper.named_module import NamedModule
from ..quantization import QuantizeConfig
from ..quantization.config import (
    FORMAT,
    FallbackStrategy,
    SmoothMSE,
    mse_search_exponent,
    mse_uses_input_energy,
)
from ..utils.device import get_device
from ..utils.env import env_flag
from ..utils.kernel import resolve_kernel_config
from ..utils.logger import setup_logger
from ..utils.p2p import p2p_all_enabled, safe_move_to
from ..utils.rocm import quant_blas_backend
from ..utils.torch_linalg import cholesky_upper
from .astro import astro_preprocess
from .conv_padding import conv_padding_pairs, pad_mode
from .device_order import ordered_partial_devices as _ordered_partial_devices
from .drq import DRQCapture, refine_drq
from .fallback_smooth import (
    affine_fallback_quantize,
    element_saliency_weights,
    hessian_column_weights,
    mse_optimal_quant,
    smooth_applies,
    smooth_block,
)
from .gar import (
    compose_final_perm,
    compute_global_perm,
    compute_local_perms,
    extend_perm_with_tail,
    invert_perm,
)
from .gsq_scalar import gsq_enabled_for, refine_gptq_scalar
from .magr import magr_preprocess, resolve_magr_alpha
from .npu_linalg import npu_inverse_cholesky_factor
from .osaq import osaq_preprocess
from .quantizer import (
    HF_OPTIMUM,
    SCALE_STORAGE_FLOOR,
    FitLimits,
    Quantizer,
    WeightGrid,
    _lane_aligned,
    _neutralize_dead_columns,
    _replace_zero_scale,
    finite_grid_steps,
    gptq_storage_scales,
    narrowing_loses_codes,
)


log = setup_logger()


@contextlib.contextmanager
def native_correction_precision(
    *devices: Optional[Union[torch.device, str]],
    include_cpu: bool = True,
):
    """Keep calibration and solver math in FP32 across the given devices and CPU retries."""
    device_types = []
    for device in devices:
        if device is None:
            continue
        if isinstance(device, torch.device):
            device_type = device.type
        else:
            device_type = str(device).strip().split(":", 1)[0]
        if device_type and device_type not in device_types:
            device_types.append(device_type)
    if include_cpu and "cpu" not in device_types:
        device_types.append("cpu")
    with contextlib.ExitStack() as contexts:
        for device_type in device_types:
            if torch.amp.is_autocast_available(device_type) and torch.is_autocast_enabled(device_type):
                contexts.enter_context(torch.autocast(device_type=device_type, enabled=False))
        yield


# Accelerator solver/allocator status codes that mean "allocation failed" even
# though the message does not contain the legacy "out of memory" phrase.
_MEMORY_ALLOCATION_ERROR_MARKERS = (
    "cusolver_status_alloc_failed",
    "hipsolver_status_alloc_failed",
    "cublas_status_alloc_failed",
    "hipblas_status_alloc_failed",
    "cudnn_status_alloc_failed",
    "miopen_status_out_of_resources",
    "cuda_error_out_of_memory",
    "cudaerroroutofmemory",
    "cudaerrormemoryallocation",
    "cuda_error_memory_allocation",
    "cudaerror_memoryallocation",
    "hiperroroutofmemory",
    "hiperrormemoryallocation",
    "hiperror_out_of_memory",
)


def _is_memory_allocation_failure(exc: BaseException) -> bool:
    """Whether ``exc`` is an accelerator memory/allocation failure.

    The GPTQ CPU fallbacks used to match only ``"out of memory"``. cuSOLVER and
    hipSOLVER report a failed workspace allocation as
    ``CUSOLVER_STATUS_ALLOC_FAILED`` / ``HIPSOLVER_STATUS_ALLOC_FAILED``, so the
    exception type and solver status code are the primary discriminator and the
    historical phrase is only a last-resort supplement (issue #4350).

    A non-positive-definite factorization is a numerical failure, not a memory
    failure. ``torch._C._LinAlgError`` is excluded first so it can never be
    downgraded to the CPU retry.
    """

    if isinstance(exc, torch._C._LinAlgError):
        return False
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    text = str(exc).lower()
    if any(marker in text for marker in _MEMORY_ALLOCATION_ERROR_MARKERS):
        return True
    return "out of memory" in text


def _mlx_linalg():
    """Import the Metal linear algebra lazily.

    Loading ``mlx.core`` initializes Metal; a CPU or CUDA run must not pay for
    it just because the quantizers import this module.
    """

    from ..utils import mlx_linalg

    return mlx_linalg


def _finite_value_limit(weight_dtype: torch.dtype) -> Optional[float]:
    """Largest magnitude a weight grid may reconstruct in ``weight_dtype``.

    The rule lives in :class:`FitLimits` (#6020); this wrapper keeps the
    fallback-strategy call sites, which pass the limit to the affine grid
    helpers rather than through ``Quantizer.fit_weight``.
    """

    return FitLimits.for_dtype(weight_dtype).max_abs_value


def _column_span(
    energy: Optional[torch.Tensor], start: int, stop: int
) -> Optional[torch.Tensor]:
    """Slice a per-column vector like ``W[:, start:stop]``; ``None`` stays ``None``."""

    return None if energy is None else energy[start:stop]


def _gather_columns(
    energy: Optional[torch.Tensor], order: torch.Tensor
) -> Optional[torch.Tensor]:
    """Reorder a per-column vector like ``W[:, order]``; ``None`` stays ``None``."""

    return None if energy is None else energy[order.to(energy.device)]


def _fused_code_bounds(
    quantizer: Quantizer,
    device: torch.device,
    grid: Optional[WeightGrid] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return one group's fused-kernel code bounds as flat ``[rows]`` tensors.

    ``Quantizer.find_params`` stores the inclusive code range for the grid it
    just fitted. The fused block kernel needs it on the same ``[groups, rows]``
    layout as ``scale``/``zero``, so the caller adds the group axis when a
    block names exactly one group and stacks these rows when it names several.
    ``None`` means the grid has no bound (an FP32 module or an unconstrained
    activation fit) and the kernel keeps its natural ``[0, maxq]`` range.
    """

    if grid is None:
        grid = getattr(quantizer, "_last_grid", None)
    code_lo = grid.code_lo if grid is not None else quantizer.code_lo
    code_hi = grid.code_hi if grid is not None else quantizer.code_hi
    if code_lo is None or code_hi is None:
        return None, None
    return code_lo.flatten().to(device=device), code_hi.flatten().to(device=device)


def _log_hessian_verbose() -> bool:
    """Verbose per-module hessian-inverse markers are opt-in.

    The QuantizationRegionTimer measurement is always recorded and flushed
    periodically, which provides aggregate stall isolation without per-module
    line noise.
    """
    return env_flag("GPTQMODEL_LOG_HESSIAN")


# ``desc_act`` orders the columns by Hessian diagonal, so a handful of
# massive-activation rows can own the ordering and saturate the columns
# correlated with them (issue #4742). Rows above this percentile of the
# row-norm distribution are clamped to it before ``X^T X``.
SINK_ROW_CAP_PERCENTILE = 99.9


_WORKSPACE_LOCKS_GUARD = threading.Lock()


class _HessianAccumulatorState:
    """Reference-counted capture state shared by identical projection inputs."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.hessian: Optional[torch.Tensor] = None
        self.cpu_after_oom = False
        self.nsamples = 0
        self.device_partials: Dict[torch.device, torch.Tensor] = {}
        self.device_partial_ready: Dict[torch.device, Optional[torch.cuda.Event]] = {}
        self.ready_event: Optional[torch.cuda.Event] = None
        self.deferred_sources: list[Tuple[torch.Tensor, Optional[torch.cuda.Event]]] = []
        self.device_sample_counts: Dict[torch.device, int] = {}
        self.dirty = False
        self.capture_failed = False
        # An existing sum may hold rows of a batch that is not counted yet.
        self.uncounted_rows = False
        self.final_device_hint: Optional[torch.device] = None
        self.users = 1

    def release(self) -> None:
        with self.lock:
            self.users -= 1
            if self.users < 0:
                raise RuntimeError("Hessian accumulator state was released twice")
            if self.users == 0:
                # Cross-device copies may still consume source tensors after
                # their producing projection has released its capture handle.
                for _, event in self.deferred_sources:
                    if event is not None:
                        event.synchronize()
                self.deferred_sources.clear()
                self.device_partial_ready.clear()
                self.ready_event = None
                self.hessian = None
                self.cpu_after_oom = False
                self.device_partials.clear()
                self.device_sample_counts.clear()
                self.dirty = False

# Shared workspaces are cached globally per device and dtype so concurrent
# GPTQ instances reuse temporary buffers instead of repeatedly allocating
# large tensors during Hessian accumulation. Each pool is bounded below.
# ``_WORKSPACE_CACHE`` remains a compatibility view of the most recently
# released tensor. The actual reusable slots live in ``_WORKSPACE_SLOTS``;
# a slot is reusable from another CUDA stream only after that stream waits
# on the release event.
#
# A slot is only reusable at its exact column width, so a worker that visits
# different projection widths could retain one slot per width ever seen and
# never reuse any of them (#5758). Idle storage is therefore bounded in bytes:
# the shape just released stays resident for the next layer and concurrent
# workers, and other shapes are evicted least-recently-released first.
_WORKSPACE_CACHE: Dict[Tuple[str, Optional[int]], torch.Tensor] = {}
_WORKSPACE_SLOTS: Dict[Tuple[Tuple[str, Optional[int]], torch.dtype], list["_WorkspaceSlot"]] = {}
_WORKSPACE_LOCKS: Dict[Tuple[str, Optional[int]], threading.Lock] = {}
_WORKSPACE_GENERATION = 0
_WORKSPACE_SEQUENCE = 0
_WORKSPACE_IDLE_SHAPE_FACTOR = 2
_BF16_SUPPORT_CACHE: Dict[Tuple[str, Optional[int]], bool] = {}


@dataclass
class _WorkspaceSlot:
    tensor: torch.Tensor
    ready_event: Optional[torch.cuda.Event] = None
    #: Release order, used to evict the least recently idle shape first.
    seq: int = 0


class SharedHessianFactorCache:
    """Single-flight, group-scoped cache for inverse Hessian factors.

    A cache is created for one shared-input capture cohort by
    :class:`GPTQProcessor`; it is intentionally never global.  Producers put
    tensors in the cache only after the computation succeeds.  CUDA consumers
    use the recorded event rather than synchronizing the host.
    """

    def __init__(self, generation: int, cohort: str, leader: Optional[str] = None):
        self.generation = int(generation)
        self.cohort = str(cohort)
        self.leader = str(leader if leader is not None else cohort)
        self._lock = threading.Lock()
        self._values: Dict[Tuple[Any, ...], Future] = {}

    def _publish(self, future: Future, value: Any) -> None:
        factor = value[0]
        device = factor.device if isinstance(factor, torch.Tensor) else None
        if device is not None and device.type == "cuda" and torch.cuda.is_available():
            event = torch.cuda.Event(blocking=False, interprocess=False)
            event.record(torch.cuda.current_stream(device))
            # Keep the event adjacent to the immutable result without wrapping
            # the public artifact in a mutable holder.
            future._gptq_ready_event = event  # type: ignore[attr-defined]
        future.set_result(value)

    def get_or_compute(
        self,
        key: Tuple[Any, ...],
        producer: Callable[[], Any],
    ) -> Any:
        with self._lock:
            future = self._values.get(key)
            if future is None:
                future = Future()
                self._values[key] = future
                owner = True
            else:
                owner = False

        if owner:
            try:
                self._publish(future, producer())
            except BaseException as exc:
                # Failed/OOM computations are never published as artifacts;
                # remove the failed single-flight so callers can fall back or
                # retry independently without poisoning the cohort cache.
                with self._lock:
                    if self._values.get(key) is future:
                        del self._values[key]
                future.set_exception(exc)
                raise
        value = future.result()
        factor = value[0]
        event = getattr(future, "_gptq_ready_event", None)
        if event is not None and isinstance(factor, torch.Tensor) and factor.device.type == "cuda":
            torch.cuda.current_stream(factor.device).wait_event(event)
        return value


def _device_cache_key(device: torch.device) -> Tuple[str, Optional[int]]:
    dev = torch.device(device)
    return dev.type, dev.index


def _workspace_cache_key(device: torch.device) -> Tuple[str, Optional[int]]:
    return _device_cache_key(device)


def _workspace_lock(key: Tuple[str, Optional[int]]) -> threading.Lock:
    lock = _WORKSPACE_LOCKS.get(key)
    if lock is not None:
        return lock

    with _WORKSPACE_LOCKS_GUARD:
        lock = _WORKSPACE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _WORKSPACE_LOCKS[key] = lock
    return lock


def _next_workspace_sequence() -> int:
    """Monotonic release order for idle slots; only the LRU policy reads it."""

    global _WORKSPACE_SEQUENCE
    with _WORKSPACE_LOCKS_GUARD:
        _WORKSPACE_SEQUENCE += 1
        return _WORKSPACE_SEQUENCE


def _workspace_slot_bytes(slot: "_WorkspaceSlot") -> int:
    tensor = slot.tensor
    return tensor.numel() * tensor.element_size()


def _prune_workspace_slots(
    key: Tuple[str, Optional[int]],
    keep_shape: Tuple[int, ...],
) -> None:
    """Bound idle staging storage for one device (#5758).

    Called with the device lock held, after the released slot is back in the
    pool. Slots of ``keep_shape`` -- the shape just released -- stay resident,
    so concurrent workers and the next projection of that width still reuse
    them. The remaining shapes are evicted least-recently-released first until
    idle storage is at most ``_WORKSPACE_IDLE_SHAPE_FACTOR`` working sets of
    the retained shape. ``_WORKSPACE_CACHE`` always points at a retained slot,
    so evicting a slot releases its allocation.
    """

    # Other devices prune their own entries concurrently: take the pool guard
    # so this scan cannot observe a dict that changed size mid-iteration.
    with _WORKSPACE_LOCKS_GUARD:
        keep_bytes = 0
        idle_bytes = 0
        victims = []
        for slot_key, slots in _WORKSPACE_SLOTS.items():
            if slot_key[0] != key:
                continue
            for slot in slots:
                size = _workspace_slot_bytes(slot)
                idle_bytes += size
                if tuple(slot.tensor.shape) == keep_shape:
                    keep_bytes += size
                else:
                    victims.append((slot.seq, id(slot), slot))
        if keep_bytes <= 0 or idle_bytes <= _WORKSPACE_IDLE_SHAPE_FACTOR * keep_bytes:
            return

        budget = _WORKSPACE_IDLE_SHAPE_FACTOR * keep_bytes
        evicted = set()
        for _, identity, slot in sorted(victims, key=lambda item: item[0]):
            if idle_bytes <= budget:
                break
            evicted.add(identity)
            idle_bytes -= _workspace_slot_bytes(slot)
        if not evicted:
            return
        for slot_key in list(_WORKSPACE_SLOTS):
            if slot_key[0] != key:
                continue
            kept = [slot for slot in _WORKSPACE_SLOTS[slot_key] if id(slot) not in evicted]
            if kept:
                _WORKSPACE_SLOTS[slot_key] = kept
            else:
                del _WORKSPACE_SLOTS[slot_key]


def _needs_workspace_resize(
    workspace: Optional[torch.Tensor],
    dtype: torch.dtype,
    required_rows: int,
    cols: int,
) -> bool:
    if workspace is None:
        return True
    if workspace.ndim != 2:
        return True
    if workspace.dtype != dtype:
        return True
    if workspace.shape[1] != cols:
        return True
    if workspace.shape[0] < required_rows:
        return True
    return False


@contextlib.contextmanager
def _lease_workspace(
    device: torch.device,
    dtype: torch.dtype,
    cols: int,
    required_rows: int,
) -> Tuple[torch.Tensor, bool]:
    key = _workspace_cache_key(device)
    lock = _workspace_lock(key)
    slot_key = (key, dtype)
    with _WORKSPACE_LOCKS_GUARD:
        generation = _WORKSPACE_GENERATION
    with lock:
        # Test fixtures and callers historically clear ``_WORKSPACE_CACHE``;
        # treat that as clearing the event-gated pool too.
        if key not in _WORKSPACE_CACHE:
            _WORKSPACE_SLOTS.pop(slot_key, None)
        slots = _WORKSPACE_SLOTS.setdefault(slot_key, [])
        slot_index = next(
            (
                idx
                for idx, candidate in enumerate(slots)
                if not _needs_workspace_resize(candidate.tensor, dtype, required_rows, cols)
            ),
            None,
        )
        if slot_index is None:
            rows = max(required_rows, 1)
            workspace = torch.empty((rows, cols), dtype=dtype, device=device)
            slot = _WorkspaceSlot(workspace)
            reused = False
        else:
            slot = slots.pop(slot_index)
            workspace = slot.tensor
            reused = True
            if slot.ready_event is not None and torch.device(device).type == "cuda":
                # Wait for the stream that released this slot before reusing it.
                torch.cuda.current_stream(device).wait_event(slot.ready_event)
    try:
        if workspace.device.type == "cuda":
            # ``record_stream`` only extends allocator lifetime.  The event
            # below is the ordering primitive used for cross-stream reuse.
            workspace.record_stream(torch.cuda.current_stream(device))
        yield workspace, reused
    finally:
        with lock:
            if workspace.device.type == "cuda":
                stream = torch.cuda.current_stream(device)
                workspace.record_stream(stream)
                # Publish completion so a later stream can safely reuse the slot.
                slot.ready_event = torch.cuda.Event(blocking=False, interprocess=False)
                slot.ready_event.record(stream)
            else:
                slot.ready_event = None
            with _WORKSPACE_LOCKS_GUARD:
                released_while_leased = _WORKSPACE_GENERATION != generation
            if not released_while_leased:
                slots = _WORKSPACE_SLOTS.setdefault(slot_key, [])
                slot.seq = _next_workspace_sequence()
                slots.append(slot)
                # Keep a small bounded pool (the default CUDA worker pool is four
                # workers/GPU) while allowing concurrent leases without a host
                # synchronization.  Extra slots are safe to release.
                if len(slots) > 8:
                    del slots[:-8]
                _WORKSPACE_CACHE[key] = workspace
                # The alias above keeps the released tensor alive, so pruning
                # here always drops the allocation of the shapes it evicts.
                _prune_workspace_slots(key, tuple(workspace.shape))


def release_workspace_cache() -> None:
    """Drop every cached Hessian workspace slot.

    The slots are process-wide tensors, so they survive ``quantize()`` returning
    and the model being deleted, and ``torch.cuda.empty_cache()`` cannot
    reclaim them. A lease that is still running observes the generation change
    and drops its slot instead of repopulating the pool.
    """

    global _WORKSPACE_GENERATION
    with _WORKSPACE_LOCKS_GUARD:
        _WORKSPACE_GENERATION += 1
        keys = list(_WORKSPACE_LOCKS)
    for key in keys:
        with _workspace_lock(key):
            _WORKSPACE_CACHE.pop(key, None)
            for slot_key in [slot_key for slot_key in _WORKSPACE_SLOTS if slot_key[0] == key]:
                _WORKSPACE_SLOTS.pop(slot_key, None)


def _device_supports_bfloat16(device: torch.device) -> bool:
    cache_key = _device_cache_key(device)
    cached = _BF16_SUPPORT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    dev = torch.device(device)
    if dev.type == "meta":
        _BF16_SUPPORT_CACHE[cache_key] = False
        return False

    try:
        a = torch.zeros((1, 1), dtype=torch.bfloat16, device=dev)
        b = torch.zeros((1, 1), dtype=torch.bfloat16, device=dev)
        _ = torch.matmul(a, b)
        support = True
    except Exception:
        support = False

    _BF16_SUPPORT_CACHE[cache_key] = support
    return support


def get_number_of_rows_and_cols(layer: nn.Module):
    # return layer.weight.shape[0], np.prod(layer.weight.shape[1:])
    if isinstance(layer, NamedModule):
        layer = layer.module

    if isinstance(layer, nn.Embedding):
        return layer.weight.shape[1], layer.weight.shape[0]

    if is_transformers_conv1d(layer):
        # transformers.Conv1D: weight shape is (n_in, n_out)
        return layer.weight.shape[1], layer.weight.shape[0]
    if getattr(layer, "_packed_source_linear", False):
        # Reading `.weight` decodes the packed checkpoint into its dense bf16
        # quantization source. Planning only needs the geometry, so answer from
        # the declared features and keep calibration on the packed kernel.
        return layer.out_features, layer.in_features
    # weight shape is (n_out, n_in); math.prod keeps `columns` a plain int
    return layer.weight.shape[0], math.prod(layer.weight.shape[1:])


def conv_patch_matrix(
    module: _ConvNd, inp: torch.Tensor, *, columns_first: bool = False
) -> torch.Tensor:
    """Return ``[patches, columns]`` im2col activations for a conv module.

    ``nn.Unfold`` only accepts integer zero padding, so the layer's own padding
    (including its mode) is applied first and the already-padded input is
    unfolded. That keeps the calibration on the operator that will actually
    run (#5646). Groups are folded into the batch axis, matching the packed
    weight layout ``(out_channels, in_channels // groups, *kernel)``; without
    that fold a grouped Conv2d produced ``in_channels * kernel`` columns for a
    weight that has ``in_channels // groups * kernel`` (#5763).

    Every solver must use this helper: plain GPTQ, GPTAQ, and FOEM have to
    calibrate the same patches or their Hessians describe different operators.
    ``columns_first`` returns the contiguous ``[columns, patches]`` layout the
    correction accumulators consume; transposing a ``[patches, columns]`` result
    instead leaves a strided view that their GEMM has to copy.
    """

    groups = module.groups
    if isinstance(module, nn.Conv1d):
        batch, channels, length = inp.shape
        padded = inp.reshape(batch * groups, channels // groups, length, 1)
        (left, right), = conv_padding_pairs(module)
        padded = F.pad(
            padded, (0, 0, left, right), mode=pad_mode(module.padding_mode)
        )
        kernel = module.kernel_size + (1,)
        dilation = module.dilation + (1,)
        stride = module.stride + (1,)
    else:
        batch, channels, height, width = inp.shape
        padded = inp.reshape(batch * groups, channels // groups, height, width)
        # ``conv_padding_pairs`` reports pairs in the module's spatial order
        # (height, width); ``F.pad`` wants the last dimension first.
        (top, bottom), (left, right) = conv_padding_pairs(module)
        padded = F.pad(
            padded, (left, right, top, bottom), mode=pad_mode(module.padding_mode)
        )
        kernel, dilation, stride = module.kernel_size, module.dilation, module.stride
    patches = F.unfold(padded, kernel, dilation=dilation, padding=0, stride=stride)
    if columns_first:
        # (batch_size, columns, num_patches) -> (columns, batch_size * num_patches)
        return patches.permute(1, 0, 2).flatten(1)
    # (batch_size, columns, num_patches) -> (batch_size * num_patches, columns)
    return patches.transpose(1, 2).flatten(0, 1)


def _uniform_column_group_stream(device: torch.device):
    """Identify the stream whose ordering makes a cached zero-fill visible.

    The cached tensor's fill is queued on the stream that created it. A second
    worker on another stream could otherwise observe the tensor before that
    fill completes. Keying the cache by the stream object keeps one tensor per
    stream and keeps the stream alive for as long as the entry is cached.
    """

    if device.type == "cuda":
        return torch.cuda.current_stream(device)
    return None


@lru_cache(maxsize=32)
def _uniform_column_group_cached(
    count: int,
    device: torch.device,
    stream,
) -> torch.Tensor:
    del stream
    return torch.zeros(count, device=device, dtype=torch.int32)


def _uniform_column_group(count: int, device: torch.device) -> torch.Tensor:
    """Constant group index for blocks whose columns share one quantizer group."""

    return _uniform_column_group_cached(count, device, _uniform_column_group_stream(device))


# Upper bound on the additive damping candidates materialized during recovery.
# The default increment needs ~667 entries; a smaller increment would otherwise
# grow the Python list in proportion to 1 / increment (#5790).
_DAMP_GRID_WORK_BUDGET = 1 << 16


def _propagate_block_error(
    trailing_weight: torch.Tensor,
    block_error: torch.Tensor,
    trailing_factor: torch.Tensor,
) -> None:
    """Subtract the block's error in place, without a product buffer."""
    rows, columns = trailing_weight.shape
    if rows == 0 or columns == 0:
        return

    # ``addmm`` with ``out=`` accumulates straight into the trailing weight, so
    # the product never becomes a second full-size buffer. On MPS that is also
    # 1.5x faster than materializing it and subtracting: the temporary costs a
    # 65 MB write plus a 65 MB read for the subtraction on a 4096-wide layer.
    # The row tiling this used to do existed only to bound that temporary, and
    # rows are independent, so dropping it cannot change a single element.
    torch.addmm(
        trailing_weight,
        block_error,
        trailing_factor,
        alpha=-1.0,
        beta=1.0,
        out=trailing_weight,
    )


def _rank_one_outer(error: torch.Tensor, factor_row: torch.Tensor) -> torch.Tensor:
    """Outer product of one column error and one inverse-factor row.

    Every output element is one multiply of the same two operands, so this is
    bit-identical to the K=1 ``matmul`` it replaces: the product of two
    same-dtype operands rounds once either way. ``matmul`` dispatches a GEMM,
    which is 1.4x-4.8x slower on CPU for the row widths and block widths the
    quantization loop uses, and needs an extra launch on CUDA.

    ``factor_row`` is normally a row of a transposed Cholesky factor, so its
    elements are one parent-matrix row apart (stride ``N``, not 1). The
    broadcast kernel cannot vectorize that layout; ``contiguous()`` copies at
    most one block-width row and is a no-op when the row is already dense.
    """

    if error.dtype != factor_row.dtype:
        # ``matmul`` refuses mixed operand dtypes. Keep that contract instead of
        # silently promoting through the broadcast.
        return error.unsqueeze(1).matmul(factor_row.unsqueeze(0))
    return error.unsqueeze(1) * factor_row.contiguous()


def accumulate_native_hessian_products(
    hessian: torch.Tensor,
    native_correction: Optional[torch.Tensor],
    inp: torch.Tensor,
    native_inp: Optional[torch.Tensor],
    scale: float,
) -> None:
    """Accumulate request- or token-normalized FP32 calibration products in place."""

    scaled = scale * inp.float()
    transposed = scaled.t()
    # In-place addmm also keeps these products in FP32 under model autocast.
    hessian.addmm_(scaled, transposed)
    if native_correction is not None:
        native_correction.addmm_(scale * native_inp - scaled, transposed)


def _static_group_of_column(static_group_perm, group_size: int):
    """Host map from a block-pass column to its static quantizer group.

    ``static_group_perm`` lives on the compute device. Resolving one column per
    iteration through ``perm[column].item()`` is an ``aten::_local_scalar_dense``
    call, which on CUDA drains the stream and blocks the host once per column
    (#5720). The permutation never changes after activation ordering, so the
    integer map is built once per module with a single device read.

    ``None`` means there is no permutation to apply: columns index the natural
    group directly.
    """

    if static_group_perm is None or group_size <= 0:
        return None
    return [int(source_column) // group_size for source_column in static_group_perm.tolist()]


def _dynamic_group_processing_blocks(
    columns: int,
    blocksize: int,
    group_size: int,
):
    """Yield processing blocks that never cross a dynamic group boundary.

    A grouped fit reads the whole group from the current working weight. Once
    a processing block propagates an earlier group's error into ``W``, the
    next group must fit from that updated weight. Keeping each block inside one
    group makes the result independent of whether the requested block is wider
    than the quantization group.
    """

    if blocksize <= 0:
        raise ValueError("blocksize must be positive")

    start = 0
    while start < columns:
        stop = min(start + blocksize, columns)
        if group_size > 0:
            stop = min(stop, ((start // group_size) + 1) * group_size)
        yield start, stop
        start = stop


def _move_static_groups(groups, device: torch.device):
    """Move static-group quantizers to ``device`` and return their parameters.

    Static groups measure ``scale``/``zero`` once, before activation ordering
    and the block pass. A CPU fallback that moves ``W``/``H`` must carry those
    quantizers along, otherwise the block pass mixes host weights with
    accelerator parameters (issue #4464). The returned lists replace the
    caller's ``scale``/``zero`` lists, whose entries still point at the old
    device tensors.
    """

    for group_quantizer in groups:
        group_quantizer.to(device=device)
    return (
        [group_quantizer.scale for group_quantizer in groups],
        [group_quantizer.zero for group_quantizer in groups],
    )


#: Largest scratch a column permutation may allocate.  The gather is chunked by
#: rows, so a wide projection permutes through a bounded buffer instead of a
#: second full-size copy of its FP32 weight.  The budget also bounds the
#: symmetric Hessian gather, where the full matrix and weight are live.
_PERMUTE_CHUNK_VALUES = 2 * 1024 * 1024
# Cap the elementwise difference and absolute-value temporaries used by the
# diagnostic reconstruction error. The values are the same; only the
# reduction is chunked so a full rows x columns scratch is never allocated.
_ERROR_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _permutation_scratch(weight):
    """Allocate the bounded scratch one column permutation writes through.

    Kept separate from :func:`_apply_column_permutation` so the only allocation
    happens before anything is mutated: a failure here leaves ``weight``
    untouched for the caller's CPU fallback (issue #4464).
    """

    rows, columns = weight.shape
    chunk = max(1, min(rows, _PERMUTE_CHUNK_VALUES // max(1, columns)))
    return torch.empty((chunk, columns), dtype=weight.dtype, device=weight.device), chunk


def _apply_column_permutation(weight, perm, scratch, chunk):
    """Apply ``weight = weight[:, perm]`` in place through ``scratch``.

    A column permutation never moves a value between rows, so each row chunk
    can be gathered into the scratch and written back.  That bounds the
    transient by ``_PERMUTE_CHUNK_VALUES`` instead of doubling the weight, and
    the result is bit-identical to the full gather.
    """

    rows = weight.shape[0]
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        view = scratch[: stop - start]
        torch.index_select(weight[start:stop], 1, perm, out=view)
        weight[start:stop].copy_(view)


def gather_symmetric_permutation(matrix: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Gather both axes into a new matrix using a bounded row workspace."""

    result = torch.empty_like(matrix, memory_format=torch.contiguous_format)
    scratch, chunk = _permutation_scratch(matrix)
    for start in range(0, matrix.shape[0], chunk):
        stop = min(start + chunk, matrix.shape[0])
        rows = scratch[: stop - start]
        torch.index_select(matrix, 0, perm[start:stop], out=rows)
        torch.index_select(rows, 1, perm, out=result[start:stop])
    return result


def _bounded_mean_abs_error(
    value: torch.Tensor,
    reference: torch.Tensor,
) -> float:
    """Mean absolute difference reduced over bounded row chunks."""

    if value.shape != reference.shape:
        raise ValueError(
            f"mean-abs-error shape mismatch: {tuple(value.shape)} vs {tuple(reference.shape)}"
        )
    total = reference.numel()
    rows = reference.shape[0] if reference.dim() > 0 else 0
    if total == 0 or rows == 0:
        return float("nan")
    per_row = total // rows
    step = max(1, _ERROR_CHUNK_ELEMENTS // max(1, per_row))
    # Accumulate the chunk sums on-device and read one scalar at the end, so
    # the bounded reduction does not add a host synchronization per chunk.
    abs_sum = torch.zeros((), dtype=torch.float32, device=value.device)
    for start in range(0, rows, step):
        stop = min(start + step, rows)
        abs_sum += (
            (value[start:stop] - reference[start:stop])
            .abs()
            .sum(dtype=torch.float32)
        )
    return float(abs_sum.item()) / float(total)


def recover_damped_hessian_factor(
    H: torch.Tensor,
    *,
    damp_percent: float,
    damp_auto_increment: float,
    name: str = "",
    npu_block_size: Optional[int] = None,
) -> Tuple[Optional[torch.Tensor], float]:
    """Damp ``H``'s diagonal and return its inverse-Cholesky factor.

    Shared by every quantizer that solves a layer Hessian: the configured
    ``damp_percent`` is probed first on the untouched diagonal, then the
    additive ``damp_auto_increment`` grid, then a diagonal floor. The
    diagonal is restored between attempts, so the selected candidate is
    reproducible from the original matrix. ``damp_auto_increment == 0`` is
    the explicit no-recovery control: one attempt, then ``None``.

    On Apple Silicon the factor is produced by the Metal path in
    :mod:`gptqmodel.utils.mlx_linalg`: the reversal identity
    ``chol_upper(H^-1) = P inv(chol_lower(P H P)) P`` collapses the classic
    ``cholesky -> cholesky_inverse -> cholesky`` triple into one Cholesky plus
    an exact-FP32 triangular inverse. It is both faster and measurably closer
    to the FP64 reference than the torch MPS sequence. A host Hessian is
    staged to MPS for the factorization, so a CPU-only calibration run picks
    the same path up. Anything that is not an exactly symmetric FP32 matrix
    falls back to the torch sequence.

    Returns ``(factor, used_damp)``; ``(None, 1.0)`` when no candidate works.
    ``H`` is mutated in place, ending on the last diagonal floor tried.
    """

    # The Metal path is probed once per Hessian: it needs an exactly
    # symmetric FP32 matrix and is only a win above a minimum size.
    metal_supported = None

    def use_metal() -> bool:
        nonlocal metal_supported
        if metal_supported is None:
            metal_supported = _mlx_linalg().metal_factor_supported(H)
        return metal_supported

    # Capture a writable view of the Hessian diagonal so we can restore it between attempts.
    diag_view = H.diagonal()
    orig_diag = diag_view.clone()
    max_floor_attempts = 6
    last_error = None
    damp_candidates = None
    damp_grid_skipped = False
    floor_base = None

    def try_damp(current_diag: torch.Tensor, mean: torch.Tensor, damp: float):
        """Return a Cholesky result for one grid value, restoring ``H``."""

        nonlocal last_error
        diag_view.add_(damp * mean)
        try:
            if H.device.type == "npu":
                return npu_inverse_cholesky_factor(
                    H,
                    block_size=npu_block_size,
                )

            if use_metal():
                # Same positive-definiteness probe, taken on the mirrored
                # matrix so the factor feeds the Metal inverse directly.
                factor, info = _mlx_linalg().reversed_cholesky_ex(H)
                info_value = int(info.item())
                if info_value != 0:
                    last_error = f"torch.linalg.cholesky_ex info={info_value}"
                    del factor
                    return None
                return factor

            # ``cholesky_ex`` reports a non positive-definite input through
            # ``info`` instead of raising, so failed probes stay cheap.
            H2, info = linalg_dispatch("cholesky_ex", H, check_errors=False)
            info_value = int(info.item())
            if info_value != 0:
                last_error = f"torch.linalg.cholesky_ex info={info_value}"
                del H2
                return None
            return H2
        except torch._C._LinAlgError as exc:
            last_error = exc
            return None
        finally:
            diag_view.copy_(current_diag)

    def inverse_factor(cholesky_result: torch.Tensor) -> torch.Tensor:
        """Finish only the selected successful candidate."""

        if H.device.type == "npu":
            return cholesky_result
        if use_metal():
            factor = _mlx_linalg().inverse_from_reversed_cholesky(cholesky_result, H)
            # ``cholesky_inverse`` raises on a singular factor; the Metal
            # kernel propagates inf/nan instead, so fail the candidate here to
            # keep the damp-retry walk identical.
            if not bool(torch.isfinite(factor).all().item()):
                raise torch._C._LinAlgError("non-finite Hessian inverse factor")
            return factor
        if H.device.type in ("cpu", "cuda"):
            # cholesky_inverse permits the factor as its output.
            # Reuse that buffer while keeping H intact for damp retries.
            native_inverse = native_supported(
                "cholesky_inverse", cholesky_result, out=cholesky_result
            )
            linalg_dispatch("cholesky_inverse", cholesky_result, out=cholesky_result)
            # The native Cholesky kernel returns a fresh tensor. Keep that
            # path where it runs; the Torch fallback accepts ``out`` and can
            # finish in place without a second matrix allocation.
            if native_supported("cholesky", cholesky_result, upper=True):
                return cholesky_upper(cholesky_result)
            f_contiguous = (
                cholesky_result.dim() == 2
                and cholesky_result.stride() == (1, cholesky_result.shape[0])
            )
            if cholesky_result.is_contiguous() and native_inverse:
                # The native inverse wrote a symmetric matrix in row-major
                # order. Torch's upper Cholesky on a row-major ``out`` allocates
                # a full matrix-sized temporary, while its column-major path
                # runs in place. The transpose view is the same symmetric
                # matrix and keeps the exact factor bits.
                upper_view = cholesky_result.mT
                return cholesky_upper(upper_view, out=upper_view)
            if cholesky_result.is_contiguous() or f_contiguous:
                return cholesky_upper(cholesky_result, out=cholesky_result)
            return cholesky_upper(cholesky_result)
        return cholesky_upper(linalg_dispatch("cholesky_inverse", cholesky_result))

    def try_factor(current_diag: torch.Tensor, mean: torch.Tensor, damp: float):
        """Return the finished inverse factor for one grid value, or ``None``.

        The cheap probe only proves the Cholesky factor exists. The legacy
        linear walk also required the inverse step to succeed, which can
        fail for Hessians with an extreme dynamic range even when the
        factorization itself reports success, so both steps must agree.
        """

        nonlocal last_error
        cholesky_result = try_damp(current_diag, mean, damp)
        if cholesky_result is None:
            return None
        try:
            return inverse_factor(cholesky_result)
        except torch._C._LinAlgError as exc:
            last_error = exc
            return None

    def legacy_damp_candidates() -> Optional[list[float]]:
        """Materialize the old additive grid without changing float rounding.

        Returns ``None`` when the increment needs more candidates than the
        work budget allows, so a misconfigured increment cannot allocate an
        unbounded list before the first probe.
        """

        # Repeated addition (not one multiply-add) keeps the selected damp
        # bit-identical to the former linear walk.
        values = [float(damp_percent)]
        increment = float(damp_auto_increment)
        if increment == 0.0:
            return values
        while True:
            next_damp = values[-1] + increment
            # The progress guard also makes malformed/non-finite increments
            # terminate instead of spinning forever.
            if not (values[-1] < next_damp < 1.0):
                return values
            if len(values) >= _DAMP_GRID_WORK_BUDGET:
                return None
            values.append(next_damp)

    def finish_damped_candidate(first_success: int, first_cholesky: torch.Tensor):
        """Finish the first grid value whose Cholesky factor also inverts.

        Bisection only checks the cheap factorization probe. If the selected
        factor still fails the inverse step, keep walking the legacy grid so
        the chosen ``damp`` stays identical to the former linear scan.
        """

        nonlocal last_error
        index = first_success
        cholesky_result = first_cholesky
        while index < len(damp_candidates):
            if cholesky_result is None:
                cholesky_result = try_damp(current_diag, mean, damp_candidates[index])
            if cholesky_result is None:
                index += 1
                continue
            try:
                return inverse_factor(cholesky_result), damp_candidates[index]
            except torch._C._LinAlgError as exc:
                last_error = exc
                cholesky_result = None
            index += 1
        return None

    def log_failure_diagnostics() -> float:
        """Run full-matrix diagnostics only after the healthy path failed.

        Healthy layers therefore never pay for these matrix-wide scans.
        """

        finite = bool(torch.isfinite(H).all().item())
        if not finite:
            log.error(
                f"Quantization: Module `{name}` -> Hessian contains non-finite values."
            )
        elif not torch.equal(H, H.mT):
            log.warn(
                f"Quantization: Module `{name}` -> Hessian is not exactly symmetric; "
                "recovery will not modify or symmetrize it."
            )

        base_abs_max = torch.max(orig_diag.abs()).item()
        if not math.isfinite(base_abs_max) or base_abs_max == 0.0:
            log.warn(
                f"Quantization: Module `{name}` -> Hessian diagonal is degenerate; "
                "using the minimum diagonal-floor scale."
            )
            return 1.0
        return base_abs_max

    attempt = 0
    while attempt <= max_floor_attempts:
        if attempt == 0:
            current_diag = orig_diag
        else:
            assert floor_base is not None
            floor_increment = floor_base * math.pow(10.0, attempt - 1)
            current_diag = torch.clamp(orig_diag + floor_increment, min=floor_increment)
            if attempt == 1:
                log.warn(
                    f"Quantization: Module `{name}` -> Applying Hessian diagonal floor (+{floor_increment:.2e}) to recover positive definiteness.")
            else:
                log.warn(
                    f"Quantization: Module `{name}` -> Increasing Hessian diagonal floor to +{floor_increment:.2e}.")

        diag_view.copy_(current_diag)
        mean = torch.mean(current_diag)
        initial_damp = float(damp_percent)
        # Probe the configured damp first, on the untouched diagonal.
        initial_factor = try_factor(current_diag, mean, initial_damp)
        if initial_factor is not None:
            return initial_factor, initial_damp

        if attempt == 0:
            # Defer matrix-wide scans and their host decisions until the
            # first Cholesky failure. The healthy path stays untouched.
            floor_base = log_failure_diagnostics() * 1e-6

        if float(damp_auto_increment) == 0.0:
            log.warn(
                f"Quantization: Module `{name}` -> Hessian Cholesky failed with "
                f"`damp_percent={initial_damp:.5f}` and no auto increment configured."
            )
        else:
            increment = float(damp_auto_increment)
            log.warn(
                f"Quantization: Module `{name}` -> Starting compatible damp recovery at "
                f"`damp_percent={initial_damp:.5f}`, increment step "
                f"`{float(damp_auto_increment):.5f}`."
            )

            # Recovery normally succeeds on the very next candidate, so
            # probe it before materializing the additive grid (#5790).
            next_damp = initial_damp + increment
            if initial_damp < next_damp < 1.0:
                next_factor = try_factor(current_diag, mean, next_damp)
                if next_factor is not None:
                    log.warn(
                        f"Quantization: Module `{name}` -> Damp recovery succeeded at "
                        f"`damp_percent={next_damp:.5f}` (started at {initial_damp:.5f})."
                    )
                    return next_factor, next_damp

            if damp_candidates is None and not damp_grid_skipped:
                damp_candidates = legacy_damp_candidates()
                if damp_candidates is None:
                    # The grid depends only on the configured damp and
                    # increment, so decide once instead of re-walking and
                    # re-logging for every diagonal-floor attempt.
                    damp_grid_skipped = True
                    minimum_increment = (1.0 - initial_damp) / (
                        _DAMP_GRID_WORK_BUDGET - 1
                    )
                    log.error(
                        f"Quantization: Module `{name}` -> Skipping damp recovery: "
                        f"`damp_auto_increment={increment:g}` needs more than "
                        f"{_DAMP_GRID_WORK_BUDGET} candidates before reaching 1.0. "
                        f"Use an increment of at least {minimum_increment:.3e} or a larger "
                        f"`damp_percent`."
                    )

            if damp_grid_skipped:
                attempt += 1
                continue

            if len(damp_candidates) > 1:
                # Cholesky success is monotone on this grid when the
                # diagonal mean is positive. Test the endpoint first,
                # then find the first successful legacy candidate.
                high = len(damp_candidates) - 1
                high_cholesky = try_damp(current_diag, mean, damp_candidates[high])
                if high_cholesky is not None:
                    low = 0  # The initial candidate already failed.
                    while high - low > 1:
                        middle = (low + high) // 2
                        middle_cholesky = try_damp(current_diag, mean, damp_candidates[middle])
                        if middle_cholesky is None:
                            low = middle
                        else:
                            high = middle
                            high_cholesky = middle_cholesky

                    selected = finish_damped_candidate(high, high_cholesky)
                    if selected is not None:
                        factor, used_damp = selected
                        log.warn(
                            f"Quantization: Module `{name}` -> Damp recovery succeeded at "
                            f"`damp_percent={used_damp:.5f}` (started at {initial_damp:.5f})."
                        )
                        return factor, used_damp

            log.warn(
                f"Quantization: Module `{name}` -> Damp recovery failed after reaching "
                f"`damp_percent={damp_candidates[-1]:.5f}`."
            )

        attempt += 1

    log.error(
        f"Quantization: Module `{name}` -> Hessian remained non positive-definite after diagonal floor attempts. "
        f"Last `damp_percent` tried = "
        f"{(damp_candidates[-1] if damp_candidates else float(damp_percent)):.5f}."
    )
    if last_error is not None:
        log.debug(f"Hessian failure detail: {last_error}")
    return None, 1.0


@dataclass(frozen=True)
class ReplayPackHandoff:
    """The two block-pass outputs the processor must keep distinct (#5960).

    ``replay`` is the source-dtype reconstruction installed as
    ``linear.weight`` for calibration replay. ``pack_source`` is the tensor
    the packers recover integer codes from: ``replay`` when narrowing to the
    source dtype is lossless, otherwise the exact pre-narrowing
    reconstruction. ``pack_source_is_replay`` records which case this is, so
    the processor never has to infer intent from an absent optional attribute.
    """

    replay: torch.Tensor
    pack_source: torch.Tensor
    pack_source_is_replay: bool


class _NativeInputQueue:
    """Index tagged captures by batch while retaining FIFO and untagged callers."""

    def __init__(self, entries):
        self._tagged = OrderedDict()
        self._positions = defaultdict(deque)
        self._untagged = deque()
        for index, entry in enumerate(entries):
            if isinstance(entry, tuple):
                batch_index, tensor = entry
                self._tagged[index] = (batch_index, tensor)
                self._positions[batch_index].append(index)
            else:
                self._untagged.append((index, entry))

    def take(self, batch_index, module_name):
        if not self._tagged and not self._untagged:
            raise RuntimeError(
                f"Quantization: Module `{module_name}` -> no native calibration input "
                f"remains for batch `{batch_index}`."
            )

        if self._tagged and batch_index is None:
            _, (batch_index, _) = next(iter(self._tagged.items()))
        positions = self._positions.get(batch_index)
        if positions:
            index = positions.popleft()
            if not positions:
                del self._positions[batch_index]
            return self._tagged.pop(index)[1]
        if self._untagged:
            first_untagged, _ = self._untagged[0]
            if not self._tagged or first_untagged < next(iter(self._tagged)):
                return self._untagged.popleft()[1]
        raise RuntimeError(
            f"Quantization: Module `{module_name}` -> no native calibration input "
            f"for batch `{batch_index}`."
        )


class GPTQ:
    #: Whether the capture hook must hand this task the module's forward output.
    #: GPTQ (and its GPTAQ/FOEM subclasses) accumulate only ``X^T X`` from the
    #: module input, so building a per-sample output slice is pure work: one
    #: ``kept_tokens x out_features`` copy per sample per hooked module, plus a
    #: ``nonzero`` sync for every boolean index on CUDA (#5724). A task that
    #: reads ``out`` sets this to ``True`` and the hook gathers it again.
    needs_module_output = False

    @property
    def H(self) -> Optional[torch.Tensor]:
        return self._hessian_state.hessian

    @H.setter
    def H(self, value: Optional[torch.Tensor]) -> None:
        if self._hessian_state.hessian is not value:
            self._hessian_state.cpu_after_oom = False
        self._hessian_state.hessian = value

    @H.deleter
    def H(self) -> None:
        self.H = None

    @property
    def hessian_on_cpu_after_oom(self) -> bool:
        """Only a failed CUDA allocation can exempt H from processor placement."""
        return self._hessian_state.cpu_after_oom

    def _can_retry_hessian_on_cpu(self, device: torch.device, exc: RuntimeError) -> bool:
        # Other solvers may require companion tensors on the same device.
        return (
            type(self) is GPTQ and getattr(self.qcfg, "gsq", None) is None
            and device.type == "cuda" and _is_memory_allocation_failure(exc)
        )

    @property
    def nsamples(self) -> int:
        return self._hessian_state.nsamples

    @nsamples.setter
    def nsamples(self, value: int) -> None:
        self._hessian_state.nsamples = int(value)

    @property
    def _device_hessian_partials(self) -> Dict[torch.device, torch.Tensor]:
        return self._hessian_state.device_partials

    @_device_hessian_partials.setter
    def _device_hessian_partials(
        self, value: Dict[torch.device, torch.Tensor]
    ) -> None:
        self._hessian_state.device_partials = value

    @property
    def _device_hessian_partial_ready(self) -> Dict[torch.device, Optional[torch.cuda.Event]]:
        return self._hessian_state.device_partial_ready

    @_device_hessian_partial_ready.setter
    def _device_hessian_partial_ready(self, value: Dict[torch.device, Optional[torch.cuda.Event]]) -> None:
        self._hessian_state.device_partial_ready = value

    @property
    def _hessian_ready_event(self) -> Optional[torch.cuda.Event]:
        return self._hessian_state.ready_event

    @_hessian_ready_event.setter
    def _hessian_ready_event(self, value: Optional[torch.cuda.Event]) -> None:
        self._hessian_state.ready_event = value

    @property
    def _deferred_hessian_sources(self) -> list[Tuple[torch.Tensor, Optional[torch.cuda.Event]]]:
        return self._hessian_state.deferred_sources

    @_deferred_hessian_sources.setter
    def _deferred_hessian_sources(self, value: list[Tuple[torch.Tensor, Optional[torch.cuda.Event]]]) -> None:
        self._hessian_state.deferred_sources = value

    @property
    def _device_sample_counts(self) -> Dict[torch.device, int]:
        return self._hessian_state.device_sample_counts

    @_device_sample_counts.setter
    def _device_sample_counts(self, value: Dict[torch.device, int]) -> None:
        self._hessian_state.device_sample_counts = value

    @property
    def _hessian_dirty(self) -> bool:
        return self._hessian_state.dirty

    @_hessian_dirty.setter
    def _hessian_dirty(self, value: bool) -> None:
        self._hessian_state.dirty = bool(value)

    @property
    def _final_hessian_device_hint(self) -> Optional[torch.device]:
        return self._hessian_state.final_device_hint

    @_final_hessian_device_hint.setter
    def _final_hessian_device_hint(
        self, value: Optional[torch.device]
    ) -> None:
        self._hessian_state.final_device_hint = (
            None if value is None else torch.device(value)
        )

    @staticmethod
    def resolve_module_source(module: nn.Module) -> nn.Module:
        """Resolve the dense module view GPTQ should quantize for one wrapper."""

        if isinstance(module, NamedModule):
            quant_source = module.state.get("quant_source_module")
            if isinstance(quant_source, nn.Module):
                return quant_source
            return module.module
        return module

    def __init__(self, module: nn.Module, qcfg: Optional[QuantizeConfig] = None, region_timer=None):
        self._hessian_state = _HessianAccumulatorState()
        self.lock = self._hessian_state.lock
        self._hessian_capture_enabled = True
        self._hessian_state_released = False
        self._hessian_accumulator_device: Optional[torch.device] = None
        self.region_timer = region_timer

        # self.num_tied_handles = 0
        # if qcfg.tied_gptq_handle is not None:
        #     qcfg.tied_gptq_handle.num_tied_handles += 1

        # Flags indicating issues
        # self.issue_zero_samples = False
        # self.issue_nan_hessian = False
        # self.issue_non_invertible = False

        # self.W = module.weight
        resolved_module = self.resolve_module_source(module)
        self.rows, self.columns = get_number_of_rows_and_cols(resolved_module)
        if isinstance(module, NamedModule):
            self.module = resolved_module
            self.name = module.name
            self._named_module = module
        else:
            self.name = HF_OPTIMUM
            self.module = resolved_module
            self._named_module = None

        self._original_rows = self.rows
        self._original_columns = self.columns
        if self._named_module is not None:
            pad_info = self._named_module.state.get("tp_pad_info")
        else:
            pad_info = getattr(self.module, "_tp_pad_info", None)
        if isinstance(pad_info, dict):
            pad_cols = int(pad_info.get("pad_cols", 0) or 0)
            pad_cols = max(pad_cols, 0)
        else:
            pad_info = None
            pad_cols = 0

        self._tp_pad_info = pad_info
        self._tp_pad_cols = pad_cols
        if self._tp_pad_cols:
            self.columns += self._tp_pad_cols

        module_device = get_device(self.module)
        setattr(self.module, "target_device", module_device)

        if module_device.type == "meta":
            self._final_hessian_device_hint = torch.device("cpu")
        else:
            self._final_hessian_device_hint = torch.device(module_device)

        self.validate_module(self.module)

        self.qcfg = qcfg if qcfg else QuantizeConfig()  # HF compat will not pass qcfg
        self._validate_act_group_aware_shape()

        drq_cfg = getattr(self.qcfg, "drq", None)
        self._drq_capture: Optional[DRQCapture] = None
        self.drq_diagnostics: Optional[Dict[str, Any]] = None
        self.osaq_diagnostics: Optional[Dict[str, Any]] = None
        if (
            drq_cfg is not None
            and not isinstance(self.module, nn.Embedding)
            and not isinstance(self.module, _ConvNd)
        ):
            capacity = int(drq_cfg.search_size) + 2 * int(drq_cfg.check_size)
            self._drq_capture = DRQCapture(
                self._original_columns,
                capacity=capacity,
                seed=int(drq_cfg.seed),
            )

        self.module_copy = None
        # The block pass publishes its replay/pack handoff here; the processor
        # takes it once after the last calibration forward (#5960).
        self._pending_replay_pack: Optional[ReplayPackHandoff] = None

        self.H = None
        self.nsamples = 0

        self.quantizer = self.create_quantizer(name=self.name)

        # fwd counter
        self.fwd_counter = 0

        self.fallback = self.qcfg.fallback
        self.expected_nsamples: Optional[float] = None
        # FEED marks an augmented task so the synthetic rows satisfy the
        # calibration-coverage gate; the original threshold fallback would
        # otherwise discard them and send starved experts back to RTN.
        self.feed_augmented = False
        self.feed_real_nsamples = 0
        self.feed_synthetic_nsamples = 0

        self.H: Optional[torch.Tensor] = None
        self._H_diag: Optional[torch.Tensor] = None

        # Store per-device Hessian contributions so multi-GPU calibration can
        # keep local accumulators and merge only once when quantization begins.
        self._device_hessian_partials: Dict[torch.device, torch.Tensor] = {}
        # Readiness events order stream-local writes before partial or final-H reads.
        self._device_hessian_partial_ready: Dict[torch.device, Optional[torch.cuda.Event]] = {}
        self._device_embedding_counts: Dict[torch.device, torch.Tensor] = {}
        self._device_sample_counts: Dict[torch.device, int] = {}
        self._hessian_total_samples: int = 0
        self._hessian_dirty: bool = False
        self._hessian_ready_event: Optional[torch.cuda.Event] = None
        # Keep asynchronous source tensors alive until their destination
        # stream has consumed them.  This is required for cross-device partial
        # reductions and leader->follower Hessian copies.
        self._deferred_hessian_sources: list[Tuple[torch.Tensor, Optional[torch.cuda.Event]]] = []
        self._shared_hessian_cache: Optional[SharedHessianFactorCache] = None
        self._shared_hessian_cache_disabled = False

        self._borrow_workspace_stats = {
            "requests": 0,
            "staging_requests": 0,
            "staging_hits": 0,
            "staging_misses": 0,
            "materialized_requests": 0,
            "materialized_hits": 0,
            "materialized_misses": 0,
        }
        self._borrow_workspace_totals = {
            "requests": 0,
            "materialized_hits": 0,
            "materialized_misses": 0,
            "staging_hits": 0,
            "staging_misses": 0,
        }
        self._borrow_workspace_last_summary: Optional[Dict[str, object]] = None
        self._borrow_workspace_stage_dtype: Optional[torch.dtype] = None
        self._borrow_workspace_last_chunk_rows: Optional[int] = None

    def share_hessian_state_from(self, source: "GPTQ") -> None:
        """Use one accumulator for projections fed by exactly the same rows."""

        if not isinstance(source, GPTQ) or source is self:
            raise TypeError("shared Hessian source must be another GPTQ capture")
        if self.columns != source.columns:
            raise ValueError("shared Hessian projections have different input widths")
        if (
            self.nsamples
            or self.H is not None
            or self._device_hessian_partials
            or self._device_sample_counts
        ):
            raise RuntimeError("cannot share a Hessian after capture has started")
        self._hessian_state.release()
        self._hessian_state = source._hessian_state
        self._hessian_state.users += 1
        self.lock = self._hessian_state.lock
        self._hessian_capture_enabled = False
        self._hessian_accumulator_device = source._hessian_accumulator_device

    def set_hessian_accumulator_device(
        self, device: torch.device | str | None
    ) -> None:
        target = None if device is None else torch.device(device)
        if (
            target is not None
            and target.type != "cpu"
            and target.index is None
        ):
            raise ValueError(
                f"GPTQ module `{getattr(self, 'name', '<unknown>')}`: the "
                "Hessian accumulator device "
                f"must name a concrete ordinal, got `{target}`. An index-less "
                "accelerator device resolves to the calling thread's current "
                "device, so data-parallel workers would key different GPUs "
                "under the same accumulator entry (#5093)."
            )
        current = self._hessian_accumulator_device
        if current is not None and target is not None and current != target:
            raise RuntimeError("shared Hessian accumulator ownership changed")
        self._hessian_accumulator_device = target
        if target is not None:
            self._final_hessian_device_hint = target

    @property
    def hessian_accumulator_device(self) -> Optional[torch.device]:
        return self._hessian_accumulator_device

    @property
    def hessian_is_shared(self) -> bool:
        return self._hessian_state.users > 1

    def _validate_act_group_aware_shape(self) -> None:
        if not getattr(self.qcfg, "act_group_aware", False):
            return

        group_size = int(getattr(self.qcfg, "group_size", -1) or -1)
        if group_size <= 0:
            raise ValueError(
                f"Quantization: Module `{self.name}` -> `act_group_aware=True` requires `group_size > 0`, "
                f"got `{group_size}`."
            )

    @staticmethod
    def validate_module(module):
        supported = isinstance(module, (nn.Embedding, nn.Linear, nn.Conv1d, nn.Conv2d)) or is_transformers_conv1d(module)
        assert supported, f"Unsupported quantization layer: {module}"
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            # Resolve the padding contract before calibration: a setting whose
            # im2col geometry cannot be reproduced must not silently capture a
            # Hessian for a different operator.
            conv_padding_pairs(module)

    # def has_hessian_issues(self) -> bool:
    #     return any([self.issue_zero_samples, self.issue_nan_hessian, self.issue_non_invertible])

    def create_quantizer(self, name: str) -> Quantizer:
        return Quantizer(qcfg=self.qcfg, name=name)

    def _magr_preprocess_weight(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """Preprocess the working weight, or return None without calibration energy."""

        cfg = self.qcfg.magr
        if not bool(torch.count_nonzero(self.H)):
            log.warn(
                "MagR: Module `%s` -> Hessian has no calibration energy; skipping MagR preprocessing.",
                self.name,
            )
            return None
        alpha = resolve_magr_alpha(cfg.alpha, self.qcfg.group_size, self.columns)
        if alpha == 0.0:
            return weight
        return magr_preprocess(
            weight,
            self.H,
            alpha=alpha,
            iterations=cfg.iterations,
            group_size=self.qcfg.group_size,
            hessian_scale=float(self.nsamples) / 2.0,
            work_dtype=torch.float64 if cfg.dtype == "float64" else torch.float32,
            device=cfg.device,
        )

    def _astro_preprocess_weight(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """Preprocess the working weight, or return None without calibration energy."""

        cfg = self.qcfg.astro
        if not bool(torch.count_nonzero(self.H)):
            log.warn(
                "Astro: Module `%s` -> Hessian has no calibration energy; skipping Astro preprocessing.",
                self.name,
            )
            return None
        if cfg.beta == 0.0:
            return weight
        return astro_preprocess(
            weight,
            self.H,
            beta=cfg.beta,
            iterations=cfg.iterations,
            group_size=self.qcfg.group_size,
            hessian_scale=float(self.nsamples) / 2.0,
            work_dtype=torch.float64 if cfg.dtype == "float64" else torch.float32,
            device=cfg.device,
        )

    def _osaq_preprocess_weight(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """Preprocess the working weight with OSAQ, or return None without energy."""

        cfg = getattr(self.qcfg, "osaq", None)
        if cfg is None:
            return None
        self._validate_osaq_order()
        if self.H is None or not bool(torch.count_nonzero(self.H)):
            log.warn(
                "OSAQ: Module `%s` -> Hessian has no calibration energy; skipping OSAQ preprocessing.",
                self.name,
            )
            self._record_osaq_skipped()
            return None
        columns = self._original_columns
        working = weight[:, :columns]
        result = osaq_preprocess(
            working,
            self.H[:columns, :columns],
            gamma=cfg.gamma,
            temperature=cfg.temperature,
            mu1=cfg.mu1,
            mu2=cfg.mu2,
            work_dtype=torch.float64 if cfg.dtype == "float64" else torch.float32,
            device=cfg.device,
            hessian_scale=0.5,
            return_aux=False,
            _output_buffer=working,
        )
        self.osaq_diagnostics = {
            "k": int(result.k),
            "total_energy": float(result.total_energy),
            "selected_energy": float(result.selected_energy),
            "energy_fraction": float(result.energy_fraction),
            "max_residual": float(result.max_residual),
            "skipped": bool(result.skipped),
        }
        if result.skipped:
            log.warn(
                "OSAQ: Module `%s` -> spectrum has no usable energy; skipping OSAQ preprocessing.",
                self.name,
            )
            del result
            return None
        if self._tp_pad_cols:
            # Padding is needed by the downstream block pass and stayed
            # untouched while OSAQ wrote the original columns in place.
            return weight
        return result.weight

    def _validate_osaq_order(self) -> None:
        """OSAQ requires the natural column order and non-static groups."""

        if getattr(self.qcfg, "osaq", None) is None:
            return
        if (
            getattr(self.qcfg, "desc_act", False)
            or getattr(self.qcfg, "act_group_aware", False)
            or getattr(self.qcfg, "static_groups", False)
        ):
            raise ValueError(
                "GPTQ: `osaq` requires natural column order (`desc_act=False`, "
                "`act_group_aware=False`) and `static_groups=False`."
            )

    def _record_osaq_skipped(self) -> None:
        """Record OSAQ diagnostics when preprocessing has no usable Hessian."""

        self.osaq_diagnostics = {
            "k": 0,
            "total_energy": 0.0,
            "selected_energy": 0.0,
            "energy_fraction": 0.0,
            "max_residual": 0.0,
            "skipped": True,
        }

    def prepare_block_grid(
        self,
        weight: torch.Tensor,
        hessian: Optional[torch.Tensor] = None,
        correction: Optional[torch.Tensor] = None,
        *,
        fit_whole_row: bool = True,
        energy: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Neutralize dead columns, then fit the grid the block pass reads.

        This is the one owner of the preparation order for the GPTQ family. A
        channel absent from every calibration sample has a zero Hessian
        diagonal; its weight must be zeroed *before* the range search, or it
        sets the per-channel scale every live column is quantized with
        (#5611, #5714). ``correction`` is GPTAQ/FOEM's method-specific
        ``dXXT`` matrix; it is neutralized in the same step so a correction
        cannot reintroduce a dead column after the grid was fitted.

        ``hessian=None`` is the Hessian-free path (for example the CPU retry
        after the Hessian was already neutralized): no dead columns are
        invented, the weight is only (re)measured. Grouped solvers pass
        ``fit_whole_row=False`` because their block loop fits each group it
        actually reads.

        Returns the boolean dead-column mask, or ``None`` when no Hessian was
        supplied.
        """

        dead_columns = None
        if hessian is not None:
            dead_columns = _neutralize_dead_columns(
                hessian,
                weight,
                *(() if correction is None else (correction,)),
            )
        if fit_whole_row:
            self._fit_weight_params(weight, energy=energy)
        return dead_columns

    def _fit_weight_params(
        self,
        weight: torch.Tensor,
        quantizer: Optional[Quantizer] = None,
        limits: Optional[FitLimits] = None,
        *,
        energy: Optional[torch.Tensor] = None,
    ) -> WeightGrid:
        """Fit a weight grid bounded by the dtype the reconstruction narrows to.

        Every weight fit in the GPTQ family goes through this entry: the block
        pass narrows its FP32 reconstruction back to ``self.module.weight.dtype``
        and the packers recover codes from that narrowed tensor, so a grid
        endpoint outside the dtype's finite range would store ``-inf`` and
        corrupt both replay and packing (#6001, #6012, #6020). Activations are
        never narrowed, so they keep the unconstrained grid.

        ``energy`` is the input energy of exactly the columns in ``weight``, in
        their current order (see ``_search_energy``). A caller that does not
        pass it gets an unweighted fit, so a solver that reorders columns
        cannot silently weight the wrong ones.
        """

        target = self.quantizer if quantizer is None else quantizer
        limits = limits or FitLimits.for_module(self.module)
        if energy is None or not target.perchannel:
            return target.fit_weight(weight, limits)
        return target.fit_weight(weight, limits, energy)

    def _search_energy(self, hessian: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Return each column's input energy for the scale search, or ``None``.

        Read it before dead columns are neutralized: neutralizing writes a
        placeholder on their diagonal that must not count as input energy.
        ``None`` keeps the fit unweighted (no calibration Hessian, or a config
        whose search does not use it).
        """

        if (
            hessian is None
            or not mse_uses_input_energy(self.qcfg)
            or mse_search_exponent(self.qcfg, True) <= 0.0
        ):
            return None
        return hessian_column_weights(hessian, self.columns)

    def shape(self):
        if hasattr(self, "module"):
            return self.module.weight.shape
        else:
            return (0, 0)

    def mock_hessian_inverse(self, H: torch.Tensor):
        """Mock hessian inverse for fast testing"""
        damp = self.qcfg.damp_percent
        # Return identity matrix instead of complex inversion
        identity = torch.eye(H.shape[0], dtype=torch.float32, device=H.device)
        return identity, damp

    def log_cpu_fallback(self, stage: str, source_device: torch.device) -> None:
        """Explain when a memory-heavy GPTQ step moves from CUDA to CPU."""

        log.warn(
            "Quantization: Module `%s` -> CUDA OOM during %s on %s; falling back to CPU. "
            "Due to this fallback, the calculation may take much longer than normal.",
            self.name,
            stage,
            source_device,
        )
        # A wide projection (e.g. a 40960-wide `down_proj`) needs three
        # `columns ** 2 * 4` buffers at once: the Hessian, the Cholesky factor
        # and the cuSOLVER workspace. The native caching allocator fails that
        # request on a busy multi-device run even with plenty of free memory.
        hint = large_hessian_alloc_hint()
        if hint is not None:
            log.warn("Quantization: Module `%s` -> %s", self.name, hint)

    def _run_with_accelerator_oom_cpu_fallback(
        self,
        compute: Callable[[], Any],
        *,
        source_device: torch.device,
        stage: str,
        prepare_cpu: Callable[[torch.device], None],
    ) -> Tuple[Any, bool]:
        """Run ``compute`` on the accelerator, retrying once on the host after an OOM.

        GPTAQ and FOEM re-implement the block pass but used to call
        ``hessian_inverse`` (and GPTAQ's native-delta product) without GPTQ's
        allocation guard, so a cuSOLVER/hipSOLVER workspace failure aborted a
        run GPTQ would have finished on CPU (issue #4604).

        ``prepare_cpu`` must move every tensor the retry reads (Hessian,
        weight, native delta, act-order permutations, static-group quantizers)
        to the host and rebind the caller's variables through ``nonlocal``.
        ``compute`` closes over those same variables, so its second invocation
        runs entirely on the host.
        """

        try:
            return compute(), False
        except RuntimeError as exc:
            if (
                source_device.type != "cuda"
                or not _is_memory_allocation_failure(exc)
            ):
                raise
            self.log_cpu_fallback(stage, source_device)
        # Leave the exception scope before retrying so the traceback releases
        # allocations that belonged to the failed solve.
        prepare_cpu(torch.device("cpu"))
        return compute(), True

    def _sanitize_scale_and_log(self, scale: torch.Tensor, zero: torch.Tensor):
        """Bypass zero scales and report the unstable module once per pass."""

        zero_mask = scale == 0
        if bool(zero_mask.any()):
            log.error(
                "Quantization: Module `%s` -> zero scale found and bypassed. "
                "This module may not be properly trained or received enough calibration data, "
                "causing unmanageable outliers. If this is a MoE module, please check with the "
                "model publisher and/or provide more calibration data.",
                self.name,
            )
        return _replace_zero_scale(scale, zero, zero_mask=zero_mask)

    def finalize_replay_pack(self, Q: torch.Tensor) -> ReplayPackHandoff:
        """Return the replay tensor and the explicit packing source for one pass.

        The packers never see the quantizer's integer codes: they recover
        them from ``linear.weight`` with ``round(Q / scale) + zero``. That
        round trip is exact only while half an ULP of the narrowed dtype is
        narrower than half a quantization step, which BF16 fails for 8-bit
        asymmetric codes. Keep the FP32 reconstruction for packing in that
        case; the replay parameter still receives the narrowed copy (#5721).

        Range is a separate constraint from code recovery. Every weight grid in
        this family is fitted through ``_fit_weight_params``, which bounds the
        selected codes by ``_finite_value_limit(self.module.weight.dtype)``, so
        this cast cannot turn a finite reconstruction into ``inf``. The cast is
        deliberately not followed by a clamp: changing the stored value
        without changing the selected code would desynchronize replay from the
        codes the packers recover.

        The returned handoff is also kept as the pass's pending result. The
        processor must consume it with :meth:`take_replay_pack`; a missing
        handoff is an error, never an implicit lossless replay (#5960).
        """

        if is_transformers_conv1d(self.module):
            Q = Q.t()

        if Q.shape != self.module.weight.shape:
            Q = Q.reshape(self.module.weight.shape)

        replay = Q.to(self.module.weight.dtype)
        if narrowing_loses_codes(self.module.weight.dtype, self.qcfg.bits, self.qcfg.sym):
            handoff = ReplayPackHandoff(
                replay=replay,
                pack_source=Q.detach(),
                pack_source_is_replay=False,
            )
        else:
            handoff = ReplayPackHandoff(
                replay=replay,
                pack_source=replay,
                pack_source_is_replay=True,
            )
        self._pending_replay_pack = handoff
        return handoff

    def take_replay_pack(self) -> ReplayPackHandoff:
        """Consume the pass's finalization handoff exactly once.

        The processor calls this after the last source forward and before it
        writes ``linear.weight``. A missing handoff is not a lossless replay:
        it means a solver bypassed :meth:`finalize_replay_pack`, so the exact
        codes may already have been lost in the source-dtype cast. Refuse to
        pack codes recovered from the replay copy in that case (#5960).
        """

        handoff = self._pending_replay_pack
        self._pending_replay_pack = None
        if handoff is None:
            raise RuntimeError(
                f"Quantization: Module `{self.name}` -> the block pass finished "
                "without a replay/pack handoff; refusing to pack codes recovered "
                "from the narrowed replay weight."
            )
        return handoff

    def release_replay_pack(self) -> None:
        """Drop an unconsumed handoff so no dense pack source survives a failure."""

        self._pending_replay_pack = None

    def _narrow_reconstruction(self, Q: torch.Tensor) -> torch.Tensor:
        """Adapter: publish the finalization handoff and return the replay copy."""

        return self.finalize_replay_pack(Q).replay

    def clone_module(self, copy=True, device: torch.device = None):
        if not device:
            device = self.module.weight.data.device

        # A cross-device clone is a peer copy; on an asymmetric ROCm link the
        # direct path segfaults, so go through the direction-aware helper.
        # Widen in the same transfer so a half-precision source does not hold
        # a full module-dtype copy beside the FP32 working weight.
        clone = safe_move_to(
            self.module.weight.data, device, dtype=torch.float32, copy=copy
        )

        if isinstance(self.module, nn.Embedding):
            clone = clone.t()

        if isinstance(self.module, _ConvNd):
            clone = clone.flatten(1)

        if is_transformers_conv1d(self.module):
            clone = clone.t()

        if self._tp_pad_cols:
            pad = torch.zeros(
                (clone.shape[0], self._tp_pad_cols),
                dtype=clone.dtype,
                device=clone.device,
            )
            clone = torch.cat((clone, pad), dim=1)

        # Fused block updates require contiguous columns; a Conv1D/embedding
        # transpose leaves the clone non-contiguous and the kernel rejects it.
        return clone.contiguous()

    @staticmethod
    def truncate_last_dim(tensor: torch.Tensor, length: int) -> torch.Tensor:
        if tensor.dim() == 0:
            return tensor

        trim = min(length, tensor.shape[-1])
        if trim == tensor.shape[-1]:
            return tensor

        return tensor.narrow(tensor.dim() - 1, 0, trim).contiguous()

    def pad_tp_features(self, inp: torch.Tensor) -> torch.Tensor:
        """Append the planned TP columns to a ``[features, tokens]`` batch.

        Plain GPTQ pads the feature axis while reshaping ``[tokens, features]``.
        GPTAQ and FOEM transpose first, so their accumulator receives
        ``[features, tokens]``; pad dimension 0 there instead, otherwise the
        batch cannot be added to the expanded ``self.columns`` Hessian (#5823).
        """

        if not self._tp_pad_cols:
            return inp
        pad = inp.new_zeros((self._tp_pad_cols, inp.shape[1]))
        return torch.cat((inp, pad), dim=0)

    def _take_native_input(self, batch_index: Optional[int]) -> torch.Tensor:
        """Consume the oldest native input tagged with the replay batch index."""

        if isinstance(self.native_inps, list):
            self.native_inps = _NativeInputQueue(self.native_inps)
        return self.native_inps.take(batch_index, self.name)

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        if not self._hessian_capture_enabled:
            return
        if self._drq_capture is not None:
            if row_weights is not None:
                raise ValueError(
                    "DRQ does not support weighted calibration rows "
                    "(attention-sink weighting or MoEQuant AGQ)."
                )
            self._drq_capture.add(inp, batch_index=batch_index)
        if isinstance(self.module, nn.Embedding):
            if row_weights is not None:
                raise ValueError("MoEQuant AGQ: embedding capture does not accept affinity weights.")
            del out
            token_count, counts, device = self.process_batch(inp, batch_index=batch_index)
            if token_count == 0 or counts is None:
                return

            dev = torch.device(device)
            with self.lock:
                self.fwd_counter += 1
                existing = self._device_embedding_counts.get(dev)
                if existing is None:
                    self._device_embedding_counts[dev] = counts
                else:
                    self._wait_partial_ready(dev)
                    existing.add_(counts)
                self._record_partial_ready(dev)
                self._device_sample_counts[dev] = self._device_sample_counts.get(dev, 0) + token_count
                self.nsamples += token_count
                self._hessian_dirty = True
            return

        # The partial is keyed by its capture source (see ``process_batch``).
        # Resolving it before the capture lets an existing same-device partial
        # absorb this batch in place (#5731).
        dev = torch.device(get_device(inp))

        with self._inplace_accumulation(dev) as target:
            batch_token_size, xtx, device = self.process_batch(
                inp, batch_index=batch_index, out=target, row_weights=row_weights,
            )
            if batch_token_size == 0 or xtx is None:
                return

            partial_device = xtx.device
            # ``process_batch`` detaches the product, which returns a new view
            # of the same allocation, so identity alone cannot tell whether the
            # batch was already accumulated into the partial.
            accumulated_in_place = self._same_storage(xtx, target)

            with self.lock:
                self._check_capture_valid()
                self.fwd_counter += 1

                if target is not None and not accumulated_in_place and self._hessian_state.uncounted_rows:
                    # A resumed capture returns the entire moved accumulator.
                    self._device_hessian_partials[dev] = xtx
                elif not accumulated_in_place:
                    existing = self._device_hessian_partials.get(dev)
                    if existing is None:
                        self._hessian_state.capture_failed = True
                        self._device_hessian_partials[dev] = xtx
                    else:
                        self._wait_partial_ready(dev, on=existing.device)
                        if existing.device != partial_device:
                            # The compute device can move between batches (for
                            # example after a CPU allocation fallback). Keep a
                            # single running sum per capture source instead of
                            # splitting it.
                            existing = safe_move_to(
                                existing, partial_device, dtype=torch.float32
                            )
                            self._device_hessian_partials[dev] = existing
                        # Stays set if an error leaves the sum updated but not counted.
                        self._hessian_state.capture_failed = True
                        existing.add_(xtx)
                        del xtx

                self._record_partial_ready(dev, on=partial_device)

                self._device_sample_counts[dev] = self._device_sample_counts.get(dev, 0) + batch_token_size
                self.nsamples += batch_token_size
                self._hessian_dirty = True
                self._hessian_state.capture_failed = False

    @staticmethod
    def _same_storage(left: object, right: object) -> bool:
        """True when two tensor objects are views of one allocation."""

        if not torch.is_tensor(left) or not torch.is_tensor(right):
            return False
        if left.device != right.device or tuple(left.shape) != tuple(right.shape):
            return False
        try:
            return left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
        except Exception:  # pragma: no cover - non-torch stand-ins
            return False

    def _can_accumulate_into(self, out: object, device: torch.device) -> bool:
        """True when ``out`` can receive this capture's GEMM in place (#5731)."""

        return (
            torch.is_tensor(out)
            and out.dtype == torch.float32
            and out.device == torch.device(device)
            and tuple(out.shape) == (self.columns, self.columns)
        )

    def _planned_partial_device(self, source: torch.device) -> torch.device:
        """Device ``process_batch`` will compute this source's product on."""

        accumulator = self._hessian_accumulator_device
        return torch.device(accumulator) if accumulator is not None else torch.device(source)

    def _prepare_inplace_partial(
        self,
        dev: torch.device,
        existing: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Return the partial this batch may accumulate into, else ``None``.

        Called with ``self.lock`` held. The returned tensor is the live
        per-device partial, so the caller must keep the lock until its GEMM has
        been enqueued: two concurrent ``addmm_`` writes into one accumulator
        would interleave. The previous writer's completion event is waited on
        before the write, mirroring the out-of-place merge.
        """

        if existing is None or existing.dtype != torch.float32:
            return None
        planned = self._planned_partial_device(dev)
        self._wait_partial_ready(dev, on=existing.device)
        if existing.device != planned:
            # Same rule as the merge path: one running sum per capture source,
            # moved to wherever this batch is computed.
            existing = safe_move_to(existing, planned, dtype=torch.float32)
            self._device_hessian_partials[dev] = existing
        if not self._can_accumulate_into(existing, planned):
            return None
        return existing

    def _check_capture_valid(self) -> None:
        if self._hessian_state.capture_failed:
            raise RuntimeError("Hessian capture failed after an in-place update; create a new capture.")

    @contextlib.contextmanager
    def _inplace_accumulation(self, dev: torch.device):
        """Yield the partial to accumulate into, holding the lock while it runs.

        ``None`` means this batch must allocate its own ``X^T X``; the lock is
        then released before the capture so a first batch keeps the previous
        concurrency.
        """

        self.lock.acquire()
        try:
            self._check_capture_valid()
            existing = self._device_hessian_partials.get(dev)
            target = self._prepare_inplace_partial(dev, existing)
        except BaseException:
            self.lock.release()
            raise
        if target is None:
            self.lock.release()
            yield None
            return
        self._hessian_state.uncounted_rows = False
        try:
            yield target
        except BaseException:
            if self._hessian_state.uncounted_rows:
                self._hessian_state.capture_failed = True
            raise
        finally:
            self.lock.release()

    @staticmethod
    def _cuda_event_for(device: torch.device) -> Optional[torch.cuda.Event]:
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            return None
        return torch.cuda.Event(blocking=False, interprocess=False)

    def _wait_partial_ready(
        self, device: torch.device, on: Optional[torch.device] = None
    ) -> None:
        """Wait for the partial keyed by ``device`` on the stream that reads it.

        The key is the capture source, which can differ from the device holding
        the partial when a Hessian owner is configured (#5518).
        """

        event = self._device_hessian_partial_ready.get(torch.device(device))
        if event is not None:
            target = torch.device(device if on is None else on)
            if target.type == "cuda":
                torch.cuda.current_stream(target).wait_event(event)
            else:
                event.synchronize()

    def _record_partial_ready(
        self, device: torch.device, on: Optional[torch.device] = None
    ) -> None:
        """Mark the partial keyed by ``device`` ready on its compute stream."""

        target = torch.device(device if on is None else on)
        event = self._cuda_event_for(target)
        if event is not None:
            event.record(torch.cuda.current_stream(target))
        # A later update or reduction waits for this partial's completion.
        self._device_hessian_partial_ready[torch.device(device)] = event

    def _wait_hessian_ready(self, consumer_device: torch.device) -> None:
        event = self._hessian_ready_event
        consumer_device = torch.device(consumer_device)
        if event is None:
            return
        if consumer_device.type == "cuda":
            # The event may have been recorded on another device.  Enqueue
            # the dependency on the stream that will consume the Hessian,
            # never on the producer/ready device's stream.
            torch.cuda.current_stream(consumer_device).wait_event(event)
        else:
            # A CPU consumer cannot enqueue a CUDA-stream dependency.  This
            # is an explicit cross-device consumption boundary, so wait only
            # for the producer event (never the whole device).
            event.synchronize()

    def _record_hessian_ready(self, device: torch.device) -> None:
        device = torch.device(device)
        event = self._cuda_event_for(device)
        if event is not None:
            event.record(torch.cuda.current_stream(device))
        # Consumers use this marker before reading the merged Hessian elsewhere.
        self._hessian_ready_event = event

    def _defer_hessian_sources(
        self,
        sources: list[torch.Tensor],
        event: Optional[torch.cuda.Event],
    ) -> None:
        if event is None:
            return
        # Keep sources alive until the consuming stream has finished reading them.
        self._deferred_hessian_sources.extend((source, event) for source in sources)

    def _reap_deferred_hessian_sources(self) -> None:
        if not self._deferred_hessian_sources:
            return
        pending = []
        for source, event in self._deferred_hessian_sources:
            # Poll completion so the hot path can release sources without syncing.
            if event is None or event.query():
                del source
            else:
                pending.append((source, event))
        self._deferred_hessian_sources = pending

    def _release_deferred_hessian_sources(self) -> None:
        """Synchronize and release sources before memory-heavy quantization."""

        if not self._deferred_hessian_sources:
            return
        for _, event in self._deferred_hessian_sources:
            if event is not None:
                event.synchronize()
        self._deferred_hessian_sources.clear()

    def preferred_staging_dtype(self, input_dtype: torch.dtype, device: torch.device) -> torch.dtype:
        device = torch.device(device)

        staging_dtype = self.qcfg.hessian.staging_dtype
        if staging_dtype == torch.float32:
            return torch.float32

        if input_dtype not in (torch.float16, torch.bfloat16):
            return torch.float32

        if staging_dtype == torch.bfloat16:
            if not _device_supports_bfloat16(device):
                return torch.float32
            return torch.bfloat16

        if staging_dtype == torch.float16:
            # float16 has a much narrower exponent range than bfloat16, so a
            # bf16 activation outside +/-65504 becomes inf when staged. Never
            # stage to a narrower-range dtype than the input.
            if input_dtype == torch.bfloat16:
                if not _device_supports_bfloat16(device):
                    return torch.float32
                return torch.bfloat16
            return torch.float16

        return torch.float32

    def resolve_hessian_chunk_size(self, rows: int, stage_dtype: torch.dtype) -> Optional[int]:
        if rows == 0:
            return None

        cfg_chunk = self.qcfg.hessian.chunk_size
        if cfg_chunk is not None:
            return max(1, min(cfg_chunk, rows))

        bytes_budget = self.qcfg.hessian.chunk_bytes
        if bytes_budget is not None:
            bytes_per_row = self.columns * torch.tensor([], dtype=stage_dtype).element_size()
            if bytes_per_row > 0:
                chunk_rows = bytes_budget // bytes_per_row
                if chunk_rows > 0:
                    return max(1, min(int(chunk_rows), rows))
            return 1

        return None

    @contextlib.contextmanager
    def borrow_materialized_chunk_fp32(
        self,
        chunk: torch.Tensor,
        rows: int,
    ) -> torch.Tensor:
        if rows == 0:
            yield chunk.new_zeros((0, self.columns), dtype=torch.float32)
            return

        device = chunk.device
        stage_dtype = self.preferred_staging_dtype(chunk.dtype, device)

        stats = self._borrow_workspace_stats
        stats["requests"] += 1

        with _lease_workspace(device, stage_dtype, self.columns, rows) as (
            staging_workspace,
            staging_reused,
        ):
            stats["staging_requests"] += 1
            if staging_reused:
                stats["staging_hits"] += 1
            else:
                stats["staging_misses"] += 1

            staging_view = staging_workspace[:rows, :]
            staging_view.copy_(chunk)

            if stage_dtype == torch.float32:
                stats["materialized_requests"] += 1
                if staging_reused:
                    stats["materialized_hits"] += 1
                else:
                    stats["materialized_misses"] += 1

                try:
                    yield staging_view
                finally:
                    # The lease records a completion event; no host wait is
                    # needed before returning the slot to the pool.
                    pass
            else:
                with _lease_workspace(
                    device,
                    torch.float32,
                    self.columns,
                    rows,
                ) as (
                    fp32_workspace,
                    fp32_reused,
                ):
                    stats["materialized_requests"] += 1
                    if fp32_reused:
                        stats["materialized_hits"] += 1
                    else:
                        stats["materialized_misses"] += 1

                    try:
                        fp32_view = fp32_workspace[:rows, :]
                        fp32_view.copy_(staging_view)
                        yield fp32_view
                    finally:
                        pass

    def sink_row_cap_median_multiple(self) -> Optional[float]:
        """Return the sink-row cap multiplier, or ``None`` when it does not apply.

        ``desc_act=True`` disables ``act_group_aware``, and with it the
        per-group scale protection that keeps a few massive-activation
        ("attention sink") rows from dominating ``X^T X``. Those rows then own
        the largest Hessian diagonal entries, so ``desc_act`` quantizes their
        columns first with a tiny ``Hinv[i, i]``; the resulting error is
        amplified into every column correlated with the sink and saturates it
        (issue #4742). Capping each row's norm bounds that contribution while
        keeping the sink direction in the Hessian.

        The cap is a no-op whenever ``act_group_aware`` is active (the default
        GPTQ path) so that configuration stays bit-identical.
        """

        qcfg = getattr(self, "qcfg", None)
        if qcfg is None or not qcfg.desc_act or qcfg.act_group_aware:
            return None

        multiple = getattr(qcfg.hessian, "sink_row_cap_median_multiple", None)
        if multiple is None:
            return None
        multiple = float(multiple)
        if multiple <= 0.0:
            return None
        return multiple

    def _sink_row_norms(
        self,
        matrix: torch.Tensor,
        chunk_size: Optional[int],
        *,
        feature_dim: int = 1,
    ) -> torch.Tensor:
        """Return range-safe per-row L2 norms, chunked without reading the host.

        ``feature_dim`` is the axis the norm reduces over; the other axis holds
        the rows. ``compute_hessian_xtx`` receives ``[rows, columns]``
        (``feature_dim=1``), while the GPTAQ/FOEM accumulators hold
        ``[columns, rows]`` (``feature_dim=0``) so both paths cap the same
        calibration tokens (#5769).
        """

        row_dim = 1 - feature_dim
        rows = matrix.shape[row_dim]
        features = matrix.shape[feature_dim]
        narrow_safe = matrix.dtype == torch.float16
        wide = not narrow_safe and matrix.device.type in ("cpu", "cuda")
        wide_chunks: list[torch.Tensor] = []
        if not wide:
            norms = torch.empty(rows, dtype=torch.float32, device=matrix.device)
        # Keep fallback staging bounded even when the caller accumulates the
        # Hessian in one chunk.
        step = chunk_size if chunk_size is not None else max(1, (1 << 20) // max(1, features))
        step = min(step, rows)
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            block = matrix[start:stop] if row_dim == 0 else matrix[:, start:stop]
            if wide:
                wide_chunks.append(range_safe_vector_norm_rows(block.movedim(feature_dim, -1)))
            elif narrow_safe:
                norms[start:stop] = linalg_dispatch(
                    "vector_norm", block, ord=2, dim=feature_dim, dtype=torch.float32
                )
            else:
                # Devices without FP64 can still avoid an overflowing
                # square by dividing each row by its maximum magnitude.
                block = block.float()
                largest = block.abs().amax(dim=feature_dim, keepdim=True)
                divisor = torch.where(torch.isfinite(largest) & (largest > 0.0), largest, 1.0)
                norms[start:stop] = (
                    torch.linalg.vector_norm(block / divisor, dim=feature_dim) * divisor.squeeze(feature_dim)
                )
        if wide:
            # Each GPU reduction already owns its result. Join the chunk
            # outputs once so a single chunk needs no extra allocation or copy.
            return wide_chunks[0] if len(wide_chunks) == 1 else torch.cat(wide_chunks)
        return norms

    def _sink_row_cap_state(
        self,
        matrix: torch.Tensor,
        chunk_size: Optional[int],
        *,
        feature_dim: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Resolve the batch-local norms and scalar threshold without a host read."""
        multiple = self.sink_row_cap_median_multiple()
        rows = matrix.shape[1 - feature_dim]
        if multiple is None or rows == 0:
            return None

        norms = self._sink_row_norms(matrix, chunk_size, feature_dim=feature_dim)
        # A single device sort provides both the median and nearest-rank
        # percentile for the whole batch, independently of the chunk layout.
        ordered = torch.sort(norms, stable=True).values
        median = ordered[(rows + 1) // 2 - 1]
        rank = max(1, min(rows, math.ceil(SINK_ROW_CAP_PERCENTILE / 100.0 * rows)))
        percentile = ordered[rank - 1]
        threshold = torch.minimum(percentile, median * multiple)
        if norms.dtype == torch.float64:
            # Retain the FP32 cutoff rounding while it fits in that range.
            narrow = torch.minimum(percentile.float(), median.float() * multiple)
            threshold = torch.where(torch.isfinite(narrow) & (narrow > 0.0), narrow, threshold)
        usable = torch.isfinite(norms).all() & torch.isfinite(threshold) & (threshold > 0.0)
        return norms, torch.where(usable, threshold, torch.full_like(threshold, float("inf")))

    def resolve_sink_row_cap_threshold(
        self,
        matrix: torch.Tensor,
        chunk_size: Optional[int],
        *,
        feature_dim: int = 1,
    ) -> Optional[torch.Tensor]:
        """Return min(p99.9 of row norms, multiple x median) for this batch."""
        state = self._sink_row_cap_state(matrix, chunk_size, feature_dim=feature_dim)
        return None if state is None else state[1]

    def resolve_sink_row_cap_scale(
        self,
        matrix: torch.Tensor,
        chunk_size: Optional[int],
        *,
        feature_dim: int = 1,
    ) -> Optional[torch.Tensor]:
        """Return a per-row clamp scale that caps sink-row norms, or ``None``.

        ``feature_dim=0`` serves the ``[columns, rows]`` activation layout used
        by GPTAQ and FOEM. Each scale applies to one calibration row.
        """
        state = self._sink_row_cap_state(matrix, chunk_size, feature_dim=feature_dim)
        if state is None:
            return None

        norms, threshold = state
        usable_rows = torch.isfinite(norms) & (norms > 0.0)
        ratio = (threshold / norms.clamp_min(torch.finfo(norms.dtype).tiny)).clamp(max=1.0)
        return torch.where(usable_rows, ratio, torch.ones_like(norms)).float()

    @staticmethod
    def _product_not_started(exc: BaseException, device: torch.device) -> bool:
        """Whether a failed CUDA product left its destination untouched.

        PyTorch allocates the BLAS workspace before it launches the product and
        reports a refusal as ``OutOfMemoryError``. An error raised by the BLAS
        library itself gives no such guarantee.
        """

        return device.type == "cuda" and isinstance(exc, torch.OutOfMemoryError)

    def compute_hessian_xtx(
        self,
        matrix: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        row_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return this batch's ``X^T X``, accumulating into ``out`` when given.

        ``out`` is an existing fp32 accumulator of the module's shape on the
        capture device -- the per-device partial. The GEMM then writes straight
        into it instead of materializing a second ``columns ** 2`` product that
        the caller adds afterwards, so a capture peaks at one Hessian instead
        of two (#5731). ``out`` is ignored when it does not match the capture,
        and the caller keeps merging the returned product as before.

        When a CUDA chunk cannot allocate, the capture resumes on CPU and
        returns the moved accumulator, including any supplied ``out``.
        ``uncounted_rows`` stays set while ``out`` may hold rows of this batch,
        so `_inplace_accumulation` refuses the capture if an error leaves it so.
        """

        if out is not None and not self._can_accumulate_into(out, matrix.device):
            out = None

        rows = matrix.shape[0]
        if rows == 0:
            if out is not None:
                return out
            return torch.zeros((self.columns, self.columns), dtype=torch.float32, device=matrix.device)

        row_scale = None
        if row_weights is not None:
            if (
                not torch.is_tensor(row_weights)
                or row_weights.ndim != 1
                or row_weights.numel() != rows
            ):
                raise ValueError(
                    "MoEQuant AGQ: row_weights must be a 1-D tensor with one entry per "
                    f"calibration row; got {type(row_weights).__name__} for {rows} rows."
                )
            if not torch.isfinite(row_weights).all():
                raise ValueError("MoEQuant AGQ: row_weights must be finite.")
            if bool((row_weights < 0).any()):
                raise ValueError("MoEQuant AGQ: row_weights must be non-negative.")
            row_scale = torch.sqrt(
                row_weights.to(device=matrix.device, dtype=torch.float32)
            )

        stage_dtype = self.preferred_staging_dtype(matrix.dtype, matrix.device)
        chunk_size = self.resolve_hessian_chunk_size(rows, stage_dtype)
        self._borrow_workspace_stage_dtype = stage_dtype
        self._borrow_workspace_last_chunk_rows = chunk_size if chunk_size is not None else rows

        cap_scale = self.resolve_sink_row_cap_scale(matrix, chunk_size)
        scale = cap_scale
        if row_scale is not None:
            scale = row_scale if scale is None else scale * row_scale

        if chunk_size is None:
            needs_copy = matrix.dtype != torch.float32
            mat32 = matrix.to(dtype=torch.float32)
            if scale is not None:
                # Fold the cap into the fp32 GEMM input instead of switching
                # to the chunk-workspace lease: an all-ones scale is a
                # bitwise no-op, and a capped batch keeps the single-GEMM
                # fast path (issue #4950).
                # ``matrix.to(float32)`` returns the caller's tensor unchanged
                # when it is already fp32 (and activations may be shared by
                # several projections), so this must be out of place.
                if needs_copy:
                    mat32.mul_(scale.unsqueeze(1))
                else:
                    mat32 = mat32 * scale.unsqueeze(1)
            # Determinism across processes comes from this fp32 X^T X GEMM
            # running on rocBLAS (see ``utils/rocm.py``). The quantization run
            # already holds the override for Hessian methods; this per-call
            # context keeps a direct Hessian computation on the deterministic
            # path too, and is a reference-counted no-op when nested.
            with quant_blas_backend(matrix.device):
                if out is not None:
                    # ``C += A^T A`` in the BLAS epilogue: no transient product
                    # and no second read-modify-write pass over the Hessian.
                    self._hessian_state.uncounted_rows = True
                    try:
                        out.addmm_(mat32.T, mat32)
                    except RuntimeError as exc:
                        if self._product_not_started(exc, matrix.device):
                            self._hessian_state.uncounted_rows = False
                        raise
                    xtx = out
                else:
                    # A first capture has no destination yet. Like the
                    # in-place accumulation, its product must bypass autocast.
                    xtx = torch.empty(
                        (self.columns, self.columns), dtype=torch.float32, device=mat32.device,
                    )
                    torch.mm(mat32.T, mat32, out=xtx)
            del mat32
            return xtx

        xtx_accum = (
            out
            if out is not None
            else torch.zeros((self.columns, self.columns), dtype=torch.float32, device=matrix.device)
        )

        start = 0
        while start < rows:
            rows_this = min(chunk_size, rows - start)
            source = matrix[start:start + rows_this]
            writing = written = False
            try:
                with self.borrow_materialized_chunk_fp32(source, rows_this) as materialized:
                    materialized32 = materialized
                    if scale is not None:
                        # The private workspace leaves the source unchanged.
                        materialized32.mul_(scale[start:start + rows_this].unsqueeze(1))
                    with quant_blas_backend(matrix.device):
                        writing = True
                        if out is not None:
                            self._hessian_state.uncounted_rows = True
                        xtx_accum.addmm_(materialized32.T, materialized32)
                        written = True
            except RuntimeError as exc:
                if writing:
                    resumable = not written and self._product_not_started(exc, matrix.device)
                else:
                    resumable = matrix.device.type == "cuda" and _is_memory_allocation_failure(exc)
                if not resumable:
                    raise
            else:
                start += rows_this
                continue

            if out is not None and start == 0:
                self._hessian_state.uncounted_rows = False
            # This chunk's product never started. Keep the committed prefix and
            # the original whole-batch scales, then retry this chunk on the host.
            # Leave the exception scope first to release its workspace lease.
            self.log_cpu_fallback("Hessian chunk", matrix.device)
            xtx_accum = safe_move_to(xtx_accum, torch.device("cpu"), dtype=torch.float32)
            matrix = matrix.to(device=torch.device("cpu"))
            if scale is not None:
                scale = scale.to(device=torch.device("cpu"))

        return xtx_accum

    def process_batch(
        self,
        inp: torch.Tensor,
        batch_index: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
        row_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[int, Optional[torch.Tensor], torch.device]:
        """Return ``(token_count, xtx_or_counts, partial_key_device)`` for one batch.

        ``partial_key_device`` is the *capture source* the activations came
        from. It is not necessarily the device that holds ``xtx``: a Hessian
        owner accumulates every replica's partial on one device but the partial
        stays keyed by its source, so reductions keep a fixed device order
        instead of following worker-thread arrival order (#5518).

        ``batch_index`` is the native-input pairing hook used by GPTAQ/FOEM;
        plain GPTQ does not use it. ``out`` is an existing accumulator the
        Hessian may be written into in place (#5731).
        """
        del batch_index
        inp_device = get_device(inp)

        if isinstance(self.module, nn.Embedding):
            token_ids = inp.reshape(-1).to(torch.long)
            token_count = token_ids.numel()
            device = torch.device(inp_device)
            if token_count == 0:
                return 0, None, device

            min_id, max_id = torch.aminmax(token_ids)
            if min_id.item() < 0 or max_id.item() >= self.columns:
                raise ValueError(
                    f"Embedding calibration token IDs must be in [0, {self.columns}); "
                    f"observed range [{min_id.item()}, {max_id.item()}]."
                )
            counts = torch.bincount(token_ids, minlength=self.columns).to(dtype=torch.float32)
            return token_count, counts, device

        #inp = inp.to(device=self.module.target_device, dtype=torch.float32)

        # input reshaping
        if isinstance(self.module, nn.Linear) or is_transformers_conv1d(self.module):
            reshaped_inp = inp.reshape(-1, inp.shape[-1])
        else:
            reshaped_inp = conv_patch_matrix(self.module, inp)

        # Delay dtype conversion until we materialize Hessian chunks to avoid unnecessary temporaries
        reshaped_inp = reshaped_inp.contiguous()
        if self._tp_pad_cols:
            pad = reshaped_inp.new_zeros((reshaped_inp.shape[0], self._tp_pad_cols))
            reshaped_inp = torch.cat((reshaped_inp, pad), dim=1)
            del pad
        source_device = torch.device(inp_device)

        # A Hessian owner moves the compute to one device, but the partial is
        # still keyed by the replica it came from so the final reduction has a
        # deterministic, thread-independent order (#5518).
        accumulator_device = self._hessian_accumulator_device
        if accumulator_device is not None and source_device != accumulator_device:
            reshaped_inp = reshaped_inp.to(
                device=accumulator_device,
                non_blocking=False,
            )

        batch_token_size = reshaped_inp.shape[0]

        if batch_token_size == 0:
            del reshaped_inp
            return 0, None, source_device

        if row_weights is not None:
            if (
                not torch.is_tensor(row_weights)
                or row_weights.ndim != 1
                or row_weights.numel() != batch_token_size
            ):
                raise ValueError(
                    "MoEQuant AGQ: row_weights must be a 1-D tensor with one entry per "
                    f"calibration row; got {type(row_weights).__name__} for "
                    f"{batch_token_size} rows."
                )
            if not torch.isfinite(row_weights).all():
                raise ValueError("MoEQuant AGQ: row_weights must be finite.")
            if bool((row_weights < 0).any()):
                raise ValueError("MoEQuant AGQ: row_weights must be non-negative.")
            if float(row_weights.sum().item()) <= 0.0:
                del reshaped_inp
                return 0, None, source_device
            row_weights = row_weights.to(device=reshaped_inp.device, dtype=torch.float32)

        try:
            xtx = self.compute_hessian_xtx(
                reshaped_inp, out=out, row_weights=row_weights
            ).to(dtype=torch.float32)
        except RuntimeError as exc:
            if (
                torch.device(inp_device).type == "cuda"
                and _is_memory_allocation_failure(exc)
                and not (out is not None and self._hessian_state.uncounted_rows)
            ):
                log.warn(
                    "GPTQ module '%s' fell back to CPU Hessian accumulation due to GPU OOM during batch processing.",
                    getattr(self, "name", "<unknown>"),
                )
                reshaped_inp_cpu = reshaped_inp.to(device=torch.device("cpu"))
                del reshaped_inp
                row_weights_cpu = (
                    row_weights.to(device=torch.device("cpu"))
                    if row_weights is not None
                    else None
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # ``out`` lives on the device that just failed; the retry has to
                # allocate its own product and be merged like a first batch.
                xtx = self.compute_hessian_xtx(
                    reshaped_inp_cpu, row_weights=row_weights_cpu
                ).to(dtype=torch.float32)
                xtx = xtx.detach()
                del reshaped_inp_cpu
            else:
                del reshaped_inp
                raise
        else:
            xtx = xtx.detach()
            del reshaped_inp

        self._snapshot_borrow_workspace_stats(context="process_batch")
        return batch_token_size, xtx, source_device

    def _select_hessian_target_device(self, requested: Optional[torch.device]) -> torch.device:
        with self.lock:
            if requested is not None:
                return torch.device(requested)

            hint = getattr(self, "_final_hessian_device_hint", None)
            if hint is not None:
                return torch.device(hint)

            if self._device_hessian_partials:
                partial_device = _ordered_partial_devices(self._device_hessian_partials)[0]
                return torch.device(partial_device)

            if self._device_embedding_counts:
                partial_device = _ordered_partial_devices(self._device_embedding_counts)[0]
                return torch.device(partial_device)

            return torch.device("cpu")

    def _captured_hessian_diagonal(
        self, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Fold the captured Hessian state into its diagonal.

        The low-sample fallback and SignRound only need per-channel input energy, so
        reduce the per-device ``XtX`` partials straight to a ``columns``
        vector instead of materializing the ``columns ** 2`` matrix that
        ``finalize_hessian`` would build (#5300). The result follows the same
        weighting as ``finalize_hessian``: an existing materialized ``H``
        contributes with its own sample count and each partial contributes
        ``2 / total_samples``.
        """

        with self.lock:
            self._check_capture_valid()
            self._reap_deferred_hessian_sources()
            previous_samples = self._hessian_total_samples
            new_samples = sum(self._device_sample_counts.values())
            total_samples = previous_samples + new_samples
            if total_samples == 0:
                return None

            diagonal = torch.zeros(self.columns, dtype=torch.float32, device=device)
            if (
                previous_samples
                and self.H is not None
                and self.H.dim() == 2
                and self.H.shape[0] == self.columns
            ):
                self._wait_hessian_ready(device)
                source = self.H.diagonal()
                if source.device != device or source.dtype != torch.float32:
                    source = safe_move_to(source, device, dtype=torch.float32)
                diagonal.add_(
                    source,
                    alpha=float(previous_samples) / float(total_samples),
                )

            for partial_device in _ordered_partial_devices(self._device_hessian_partials):
                partial = self._device_hessian_partials[partial_device]
                event = self._device_hessian_partial_ready.get(
                    torch.device(partial_device)
                )
                if event is not None:
                    if device.type == "cuda":
                        torch.cuda.current_stream(device).wait_event(event)
                    else:
                        event.synchronize()
                partial_diagonal = partial.diagonal()
                if partial_diagonal.device != device or partial_diagonal.dtype != torch.float32:
                    partial_diagonal = safe_move_to(partial_diagonal, device, dtype=torch.float32)
                diagonal.add_(partial_diagonal, alpha=2.0 / float(total_samples))
            return diagonal

    def materialize_global_hessian(self, target_device: Optional[torch.device] = None) -> None:
        with self.lock:
            self._check_capture_valid()
            self._reap_deferred_hessian_sources()
            # Select the destination under the same lock as partial-state reads;
            # this closes the GIL=0 window between device selection and merge.
            device = self._select_hessian_target_device(target_device)
            if isinstance(self.module, nn.Embedding):
                if not self._hessian_dirty and self._H_diag is not None:
                    self._wait_hessian_ready(device)
                    if self._H_diag.device != device:
                        source_diag = self._H_diag
                        self._H_diag = safe_move_to(self._H_diag, device)
                        self._record_hessian_ready(device)
                        self._defer_hessian_sources([source_diag], self._hessian_ready_event)
                    self.H = None
                    self.nsamples = self._hessian_total_samples
                    self._final_hessian_device_hint = device
                    return

                previous_samples = self._hessian_total_samples
                new_samples = sum(self._device_sample_counts.values())
                total_samples = previous_samples + new_samples
                reduction_sources = list(self._device_embedding_counts.values())
                source_diag: Optional[torch.Tensor] = None

                if self._H_diag is None or self._H_diag.shape != (self.columns,):
                    diag = torch.zeros(self.columns, dtype=torch.float32, device=device)
                    previous_samples = 0
                else:
                    existing_diag = self._H_diag
                    self._wait_hessian_ready(device)
                    diag = safe_move_to(existing_diag, device, dtype=torch.float32)
                    if diag is not existing_diag:
                        source_diag = existing_diag

                if total_samples == 0:
                    diag.zero_()
                else:
                    if previous_samples:
                        diag.mul_(float(previous_samples) / float(total_samples))
                    else:
                        diag.zero_()
                    for partial_device in _ordered_partial_devices(self._device_embedding_counts):
                        counts = self._device_embedding_counts[partial_device]
                        partial_event = self._device_hessian_partial_ready.get(torch.device(partial_device))
                        if partial_event is not None:
                            if device.type == "cuda":
                                torch.cuda.current_stream(device).wait_event(partial_event)
                            else:
                                partial_event.synchronize()
                        diag.add_(
                            safe_move_to(counts, device, dtype=torch.float32),
                            alpha=2.0 / float(total_samples),
                        )

                self._H_diag = diag
                self.H = None
                self.nsamples = total_samples
                self._hessian_total_samples = total_samples
                self._hessian_dirty = False
                self._final_hessian_device_hint = device
                self._device_embedding_counts.clear()
                self._device_sample_counts.clear()
                self._device_hessian_partial_ready.clear()
                self._record_hessian_ready(device)
                if source_diag is not None:
                    reduction_sources.insert(0, source_diag)
                self._defer_hessian_sources(reduction_sources, self._hessian_ready_event)
                return

            if not self._hessian_dirty and self.H is not None:
                self._wait_hessian_ready(device)
                if self.H.device != device:
                    source_hessian = self.H
                    retrying = self.hessian_on_cpu_after_oom
                    try:
                        self.H = safe_move_to(self.H, device)
                    except RuntimeError as exc:
                        if self.hessian_on_cpu_after_oom and self._can_retry_hessian_on_cpu(device, exc):
                            return
                        raise
                    self._record_hessian_ready(device)
                    if retrying:
                        # A later follower resolves its leader without a target.
                        self._final_hessian_device_hint = self.H.device
                    self._defer_hessian_sources([source_hessian], self._hessian_ready_event)
                return

            previous_samples = self._hessian_total_samples
            new_samples = sum(self._device_sample_counts.values())
            total_samples = previous_samples + new_samples

            self._wait_hessian_ready(device)

            # Reuse the existing tensor when possible to avoid an extra allocation.
            reuse_buffer = (
                self.H is not None
                and self.H.shape == (self.columns, self.columns)
                and self.H.device == device
            )
            reuse_partial = None
            if (
                self.H is None
                and total_samples > 0
                and self._device_hessian_partials
                and all(
                    torch.device(partial_device) == device
                    and partial.dtype == torch.float32
                    for partial_device, partial in self._device_hessian_partials.items()
                )
            ):
                first_partial_device = _ordered_partial_devices(
                    self._device_hessian_partials
                )[0]
                reuse_partial = self._device_hessian_partials[first_partial_device]
                partial_event = self._device_hessian_partial_ready.get(
                    torch.device(first_partial_device)
                )
                if partial_event is not None:
                    if device.type == "cuda":
                        torch.cuda.current_stream(device).wait_event(partial_event)
                    else:
                        partial_event.synchronize()

            cpu_after_oom = reuse_buffer and self.hessian_on_cpu_after_oom
            result_accum: torch.Tensor
            if reuse_buffer and self.H.dtype == torch.float32:
                result_accum = self.H
                if previous_samples:
                    result_accum.mul_(float(previous_samples) / float(total_samples))
                else:
                    result_accum.zero_()
            elif reuse_partial is not None:
                # All live partials already live on the target device, so the
                # first one can become the normalized Hessian instead of a
                # separate zero matrix that doubles the transient.
                result_accum = reuse_partial
                result_accum.mul_(2.0 / float(total_samples))
            else:
                try:
                    result_accum = torch.zeros(
                        (self.columns, self.columns),
                        dtype=torch.float32,
                        device=device,
                    )
                except RuntimeError as exc:
                    if not self._can_retry_hessian_on_cpu(device, exc):
                        raise
                    cpu_after_oom = True
                    device = torch.device("cpu")
                    self._wait_hessian_ready(device)
                    result_accum = torch.zeros(
                        (self.columns, self.columns),
                        dtype=torch.float32,
                        device=device,
                    )
                if previous_samples and self.H is not None:
                    source_hessian = self.H
                    try:
                        previous = safe_move_to(
                            source_hessian, device, dtype=torch.float32
                        )
                    except RuntimeError as exc:
                        if not self._can_retry_hessian_on_cpu(device, exc):
                            raise
                        cpu_after_oom = True
                        device = torch.device("cpu")
                        self._wait_hessian_ready(device)
                        result_accum = safe_move_to(result_accum, device)
                        previous = safe_move_to(source_hessian, device, dtype=torch.float32)
                    result_accum.add_(
                        previous,
                        alpha=float(previous_samples) / float(total_samples),
                    )
                    if previous is not source_hessian:
                        self._defer_hessian_sources(
                            [source_hessian], self._hessian_ready_event
                        )

            if total_samples == 0:
                self.H = result_accum
                self._hessian_state.cpu_after_oom = cpu_after_oom
                self.nsamples = 0
                self._hessian_total_samples = 0
                self._hessian_dirty = False
                self._final_hessian_device_hint = device
                self._device_hessian_partials.clear()
                self._device_sample_counts.clear()
                self._device_hessian_partial_ready.clear()
                self._record_hessian_ready(device)
                return

            # GPU workers can finish in a different order after restart. A
            # stable reduction order avoids changing floating-point rounding.
            reduction_sources = [
                partial
                for partial in self._device_hessian_partials.values()
                if partial is not reuse_partial
            ]
            # Reuse one staging buffer instead of allocating a temporary per
            # partial. With P2P enabled the copy is direct GPU-to-GPU; without
            # it the regular ``to(device)`` fallback below still applies.
            reduction_staging = None
            if result_accum.device.type == "cuda" and len(reduction_sources) > 1:
                try:
                    if p2p_all_enabled(
                        [
                            *[partial.device for partial in reduction_sources],
                            result_accum.device,
                        ]
                    ):
                        # Avoid turning a memory-tight layer into an avoidable
                        # OOM: only allocate the staging buffer when the device
                        # has room for it.
                        staging_bytes = result_accum.numel() * result_accum.element_size()
                        free_bytes, _ = torch.cuda.mem_get_info(result_accum.device)
                        if free_bytes > staging_bytes * 1.1:
                            reduction_staging = torch.empty_like(result_accum)
                except Exception:
                    reduction_staging = None
            for partial_device in _ordered_partial_devices(self._device_hessian_partials):
                partial = self._device_hessian_partials[partial_device]
                if partial is reuse_partial:
                    continue
                partial_device = torch.device(partial_device)
                partial_event = self._device_hessian_partial_ready.get(partial_device)
                if partial_event is not None:
                    if result_accum.device.type == "cuda":
                        torch.cuda.current_stream(result_accum.device).wait_event(partial_event)
                    else:
                        partial_event.synchronize()
                if partial.device != result_accum.device or partial.dtype != torch.float32:
                    if reduction_staging is not None and partial.device.type == "cuda":
                        reduction_staging.copy_(partial, non_blocking=True)
                        result_accum.add_(
                            reduction_staging,
                            alpha=2.0 / float(total_samples),
                        )
                    else:
                        try:
                            staged = safe_move_to(partial, result_accum.device, dtype=torch.float32)
                        except RuntimeError as exc:
                            if not self._can_retry_hessian_on_cpu(result_accum.device, exc):
                                raise
                            # Keep the partials already reduced and finish on the host.
                            cpu_after_oom = True
                            reduction_staging = None
                            result_accum = safe_move_to(result_accum, torch.device("cpu"))
                            if partial_event is not None:
                                partial_event.synchronize()
                            staged = safe_move_to(partial, result_accum.device, dtype=torch.float32)
                        result_accum.add_(staged, alpha=2.0 / float(total_samples))
                        del staged
                else:
                    result_accum.add_(partial, alpha=2.0 / float(total_samples))
            del reduction_staging

            self.H = result_accum
            self._hessian_state.cpu_after_oom = cpu_after_oom
            self.nsamples = total_samples
            self._hessian_total_samples = total_samples
            self._hessian_dirty = False
            self._final_hessian_device_hint = result_accum.device
            self._device_hessian_partials.clear()
            self._device_hessian_partial_ready.clear()
            self._device_sample_counts.clear()
            self._record_hessian_ready(result_accum.device)
            self._defer_hessian_sources(reduction_sources, self._hessian_ready_event)
            del result_accum

    def adopt_hessian_from(self, leader: "GPTQ") -> None:
        """Replace this task's Hessian statistics with a private copy of ``leader``'s.

        Both modules must consume the identical input tensor (see ``:in=<tag>`` in
        ``module_tree``). The copy is independent because :meth:`quantize` mutates
        ``self.H`` in place and :meth:`free` drops it.
        """
        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"GPTQ: cannot share Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )

        leader.materialize_global_hessian()
        with leader.lock:
            source = leader.H
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            if source is None:
                source = leader.create_H(None)

            target_device = self._select_hessian_target_device(getattr(self.module, "target_device", None))
            # The follower's destination stream consumes ``source``.  Queue
            # the leader readiness dependency there before an asynchronous
            # cross-device copy, rather than waiting on the leader stream.
            leader._wait_hessian_ready(target_device)
            try:
                copy = safe_move_to(
                    source.detach(),
                    target_device,
                    dtype=torch.float32,
                    copy=True,
                    non_blocking=(target_device.type == "cuda" and source.device.type == "cuda"),
                )
            except RuntimeError as exc:
                if not self._can_retry_hessian_on_cpu(target_device, exc):
                    raise
                cpu = torch.device("cpu")
                leader._wait_hessian_ready(cpu)
                copy = safe_move_to(source.detach(), cpu, dtype=torch.float32, copy=True)

        with self.lock:
            self.H = copy
            self._hessian_state.cpu_after_oom = target_device.type == "cuda" and copy.device.type == "cpu"
            self.nsamples = nsamples
            self._hessian_total_samples = nsamples
            self.fwd_counter = fwd_counter
            self._device_hessian_partials.clear()
            self._device_hessian_partial_ready.clear()
            self._device_sample_counts.clear()
            self._hessian_dirty = False
            self._final_hessian_device_hint = copy.device
            self._record_hessian_ready(copy.device)
            self._defer_hessian_sources([source], self._hessian_ready_event)

        # Adoption is the last consumer of the leader's reduction partials and
        # of the follower's reference to ``leader.H``.  Release both now rather
        # than at each task's own ``quantize()``: otherwise every leader/
        # follower pair keeps leader H + leader partial + follower copy alive
        # simultaneously until quantization begins.  Both registries only hold
        # sources that a consuming stream may still be reading, so the
        # synchronizing release is safe here and drops no live Hessian.
        with leader.lock:
            leader._release_deferred_hessian_sources()
        with self.lock:
            self._release_deferred_hessian_sources()

    def attach_shared_hessian_cache(self, cache: Optional[SharedHessianFactorCache]) -> None:
        """Attach the current layer/group cache to this task."""

        with self.lock:
            self._shared_hessian_cache = cache
            self._shared_hessian_cache_disabled = False

    def clear_shared_hessian_cache(self) -> None:
        with self.lock:
            self._shared_hessian_cache = None
            self._shared_hessian_cache_disabled = False

    def _shared_factor_key(self, ordering: str) -> Tuple[Any, ...]:
        """Return a complete same-device compatibility key for a factor."""

        hessian = self.qcfg.hessian
        return (
            self._shared_hessian_cache.generation if self._shared_hessian_cache else None,
            self._shared_hessian_cache.cohort if self._shared_hessian_cache else None,
            self._shared_hessian_cache.leader if self._shared_hessian_cache else None,
            tuple(self.H.shape) if self.H is not None else None,
            self.H.dtype if self.H is not None else None,
            # Include device identity so a factor is reused only on its device.
            self.H.device.type if self.H is not None else None,
            self.H.device.index if self.H is not None else None,
            ordering,
            int(self.qcfg.group_size),
            bool(self.qcfg.desc_act),
            bool(self.qcfg.act_group_aware),
            float(self.qcfg.damp_percent),
            float(self.qcfg.damp_auto_increment),
            bool(self.qcfg.mock_quantization),
            str(hessian.staging_dtype),
            hessian.chunk_size,
            hessian.chunk_bytes,
        )

    def _shared_factor_or_local(self, ordering: str, producer: Callable[[], Any]) -> Any:
        cache = self._shared_hessian_cache
        if cache is None or self._shared_hessian_cache_disabled:
            return producer()
        try:
            return cache.get_or_compute(
                self._shared_factor_key(ordering),
                producer,
            )
        except RuntimeError as exc:
            # Memory/CPU fallback paths must not leave a partially computed
            # artifact visible to sibling tasks.
            if _is_memory_allocation_failure(exc):
                self._shared_hessian_cache_disabled = True
            raise

    def _disable_shared_hessian_cache(self) -> None:
        self._shared_hessian_cache_disabled = True

    def finalize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        self.materialize_global_hessian(target_device=target_device)
        if isinstance(self.module, nn.Embedding):
            assert self._H_diag is not None
            return self._H_diag
        if self.H is None:
            self.H = self.create_H(target_device)
        return self.H

    def snapshot_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Return a normalized Hessian without changing the live capture.

        Durable capture-frontier writers use this to stream one Hessian at a
        time to host storage.  Unlike :meth:`finalize_hessian`, this method
        deliberately leaves ``H`` and the per-device partials in place so the
        subsequent quantization pass can consume the original device-local
        capture without retaining every Hessian in host memory.

        Both the already-finalized contribution (``self.H`` or ``self._H_diag``)
        and any partials collected after it are merged by their own sample
        counts, mirroring :meth:`materialize_global_hessian`.  Embedding
        captures use the same count-derived diagonal normalization as
        :meth:`finalize_hessian`.
        """

        with self.lock:
            self._check_capture_valid()
            device = self._select_hessian_target_device(target_device)

            if isinstance(self.module, nn.Embedding):
                if not self._hessian_dirty and self._H_diag is not None:
                    self._wait_hessian_ready(device)
                    source_diag = self._H_diag
                    result = source_diag.detach().to(device=device, dtype=torch.float32)
                    if result.data_ptr() == source_diag.data_ptr():
                        # `.to()` is a no-op that returns the live diagonal
                        # itself when the device and dtype already match. The
                        # snapshot outlives the capture, so detach it from the
                        # storage that later finalization mutates in place.
                        result = result.clone()
                    elif result.device != source_diag.device or result.dtype != source_diag.dtype:
                        event = self._cuda_event_for(device)
                        if event is not None:
                            event.record(torch.cuda.current_stream(device))
                        self._defer_hessian_sources([source_diag], event)
                    return result

                finalized_samples, pending_samples = self._snapshot_sample_counts()
                total_samples = finalized_samples + pending_samples
                diag = torch.zeros(self.columns, dtype=torch.float32, device=device)
                if total_samples == 0:
                    return diag

                sources: list[torch.Tensor] = []
                if finalized_samples and self._H_diag is not None:
                    self._wait_hessian_ready(device)
                    source_diag = self._H_diag
                    previous = safe_move_to(source_diag, device, dtype=torch.float32)
                    diag.add_(
                        previous,
                        alpha=float(finalized_samples) / float(total_samples),
                    )
                    if previous is not source_diag:
                        sources.append(source_diag)

                for partial_device in _ordered_partial_devices(self._device_embedding_counts):
                    counts = self._device_embedding_counts[partial_device]
                    partial_event = self._device_hessian_partial_ready.get(
                        torch.device(partial_device)
                    )
                    if partial_event is not None:
                        if device.type == "cuda":
                            torch.cuda.current_stream(device).wait_event(partial_event)
                        else:
                            partial_event.synchronize()
                    diag.add_(
                        safe_move_to(counts, device, dtype=torch.float32),
                        alpha=2.0 / float(total_samples),
                    )
                event = self._cuda_event_for(device)
                if event is not None:
                    event.record(torch.cuda.current_stream(device))
                self._defer_hessian_sources(sources, event)
                return diag

            if not self._hessian_dirty and self.H is not None:
                self._wait_hessian_ready(device)
                source = self.H
                result = source.detach().to(device=device, dtype=torch.float32)
                if result.data_ptr() == source.data_ptr():
                    # Same device and dtype: `.to()` returned the live Hessian,
                    # which `materialize_global_hessian` mutates in place on the
                    # next finalization. The snapshot must be independent.
                    result = result.clone()
                elif result.device != source.device:
                    event = self._cuda_event_for(device)
                    if event is not None:
                        event.record(torch.cuda.current_stream(device))
                    self._defer_hessian_sources([source], event)
                return result

            finalized_samples, pending_samples = self._snapshot_sample_counts()
            total_samples = finalized_samples + pending_samples
            result = torch.zeros(
                (self.columns, self.columns),
                dtype=torch.float32,
                device=device,
            )
            if total_samples == 0:
                return result

            sources = list(self._device_hessian_partials.values())
            if finalized_samples and self.H is not None:
                self._wait_hessian_ready(device)
                source_hessian = self.H
                previous = safe_move_to(source_hessian, device, dtype=torch.float32)
                result.add_(
                    previous,
                    alpha=float(finalized_samples) / float(total_samples),
                )
                if previous is not source_hessian:
                    sources.insert(0, source_hessian)
            for partial_device in _ordered_partial_devices(self._device_hessian_partials):
                partial = self._device_hessian_partials[partial_device]
                event = self._device_hessian_partial_ready.get(torch.device(partial_device))
                if event is not None:
                    if device.type == "cuda":
                        torch.cuda.current_stream(device).wait_event(event)
                    else:
                        event.synchronize()
                result.add_(
                    safe_move_to(partial, device, dtype=torch.float32),
                    alpha=2.0 / float(total_samples),
                )
            event = self._cuda_event_for(device)
            if event is not None:
                event.record(torch.cuda.current_stream(device))
            self._defer_hessian_sources(sources, event)
            return result

    def _snapshot_sample_counts(self) -> Tuple[int, int]:
        """Return the finalized and pending sample counts of the live capture."""

        finalized_samples = self._hessian_total_samples
        pending_samples = sum(self._device_sample_counts.values())
        if finalized_samples + pending_samples != self.nsamples:
            raise RuntimeError(
                f"Hessian snapshot sample-count drift: finalized={finalized_samples}, "
                f"partials={pending_samples}, capture={self.nsamples}"
            )
        return finalized_samples, pending_samples

    def create_H(self, target_device):
        return torch.zeros((self.columns, self.columns), dtype=torch.float32,
                           device=self._select_hessian_target_device(target_device))

    def _apply_drq(
        self,
        Q: torch.Tensor,
        scale: torch.Tensor,
        zero: torch.Tensor,
        g_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = getattr(self.qcfg, "drq", None)
        if cfg is None or self._drq_capture is None:
            return Q, scale
        try:
            rows = self._drq_capture.finalize()
            columns = Q.shape[1]
            bits = int(self.qcfg.bits)
            max_code = (1 << bits) - 1
            group_map = g_idx.to(device=Q.device, dtype=torch.long).reshape(-1)
            if group_map.numel() != columns:
                raise ValueError(
                    f"DRQ: g_idx length {group_map.numel()} does not match {columns}."
                )
            scale = scale.to(device=Q.device, dtype=torch.float32)
            zero = zero.to(device=Q.device, dtype=torch.float32)
            weight_dtype = self.module.weight.dtype
            stored_scales = gptq_storage_scales(
                scale,
                zero,
                maxq=max_code,
                sym=bool(self.qcfg.sym),
                format_code=getattr(self.qcfg, "format", FORMAT.GPTQ),
                weight_dtype=weight_dtype,
                name=f"{self.name}.scales",
            )
            zero_cols = zero.index_select(1, group_map)

            def pack_codes(weight: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
                grid_cols = grid.float().index_select(1, group_map)
                return ((weight.float() + zero_cols * grid_cols) / grid_cols).round().clamp_(0, max_code).long()

            # The base packer recovers codes on the fitted grid. DRQ scores the
            # resulting codes on the rounded checkpoint grid.
            codes = pack_codes(Q.to(dtype=weight_dtype), scale)
            limit = float(torch.finfo(weight_dtype).max)
            steps = finite_grid_steps(stored_scales.float(), limit).clamp_(max=max_code)
            zero_int = zero.long()
            step_int = steps.to(dtype=torch.int64)
            code_lo = (zero_int - step_int).clamp_(0, max_code)
            code_hi = (zero_int + step_int).clamp_(0, max_code)

            target = self.clone_module(device=Q.device)
            if self._tp_pad_cols:
                target = target[:, : self._original_columns]

            work_dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
            tolerance = (
                float(cfg.tolerance)
                if cfg.tolerance is not None
                else 0.03
            )
            result = refine_drq(
                weight=target,
                codes=codes,
                scales=stored_scales,
                zeros=zero,
                g_idx=g_idx,
                bits=bits,
                group_size=int(self.qcfg.group_size),
                rows=rows,
                alpha=float(cfg.alpha),
                beta=float(cfg.beta),
                rounds=int(cfg.rounds),
                shortlist=int(cfg.shortlist),
                fractions=(1.0 / 32.0, 1.0 / 16.0, 1.0 / 8.0, 1.0 / 4.0, 0.5, 1.0),
                tolerance=tolerance,
                work_dtype=work_dtype,
                search_size=int(cfg.search_size),
                check_size=int(cfg.check_size),
                seed=int(cfg.seed),
                code_lo=code_lo,
                code_hi=code_hi,
            )
            replay = result.weight.to(dtype=weight_dtype)
            if not torch.equal(pack_codes(replay, stored_scales), result.codes):
                raise ValueError("DRQ: refined codes do not round-trip through the GPTQ packer.")
            self.drq_diagnostics = dict(result.diagnostics)
            # Give the base packer the same scale that generated the replay
            # weight. The FP16 scale is already in its final stored form.
            return replay, stored_scales
        finally:
            self._drq_capture.release()

    def _fallback_quantize(
        self,
        strategy: FallbackStrategy,
        blocksize: int,
        target_device: Optional[torch.device] = None,
        hessian_diag: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
    ):
        """Apply a lightweight quantization fallback using the requested strategy.

        ``weight`` supplies a prepared working copy when the caller has one.
        ``target_device`` is the device the weight clone is quantized on; when
        None it is taken from ``self.H`` if present, else the weight.
        ``hessian_diag`` supplies the captured Hessian diagonal when the full
        matrix has already been released (the low-sample fallback path). When
        present it is preferred over ``self.H``: the diagonal is reduced from
        the live capture immediately before this call, so it also includes
        batches captured after an earlier ``finalize_hessian()``, while
        ``self.H`` is only the last finalized snapshot.

        A block that is smoothed is fitted inside the normalized domain and
        restored afterwards, so it derives one ``FitLimits`` from that block's
        factor. Both the storage floor and the finite replay magnitude come
        from the same derivation; splitting them would let a restored code
        leave the module dtype (#6020).
        """
        maxq = 2 ** self.qcfg.bits - 1
        sigma = 3.0
        effective_group_size = self.qcfg.group_size if self.qcfg.group_size != -1 else self.columns
        start_time = time.time()
        smooth_method = getattr(self.fallback, "smooth", None)
        search_mse = isinstance(smooth_method, SmoothMSE) and smooth_applies(
            smooth_method, effective_group_size
        )
        mse_steps = 32
        mse_maxshrink = 0.8
        if isinstance(smooth_method, SmoothMSE):
            mse_steps = smooth_method.steps
            mse_maxshrink = smooth_method.maxshrink

        if target_device is None:
            target_device = self.H.device if self.H is not None else self.module.weight.device
        # When the Hessian exists its diagonal is the exact input-channel
        # importance for the layer's output error, so weight the SmoothMSE
        # objective with it instead of averaging every channel equally. A
        # fallback without captured activations uses the weight-magnitude
        # proxy instead of the harmful uniform mean. Resolve the diagonal
        # before cloning so the full matrix is released before the weight
        # clone and output buffers overlap it (#5778).
        col_weights = None
        if search_mse:
            col_weights = hessian_column_weights(
                hessian_diag, self.columns, device=target_device
            )
            if col_weights is None:
                col_weights = hessian_column_weights(
                    self.H, self.columns, device=target_device
                )
        self.H = None
        if weight is None:
            W = self.clone_module(device=target_device)
            # The clone is owned by this pass, so the quantized columns can
            # overwrite it in place instead of allocating a second FP32 plane.
            Q = W
        else:
            # The caller supplies a prepared working copy, so the quantized
            # columns overwrite it in place instead of allocating a second
            # FP32 output plane beside it.
            W = safe_move_to(weight, target_device, dtype=torch.float32)
            Q = W
        scale_chunks = []
        zero_chunks = []
        # The fallback narrows ``Q`` to the module dtype below, so a strategy
        # grid whose endpoint exceeds that dtype's finite range would store
        # ``-inf`` in the replay weight. Bound the selected codes here too.
        value_limit = _finite_value_limit(self.module.weight.dtype)


        for start in range(0, self.columns, effective_group_size):
            end = min(start + effective_group_size, self.columns)
            block = W[:, start:end]

            if search_mse:
                weights = element_saliency_weights(block) if col_weights is None else col_weights[start:end]
                dequant, scale, zero = mse_optimal_quant(
                    block,
                    self.qcfg,
                    maxq,
                    steps=mse_steps,
                    maxshrink=mse_maxshrink,
                    eps=SCALE_STORAGE_FLOOR,
                    weights=weights,
                    value_limit=value_limit,
                )
            else:
                block_mod, scale_factor = smooth_block(
                    block,
                    self.fallback,
                    group_size=effective_group_size,
                    maxq=maxq,
                )
                # Row/column smoothing restores this factor after quantization,
                # so the storage floor *and* the finite replay magnitude both
                # belong to the final weight domain. Derive them together for
                # this block: passing the un-scaled magnitude would let a
                # smoothed code reconstruct outside the module dtype (#6020).
                block_limits = FitLimits.for_module(
                    self.module, restore_factor=scale_factor
                )
                if strategy == FallbackStrategy.MIDPOINT:
                    w_min = block_mod.min(dim=1, keepdim=True).values
                    w_max = block_mod.max(dim=1, keepdim=True).values
                    dequant, scale, zero = affine_fallback_quantize(
                        block_mod,
                        w_min,
                        w_max,
                        sym=self.qcfg.sym,
                        maxq=maxq,
                        scale_min=block_limits.scale_floor,
                        value_limit=block_limits.max_abs_value,
                    )
                elif strategy == FallbackStrategy.MEAN:
                    mean = block_mod.mean(dim=1, keepdim=True)
                    max_dev = torch.max((block_mod - mean).abs(), dim=1, keepdim=True).values
                    max_dev = torch.clamp(max_dev, min=1e-8)
                    dequant, scale, zero = affine_fallback_quantize(
                        block_mod,
                        mean - max_dev,
                        mean + max_dev,
                        sym=self.qcfg.sym,
                        maxq=maxq,
                        scale_min=block_limits.scale_floor,
                        value_limit=block_limits.max_abs_value,
                    )
                elif strategy == FallbackStrategy.MEDIAN:
                    median = block_mod.median(dim=1, keepdim=True).values
                    max_dev = torch.max((block_mod - median).abs(), dim=1, keepdim=True).values
                    max_dev = torch.clamp(max_dev, min=1e-8)
                    dequant, scale, zero = affine_fallback_quantize(
                        block_mod,
                        median - max_dev,
                        median + max_dev,
                        sym=self.qcfg.sym,
                        maxq=maxq,
                        scale_min=block_limits.scale_floor,
                        value_limit=block_limits.max_abs_value,
                    )
                elif strategy == FallbackStrategy.STDCLIP:
                    mean = block_mod.mean(dim=1, keepdim=True)
                    std = block_mod.std(dim=1, keepdim=True, unbiased=False)
                    std = torch.clamp(std, min=1e-8)
                    lo = mean - sigma * std
                    hi = mean + sigma * std
                    dequant, scale, zero = affine_fallback_quantize(
                        block_mod,
                        lo,
                        hi,
                        sym=self.qcfg.sym,
                        maxq=maxq,
                        scale_min=block_limits.scale_floor,
                        value_limit=block_limits.max_abs_value,
                    )
                elif strategy == FallbackStrategy.RTN:
                    # ``scale_factor`` is restored after quantization, so the
                    # final-domain bound is expressed in the smoothed domain by
                    # FitLimits instead of being divided by hand.
                    self.quantizer.fit_weight(block_mod, block_limits)
                    dequant = self.quantizer.quantize(block_mod)
                    scale, zero = _replace_zero_scale(
                        self.quantizer.scale, self.quantizer.zero
                    )
                else:
                    raise ValueError(f"Unsupported fallback strategy: {strategy}")

                if scale_factor is not None:
                    scale = scale * scale_factor
                    dequant = dequant * scale_factor

            Q[:, start:end] = dequant

            scale_block = scale if scale.dim() > 1 else scale.unsqueeze(1)
            zero_block = zero if zero.dim() > 1 else zero.unsqueeze(1)
            if scale_block.shape[1] > 1:
                scale_block = scale_block.mean(dim=1, keepdim=True)
            if zero_block.shape[1] > 1:
                zero_block = zero_block.mean(dim=1, keepdim=True)
            scale_chunks.append(scale_block)
            zero_chunks.append(zero_block)

        # The last block slice still views the FP32 source plane, so drop
        # the loop locals before the diagnostic pass.  Otherwise ``del W``
        # cannot release the clone and it stays resident beside the narrowed
        # replay tensor.
        if self.columns:
            del block, dequant
            if search_mse:
                del weights
            else:
                del block_mod
        scale = torch.cat(scale_chunks, dim=1)
        zero = torch.cat(zero_chunks, dim=1)
        del scale_chunks, zero_chunks

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            Q = Q[:, :valid_cols]
            scale = self.truncate_last_dim(scale, valid_cols)
            zero = self.truncate_last_dim(zero, valid_cols)
        else:
            valid_cols = self.columns

        scale, zero = self._sanitize_scale_and_log(scale, zero)

        group_size = effective_group_size if effective_group_size != -1 else self.columns
        g_idx = torch.arange(valid_cols, device=Q.device, dtype=torch.int32) // group_size

        del W
        Q, scale = self._apply_drq(Q, scale, zero, g_idx)
        Q = self._narrow_reconstruction(Q)

        Q = safe_move_to(Q, self.module.weight.data.device)
        mean_abs_err = _bounded_mean_abs_error(Q, self.module.weight.data)
        duration = time.time() - start_time
        avg_loss = f"fallback({strategy.value}): {mean_abs_err:.7f}"
        damp = 0.0

        return Q, scale, zero, g_idx, duration, avg_loss, damp, self.nsamples

    def _rtn_fallback_after_hessian_failure(self, blocksize: int):
        """Quantize with GPTQ's data-independent RTN grid.

        ``hessian_inverse`` returns ``(None, 1.0)`` when every damp and
        diagonal-floor attempt fails. GPTAQ and FOEM call this helper so a
        non-invertible Hessian degrades to the same weight-only grid GPTQ uses
        for low-sample modules instead of dereferencing the missing inverse.
        It delegates to ``_fallback_quantize``; there is no second fallback
        implementation.
        """

        log.warn(
            "Quantization: Module `%s` -> Hessian inverse unavailable; using `%s` fallback quantization.",
            self.name,
            FallbackStrategy.RTN.value,
        )
        self.H = None
        return self._fallback_quantize(FallbackStrategy.RTN, blocksize)

    # FIXME, optimum needs fasterquant, we need to remove it
    def fasterquant(
            self,
            blocksize=128,
            percdamp=0.01,
            damp_auto_increment=0.0015,
            group_size=-1,
            actorder=False,
            static_groups=False,
    ):
        return self.hf_quantize(blocksize, percdamp, damp_auto_increment, group_size, actorder, static_groups)

    # public api exposed to hf
    def hf_quantize(
            self,
            blocksize=128,
            percdamp=0.01,
            damp_auto_increment=0.0015,
            group_size=-1,
            actorder=False,
            static_groups=False,
            act_group_aware: Optional[bool] = None,
    ):
        self.qcfg.group_size = group_size
        self.qcfg.damp_percent = percdamp
        self.qcfg.damp_auto_increment = damp_auto_increment
        self.qcfg.desc_act = actorder
        if act_group_aware is not None:
            self.qcfg.act_group_aware = act_group_aware
        self.qcfg._resolve_activation_ordering(actorder, act_group_aware)
        self.qcfg.static_groups = static_groups
        (Q, scale, zero, g_idx, duration, avg_loss, damp_percent, nsamples) = self.quantize(blocksize=blocksize)
        self.module.weight.data = Q
        return scale, zero, g_idx, duration, avg_loss, damp_percent

    def hessian_inverse(self, H: torch.Tensor, *, damp_percent_override: Optional[float] = None):
        timer = getattr(self, "region_timer", None)
        timer_cm = (
            timer.measure("hessian_inverse")
            if timer is not None
            else contextlib.nullcontext()
        )
        # Keep the deterministic rocBLAS selection on the Hessian/linalg path
        # (rocSOLVER GEMMs included) for direct callers; the run-scoped override
        # in ``models/base.py`` already covers the quantization path.
        with timer_cm, quant_blas_backend(H.device):
            if _log_hessian_verbose():
                log.info(f"GPTQ: hessian_inverse begin {self.name} shape={tuple(H.shape)}")
            try:
                npu_block_size = (
                    resolve_kernel_config(self.qcfg).npu_cholesky_block_size
                    if H.device.type == "npu"
                    else None
                )
                damp_percent = float(self.qcfg.damp_percent)
                if damp_percent_override is not None:
                    damp_percent = float(damp_percent_override)
                return recover_damped_hessian_factor(
                    H,
                    damp_percent=damp_percent,
                    damp_auto_increment=float(self.qcfg.damp_auto_increment),
                    name=self.name,
                    npu_block_size=npu_block_size,
                )
            finally:
                if _log_hessian_verbose():
                    log.info(f"GPTQ: hessian_inverse end {self.name}")

    @torch.inference_mode()
    def _quantize_embedding(self, blocksize=128):
        """Quantize an embedding using its token-frequency diagonal Hessian."""

        del blocksize
        for preprocessor in ("magr", "astro"):
            if getattr(self.qcfg, preprocessor, None) is not None:
                label = "MagR" if preprocessor == "magr" else "Astro"
                raise ValueError(
                    f"{label} does not support embedding quantization; exclude embeddings or disable `{preprocessor}`."
                )
        start = time.time()
        target_device = getattr(self.module, "target_device", None)
        if target_device is None:
            target_device = self.module.weight.device
        target_device = torch.device(target_device)

        diag = self.finalize_hessian(target_device=target_device)
        self._release_deferred_hessian_sources()
        weight = self.clone_module(device=target_device)
        inverse_permutation = None
        group_permutation = None
        permutation = None

        if self.qcfg.static_groups:
            pass
        elif self.qcfg.desc_act:
            permutation = torch.argsort(diag, descending=True, stable=True)
            inverse_permutation = torch.argsort(permutation, stable=True)
        elif self.qcfg.act_group_aware:
            local_perms, local_values = compute_local_perms(
                diag, self.qcfg.group_size, return_values=True
            )
            group_permutation = compute_global_perm(
                diag,
                self.qcfg.group_size,
                precomputed_values=local_values,
            )
            permutation = compose_final_perm(local_perms, group_permutation, self.qcfg.group_size)
            permutation = extend_perm_with_tail(permutation, self.columns)
            inverse_permutation = invert_perm(permutation)

        if permutation is not None:
            # Permute the working weight in place through the bounded scratch
            # instead of holding a second full FP32 projection.
            scratch, chunk = _permutation_scratch(weight)
            _apply_column_permutation(weight, permutation, scratch, chunk)
            del scratch, chunk

        # The processed columns are never read again, so the quantized value
        # replaces the source column in place. Only the column error is
        # accumulated for the reported loss.
        quantized = weight
        scales = []
        zeros = []
        group_size = self.qcfg.group_size if self.qcfg.group_size != -1 else self.columns

        for start_col in range(0, self.columns, group_size):
            end_col = min(start_col + group_size, self.columns)
            block = quantized[:, start_col:end_col]
            self._fit_weight_params(block)
            quantized[:, start_col:end_col] = self.quantizer.quantize(block)
            scales.append(self.quantizer.scale)
            zeros.append(self.quantizer.zero)

        if self.columns:
            del block
        scale = torch.cat(scales, dim=1)
        zero = torch.cat(zeros, dim=1)
        del scales, zeros
        base_group_index = torch.arange(self.columns, dtype=torch.int32, device=quantized.device) // group_size
        if self.qcfg.desc_act and not self.qcfg.static_groups:
            g_idx = base_group_index[inverse_permutation]
        else:
            g_idx = base_group_index

        if inverse_permutation is not None:
            scratch, chunk = _permutation_scratch(quantized)
            _apply_column_permutation(quantized, inverse_permutation, scratch, chunk)
            del scratch, chunk
        del weight

        # The column error is the same sum in either column frame, so take it
        # after the in-place un-permutation. Reduce it in bounded row chunks so
        # the full difference and square planes never coexist.
        valid_cols = self._original_columns if self._tp_pad_cols else self.columns
        column_error = torch.zeros(
            self.columns, dtype=torch.float32, device=target_device
        )
        source_weight = self.module.weight.data
        row_step = max(1, _ERROR_CHUNK_ELEMENTS // max(1, valid_cols))
        for row_start in range(0, self.rows, row_step):
            row_stop = min(row_start + row_step, self.rows)
            quantized_rows = quantized[row_start:row_stop, :valid_cols]
            source_rows = source_weight[:, row_start:row_stop].t().to(
                device=target_device, dtype=torch.float32
            )
            column_error[:valid_cols] += (
                (quantized_rows - source_rows).square().sum(dim=0)
            )
            del source_rows, quantized_rows
        del source_weight

        if group_permutation is not None:
            full_group_count = self.columns // group_size
            if full_group_count:
                inverse_groups = invert_perm(group_permutation).to(device=scale.device)
                full_scale = scale[:, :full_group_count].index_select(1, inverse_groups)
                full_zero = zero[:, :full_group_count].index_select(1, inverse_groups.to(device=zero.device))
                scale = torch.cat((full_scale, scale[:, full_group_count:]), dim=1)
                zero = torch.cat((full_zero, zero[:, full_group_count:]), dim=1)

        scale, zero = self._sanitize_scale_and_log(scale, zero)

        # Keep the floor selection on-device: the following loss read already
        # synchronizes the stream, so reading `diag.max()` here only adds a
        # second host round trip per module. `max(x, 1) * 1e-6` is
        # `max(x * 1e-6, 1e-6)`; computing it in the diagonal dtype can differ
        # from the former double-precision product by at most one ULP.
        floor = torch.clamp(diag.max() * 1e-6, min=1e-6)
        effective_diag = torch.clamp(diag, min=floor) + self.qcfg.damp_percent * diag.mean()
        if self.nsamples:
            avg_loss = (0.5 * torch.sum(effective_diag * column_error) / self.nsamples).item()
        else:
            avg_loss = 999999999

        if self._tp_pad_cols:
            quantized = quantized[:, :self._original_columns]
            g_idx = g_idx[:self._original_columns]

        # Embeddings share the block-pass finalization contract: the replay
        # copy is narrowed, and the exact reconstruction is retained only when
        # that cast cannot round-trip the packing codes (#5721, #5960).
        handoff = self.finalize_replay_pack(
            quantized.t().reshape(self.module.weight.shape)
        )
        quantized = safe_move_to(handoff.replay, self.module.weight.device)

        self.H = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        return (
            quantized,
            scale,
            zero,
            g_idx,
            time.time() - start,
            avg_loss,
            self.qcfg.damp_percent,
            self.nsamples,
        )

    @torch.inference_mode()
    def quantize(
            self,
            blocksize=128,
    ):
        with native_correction_precision(
            getattr(self.module, "target_device", None),
            self.module.weight.device,
            None if self.H is None else self.H.device,
            *self._device_hessian_partials.keys(),
        ):
            return self._quantize_guarded(blocksize=blocksize)

    def _fallback_requested(self):
        from ..utils.fallback import should_use_fallback

        return self.nsamples == 0 or (
            not self.feed_augmented
            and should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples)
        )

    def _quantize_guarded(
            self,
            blocksize=128,
    ):
        config = getattr(self.qcfg, "gsq", None)
        module_name = self._named_module.full_name if self._named_module is not None else self.name
        if getattr(self, "_gsq_active", False) or not gsq_enabled_for(config, module_name):
            return self._quantize_impl(blocksize=blocksize)

        if not isinstance(self.module, nn.Linear):
            raise ValueError("GSQ currently supports GPTQ linear projections only")
        if self._tp_pad_cols:
            raise ValueError("GSQ does not support tensor-parallel padded projections")
        from ..utils.fallback import should_use_fallback

        if should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples):
            self.gsq_diagnostics = {"status": "skipped", "reason": "data_independent_fallback"}
            return self._quantize_impl(blocksize=blocksize)
        if self.nsamples == 0:
            raise ValueError("GSQ requires calibration activations")

        start = time.time()
        target = self.clone_module().detach()
        hessian = self.finalize_hessian(target_device=target.device).detach().clone()
        self._gsq_active = True
        try:
            result = self._quantize_impl(blocksize=blocksize)
        finally:
            self._gsq_active = False
        weight, scales, zeros, groups, duration, avg_loss, damp, samples = result
        if self.qcfg.mock_quantization or not isinstance(avg_loss, (int, float)) or not math.isfinite(avg_loss):
            self.gsq_diagnostics = {"status": "skipped", "reason": "initializer_fallback"}
            return result

        device = weight.device
        fitted = refine_gptq_scalar(
            weight,
            scales.to(device),
            zeros.to(device),
            groups.to(device),
            target=target.to(device),
            bits=int(self.qcfg.bits),
            config=config,
            hessian=hessian.to(device),
        )
        self.gsq_diagnostics = {
            "objective": "calibration_hessian",
            "before": fitted.before,
            "after": fitted.after,
            "learn_scales": config.learn_scales,
        }
        return (
            # The looper assigns this tensor into an inference-mode Parameter.
            # Match the tensor kind of the original GPTQ result so the next
            # calibration replay can use the updated weight.
            fitted.weight.contiguous().clone(),
            fitted.scales.to(scales.device),
            fitted.zeros.to(zeros.device),
            fitted.g_idx.to(groups.device),
            time.time() - start,
            avg_loss,
            damp,
            samples,
        )

    def _mlx_block_update_supported(self, W, Hinv, blocksize) -> bool:
        """Whether the row-parallel Metal block pass reproduces the eager loop.

        The kernel mirrors the eager arithmetic operation for operation, so it
        is only offered for the plain affine grid this module owns. Static
        groups, bounded code ranges, QQQ's groupwise grid and the mock retry
        keep the eager path.
        """

        if Hinv is None or W.device.type != "mps" or W.dtype is not torch.float32:
            return False
        if self.qcfg.mock_quantization or self.qcfg.static_groups:
            return False
        group_size = self.qcfg.group_size
        if group_size <= 0:
            return False
        if blocksize % group_size and group_size % blocksize:
            return False
        quantizer = self.quantizer
        if type(quantizer) is not Quantizer:
            return False
        if quantizer.code_lo is not None or quantizer.code_hi is not None:
            return False
        if quantizer._maxq_value != (1 << self.qcfg.bits) - 1:
            return False

        from .mlx_gptq_block import block_update_available

        return block_update_available()

    def _mlx_block_fit_spec(self, blocksize, has_energy=False):
        """The grid a block may fit for itself, or ``None`` to keep the caller's fit.

        The fit is the only part of the column loop the Metal kernel did not
        already own, and measuring it showed it is also the largest: a
        4096x4096 layer spends about 30% of its time there, because each group
        costs fifteen to twenty small dispatches on either path. Folding it into
        the block kernel turns it into a threadgroup reduction over weights the
        kernel already reads.

        Only the plain per-channel affine weight fit qualifies: a grid that
        needs the MSE shrink or a static group's own quantizer still goes
        through ``find_params``. The segment must also be a whole group inside
        one processing block, because the fit reads that group's current
        working weights for every column at once.
        """

        if self.qcfg.mock_quantization or self.qcfg.static_groups:
            return None
        group_size = self.qcfg.group_size
        if group_size <= 0 or blocksize % group_size:
            return None
        quantizer = self.quantizer
        if type(quantizer) is not Quantizer or not quantizer.perchannel:
            return None
        if quantizer._maxq_value <= 0:
            return None
        if mse_search_exponent(self.qcfg, has_energy) > 0.0:
            return None

        from .mlx_gptq_block import BlockFit

        limits = FitLimits.for_module(self.module)
        return BlockFit(
            width=group_size,
            sym=bool(self.qcfg.sym),
            groupwise=bool(quantizer.requires_groupwise_processing()),
            scale_min=_lane_aligned(limits.scale_floor),
            value_limit=_lane_aligned(limits.max_abs_value),
        )

    def _accept_block_grid(self, grid, has_limit, group, state):
        """Adopt a grid the block kernel fitted, exactly as a caller fit would."""

        scale, zero, code_lo, code_hi = grid
        target = self.quantizer
        target._prepared_grid_cache = None
        target.scale = scale
        target.zero = zero
        target._last_grid = WeightGrid(
            scale=scale, zero=zero,
            code_lo=code_lo if has_limit else None,
            code_hi=code_hi if has_limit else None,
        )
        target.code_lo = target._last_grid.code_lo
        target.code_hi = target._last_grid.code_hi
        if group - state["now_idx"] == -1:
            state["scale"].append(target.scale)
            state["zero"].append(target.zero)
            state["now_idx"] += 1

    def _quantize_blocks_mlx(self, W, Q, Hinv, blocksize, correction=None, energy=None):
        """Run the GPTQ block pass with the row-parallel Metal kernel.

        Mirrors the eager loop's ordering exactly: processing blocks stop at
        dynamic group boundaries, each group is fitted from the current ``W``,
        the fitted grid is appended at the same column, and the loss is reduced
        over the same ``[rows, block]`` shape so ``avg_loss`` stays
        bit-identical. The kernel fits that grid itself whenever
        ``_mlx_block_fit_spec`` allows it, which removes the fit's dispatch and
        hand-off from the loop entirely.

        ``correction`` is GPTAQ's activation-correction matrix. Passing it runs
        the GPTAQ update (``delta * Hinv - value * correction``) and adds the
        matching ``W1_pre @ correction`` term to the trailing propagation.
        """

        from .mlx_gptq_block import gptq_block_update_mlx

        scale, zero = [], []
        loss_total = torch.zeros((), dtype=torch.float32, device=W.device)
        group_size = self.qcfg.group_size
        current_group = None
        maxq = self.quantizer._maxq_value
        fit_spec = self._mlx_block_fit_spec(blocksize, has_energy=energy is not None)
        grid_state = {"scale": scale, "zero": zero, "now_idx": 1}
        # ``scales``/``zeros`` are unread once the kernel fits the grid itself.
        no_grid = W.new_zeros(W.shape[0]) if fit_spec is not None else None

        for i1, i2 in _dynamic_group_processing_blocks(
            self.columns, blocksize, group_size
        ):
            block = W[:, i1:i2].contiguous()
            # A dynamic processing block starts at its group boundary, so this
            # is the current group's working weight. Retain that fit origin
            # while the kernel applies in-block updates.
            origin = block
            factor = Hinv[i1:i2, i1:i2]
            correction_block = (
                None if correction is None else correction[i1:i2, i1:i2]
            )
            quantized = torch.zeros_like(block)
            losses = torch.empty_like(block)
            scaled = torch.empty_like(block)
            pre_update = torch.empty_like(block) if correction is not None else None

            position = i1
            while position < i2:
                group = position // group_size

                stop = min((group + 1) * group_size, i2)
                lo, hi = position - i1, stop - i1
                fitted = fit_spec
                if fitted is not None and fitted.width != stop - position:
                    fitted = None
                if fitted is not None:
                    outputs = gptq_block_update_mlx(
                        block,
                        factor,
                        no_grid,
                        no_grid,
                        start=lo,
                        stop=hi,
                        maxq=maxq,
                        correction=correction_block,
                        fit=fitted,
                        origin=origin,
                    )
                    q, block, loss_segment, scaled_segment, pre_segment = outputs[:5]
                    self._accept_block_grid(
                        outputs[5:],
                        fitted.value_limit is not None,
                        group,
                        grid_state,
                    )
                    # Keep the fallback below in step: a truncated last block
                    # can still reach ``_fit_weight_params`` for a partial group.
                    current_group = group
                else:
                    if group != current_group:
                        self._fit_weight_params(
                            W[:, position : position + group_size],
                            energy=_column_span(energy, position, position + group_size),
                        )
                        if group - grid_state["now_idx"] == -1:
                            scale.append(self.quantizer.scale)
                            zero.append(self.quantizer.zero)
                            grid_state["now_idx"] += 1
                        current_group = group
                    q, block, loss_segment, scaled_segment, pre_segment = gptq_block_update_mlx(
                        block,
                        factor,
                        self.quantizer.scale,
                        self.quantizer.zero,
                        start=lo,
                        stop=hi,
                        maxq=maxq,
                        correction=correction_block,
                    )
                quantized[:, lo:hi] = q[:, lo:hi]
                losses[:, lo:hi] = loss_segment[:, lo:hi]
                scaled[:, lo:hi] = scaled_segment[:, lo:hi]
                if pre_update is not None:
                    pre_update[:, lo:hi] = pre_segment[:, lo:hi]
                position = stop

            Q[:, i1:i2] = quantized
            loss_total.add_(losses.sum())
            if correction is None:
                _propagate_block_error(W[:, i2:], scaled, Hinv[i1:i2, i2:])
            elif i2 < self.columns:
                # ``A - B`` in one buffer: the correction term is accumulated
                # into the scaled-error product instead of allocating a second
                # full-width temporary for the subtraction.
                delta = scaled.matmul(Hinv[i1:i2, i2:])
                torch.addmm(
                    delta,
                    pre_update,
                    correction[i1:i2, i2:],
                    alpha=-1.0,
                    beta=1.0,
                    out=delta,
                )
                W[:, i2:] -= delta

        return scale, zero, loss_total

    @staticmethod
    def _loss_accumulator(device: torch.device) -> torch.Tensor:
        # The block sum can exceed FP32 before token normalization. Keep the
        # scratch buffer in FP32 and widen the accumulator on CPU and CUDA/ROCm.
        dtype = torch.float64 if device.type in ("cpu", "cuda") else torch.float32
        return torch.zeros((), dtype=dtype, device=device)

    @staticmethod
    def _accumulate_block_loss(loss_total: torch.Tensor, losses: torch.Tensor) -> None:
        if loss_total.dtype != torch.float64:
            losses.div_(2)
            loss_total.add_(losses.sum())
            return

        count = losses.numel()
        if count == 0:
            return

        # sum(dtype=float64) allocates a wide copy of the entire block. Scale
        # the nonnegative scratch in place only if its FP32 sum could overflow.
        # A power of two preserves ordinary small losses and bounds the scaled
        # sum to half the FP32 range. Widen and unscale only the block scalar.
        max_divisor = 2 << (count - 1).bit_length()
        limit = torch.finfo(losses.dtype).max / max_divisor
        divisor = losses.amax().gt_(limit).mul_(max_divisor - 1).add_(1)
        losses.div_(divisor)
        block_loss = losses.sum().to(dtype=loss_total.dtype).mul_(divisor)
        loss_total.add_(block_loss, alpha=0.5)

    def _normalize_avg_loss(self, loss_sum: float) -> float:
        """Convert the block loss sum to GPTQ's token-normalized average."""

        return loss_sum / self.nsamples

    @torch.inference_mode()
    def _quantize_impl(
            self,
            blocksize=128,
    ):
        osaq_cfg = getattr(self.qcfg, "osaq", None)
        if osaq_cfg is not None:
            self._validate_osaq_order()
            if isinstance(self.module, nn.Embedding):
                raise ValueError("GPTQ: `osaq` does not support embedding quantization.")
        if isinstance(self.module, nn.Embedding):
            return self._quantize_embedding(blocksize=blocksize)

        # self.H = self.H.to(device=CUDA_0)
        # log.info(f"Quantization `{self.name}` using samples: `{self.nsamples}`")
        start = time.time()

        qronos_active = bool(getattr(self, "_qronos_active", False))
        qronos_correction = None
        qronos_h00 = None

        target_device = getattr(self.module, "target_device", None)
        result_device = torch.device(self.module.weight.data.device)
        cpu_fallback_used = False
        from ..utils.fallback import resolve_fallback_strategy, resolve_threshold

        magr_cfg = getattr(self.qcfg, "magr", None)
        astro_cfg = getattr(self.qcfg, "astro", None)
        zero_samples = self.nsamples == 0
        resolved_strategy = resolve_fallback_strategy(self.fallback)
        if zero_samples:
            # A zero Hessian makes every column look calibration-dead, and
            # ``_neutralize_dead_columns`` would then zero the entire weight.
            # RTN is the only data-independent grid, so use it even when the
            # threshold fallback is disabled rather than ship an all-zero module.
            resolved_strategy = FallbackStrategy.RTN
        fallback_requested = self._fallback_requested()
        threshold_raw, is_percent = resolve_threshold(self.fallback, self.expected_nsamples)
        fallback_configured = threshold_raw is not None

        if fallback_requested:
            use_hessian = False
            self._disable_shared_hessian_cache()
            if zero_samples:
                log.warn(
                    "Quantization: Module `%s` -> no calibration samples reached this module; "
                    "forcing `%s` fallback quantization instead of quantizing a zero Hessian.",
                    self.name,
                    FallbackStrategy.RTN.value,
                )
            threshold_text = str(getattr(self.fallback, "threshold", None))
            threshold_info = f", threshold_raw={threshold_raw}" if threshold_raw is not None and is_percent else ""
            log.warn(
                f"Quantization: Module `{self.name}` -> "
                f"Using `{resolved_strategy.value}` fallback quantization (observed {self.nsamples} samples, threshold={threshold_text}{threshold_info}, max_total={self.expected_nsamples})."
            )
            # The fallback does not need the full Hessian: release the fp32
            # XtX partials (columns^2 x 4 B each) instead of folding them into
            # a throwaway zero H. Resolve the compute device first, since the
            # clear changes what _select_hessian_target_device returns.
            with self.lock:
                fallback_device = self._select_hessian_target_device(target_device)
            # SmoothMSE still needs the per-channel input energy. Reduce the
            # partials to the diagonal before releasing them; this keeps the
            # memory win while letting the documented Hessian weighting reach
            # singleton modules (o_proj/down_proj) as well (#5300).
            fallback_diag = (
                self._captured_hessian_diagonal(fallback_device)
                if isinstance(getattr(self.fallback, "smooth", None), SmoothMSE)
                else None
            )
            preprocessed_weight = None
            need_magr = (
                magr_cfg is not None
                and magr_cfg.alpha != 0.0
                and not zero_samples
            )
            need_astro = (
                astro_cfg is not None
                and astro_cfg.beta != 0.0
                and not zero_samples
            )
            need_osaq = osaq_cfg is not None and not zero_samples
            if need_magr or need_astro or need_osaq:
                # Preprocessors read the full calibrated Hessian before the
                # fallback grid fit; the ordinary fallback path drops the
                # partials to save memory, so finalize first when active.
                self.finalize_hessian(target_device=fallback_device)
                self._release_deferred_hessian_sources()
                source_weight = self.clone_module(device=self.H.device)
                if need_magr:
                    preprocessed_weight = self._magr_preprocess_weight(source_weight)
                elif need_astro:
                    preprocessed_weight = self._astro_preprocess_weight(source_weight)
                if need_osaq:
                    osaq_source = (
                        source_weight if preprocessed_weight is None else preprocessed_weight
                    )
                    osaq_weight = self._osaq_preprocess_weight(osaq_source)
                    if osaq_weight is not None:
                        if (
                            preprocessed_weight is not None
                            and preprocessed_weight is not source_weight
                        ):
                            del preprocessed_weight
                        preprocessed_weight = osaq_weight
                    del osaq_weight
                del source_weight
            elif osaq_cfg is not None and zero_samples:
                self._record_osaq_skipped()
            with self.lock:
                self._device_hessian_partials.clear()
                self._device_hessian_partial_ready.clear()
                self._device_sample_counts.clear()
                self._hessian_dirty = False

            # Shared-input followers may retain a leader Hessian source until
            # the destination copy completes.  Drain it before the fallback
            # clones weights and allocates its output buffers.
            self._release_deferred_hessian_sources()

            return self._fallback_quantize(
                resolved_strategy,
                blocksize,
                target_device=fallback_device,
                hessian_diag=fallback_diag,
                weight=preprocessed_weight,
            )
        else:
            use_hessian = True
            self.finalize_hessian(target_device=target_device)
            self._release_deferred_hessian_sources()

        if qronos_active and self.dXXT is not None:
            # GPTAQ captures (X - A)^T A. Rehome it with the finalized
            # Hessian before applying Qronos's transpose and dead-column mask.
            qronos_correction = safe_move_to(self.dXXT, self.H.device).transpose(0, 1)
            self.dXXT = None

        if self.qcfg.mock_quantization:
            # Use simplified hessian inverse (identity matrix)
            self.hessian_inverse = self.mock_hessian_inverse

        # The block-pass CPU retry must restart from the pre-pass weight; the
        # failed pass error-propagates into ``W`` in place. A module-sourced
        # ``W`` is rebuilt from the untouched module weight on retry, so the
        # common path keeps no extra copy. An explicit ``module_copy`` has no
        # such source and is snapshotted to the host before the block pass.
        weight_from_module = self.module_copy is None
        if weight_from_module:
            # log.info("copy W to cuda_1")
            W = self.clone_module(device=self.H.device)
        else:
            W = safe_move_to(self.module_copy, self.H.device)
            del self.module_copy

        if magr_cfg is not None:
            magr_weight = self._magr_preprocess_weight(W)
            # A zero Hessian would mark every column dead in GPTQ. Use
            # the data-independent grid on the source weight in that case.
            use_rtn = magr_weight is None or magr_cfg.solver == "rtn"
            if magr_weight is not None:
                # A CPU block retry must start from the preprocessed weight.
                weight_from_module = weight_from_module and magr_weight is W
                W = magr_weight
            del magr_weight
            if use_rtn:
                return self._fallback_quantize(
                    FallbackStrategy.RTN, blocksize, target_device=W.device, weight=W,
                )
        elif astro_cfg is not None:
            astro_weight = self._astro_preprocess_weight(W)
            use_rtn = astro_weight is None or astro_cfg.solver == "rtn"
            if astro_weight is not None:
                weight_from_module = weight_from_module and astro_weight is W
                W = astro_weight
            del astro_weight
            if use_rtn:
                return self._fallback_quantize(
                    FallbackStrategy.RTN, blocksize, target_device=W.device, weight=W,
                )

        if osaq_cfg is not None:
            osaq_weight = self._osaq_preprocess_weight(W)
            # A zero spectrum cannot be corrected, and the RTN solver must not
            # invert the Hessian at all.
            use_rtn = osaq_weight is None or osaq_cfg.solver == "rtn"
            if osaq_weight is not None:
                # A CPU block retry must start from the preprocessed weight.
                weight_from_module = False
                W = osaq_weight
            del osaq_weight
            if use_rtn:
                return self._fallback_quantize(
                    FallbackStrategy.RTN, blocksize, target_device=W.device, weight=W,
                )

        # H = self.H.to(device=self.H.device)

        # Capture the retry diagonal before any activation ordering. The mock
        # retry clones ``W`` in natural column order, so a diagonal captured
        # after desc_act/act_group_aware permutation would make ``argsort`` the
        # identity and silently drop act-order from the retried ``g_idx``.
        retry_hessian_diag = (
            self.H.diagonal().clone()
            if use_hessian and fallback_configured and not self.qcfg.mock_quantization
            else None
        )

        # ``energy`` follows the natural column order and ``ordered_energy`` the
        # order the block pass sees, so each fit names the one that matches the
        # weight it is given.
        energy = self._search_energy(self.H if use_hessian else None)
        ordered_energy = energy

        # One owner neutralizes calibration-dead columns and then fits the grid
        # this pass reads. Only the ungrouped solve reads the whole-row grid:
        # static groups fit every group on a deep-copied quantizer and dynamic
        # groups refit at each group boundary, so a grouped whole-projection
        # range search would be discarded after its shrink search ran (#5830).
        dead_columns = self.prepare_block_grid(
            W,
            hessian=self.H if use_hessian else None,
            correction=qronos_correction,
            fit_whole_row=self.qcfg.group_size == -1,
            energy=energy,
        )

        # g_idx = []
        scale = []
        zero = []
        now_idx = 1

        if self.qcfg.static_groups:
            import copy

            groups = []
            for i in range(0, self.columns, self.qcfg.group_size):
                quantizer = copy.deepcopy(self.quantizer)
                self._fit_weight_params(
                    W[:, i: (i + self.qcfg.group_size)],
                    quantizer,
                    energy=_column_span(energy, i, i + self.qcfg.group_size),
                )

                scale.append(quantizer.scale)
                zero.append(quantizer.zero)
                groups.append(quantizer)

        if self.qcfg.desc_act and use_hessian:
            perm = torch.argsort(torch.diag(self.H), descending=True, stable=True)
            ordered_energy = _gather_columns(energy, perm)
            try:
                # Keep the natural-order Hessian available until every gather
                # succeeds so the CPU retry can rebuild the same ordering.
                H_permuted = gather_symmetric_permutation(self.H, perm)
                correction_permuted = (
                    None if qronos_correction is None else
                    gather_symmetric_permutation(qronos_correction, perm)
                )
            except RuntimeError as exc:
                if self.H.device.type != "cuda" or not _is_memory_allocation_failure(exc):
                    raise

                H_permuted = correction_permuted = None
                self.log_cpu_fallback("Hessian permutation", self.H.device)
                self._disable_shared_hessian_cache()
                cpu_fallback_used = True
                cpu_device = torch.device("cpu")
                perm = perm.to(device=cpu_device)
                W = W.to(device=cpu_device)[:, perm]
                self.H = gather_symmetric_permutation(self.H.to(device=cpu_device), perm)
                if qronos_correction is not None:
                    qronos_correction = gather_symmetric_permutation(
                        qronos_correction.to(device=cpu_device), perm
                    )
                self._fit_weight_params(W, energy=ordered_energy)
                if self.qcfg.static_groups:
                    scale, zero = _move_static_groups(groups, cpu_device)
            else:
                # ``self.H`` owns the permuted Hessian now, so the natural-order
                # matrix is released before the weight scratch is allocated.
                self.H = H_permuted
                qronos_correction = correction_permuted
                del correction_permuted
                # ``self.H`` owns the tensor now; the local would otherwise
                # keep the full fp32 Hessian resident through the block pass
                # (#5717).
                del H_permuted
                try:
                    W_scratch, W_chunk = _permutation_scratch(W)
                except RuntimeError as exc:
                    if W.device.type != "cuda" or not _is_memory_allocation_failure(exc):
                        raise
                    self.log_cpu_fallback("Hessian permutation", W.device)
                    self._disable_shared_hessian_cache()
                    cpu_fallback_used = True
                    cpu_device = torch.device("cpu")
                    perm = perm.to(device=cpu_device)
                    W = W.to(device=cpu_device)[:, perm]
                    self.H = self.H.to(device=cpu_device)
                    if qronos_correction is not None:
                        qronos_correction = qronos_correction.to(device=cpu_device)
                    self._fit_weight_params(W, energy=ordered_energy)
                    if self.qcfg.static_groups:
                        scale, zero = _move_static_groups(groups, cpu_device)
                else:
                    _apply_column_permutation(W, perm, W_scratch, W_chunk)
                    del W_scratch
            invperm = torch.argsort(perm, stable=True)

        elif self.qcfg.act_group_aware and use_hessian:
            diag_h = torch.diag(self.H)
            local_perms, local_values = compute_local_perms(
                diag_h, self.qcfg.group_size, return_values=True
            )
            global_perm = compute_global_perm(
                diag_h,
                self.qcfg.group_size,
                precomputed_values=local_values,
            )
            del local_values
            final_perm = compose_final_perm(local_perms, global_perm, self.qcfg.group_size)
            final_perm = extend_perm_with_tail(final_perm, self.columns)
            ordered_energy = _gather_columns(energy, final_perm)
            try:
                # Keep natural-order inputs available until every gather succeeds.
                H_permuted = gather_symmetric_permutation(self.H, final_perm)
                correction_permuted = (
                    None if qronos_correction is None else
                    gather_symmetric_permutation(qronos_correction, final_perm)
                )
            except RuntimeError as exc:
                if self.H.device.type != "cuda" or not _is_memory_allocation_failure(exc):
                    raise

                H_permuted = correction_permuted = None
                self.log_cpu_fallback("act-group Hessian permutation", self.H.device)
                self._disable_shared_hessian_cache()
                cpu_fallback_used = True
                cpu_device = torch.device("cpu")
                final_perm = final_perm.to(device=cpu_device)
                W = W.to(device=cpu_device)[:, final_perm]
                self.H = gather_symmetric_permutation(self.H.to(device=cpu_device), final_perm)
                if qronos_correction is not None:
                    qronos_correction = gather_symmetric_permutation(
                        qronos_correction.to(device=cpu_device), final_perm
                    )
                self._fit_weight_params(W, energy=ordered_energy)
                if self.qcfg.static_groups:
                    scale, zero = _move_static_groups(groups, cpu_device)
            else:
                # See the desc_act branch: release the natural-order Hessian
                # before allocating the weight-permutation scratch.
                self.H = H_permuted
                qronos_correction = correction_permuted
                del correction_permuted
                # See the desc_act branch: drop the local so only ``self.H``
                # references the Hessian (#5717).
                del H_permuted
                try:
                    W_scratch, W_chunk = _permutation_scratch(W)
                except RuntimeError as exc:
                    if W.device.type != "cuda" or not _is_memory_allocation_failure(exc):
                        raise
                    self.log_cpu_fallback("act-group Hessian permutation", W.device)
                    self._disable_shared_hessian_cache()
                    cpu_fallback_used = True
                    cpu_device = torch.device("cpu")
                    final_perm = final_perm.to(device=cpu_device)
                    W = W.to(device=cpu_device)[:, final_perm]
                    self.H = self.H.to(device=cpu_device)
                    if qronos_correction is not None:
                        qronos_correction = qronos_correction.to(device=cpu_device)
                    self._fit_weight_params(W, energy=ordered_energy)
                    if self.qcfg.static_groups:
                        scale, zero = _move_static_groups(groups, cpu_device)
                else:
                    _apply_column_permutation(W, final_perm, W_scratch, W_chunk)
                    del W_scratch

        # Column order the block pass sees, for rebuilding ``W`` on retry.
        block_column_perm = None
        if self.qcfg.desc_act and use_hessian:
            block_column_perm = perm
        elif self.qcfg.act_group_aware and use_hessian:
            block_column_perm = final_perm

        static_group_perm = block_column_perm if self.qcfg.static_groups else None
        # One host read for the whole module instead of one per column (#5720).
        # The permutation is fixed once activation ordering is done, so the CPU
        # retry reuses this map unchanged.
        static_group_of_column = _static_group_of_column(static_group_perm, self.qcfg.group_size)

        if use_hessian:
            osaq_damp_override = (
                0.01
                if osaq_cfg is not None
                and osaq_cfg.solver == "gptq"
                and not self.qcfg.mock_quantization
                else None
            )
            inverse_kwargs = (
                {"damp_percent_override": osaq_damp_override}
                if osaq_damp_override is not None
                else {}
            )
            try:
                ordering = "desc_act" if self.qcfg.desc_act else (
                    "act_group_aware" if self.qcfg.act_group_aware else "natural"
                )
                cache = self._shared_hessian_cache
                if osaq_damp_override is not None:
                    # OSAQ uses its own fixed compensation damping, so a
                    # shared factor computed with qcfg.damp_percent is invalid.
                    self._disable_shared_hessian_cache()
                    Hinv, damp = self.hessian_inverse(self.H, **inverse_kwargs)
                elif cache is None or self._shared_hessian_cache_disabled:
                    Hinv, damp = self.hessian_inverse(self.H)
                else:
                    def _compute_shared_inverse():
                        factor, used_damp = self.hessian_inverse(self.H)
                        effective_diag = self.H.diagonal().detach().clone() if factor is not None else None
                        return factor, used_damp, effective_diag

                    shared_inverse = self._shared_factor_or_local(ordering, _compute_shared_inverse)
                    Hinv, damp, effective_diag = shared_inverse
                    if effective_diag is not None:
                        # Each task owns a private ordered H.  Apply the
                        # producer's post-floor diagonal before capturing the
                        # retry/mock snapshot so NaN recovery remains exact.
                        self.H.diagonal().copy_(effective_diag)
            except RuntimeError as exc:
                if self.H.device.type != "cuda" or not _is_memory_allocation_failure(exc):
                    raise

                # Full-attention blocks on very large models can exceed GPU memory during the
                # dense Hessian inverse; finish that module on CPU instead of aborting the run.
                self.log_cpu_fallback("Hessian inverse", self.H.device)
                cpu_fallback_used = True
                cpu_device = torch.device("cpu")
                self.H = self.H.to(device=cpu_device)
                W = W.to(device=cpu_device)
                if qronos_correction is not None:
                    qronos_correction = qronos_correction.to(device=cpu_device)
                self._fit_weight_params(W, energy=ordered_energy)
                if self.qcfg.static_groups:
                    scale, zero = _move_static_groups(groups, cpu_device)
                self._disable_shared_hessian_cache()
                Hinv, damp = self.hessian_inverse(self.H, **inverse_kwargs)
        else:
            Hinv, damp = None, 0.0

        # Qronos needs only the first Hessian diagonal for its first code.
        # The mock-quantization retry rebuilds a diagonal matrix from the
        # natural-order snapshot, then re-runs neutralization and
        # activation ordering so it reproduces the primary column order.
        if Hinv is not None:
            if qronos_correction is not None:
                qronos_h00 = self.H[0, 0].clone()
            self.H = None

        # The block update and its W-sized scratch run after the inverse
        # fallback decision, so a CUDA OOM here used to abort the module even
        # though the run could finish on the host. Retry the whole block pass
        # on CPU. The failed pass has already error-propagated finished blocks
        # into ``W[:, i2:]`` in place, so the retry must restart from the
        # pre-pass weight rather than move the partially updated one
        # (issue #4464). It may also have appended partial scale/zero entries
        # and advanced the quantizer, so reset that state before re-running.
        block_input_host = None
        if not weight_from_module and W.device.type == "cuda":
            block_input_host = W.to(device="cpu")
        block_retry = False
        loss_scratch = None
        loss_total = None
        errors_scratch = None
        while True:
            if block_retry:
                cpu_device = torch.device("cpu")
                loss_scratch = None
                loss_total = None
                errors_scratch = None
                del W
                if weight_from_module:
                    # Replay the pre-pass preparation on the host: clone,
                    # natural-order dead-column neutralization, quantizer
                    # measurement, then activation ordering. Each step is
                    # exact, so this reproduces the pre-pass ``W`` bit for bit.
                    W = self.clone_module(device=cpu_device)
                    if dead_columns is not None:
                        W.masked_fill_(dead_columns.to(device=cpu_device).unsqueeze(0), 0.0)
                    if not self.qcfg.static_groups:
                        self._fit_weight_params(W, energy=energy)
                    if block_column_perm is not None:
                        W = W[:, block_column_perm.to(device=cpu_device)]
                else:
                    W = block_input_host
                    block_input_host = None
                    if not self.qcfg.static_groups:
                        self._fit_weight_params(W, energy=ordered_energy)
                if Hinv is not None:
                    Hinv = Hinv.to(device=cpu_device)
                if qronos_h00 is not None:
                    qronos_h00 = qronos_h00.to(device=cpu_device)
                    qronos_correction = qronos_correction.to(device=cpu_device)
                if self.qcfg.static_groups:
                    # Static groups measured their parameters before the block
                    # pass; keep those entries but on the retry device.
                    scale, zero = _move_static_groups(groups, cpu_device)
                else:
                    scale = []
                    zero = []
                now_idx = 1

            try:
                # The block loss is only consumed as one scalar, so keep a
                # block-sized fp32 scratch plus a device scalar instead of a
                # full rows x columns buffer (issue #5734). The eager loop and
                # the fused kernel both overwrite every scratch column before
                # it is read.
                loss_scratch = None
                loss_total = None
                errors_scratch = None
                if Hinv is not None:
                    loss_scratch = torch.empty(
                        (W.shape[0], min(blocksize, self.columns)),
                        dtype=torch.float32,
                        device=W.device,
                    )
                    loss_total = self._loss_accumulator(W.device)

                fused_block_update = None
                if (
                    Hinv is not None
                    and W.device.type == "cuda"
                    and not qronos_active
                    and blocksize == 128
                    and self.qcfg.bits in (2, 3, 4, 5, 6, 7, 8)
                    and self.quantizer._maxq_value == (1 << self.qcfg.bits) - 1
                    and not self.qcfg.mock_quantization
                    and type(self.quantizer) is Quantizer
                    and resolve_kernel_config(self.qcfg).gptq_fused_block_update
                ):
                    from .gptq_cuda import block_update_available, gptq_block_update

                    if block_update_available():
                        fused_block_update = gptq_block_update

                # Apple silicon has no fused column kernel, and the eager loop
                # is dispatch-bound there: ~13 launches per column. The Metal
                # pass runs the whole block with one threadgroup per row.
                if (
                    Hinv is not None
                    and not qronos_active
                    and self._mlx_block_update_supported(W, Hinv, blocksize)
                ):
                    scale, zero, loss_total = self._quantize_blocks_mlx(
                        W, W, Hinv, blocksize, energy=ordered_energy
                    )
                    break

                # Use simplified loop when mock_quantization is active
                if self.qcfg.mock_quantization:
                    # Keep each dynamic group within a block. A group that straddles
                    # Q1 would write beyond its bounds and append duplicate metadata.
                    mock_blocksize = (
                        self.qcfg.group_size
                        if not self.qcfg.static_groups and self.qcfg.group_size > 0
                        else blocksize
                    )
                    for i1 in range(0, self.columns, mock_blocksize):
                        i2 = min(i1 + mock_blocksize, self.columns)
                        count = i2 - i1

                        W1 = W[:, i1:i2]
                        # The quantized output replaces each processed column
                        # in place; no full-projection ``Q`` copy is needed.
                        Q1 = W1

                        # Handle group quantization parameters efficiently (similar to original)
                        if self.qcfg.group_size != -1:
                            if not self.qcfg.static_groups:
                                for group_start in range(i1, i2, self.qcfg.group_size):
                                    group_end = min(
                                        group_start + self.qcfg.group_size,
                                        i2,
                                    )
                                    self._fit_weight_params(
                                        W[:, group_start:group_end],
                                        energy=_column_span(ordered_energy, group_start, group_end),
                                    )
                                    scale.append(self.quantizer.scale)
                                    zero.append(self.quantizer.zero)
                                    now_idx += 1
                                    for column in range(group_start, group_end):
                                        q = self.quantizer.quantize(
                                            W[:, column : column + 1]
                                        ).flatten()
                                        Q1[:, column - i1] = q
                            else:
                                # A static block can cross several reordered groups.
                                for i in range(count):
                                    column = i1 + i
                                    if static_group_of_column is not None:
                                        self.quantizer = groups[static_group_of_column[column]]
                                    else:
                                        self.quantizer = groups[column // self.qcfg.group_size]
                                    q = self.quantizer.quantize(
                                        W[:, column : column + 1]
                                    ).flatten()
                                    Q1[:, column - i1] = q
                        else:
                            # No grouping: let the fitted quantizer own the grid
                            # bounds. A symmetric GPTQ grid stores zero point
                            # ``2 ** (bits - 1)`` and encodes the full ``[-8, 7]``
                            # range, while the old manual clamp to ``[-7, 7]``
                            # dropped code 0 (issue #5756). QQQ keeps its signed
                            # clamp through ``requires_groupwise_processing``.
                            Q1 = self.quantizer.quantize(W1)
                            W1.copy_(Q1)
                else:
                    # Original heavy loop for normal quantization
                    effective_block = blocksize
                    if Hinv is None and self.qcfg.group_size and self.qcfg.group_size > 0:
                        # Align RTN fallback work chunks to group boundaries to avoid
                        # redundant quantizer reconfiguration across partial groups.
                        effective_block = self.qcfg.group_size

                    block_group_size = (
                        -1 if self.qcfg.static_groups else self.qcfg.group_size
                    )
                    if Hinv is not None:
                        errors_scratch = torch.empty(
                            (W.shape[0], min(effective_block, self.columns)),
                            dtype=W.dtype,
                            device=W.device,
                        )
                    for i1, i2 in _dynamic_group_processing_blocks(
                        self.columns, effective_block, block_group_size
                    ):
                        count = i2 - i1

                        # The processed columns are never read again, so the
                        # quantized output can replace them in place.  A CPU
                        # eager block keeps a contiguous work copy for cache
                        # locality while still writing its result into ``W``.
                        Q1 = W[:, i1:i2]
                        block_is_clone = Hinv is not None and W.device.type == "cpu"
                        W1 = Q1.clone() if block_is_clone else Q1
                        # ``Err1`` is fully overwritten per block by the fused kernel (or by
                        # ``torch.sub(..., out=delta)`` in the eager loop) before it is read.
                        Err1 = errors_scratch[:, :count] if Hinv is not None else None
                        Losses1 = loss_scratch[:, :count] if Hinv is not None else None

                        if Hinv is not None:
                            Hinv1 = Hinv[i1:i2, i1:i2]

                        if fused_block_update is not None and count == 128:
                            # Dynamic processing blocks stop at group boundaries,
                            # so a fused 128-column update contains one current
                            # working group. Static groups have fixed parameters.
                            block_group_size = self.qcfg.group_size
                            # A permuted block can still resolve to one static
                            # group. Detect that from the host map so the fused
                            # kernel keeps its single-group fast path instead of
                            # a per-column group map (#5720).
                            block_static_group = None
                            if block_group_size != -1 and static_group_of_column is not None:
                                block_static_group = static_group_of_column[i1]
                                for group_of_column in static_group_of_column[i1 + 1 : i2]:
                                    if group_of_column != block_static_group:
                                        block_static_group = None
                                        break
                            uniform_group = (
                                block_group_size == -1
                                or (
                                    i1 // block_group_size == (i2 - 1) // block_group_size
                                    and (
                                        not self.qcfg.static_groups
                                        or static_group_perm is None
                                    )
                                )
                                or block_static_group is not None
                            )
                            block_code_lo = None
                            block_code_hi = None
                            if uniform_group:
                                # Every column of this block resolves to the same
                                # quantizer group, so the per-column bookkeeping
                                # collapses to one lookup and a constant group index.
                                if block_group_size != -1:
                                    if not self.qcfg.static_groups:
                                        if i1 % block_group_size == 0:
                                            self._fit_weight_params(
                                                W[:, i1 : i1 + block_group_size],
                                                energy=_column_span(ordered_energy, i1, i1 + block_group_size),
                                            )
                                        if (i1 // block_group_size) - now_idx == -1:
                                            scale.append(self.quantizer.scale)
                                            zero.append(self.quantizer.zero)
                                            now_idx += 1
                                    else:
                                        self.quantizer = groups[
                                            block_static_group
                                            if block_static_group is not None
                                            else i1 // block_group_size
                                        ]
                                block_scale, block_zero = _replace_zero_scale(
                                    self.quantizer.scale, self.quantizer.zero
                                )
                                block_scale = block_scale.flatten().unsqueeze(0)
                                block_zero = block_zero.flatten().unsqueeze(0)
                                block_code_lo, block_code_hi = _fused_code_bounds(
                                    self.quantizer, W.device
                                )
                                if block_code_lo is not None:
                                    block_code_lo = block_code_lo.unsqueeze(0)
                                    block_code_hi = block_code_hi.unsqueeze(0)
                                column_group = _uniform_column_group(count, W.device)
                            else:
                                block_scales = []
                                block_zeros = []
                                block_code_los = []
                                block_code_his = []
                                column_groups = []
                                parameter_indices = {}
                                for i in range(count):
                                    column = i1 + i
                                    if self.qcfg.group_size != -1:
                                        if not self.qcfg.static_groups:
                                            if column % self.qcfg.group_size == 0:
                                                self._fit_weight_params(
                                                    W[:, column : column + self.qcfg.group_size],
                                                    energy=_column_span(
                                                        ordered_energy, column, column + self.qcfg.group_size
                                                    ),
                                                )
                                            if (column // self.qcfg.group_size) - now_idx == -1:
                                                scale.append(self.quantizer.scale)
                                                zero.append(self.quantizer.zero)
                                                now_idx += 1
                                        elif static_group_of_column is not None:
                                            self.quantizer = groups[static_group_of_column[column]]
                                        else:
                                            self.quantizer = groups[
                                                column // self.qcfg.group_size
                                            ]

                                    key = id(self.quantizer.scale)
                                    group_index = parameter_indices.get(key)
                                    if group_index is None:
                                        group_index = len(block_scales)
                                        parameter_indices[key] = group_index
                                        block_scale, block_zero = _replace_zero_scale(
                                            self.quantizer.scale, self.quantizer.zero
                                        )
                                        block_scales.append(block_scale.flatten())
                                        block_zeros.append(block_zero.flatten())
                                        bound_lo, bound_hi = _fused_code_bounds(
                                            self.quantizer, W.device
                                        )
                                        block_code_los.append(bound_lo)
                                        block_code_his.append(bound_hi)
                                    column_groups.append(group_index)

                                block_scale = torch.stack(block_scales)
                                block_zero = torch.stack(block_zeros)
                                # A module has one weight dtype, so every group
                                # either has a code bound or none does. Refuse a
                                # mix instead of silently dropping the bound.
                                bounded = [value is not None for value in block_code_los]
                                if any(bounded):
                                    if not all(bounded):
                                        raise RuntimeError(
                                            "fused block update mixed bounded and "
                                            "unbounded code ranges"
                                        )
                                    block_code_lo = torch.stack(block_code_los)
                                    block_code_hi = torch.stack(block_code_his)
                                column_group = torch.tensor(column_groups, device=W.device, dtype=torch.int32)
                            fused_block_update(
                                W1, Hinv1, block_scale, block_zero, column_group,
                                block_code_lo, block_code_hi,
                                Q1, Err1, Losses1, (1 << self.qcfg.bits) - 1,
                            )
                        else:
                            for i in range(count):
                                w = W1[:, i]
                                if Hinv is not None:
                                    d = Hinv1[i, i]

                                if self.qcfg.group_size != -1:
                                    if not self.qcfg.static_groups:
                                        if (i1 + i) % self.qcfg.group_size == 0:
                                            self._fit_weight_params(
                                                W[:, (i1 + i) : (i1 + i + self.qcfg.group_size)],
                                                energy=_column_span(
                                                    ordered_energy, i1 + i, i1 + i + self.qcfg.group_size
                                                ),
                                            )

                                        if ((i1 + i) // self.qcfg.group_size) - now_idx == -1:
                                            scale.append(self.quantizer.scale)
                                            zero.append(self.quantizer.zero)
                                            now_idx += 1
                                    else:
                                        idx = i1 + i
                                        if static_group_of_column is not None:
                                            self.quantizer = groups[static_group_of_column[idx]]
                                        else:
                                            self.quantizer = groups[idx // self.qcfg.group_size]

                                if qronos_h00 is not None and (i1 + i) == 0:
                                    from .qronos import _solve_first_column

                                    q_col, tail = _solve_first_column(
                                        W,
                                        qronos_h00,
                                        qronos_correction,
                                        Hinv,
                                        lambda values: self.quantizer.quantize(
                                            values.unsqueeze(1)
                                        ).flatten(),
                                        update_weight=True,
                                    )
                                    if block_is_clone and count > 1:
                                        W1[:, 1:count] = tail[:, : count - 1]
                                    del tail
                                    delta = Err1[:, i]
                                    torch.sub(w, q_col, out=delta)
                                    Losses1[:, i] = delta.square() / d.square()
                                    # The first step already solved the whole
                                    # trailing tail, so it must not be applied
                                    # again by block propagation.
                                    delta.zero_()
                                    Q1[:, i].copy_(q_col)
                                    continue

                                q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                                if Hinv is not None:
                                    delta = Err1[:, i]
                                    torch.sub(w, q, out=delta)
                                    Losses1[:, i] = delta.square() / d.square()
                                    delta.div_(d)
                                    W1[:, i:] -= delta.unsqueeze(1) * Hinv1[i, i:]
                                Q1[:, i].copy_(q)

                        if Hinv is not None:
                            self._accumulate_block_loss(loss_total, Losses1)
                            _propagate_block_error(W[:, i2:], Err1, Hinv[i1:i2, i2:])

                        del W1, Q1, Err1, Losses1
                        if Hinv is not None:
                            del Hinv1
                    errors_scratch = None
                break
            except RuntimeError as exc:
                if (
                    block_retry
                    or W.device.type != "cuda"
                    or not _is_memory_allocation_failure(exc)
                ):
                    raise
                self.log_cpu_fallback("block update", W.device)
                cpu_fallback_used = True
                block_retry = True

        Q = W
        qronos_correction = None

        if Hinv is not None:
            del Hinv
            if self.nsamples != 0:
                avg_loss = self._normalize_avg_loss(loss_total.item())

                if not math.isfinite(avg_loss):
                    print("Losses sum item:", loss_total.item())
                    if fallback_configured:
                        log.info(f"Quantization: Failed due to non-finite loss for `{self.name}`, use mock quantization retry for `{self.name}`")
                        del loss_total, loss_scratch, errors_scratch, Q, W
                        if retry_hessian_diag is not None:
                            self.H = torch.diag(retry_hessian_diag)
                        self.qcfg.mock_quantization = True
                        return self.quantize(blocksize=blocksize)
                    else:
                        raise ValueError(f"Quantization: Failed due to non-finite loss for `{self.name}`, please try increasing calibration data samples or enable fallback=True")
            else:
                if fallback_configured:
                    log.warn(f"Quantization: Module `{self.name}` -> using fail safe mode. Please check if calibration data is sufficient.")
                else:
                    log.warn(f"Quantization: `{self.name}` is not activated due to model inference logic (MoE)")
                avg_loss = f"{resolved_strategy.value} fallback" if fallback_configured else 999999999
        else:
            avg_loss = f"{resolved_strategy.value} fallback" if fallback_configured else 999999999

        del loss_scratch
        del self.H
        del W

        group_size = self.qcfg.group_size if self.qcfg.group_size != -1 else self.columns

        if self.qcfg.static_groups and self.qcfg.desc_act:
            g_idx = (perm // group_size).to(dtype=torch.int32, device=Q.device)
        else:
            g_idx = torch.arange(self.columns, dtype=torch.int32, device=Q.device) // group_size

        if self.qcfg.desc_act and use_hessian:
            invperm = invperm.to(device=Q.device)
            scratch, chunk = _permutation_scratch(Q)
            _apply_column_permutation(Q, invperm, scratch, chunk)
            del scratch
            g_idx = g_idx[invperm]
            del perm, invperm

        elif self.qcfg.act_group_aware and use_hessian:
            inv_final = invert_perm(final_perm).to(device=Q.device)
            scratch, chunk = _permutation_scratch(Q)
            _apply_column_permutation(Q, inv_final, scratch, chunk)
            del scratch
            if not self.qcfg.static_groups:
                # Dynamic parameters were measured in reordered group order.
                # Static parameters were measured before reordering and already
                # match the original-column g_idx returned below.
                inv_global_perm = invert_perm(global_perm)
                inv_global_perm_list = inv_global_perm.tolist()
                reordered_group_count = len(inv_global_perm_list)
                temp_scale = [scale[i] for i in inv_global_perm_list]
                temp_scale.extend(scale[reordered_group_count:])
                scale = temp_scale
                temp_zero = [zero[i] for i in inv_global_perm_list]
                temp_zero.extend(zero[reordered_group_count:])
                zero = temp_zero
            del final_perm, inv_final, global_perm, local_perms

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            Q = Q[:, :valid_cols]
            g_idx = g_idx[:valid_cols]

        if scale == []:
            scale.append(self.quantizer.scale)
            zero.append(self.quantizer.zero)

        scale = torch.cat(scale, dim=1)
        zero = torch.cat(zero, dim=1)

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            scale = self.truncate_last_dim(scale, valid_cols)
            zero = self.truncate_last_dim(zero, valid_cols)

        scale, zero = self._sanitize_scale_and_log(scale, zero)

        Q, scale = self._apply_drq(Q, scale, zero, g_idx)
        Q = self._narrow_reconstruction(Q)

        if cpu_fallback_used and Q.device != result_device:
            log.info(
                "Quantization: Module `%s` -> CPU fallback complete; moving final quantized weights back to %s.",
                self.name,
                result_device,
            )

        # ``result_device`` is the module's device, which can differ from the
        # Hessian/compute device when a follower adopted a leader's Hessian.
        # That makes this a cross-device move, so route it through the
        # direction-aware helper; it returns ``Q`` unchanged when the devices
        # already match.
        Q = safe_move_to(Q, result_device)

        duration = time.time() - start

        return Q, scale, zero, g_idx, duration, avg_loss, damp, self.nsamples

    def borrow_materialized_chunk_stats(self, reset: bool = False) -> Dict[str, int]:
        stats = dict(self._borrow_workspace_stats)
        if reset:
            for key in self._borrow_workspace_stats:
                self._borrow_workspace_stats[key] = 0
        return stats

    def _snapshot_borrow_workspace_stats(self, *, context: str) -> None:
        stats = self.borrow_materialized_chunk_stats(reset=True)
        total_requests = int(stats.get("requests", 0) or 0)
        if total_requests == 0:
            return

        materialized_hits = int(stats.get("materialized_hits", 0) or 0)
        materialized_misses = int(stats.get("materialized_misses", 0) or 0)
        staging_hits = int(stats.get("staging_hits", 0) or 0)
        staging_misses = int(stats.get("staging_misses", 0) or 0)
        chunk_rows = self._borrow_workspace_last_chunk_rows
        stage_dtype = self._borrow_workspace_stage_dtype
        stage_dtype_str = str(stage_dtype) if stage_dtype is not None else "n/a"
        hit_rate = materialized_hits / total_requests if total_requests else 0.0

        summary = {
            "context": context,
            "requests": total_requests,
            "materialized_hits": materialized_hits,
            "materialized_misses": materialized_misses,
            "staging_hits": staging_hits,
            "staging_misses": staging_misses,
            "chunk_rows": chunk_rows,
            "staging_dtype": stage_dtype_str,
            "hit_rate": hit_rate,
        }
        self._borrow_workspace_last_summary = summary

        totals = self._borrow_workspace_totals
        totals["requests"] += total_requests
        totals["materialized_hits"] += materialized_hits
        totals["materialized_misses"] += materialized_misses
        totals["staging_hits"] += staging_hits
        totals["staging_misses"] += staging_misses

    def log_workspace_stats(self, *, context: str, reset: bool = True) -> None:
        totals = self._borrow_workspace_totals
        total_requests = int(totals.get("requests", 0) or 0)
        if total_requests == 0:
            if reset:
                self.reset_workspace_stats()
            return

        total_hits = int(totals.get("materialized_hits", 0) or 0)
        total_misses = int(totals.get("materialized_misses", 0) or 0)
        total_hit_rate = total_hits / total_requests if total_requests else 0.0

        last = self._borrow_workspace_last_summary or {}
        last_requests = int(last.get("requests", 0) or 0)
        last_hits = int(last.get("materialized_hits", 0) or 0)
        last_misses = int(last.get("materialized_misses", 0) or 0)
        last_hit_rate = float(last.get("hit_rate", 0.0) or 0.0)
        rows_label = last.get("chunk_rows", "n/a")
        stage_dtype = last.get("staging_dtype", "n/a")

        log.info(
            "GPTQ workspace cache [%s]: module=%s rows=%s staging_dtype=%s "
            "requests=%d hits=%d misses=%d hit_rate=%.2f total_requests=%d "
            "total_hits=%d total_misses=%d total_hit_rate=%.2f",
            context,
            getattr(self, "name", "<unknown>"),
            rows_label,
            stage_dtype,
            last_requests,
            last_hits,
            last_misses,
            last_hit_rate,
            total_requests,
            total_hits,
            total_misses,
            total_hit_rate,
        )

        if reset:
            self.reset_workspace_stats()

    def reset_workspace_stats(self) -> None:
        for key in self._borrow_workspace_stats:
            self._borrow_workspace_stats[key] = 0
        for key in self._borrow_workspace_totals:
            self._borrow_workspace_totals[key] = 0
        self._borrow_workspace_last_summary = None
        self._borrow_workspace_stage_dtype = None
        self._borrow_workspace_last_chunk_rows = None

    def release_hessian_state(self) -> None:
        """Drop the accumulated Hessian and its staging state (idempotent).

        The accumulator is the largest per-module allocation (one fp32
        ``[columns, columns]`` tensor). :meth:`free` calls this as part of the
        full success-path teardown, and a failing :meth:`quantize` calls it
        directly so a failure does not pin the accumulator until the processor
        is destroyed (#5026). A shared capture stays live until the final
        projection releases it; factor-cache ownership remains
        projection-local.
        """

        with self.lock:
            self._shared_hessian_cache = None
            self._shared_hessian_cache_disabled = False
        if not self._hessian_state_released:
            self._hessian_state.release()
            self._hessian_state_released = True

    def free(self):
        self.release_replay_pack()
        self.release_hessian_state()
        if self._drq_capture is not None:
            self._drq_capture.release()
        if hasattr(self, "_H_diag"):
            del self._H_diag
        self._device_embedding_counts.clear()
        del self.quantizer
        if hasattr(self, "module_copy"):
            del self.module_copy

        if self._named_module is not None:
            self._named_module.state.pop("tp_pad_info", None)

        target = getattr(self, "module", None)
        if target is not None:
            del self.module

        # torch_empty_cache(self.device)


__all__ = ["GPTQ"]
