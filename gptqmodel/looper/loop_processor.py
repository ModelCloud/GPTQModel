# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
import atexit
import json
import os
import threading
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
from device_smi import Device
from torch import Tensor
from torch.nn import Module

from .. import DEVICE_THREAD_POOL
from ..looper.input_cache import InputCache
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..models.writer import (
    PROCESS_LOG_FWD_TIME,
    PROCESS_LOG_LAYER,
    PROCESS_LOG_MODULE,
    PROCESS_LOG_NAME,
    PROCESS_LOG_TIME,
    PROCESS_USED_MEMORY,
    QUANT_LOG_DAMP,
    QUANT_LOG_LOSS,
    QUANT_LOG_NSAMPLES,
)
from ..quantization.config import CalibrationConfig, QuantizeConfig, resolve_quant_format
from ..utils.attn_mask import (
    align_single_head_capture,
    exclude_attn_sinks,
    resolve_sink_token_id,
    sink_token_positions,
)
from ..utils.calibration import calibration_input_row_count
from ..utils.colors import ANSIColor, color_text
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import create_quant_module, install_quant_module
from ..utils.module_locks import parent_module_lock
from ..utils.random_str import get_random_string
from ..utils.torch import CPU, DEVICE_0, DEVICE_1, HAS_NPU, memory_stats_for_device


log = setup_logger()

def snapshot_eora_reconstructed_weight(weight: torch.Tensor) -> torch.Tensor:
    """Keep EoRA's reconstructed weight independent from module rematerialization.

    Sequential processors can reload the dense checkpoint into the module's
    parameter storage before EoRA runs. A plain tensor alias would then stop
    containing the quantizer's reconstruction and make the base packer derive
    different logical codes. The CPU copy also avoids retaining a second full
    weight on the quantization device.
    """

    return weight.detach().to(device=CPU, copy=True)


def remove_processor_log(log_path: Optional[str], *, keep: bool = True) -> bool:
    """Delete a processor log file unless ``keep`` asks for it to stay.

    Returns True when a file was removed.
    """

    if not log_path or keep:
        return False
    try:
        path = Path(log_path)
        if not path.is_file():
            return False
        path.unlink()
        return True
    except OSError:
        log.debug("Failed to remove processor log file %s", log_path, exc_info=True)
        return False


def _calibration_dataset_length(dataset) -> Optional[int]:
    """Return the calibration row count when the input exposes a size.

    ``datasets.IterableDataset`` and plain generators are valid calibration
    inputs (``prepare_calibration_dataset`` materialises them), but they do not
    implement ``__len__``. Callers must treat ``None`` as "unknown" instead of
    forcing a length the input cannot provide.

    A columnar mapping (``{"input_ids": [...], "attention_mask": [...]}``) has
    one entry per column, so ``len(mapping)`` is the column count, not the row
    count. ``calibration_input_row_count`` resolves that case to the primary
    column's length.
    """

    return calibration_input_row_count(dataset)


def _sized_calibration_dataset(dataset):
    """Return a re-iterable calibration dataset that supports ``len()``.

    Model-specific ``prepare_dataset`` overrides may return a one-shot
    iterable. The processor replays the prepared batches once per layer, so an
    unsized result is materialised here rather than failing later on ``len()``.
    """

    if _calibration_dataset_length(dataset) is None:
        return list(dataset)
    return dataset


def prepare_calibration_dataset_once(calibration: CalibrationConfig):
    """Return the prepared calibration batches of one run.

    Every calibrated processor of a run must replay the same batch order:
    GPTAQ/FOEM pair the native capture with the quantized capture by batch
    index, so preparing the same ``sort="shuffle"`` dataset once per processor
    would pair unrelated sequences (#4869). ``quantize()`` calls this once and
    hands the result to every processor in the chain.
    """

    dataset = calibration.dataset
    if dataset is None:
        return None

    prepare_dataset = calibration.prepare_dataset
    if prepare_dataset is None:
        raise ValueError(
            "CalibrationConfig.prepare_dataset must be bound (CalibrationConfig.bind()) "
            "when calibration data is supplied."
        )

    prepared = prepare_dataset(
        calibration_dataset=dataset,
        calibration_dataset_concat_size=calibration.concat_size,
        calibration_dataset_sort=calibration.sort,
        batch_size=calibration.batch_size,
        calibration_data_min_length=calibration.min_length,
        calibration_concat_separator=calibration.concat_separator,
    )
    # A model-specific ``prepare_dataset`` override may return a one-shot
    # iterable; normalise it before the checks below and before the per-layer
    # replay, which needs a reusable dataset.
    prepared = _sized_calibration_dataset(prepared)
    if len(prepared) == 0:
        raise ValueError(
            "Calibration dataset is empty after CalibrationConfig.prepare_dataset removed "
            "all samples (for example, every input_ids was shorter than "
            "CalibrationConfig.min_length). Lower CalibrationConfig.min_length "
            "or provide longer calibration samples."
        )
    return prepared


def _reusable_calibration_dataset(dataset):
    """Return a calibration input that more than one processor can prepare.

    ``quantize()`` builds separate calibration configs for the native and EoRA
    steps, and every ``LoopProcessor`` prepares its dataset again. A plain
    iterator (for example a generator expression) is exhausted by the first
    preparation, so the second processor would receive an empty dataset and
    fail with "calibration dataset is empty". Materialise such an input once,
    before it is shared. Sized containers are returned unchanged, and
    ``datasets.IterableDataset`` stays lazy because it yields a fresh iterator.
    """

    if dataset is None:
        return None
    try:
        iterator = iter(dataset)
    except TypeError:
        return dataset
    if iterator is dataset:
        return list(dataset)
    return dataset


_PROJECT_LOG_DIR = Path("logs")

# Device-SMI handles are process-scoped diagnostic helpers. Once the vendor tool
# has been proven unable to report for a device the verdict is remembered here so
# later processors in the same process do not pay the (always failing) probe again.
_DEVICE_SMI_UNUSABLE: Set[str] = set()

MODULE_FEATURE_COLUMN = "feat: in, out"
DTYPE_SIZE_COLUMN = "dtype: size"

DEFAULT_LOG_COLUMNS: List[str] = [
    PROCESS_LOG_NAME,
    PROCESS_LOG_LAYER,
    PROCESS_LOG_MODULE,
    MODULE_FEATURE_COLUMN,
    DTYPE_SIZE_COLUMN,
    QUANT_LOG_LOSS,
    QUANT_LOG_NSAMPLES,
    QUANT_LOG_DAMP,
    PROCESS_LOG_TIME,
    PROCESS_LOG_FWD_TIME,
    PROCESS_USED_MEMORY,
    "dynamic",
]


def prepare_layer_runtime_weights_for_forward(
    *,
    processors,
    full: Dict[str, object],
    fallback_device: torch.device,
) -> int:
    """Materialize deferred dense replay weights for every module in one layer.

    A processor may pack a projection and replace its dense weight with a META
    placeholder until the layer's next full forward. Subset execution prepares
    only the modules in the current subset, so projections packed by earlier
    subsets still hold META when the layer forward runs for every module.
    Offer the whole layer inventory to the processors before each forward.

    Returns the number of modules that a processor materialized.
    """

    prepared = 0
    for named_module in full.values():
        # Deferred replay state lives on the NamedModule wrapper. A raw module
        # in the inventory is either untouched native state or already packed.
        if not isinstance(named_module, NamedModule):
            continue
        for processor in processors:
            materialized = processor.prepare_runtime_weight_for_forward(
                module=named_module,
                target_device=fallback_device,
            )
            if materialized is None:
                continue
            named_module.module = materialized
            setattr(named_module, "target_device", fallback_device)
            setattr(materialized, "target_device", fallback_device)
            prepared += 1
            break
    return prepared


def _format_gib(value: float) -> str:
    """Formats a GiB value without unnecessary trailing zeros."""

    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{text}G"


class _ThreadSafeDict(dict):
    """Dictionary with synchronized mutations and snapshot-based iteration."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.RLock()

    def __getitem__(self, key):
        with self._lock:
            return super().__getitem__(key)

    def __setitem__(self, key, value):
        with self._lock:
            super().__setitem__(key, value)

    def __delitem__(self, key):
        with self._lock:
            super().__delitem__(key)

    def __contains__(self, key):
        with self._lock:
            return super().__contains__(key)

    def __iter__(self):
        with self._lock:
            return iter(list(super().__iter__()))

    def __len__(self):
        with self._lock:
            return super().__len__()

    def get(self, key, default=None):
        with self._lock:
            return super().get(key, default)

    def setdefault(self, key, default=None):
        with self._lock:
            return super().setdefault(key, default)

    def pop(self, key, *args):
        with self._lock:
            return super().pop(key, *args)

    def popitem(self):
        with self._lock:
            return super().popitem()

    def clear(self):
        with self._lock:
            super().clear()

    def update(self, *args, **kwargs):
        with self._lock:
            super().update(*args, **kwargs)

    def keys(self):
        with self._lock:
            return list(super().keys())

    def values(self):
        with self._lock:
            return list(super().values())

    def items(self):
        with self._lock:
            return list(super().items())


class _ThreadSafeInputCache:
    """Synchronize replacement and attribute access for a shared ``InputCache``."""

    def __init__(self, cache: InputCache):
        object.__setattr__(self, "_cache", cache)
        object.__setattr__(self, "_lock", threading.RLock())

    def set_cache(self, cache: Any) -> None:
        if isinstance(cache, _ThreadSafeInputCache):
            cache = cache.unwrap()
        with self._lock:
            object.__setattr__(self, "_cache", cache)

    def unwrap(self) -> InputCache:
        with self._lock:
            return object.__getattribute__(self, "_cache")

    def __getattr__(self, name: str):
        with self._lock:
            return getattr(object.__getattribute__(self, "_cache"), name)

    def __setattr__(self, name: str, value):
        if name in {"_cache", "_lock"}:
            object.__setattr__(self, name, value)
            return
        with self._lock:
            setattr(object.__getattribute__(self, "_cache"), name, value)

    def __delattr__(self, name: str):
        with self._lock:
            delattr(object.__getattribute__(self, "_cache"), name)


@dataclass(frozen=True)
class ForwardConfig:
    """Describe how a processor captures and replays layer forwards.

    Processor defaults:

    +--------------+----------+------------------------+---------------------------+------------+--------------------+
    | Processor     | required?| replay_after_process? | all_modules_in_single_pass?| early_stop?| activation_capture?|
    +--------------+----------+------------------------+---------------------------+------------+--------------------+
    | GPTQ          | yes      | yes                    | no                        | yes        | no                 |
    | AWQ           | yes      | yes                    | no                        | yes        | yes                |
    | Paro     | yes      | yes                    | no                        | yes        | yes                |
    | Native        | yes      | no                     | yes                       | no         | no                 |
    | WeightOnly    | no       | no                     | no/default                | no/default | no                 |
    +--------------+----------+------------------------+---------------------------+------------+--------------------+

    ``Native`` is a forward-only capture: it never materializes a quantization
    source, so it also disables ``allow_auto_dtype_cast``.
    """

    required: bool = True
    replay_after_process: bool = True
    # Whether layer modules are replayed in one combined pass instead of per subset.
    all_modules_in_single_pass: bool = False
    # Whether a subset forward can stop as soon as the last subset hook fires.
    subset_early_stop: bool = False
    # Whether capture-only modules/hooks (for example ':?') should be enabled.
    activation_capture: bool = False
    # Whether the processor needs the original layer IO from the pre-process
    # forward, even when the authoritative next-layer cache is produced by a
    # later replay-after-process step.
    capture_layer_context: bool = False
    # Whether the forward role may replace the dense module in the model tree
    # with a packed AUTO_NF12 wrapper. Only a processor with a follow-up
    # quantization task restores that dense source; a forward-only capture must
    # keep the module in the tree so the next processor can wrap it.
    allow_auto_dtype_cast: bool = True


class CalibrationTypes(str, Enum):
    NOT_REQUIRED = "not_required"
    EACH_MODULE_NEEDS_INPUT = "each_module_needs_input"


class CheckpointSupport(str, Enum):
    UNSUPPORTED = "unsupported"
    PRIMARY = "primary"
    SECONDARY = "secondary"


def checkpoint_chain_supported(roles) -> bool:
    """Return whether an ordered processor role chain has a checkpoint adapter.

    The run plan and the checkpoint adapter both admit a chain through this
    predicate so preflight and adapter binding cannot disagree.
    """

    return tuple(roles) in {
        (CheckpointSupport.PRIMARY,),
        (CheckpointSupport.PRIMARY, CheckpointSupport.SECONDARY),
    }


def record_quant_log(model, processors) -> list:
    """Publish one row per module from the run's primary quantization processor.

    ``processors`` is the loop's processor chain in run-plan order. The earliest
    processor that recorded per-module rows and owns the quantization log
    supplies ``model.quant_log``. Auxiliary processors such as EoRA set
    ``owns_quant_log = False`` because their rows carry adapter timing, not
    quantization loss/samples/damp; concatenating them produced a second, blank
    row for every module (#4367).

    Selecting the first owning log rather than a hard-coded processor name keeps
    every quantizer's rows publishable (FOEM, QQQ, VPTQ, Paro, FP8-GSQ, RTN,
    ...; issue #4321). When no owning processor recorded rows, an existing
    ``model.quant_log`` is preserved: the standalone EoRA-generation loop has no
    primary quantizer, so it cannot replace a restored quantization log with
    adapter rows.
    """

    for processor in processors:
        if not getattr(processor, "owns_quant_log", True):
            continue
        entries = getattr(processor, "log", None)
        if entries:
            model.quant_log = list(entries)
            return model.quant_log

    if getattr(model, "quant_log", None) is None:
        model.quant_log = []
    return model.quant_log


@dataclass
class ProcessorLifecycleConfig:
    """Mutable processor configuration consumed by the looper and checkpoint adapter."""

    forward: ForwardConfig = ForwardConfig()
    calibration: CalibrationTypes = CalibrationTypes.NOT_REQUIRED
    checkpointing: CheckpointSupport = CheckpointSupport.UNSUPPORTED

    def use(self, forward: ForwardConfig) -> "ProcessorLifecycleConfig":
        """Return a copy using the supplied forward configuration."""
        return replace(self, forward=forward)


def active_padding_mask(processor):
    """Return the padding-only ``[B, S]`` keep-mask bound to this worker thread.

    Forward-visible consumers (MoE padding zeroing, activation ranges, router
    evidence) must use this mask: the calibration mask in ``_mask_tls.value``
    can additionally drop attention-sink tokens, real tokens whose activations
    later positions still depend on.
    """

    tls = getattr(processor, "_mask_tls", None)
    if tls is None:
        return None
    return getattr(tls, "padding_value", getattr(tls, "value", None))


def install_moe_padding_zero_hook(processor, moe_block: Module, handles: List[Any]) -> bool:
    """Zero calibration padding rows on a MoE block input.

    Natively routed experts run through the model's own router, so their forward
    hooks see ``[routed_rows, H]`` rows whose count is unrelated to the
    calibration keep mask and the padding cannot be filtered there. Zeroing the
    padded rows of the MoE input makes them reach every expert as an all-zero
    row, which contributes exactly nothing to the per-expert statistics while
    leaving real rows untouched (#5719).

    The mask is read per batch, so one hook serves every replayed sample. A
    caller that also wants attention sinks zeroed must not use this: a sink is a
    real token whose output later positions attend to.
    """

    def zero_masked_rows(_module, args, kwargs):
        """Scale the hidden states by the active padding mask."""

        keep_mask = active_padding_mask(processor)
        if not torch.is_tensor(keep_mask) or keep_mask.ndim != 2:
            return None

        hidden_states = kwargs.get("hidden_states") if kwargs else None
        from_kwargs = hidden_states is not None
        if hidden_states is None:
            if not args or not torch.is_tensor(args[0]):
                return None
            hidden_states = args[0]
        if hidden_states.dim() != 3 or tuple(hidden_states.shape[:2]) != tuple(keep_mask.shape):
            return None

        row_mask = keep_mask.to(device=hidden_states.device, dtype=hidden_states.dtype).unsqueeze(-1)
        masked = hidden_states * row_mask
        if from_kwargs:
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = masked
            return args, kwargs
        return (masked,) + tuple(args[1:]), kwargs

    handles.append(moe_block.register_forward_pre_hook(zero_masked_rows, with_kwargs=True))
    return True


def bind_resolved_module_config(module, resolved_cfg) -> None:
    """Attach one resolved dynamic snapshot to a real module or test adapter."""
    state = getattr(module, "state", None)
    if state is not None:
        try:
            state["resolved_module_config"] = resolved_cfg
            return
        except (TypeError, AttributeError):
            pass
    setattr(module, "resolved_module_config", resolved_cfg)


def get_resolved_module_config(module):
    """Read the snapshot attached by ``bind_resolved_module_config``."""
    state = getattr(module, "state", None)
    if state is not None:
        try:
            return state.get("resolved_module_config")
        except AttributeError:
            pass
    return getattr(module, "resolved_module_config", None)


# Marks a processor whose Device-SMI handles were never opened. Handles are
# opened on the first metric query, so a processor that never runs starts no
# sampler thread (#4862). ``{}`` means "opened and nothing was available".
_DEVICE_SMI_UNINITIALIZED = object()


# LoopProcessor is a singleton(), not per module instance
# Device-SMI starts a daemon sampler thread per handle and registers an atexit
# ``nvmlShutdown`` when it is imported. Its ``close()`` only joins the sampler
# for 0.5 s, so a slow ``nvmlDeviceGetUtilizationRates`` call can still be in
# flight when the interpreter runs the shutdown hook and segfaults (#6509).
# Track every handle we create so an atexit hook registered *after*
# Device-SMI's own hook runs first and stops the samplers before NVML tears down.
_DEVICE_SMI_HANDLES: "weakref.WeakSet[Any]" = weakref.WeakSet()


def _stop_device_smi_samplers() -> None:
    """Join Device-SMI sampler threads before its atexit ``nvmlShutdown``."""

    for handle in list(_DEVICE_SMI_HANDLES):
        stop = getattr(handle, "_fast_metrics_stop_event", None)
        thread = getattr(handle, "_fast_metrics_thread", None)
        try:
            if stop is not None:
                stop.set()
        except Exception:
            log.debug("Failed to signal a device telemetry sampler at exit.", exc_info=True)
        try:
            if thread is not None and thread.is_alive():
                thread.join(timeout=5.0)
        except Exception:
            log.debug("Failed to join a device telemetry sampler at exit.", exc_info=True)


@lru_cache(maxsize=1)
def _register_device_smi_exit_hook() -> None:
    """Register the sampler guard once, after ``device_smi`` registered its own."""

    # Registered after ``device_smi`` imported, so LIFO ordering runs this
    # before Device-SMI's ``nvmlShutdown``.
    atexit.register(_stop_device_smi_samplers)


def _track_device_smi_handle(handle: Any) -> None:
    """Register a live Device-SMI handle and the process-exit sampler guard."""

    try:
        _DEVICE_SMI_HANDLES.add(handle)
    except TypeError:  # pragma: no cover - defensive, non-weakrefable handle
        pass
    _register_device_smi_exit_hook()


def _close_device_smi_handle(handle: Any) -> None:
    """Close a handle and wait out a sampler that is still inside NVML."""

    thread = getattr(handle, "_fast_metrics_thread", None)
    handle.close()
    try:
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
    except Exception:
        log.debug("Failed to join a device telemetry sampler during cleanup.", exc_info=True)


class LoopProcessor:
    """Base lifecycle coordinator shared by all quantization processors."""

    # Auxiliary processors (EoRA) record their own per-module timing rows but do
    # not own the quantization log. ``record_quant_log`` skips them so they
    # neither duplicate nor replace the primary quantizer's rows.
    owns_quant_log: bool = True

    # Capabilities the shared looper stages read (getattr, default False) instead
    # of isinstance checks, so duck-typed processors keep the old default.
    native_capture: bool = False  # forward-only capture of unquantized weights
    reuses_native_capture: bool = False  # may replay a prior native capture (GPTAQ/FOEM)
    heavy_finalize: bool = False  # layer boundary drains finalize and empties cache
    offloads_finalized_modules: bool = False  # finalized modules go to offload_to_disk
    # Continuation is complete after every module subset: a processed module's
    # module_result_state_dict() plus the layer's dense tensors resume it.
    checkpoint_subset_boundaries: bool = False
    uses_awq_layer_modules: bool = False  # selects the AWQ module-tree variant
    preprocess_receives_loop_fallback: bool = False  # preprocess(fallback=, region_timer=)

    # Processors that require calibration data name the owner used in
    # ``verify_calibration_dataset``'s "<owner>'s calibration_dataset must be
    # provided." error. ``None`` keeps the no-requirement default.
    calibration_dataset_owner: Optional[str] = None

    # Only processors that pass ``calibration_row_weights`` to their statistic
    # accept a weighted ``SinkTokenPolicy``; the others refuse it at
    # construction instead of ignoring it.
    supports_attn_sink_weight: bool = False

    @property
    def forward(self) -> ForwardConfig:
        """Return the forward policy from the mutable lifecycle, never a stale copy."""
        return self.lifecycle.forward

    def __init__(
            self,
            tokenizer, qcfg: QuantizeConfig,
            calibration: Optional[CalibrationConfig] = None,
            forward: Optional[ForwardConfig] = None,
            lifecycle: Optional[ProcessorLifecycleConfig] = None,
    ):
        """Initializes shared processor state, logging, and calibration bookkeeping."""

        if calibration is None:
            calibration = CalibrationConfig()
        elif not isinstance(calibration, CalibrationConfig):
            raise TypeError("calibration must be a CalibrationConfig")
        if calibration.has_attn_sink_weight and not self.supports_attn_sink_weight:
            raise ValueError(
                f"{type(self).__name__} does not support weighted SinkTokenPolicy; "
                "it applies to the plain GPTQ Hessian only."
            )
        self.calibration = calibration

        # process level lock
        self.lock = threading.Lock()

        # result is total collection of all module results mapped by module.full_name
        self._results: Dict[str, Any] = {}
        self._results_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._fwd_time_lock = threading.Lock()
        self._device_smi_lock = threading.RLock()
        self._input_cache_lock = threading.RLock()

        self.tokenizer = tokenizer
        self.qcfg = qcfg
        self.qcfg_dynamic = None # cloned and dynamic filtered

        # Keep lifecycle and replay policy in one object so the stages consume
        # one forward mode instead of a scattered set of booleans.
        if lifecycle is not None:
            if forward is not None and lifecycle.forward != forward:
                raise ValueError("lifecycle.forward conflicts with the supplied forward")
            self.lifecycle = lifecycle
        else:
            default_lifecycle = getattr(type(self), "lifecycle", None)
            if default_lifecycle is None:
                self.lifecycle = ProcessorLifecycleConfig(
                    forward=forward or ForwardConfig()
                )
            else:
                self.lifecycle = default_lifecycle.use(
                    forward or default_lifecycle.forward
                )
        self.inputs_cache = _ThreadSafeInputCache(InputCache([], [], [], []))
        self.tasks = _ThreadSafeDict()

        self.pb = None
        self.fwd_time = None
        self.layer_count = None


        self.gpu_memorys = []
        self.cpu_memorys = []
        self.durations = []
        self.module_names = []

        # logging
        self.log = []
        self.log_call_count = 0
        self._log_column_labels: List[str] = []
        # Key tuple of the last row that resolved the column layout. Rows of one
        # module family repeat the same keys, so this skips rebuilding and
        # comparing the label list for every row.
        self._log_stat_keys: tuple = ()
        self._log_columns = None
        self._log_header_interval = 20
        current_time = datetime.now().strftime("%m_%d_%Y_%Hh_%Mm_%Ss")
        self.log_tmp_log_file_name = str(self._build_log_file_path(self.name(), current_time))
        self._torch_rocm_memory_devices: List[str] = []
        # A ``device_smi.Device`` owns a daemon sampler thread. Open the handles
        # on the first metric query instead of here: a processor that never
        # runs -- rejected calibration, a failure before ``loop()``, or a later
        # processor in the chain failing -- must not start any (#4862).
        self._device_smi_handles: Any = _DEVICE_SMI_UNINITIALIZED
        self._cpu_device_smi: Optional[Device] = None
        self._device_metric_failures: Set[str] = set()


        # prepare dataset
        calibration_dataset = self.calibration.dataset
        if calibration_dataset is not None:
            min_calibration_dataset_size = 256
            min_calibration_dataset_input_ids_avg_length = 256

            # ``datasets.IterableDataset`` and plain generators are valid
            # calibration inputs but do not implement ``__len__``. Only run the
            # pre-prepare checks when the caller supplied a sized container;
            # emptiness is verified again on the prepared result by
            # ``prepare_calibration_dataset_once``.
            raw_calibration_size = _calibration_dataset_length(calibration_dataset)
            if raw_calibration_size == 0:
                raise ValueError("Calibration dataset must not be empty.")

            if raw_calibration_size is not None and raw_calibration_size < min_calibration_dataset_size:
                log.warn(f"Calibration dataset size should be more than {min_calibration_dataset_size}. "
                               f"Current: {raw_calibration_size}.")

            # ``quantize()`` prepares the batches once per run and hands the
            # same list to every processor, so processors that pair their
            # captures by batch index (GPTAQ/FOEM) see one order (#4869).
            calibration_dataset = prepare_calibration_dataset_once(self.calibration)
            prepared_calibration_size = len(calibration_dataset)

            # The size is only knowable after preparation for unsized inputs.
            if raw_calibration_size is None and prepared_calibration_size < min_calibration_dataset_size:
                log.warn(f"Calibration dataset size should be more than {min_calibration_dataset_size}. "
                               f"Current: {prepared_calibration_size}.")

            # A disk-backed calibration sequence can provide exact scalar
            # accounting without being traversed merely for a warning.  This
            # matters for MTP replay where one logical corpus expands to more
            # than a million causal positions.
            calibration_summary = getattr(
                calibration_dataset, "gptqmodel_calibration_summary", None
            )
            token_rows = len(calibration_dataset)
            if calibration_summary is not None:
                if not isinstance(calibration_summary, dict):
                    raise TypeError(
                        "gptqmodel_calibration_summary must be a dictionary"
                    )
                summary_batch_count = calibration_summary.get("batch_count")
                total_input_ids_length = calibration_summary.get(
                    "input_ids_total_length"
                )
                max_input_id_length = calibration_summary.get(
                    "input_ids_max_length"
                )
                if (
                    isinstance(summary_batch_count, bool)
                    or not isinstance(summary_batch_count, int)
                    or summary_batch_count != len(calibration_dataset)
                    or isinstance(total_input_ids_length, bool)
                    or not isinstance(total_input_ids_length, int)
                    or total_input_ids_length < 0
                    or isinstance(max_input_id_length, bool)
                    or not isinstance(max_input_id_length, int)
                    or max_input_id_length < 0
                ):
                    raise ValueError(
                        "gptqmodel_calibration_summary is inconsistent"
                    )
            else:
                total_input_ids_length = 0
                max_input_id_length = 0
                token_rows = 0
                for row in calibration_dataset:
                    # Tensor-kwargs calibration (Decision Transformer) carries no
                    # token ids, so token-length accounting does not apply.
                    if "input_ids" not in row:
                        continue
                    input_ids = row["input_ids"]
                    if isinstance(input_ids, torch.Tensor):
                        # Multiple-choice inputs add a choices axis before the token axis.
                        if input_ids.ndim in (1, 2, 3):
                            input_ids_length = input_ids.shape[-1]
                        else:
                            raise ValueError(
                                "Expected a 1-, 2- or 3-dimensional tensor for 'input_ids', but got a tensor with {0} dimensions.".format(
                                    input_ids.dim()))
                    else:
                        input_ids_length = len(input_ids)

                    token_rows += 1
                    if input_ids_length > max_input_id_length:
                        max_input_id_length = input_ids_length
                    total_input_ids_length += input_ids_length
            if token_rows:
                avg = total_input_ids_length / token_rows

                if avg < min_calibration_dataset_input_ids_avg_length:
                    log.warn(f"The average length of input_ids of calibration_dataset should be greater than "
                                   f"{min_calibration_dataset_input_ids_avg_length}: actual avg: {avg}.")

            self.num_batches = len(calibration_dataset)
            self.calibration_dataset = calibration_dataset
        else:
            self.num_batches = 0
            self.calibration_dataset = []

        self.total_calibration_tokens = self._compute_total_tokens(self.calibration_dataset)
        # Per-batch ``[B, S]`` attended positions to exclude (``None`` for a
        # batch without any), and per-policy weighted positions for the plain
        # GPTQ Hessian. Both are derived from
        # ``CalibrationConfig.attention_sink``.
        self.attn_sink_positions: Optional[List[Optional[torch.Tensor]]] = None
        self.attn_sink_weight_specs: Optional[
            List[Tuple[List[Optional[torch.Tensor]], float]]
        ] = None
        resolved = self._resolved_attn_sink_policies()
        exclusion_ids = [token_id for token_id, exclude, _weight in resolved if exclude]
        weight_ids = [(token_id, weight) for token_id, _exclude, weight in resolved if weight is not None]
        if (exclusion_ids or weight_ids) and self.calibration_dataset:
            cache: Dict[int, List[Optional[torch.Tensor]]] = {}

            def positions_for(token_id: int) -> List[Optional[torch.Tensor]]:
                if token_id not in cache:
                    cache[token_id] = self._compute_attn_sink_positions(
                        self.calibration_dataset, token_id
                    )[0]
                return cache[token_id]

            if exclusion_ids:
                excluded_positions: List[Optional[torch.Tensor]] = [
                    None for _ in self.calibration_dataset
                ]
                dropped = 0
                for token_id in exclusion_ids:
                    for index, mask in enumerate(positions_for(token_id)):
                        if mask is None:
                            continue
                        dropped += int(mask.sum().item())
                        current = excluded_positions[index]
                        excluded_positions[index] = mask if current is None else (current | mask)
                self.attn_sink_positions = excluded_positions
                # Averaging and the Hessian fallback threshold must describe
                # the same rows the hooks retain.
                self.total_calibration_tokens = max(self.total_calibration_tokens - dropped, 0)
                log.info(
                    "Calibration: attention-sink exclusion drops %s sink tokens "
                    "from %s calibration batches.",
                    dropped,
                    len(self.calibration_dataset),
                )
            if weight_ids:
                specs: List[Tuple[List[Optional[torch.Tensor]], float]] = []
                total_weighted = 0
                for token_id, weight in weight_ids:
                    masks = positions_for(token_id)
                    specs.append((masks, float(weight)))
                    total_weighted += sum(int(mask.sum().item()) for mask in masks if mask is not None)
                self.attn_sink_weight_specs = specs
                log.info(
                    "Calibration: attention-sink policies weight %s sink tokens "
                    "in %s calibration batches.",
                    total_weighted,
                    len(self.calibration_dataset),
                )

        # Track the current calibration batch index on a per-thread basis so
        # processors can retrieve deterministic ordering information (e.g.
        # GPTQ's Hessian updates) even when forwards run on multiple threads.
        self._batch_tls = threading.local()

    def _resolved_attn_sink_policies(self) -> List[Tuple[int, bool, Optional[float]]]:
        """Resolve ``CalibrationConfig.attention_sink`` to ``(token_id, exclude, weight)``.

        A ``token_id=None`` policy uses the tokenizer BOS token. Policies whose
        token is unavailable are skipped (with a warning when the policy would
        otherwise act on the default BOS token).
        """

        resolved: List[Tuple[int, bool, Optional[float]]] = []
        seen: Dict[int, Any] = {}
        for policy in self.calibration.attention_sink:
            token_id = resolve_sink_token_id(self.tokenizer, policy.token_id)
            if token_id is None:
                if policy.token_id is None and (policy.exclude or policy.weight is not None):
                    action = "exclude" if policy.exclude else "weight"
                    log.warn(
                        "Calibration: `SinkTokenPolicy` selects the tokenizer BOS token to "
                        f"{action}, but the tokenizer has no BOS token; calibration "
                        "statistics are unchanged."
                    )
                continue
            if token_id in seen:
                raise ValueError(
                    "CalibrationConfig.attention_sink resolves more than one policy to "
                    f"token id {token_id}: {seen[token_id]!r} and {policy!r}."
                )
            seen[token_id] = policy
            resolved.append((token_id, bool(policy.exclude), policy.weight))
        return resolved

    def _compute_attn_sink_positions(
        self, calibration_dataset, token_ids
    ) -> Tuple[List[Optional[torch.Tensor]], int]:
        """Locate the attended attention-sink positions of every prepared batch.

        ``token_ids`` is one token id or an iterable of ids. Returns the
        per-batch ``[B, S]`` positions (``None`` for a batch without a selected
        token or without usable ``input_ids``) and their total count.
        """

        if isinstance(token_ids, int):
            token_ids = (token_ids,)
        positions: List[Optional[torch.Tensor]] = []
        matched = 0
        for row in calibration_dataset:
            sinks = None
            if isinstance(row, dict):
                sinks = sink_token_positions(
                    row.get("input_ids"), row.get("attention_mask"), token_ids
                )
            positions.append(sinks)
            if sinks is not None:
                matched += int(sinks.sum().item())
        return positions, matched

    def attn_sink_positions_for_batch(self, batch_index: Optional[int]) -> Optional[torch.Tensor]:
        """Return the ``[B, S]`` excluded attention-sink positions of one calibration batch."""

        positions = getattr(self, "attn_sink_positions", None)
        if not positions or batch_index is None:
            return None
        batch_index = int(batch_index)
        if not 0 <= batch_index < len(positions):
            return None
        return positions[batch_index]

    def calibration_row_weights(self, batch_index: Optional[int]) -> Optional[torch.Tensor]:
        """Return the ``[B, S]`` float32 Hessian row weights of one calibration batch.

        Each weighted ``SinkTokenPolicy`` sets its selected positions to its
        weight and leaves every other row at 1. ``None`` when no policy weights
        rows or the batch holds no selected token, so those batches keep their
        exact unweighted statistics.
        """

        specs = getattr(self, "attn_sink_weight_specs", None)
        if not specs or batch_index is None:
            return None
        batch_index = int(batch_index)
        shape = None
        entries = []
        for positions, weight in specs:
            if not 0 <= batch_index < len(positions):
                continue
            mask = positions[batch_index]
            if mask is None or not bool(mask.any()):
                continue
            if shape is None:
                shape = tuple(mask.shape)
            entries.append((mask, weight))
        if not entries or shape is None:
            return None
        weights = torch.ones(shape, dtype=torch.float32)
        for mask, weight in entries:
            weights[mask.to(device="cpu", dtype=torch.bool)] = float(weight)
        return weights

    def calibration_keep_mask(
        self,
        keep_mask: Optional[torch.Tensor],
        *,
        batch_index: Optional[int],
        layer_input=None,
    ) -> Optional[torch.Tensor]:
        """Return the row mask every calibration statistic of this batch uses.

        This is the single place ``SinkTokenPolicy.exclude`` is applied: the
        padding keep-mask derived from ``attention_mask`` loses every attended
        token selected by an excluding policy (``exclude_attn_sinks`` in
        ``utils.attn_mask``). With no excluding policy, for a batch without a
        selected token, and for a tokenizer without a BOS token when the
        default policy selects BOS, ``keep_mask`` is returned unchanged (same
        object), so those batches keep their exact statistics.

        A weighted ``SinkTokenPolicy`` keeps every row. For a batch with
        weighted tokens and no padding mask it returns an all-``True`` mask
        over the replayed grid, so flattened and MLA captures take the
        row-aligned capture branches that apply ``calibration_row_weights``.
        """

        calibration = getattr(self, "calibration", None)
        if calibration is None:
            return keep_mask
        exclusion_positions = getattr(self, "attn_sink_positions", None)
        weight_specs = getattr(self, "attn_sink_weight_specs", None) or []
        batch_index_int = None if batch_index is None else int(batch_index)
        excluded = None
        if exclusion_positions and batch_index_int is not None:
            if 0 <= batch_index_int < len(exclusion_positions):
                excluded = exclusion_positions[batch_index_int]
        has_exclusion = torch.is_tensor(excluded) and bool(excluded.any())
        if not has_exclusion and (not weight_specs or keep_mask is not None):
            return keep_mask
        batch = seq_len = None
        device = None
        hidden = None
        if isinstance(layer_input, (list, tuple)) and layer_input:
            hidden = layer_input[0]
        elif torch.is_tensor(layer_input):
            hidden = layer_input
        if torch.is_tensor(hidden) and hidden.dim() >= 3:
            batch, seq_len = int(hidden.shape[0]), int(hidden.shape[1])
            device = hidden.device
        if has_exclusion:
            return exclude_attn_sinks(
                keep_mask, excluded, batch=batch, seq_len=seq_len, device=device,
            )
        if batch_index_int is None:
            return keep_mask
        for positions, _weight in weight_specs:
            if not 0 <= batch_index_int < len(positions):
                continue
            mask = positions[batch_index_int]
            if (
                torch.is_tensor(mask)
                and bool(mask.any())
                and (batch, seq_len) == tuple(mask.shape)
            ):
                return torch.ones((batch, seq_len), dtype=torch.bool, device=device)
        return keep_mask

    def calibration_rows(self, inp: torch.Tensor) -> torch.Tensor:
        """Select the calibration rows for a module input the mask wrapper left whole.

        ``ModuleLooper._masked_hook_wrapper`` already applies the calibration
        mask to ``[B, S, H]`` inputs. QQQ, MACaQ and the EXL3 capture also see
        inputs it cannot place: a flattened ``[B*S, H]`` full grid (an
        all-expert MoE bypass or a shared expert) and natively routed
        ``[routed_rows, H]`` rows.

        A flattened full grid keeps the batch geometry, so it is filtered with
        the same calibration mask as the ``[B, S, H]`` layout -- padding and
        excluded sinks alike (#5385). A ``[B, S, H]`` input that still matches
        the mask loses only the sink rows, because its padding was already
        removed by the wrapper. Routed rows cannot be mapped back to a sequence
        position and stay unfiltered.
        """

        if not torch.is_tensor(inp):
            return inp
        tls = getattr(self, "_mask_tls", None)
        keep_mask = getattr(tls, "value", None)
        padding_mask = getattr(tls, "padding_value", keep_mask)
        if not torch.is_tensor(keep_mask) or keep_mask.ndim != 2:
            return inp
        inp = align_single_head_capture(inp, keep_mask)
        all_kept = getattr(tls, "all_kept", None)
        if all_kept:
            return inp
        # A flattened `[B*S, H]` full grid still carries the batch geometry, so
        # filter it with the calibration mask exactly like `[B, S, H]`. It used
        # to keep its padding rows: only sinks were removed, which made the
        # same calibration batch accumulate 15 rows here and 12 through the
        # grid layout (#5385).
        if inp.dim() == 2 and inp.shape[0] == keep_mask.numel():
            return inp[keep_mask.reshape(-1).to(device=inp.device, dtype=torch.bool)]
        if keep_mask is padding_mask:
            # Option off or no sink in this batch: the calibration mask is the
            # padding mask itself.
            return inp
        rows = keep_mask.to(dtype=torch.bool)
        if torch.is_tensor(padding_mask) and tuple(padding_mask.shape) == tuple(rows.shape):
            rows = rows | ~padding_mask.to(device=rows.device, dtype=torch.bool)
        if inp.dim() >= 3 and tuple(inp.shape[:2]) == tuple(rows.shape):
            return inp[rows.to(device=inp.device)]
        return inp

    @staticmethod
    def _build_log_file_path(processor_name: str, current_time: str) -> Path:
        """Place processor temp log files under the project-local logs directory."""

        _PROJECT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        return _PROJECT_LOG_DIR / f"{processor_name}_log_{get_random_string()}_time_{current_time}.log"

    def draw_progress(self, title: str, subtitle: str = "") -> None:
        """Best-effort progress-bar redraw for processors with an attached progress handle."""

        with self._progress_lock:
            if self.pb is None:
                return
            self.pb.title(title).subtitle(subtitle).draw()

    @staticmethod
    def _compute_total_tokens(calibration_dataset) -> int:
        """Counts total calibration tokens using masks when available."""

        if not calibration_dataset:
            return 0
        calibration_summary = getattr(
            calibration_dataset, "gptqmodel_calibration_summary", None
        )
        if isinstance(calibration_summary, dict):
            total = calibration_summary.get("total_calibration_tokens")
            if (
                isinstance(total, bool)
                or not isinstance(total, int)
                or total < 0
            ):
                raise ValueError(
                    "gptqmodel_calibration_summary has an invalid token total"
                )
            return total
        total = 0
        for row in calibration_dataset:
            if not isinstance(row, dict):
                continue
            if "attention_mask" in row:
                mask = row["attention_mask"]
                if isinstance(mask, torch.Tensor):
                    total += int(mask.sum().item())
                else:
                    try:
                        total += sum(int(x) for x in mask)
                    except Exception:
                        total += 0
                continue
            input_ids = row.get("input_ids")
            if input_ids is None:
                continue
            if isinstance(input_ids, torch.Tensor):
                total += int(input_ids.numel())
            else:
                try:
                    total += len(input_ids)
                except Exception:
                    total += 0
        return total

    def _set_current_batch_index(self, batch_index: Optional[int]) -> None:
        """Stores the active calibration batch index in thread-local state."""

        if batch_index is None:
            if hasattr(self._batch_tls, "index"):
                delattr(self._batch_tls, "index")
        else:
            self._batch_tls.index = int(batch_index)

    def current_batch_index(self) -> Optional[int]:
        """Returns the thread-local calibration batch index, if one is set."""

        return getattr(self._batch_tls, "index", None)

    def _async_log_writer(self, stat):
        """Appends one serialized log record to the processor temp log file."""

        with open(self.log_tmp_log_file_name, 'a') as f:
            json.dump(stat, f, indent=4)
            f.write("\n")

    def log_save_async(self, stat):
        """Schedules asynchronous log persistence on the serial CPU worker."""

        # Serialize writes on the CPU-bound worker to avoid interleaved JSON output.
        future = DEVICE_THREAD_POOL.submit_serial(CPU, self._async_log_writer, stat)
        # This future is fire-and-forget, but a worker exception must not vanish:
        # the pool now reports task errors through the future instead of
        # terminating the interpreter.
        future.add_done_callback(self._on_async_log_failure)

    @staticmethod
    def _on_async_log_failure(future):
        error = future.exception()
        if error is not None:
            log.error("Async processor log write failed: %s", error)

    def log_new_row(self, stat):
        """Prints a formatted log row and queues it for async persistence."""

        with self.lock:
            self.log_call_count += 1
            columns_rebuilt = self._ensure_log_columns(stat)

            if self._log_columns is None:
                return

            if columns_rebuilt or self.log_call_count % self._log_header_interval == 1:
                self._log_columns.info.header()

            row_values = [
                self._format_log_value(column, stat.get(column, ""), stat)
                for column in self._log_column_labels
            ]
            self._log_columns.info(*row_values)

            # Emit a plain-text summary when debugging quantization quality in test runs.
            if os.getenv("GPTQMODEL_LOG_QUANT_STATS", "0") not in ("", "0", "false", "False"):
                log.info(
                    "Quant stat: method=%s layer=%s module=%s samples=%s loss=%s time=%s",
                    stat.get(PROCESS_LOG_NAME, ""),
                    stat.get(PROCESS_LOG_LAYER, ""),
                    stat.get(PROCESS_LOG_MODULE, ""),
                    stat.get(QUANT_LOG_NSAMPLES, ""),
                    stat.get(QUANT_LOG_LOSS, ""),
                    stat.get(PROCESS_LOG_TIME, ""),
                )

        self.log_save_async(stat)

    def record_stat_row(
        self,
        module,
        *,
        loss=None,
        nsamples=None,
        damp: Optional[str] = None,
        duration: float,
        extra=None,
        dynamic: bool = True,
        include_loss: bool = True,
        track: bool = True,
    ):
        """Append, track and print one per-module quantization row.

        Key order is the column order of the console table and ``quant_log.csv``:
        identity, loss, samples, damp, time, forward time, then ``extra`` and
        ``dynamic``. A string ``loss`` is shown verbatim; a numeric one is also
        tracked in ``avg_losses``. ``include_loss=False`` omits the loss,
        samples and damp columns (EoRA rows describe adapter fitting, not
        quantization loss). ``track=False`` publishes the row without
        appending to ``durations``, ``avg_losses`` or ``module_names``
        (weight-only rows are untracked).
        """

        numeric_loss = isinstance(loss, (int, float))
        stat = {
            PROCESS_LOG_NAME: self.name(),
            PROCESS_LOG_LAYER: module.layer_index,
            PROCESS_LOG_MODULE: module.name,
            MODULE_FEATURE_COLUMN: self.module_feature_summary(module),
            DTYPE_SIZE_COLUMN: self.module_dtype_size_summary(module),
        }
        if include_loss:
            stat[QUANT_LOG_LOSS] = f"{loss:.10f}" if numeric_loss else loss if isinstance(loss, str) else "unknown"
            stat[QUANT_LOG_NSAMPLES] = f"{nsamples}"
            stat[QUANT_LOG_DAMP] = damp
        stat[PROCESS_LOG_TIME] = f"{duration:.3f}"
        stat[PROCESS_LOG_FWD_TIME] = self.formatted_fwd_time()
        stat.update(extra or {})
        if dynamic and self.qcfg.dynamic is not None:
            stat["dynamic"] = self.qcfg.dynamic_get(layer_name=module.full_name)

        with self.lock:
            if track:
                self.durations.append(duration)
                if numeric_loss:
                    self.avg_losses.append(loss)
                self.module_names.append(f"layer-{module.layer_index}-{module.name}")
            self.log.append(stat)
        self.log_new_row(stat)
        return stat

    def module_stat_row(self, module) -> Optional[Dict[str, Any]]:
        """Return the row ``record_stat_row`` published for ``module``."""
        with self.lock:
            for row in reversed(self.log):
                if (row.get(PROCESS_LOG_LAYER), row.get(PROCESS_LOG_MODULE)) == (module.layer_index, module.name):
                    return dict(row)
        return None

    def restore_stat_row(self, stat: Dict[str, Any]) -> None:
        """Re-publish a row from an earlier attempt unless the restored log has it.

        Rows of the running layer form the tail of ``log``, so the scan stops
        at the first row of another layer.
        """
        with self.lock:
            for row in reversed(self.log):
                if row.get(PROCESS_LOG_LAYER) != stat[PROCESS_LOG_LAYER]:
                    break
                if row.get(PROCESS_LOG_MODULE) == stat[PROCESS_LOG_MODULE]:
                    return
            self.durations.append(float(stat[PROCESS_LOG_TIME]))
            try:
                self.avg_losses.append(float(stat[QUANT_LOG_LOSS]))
            except ValueError:
                pass
            self.module_names.append(f"layer-{stat[PROCESS_LOG_LAYER]}-{stat[PROCESS_LOG_MODULE]}")
            self.log.append(stat)
        self.log_new_row(stat)

    def build_quant_module(self, module, model, linear_cls, *, qcfg=None, **overrides):
        """Create ``module``'s quant kernel off-model, or ``None`` when its resolved config excludes it.

        ``qcfg`` defaults to ``self.qcfg``; ``overrides`` replace or add ``create_quant_module`` keywords.
        """

        qcfg = self.qcfg if qcfg is None else qcfg
        kwargs = {
            "format": resolve_quant_format(qcfg.format, qcfg.method),
            "resolved_module_config": get_resolved_module_config(module),
            **overrides,
        }
        with log_time_block("create_quant_module", logger=log, module_name=module.full_name):
            return create_quant_module(
                name=module.full_name,
                linear_cls=linear_cls,
                bits=qcfg.runtime_bits,
                desc_act=qcfg.desc_act,
                dynamic=qcfg.dynamic,
                group_size=qcfg.group_size,
                module=model.model,
                submodule=module,
                sym=qcfg.sym,
                device=qcfg.placement.device,
                lm_head_name=model.lm_head,
                pack_dtype=qcfg.pack_dtype,
                register_buffers=False,
                install=False,
                **kwargs,
            )

    @staticmethod
    def publish_quant_module(module, model, qmodule) -> None:
        """Install a fully packed kernel with one assignment, then drop the float weight.

        Installing the kernel before packing left an unusable projection in the tree when
        packing was interrupted (issue #5089).
        """

        with parent_module_lock(module.full_name):
            install_quant_module(model.model, module.full_name, qmodule)
        module.unregister_parameter("weight")

    def loss_color(self, loss_value: float) -> ANSIColor:
        """Maps a quantization loss value to a terminal highlight color."""

        if loss_value <= 0.1:
            return ANSIColor.GREEN
        elif loss_value <= 1:
            return ANSIColor.CYAN
        elif loss_value <= 5:
            return ANSIColor.YELLOW
        elif loss_value <= 20:
            return ANSIColor.ORANGE
        else:
            return ANSIColor.BRIGHT_RED

    def _ensure_log_columns(self, stat: Dict[str, Any]) -> bool:
        """Expands the CLI log table to include any new stat keys."""

        stat_keys = tuple(stat)
        if self._log_columns is not None and stat_keys == self._log_stat_keys:
            return False

        desired_labels = list(DEFAULT_LOG_COLUMNS)
        for key in stat_keys:
            if key not in desired_labels:
                desired_labels.append(key)

        if self._log_columns is not None and desired_labels == self._log_column_labels:
            self._log_stat_keys = stat_keys
            return False

        self._log_column_labels = desired_labels
        self._log_stat_keys = stat_keys
        column_specs = [{"label": label, "width": "fit"} for label in self._log_column_labels]
        self._log_columns = log.columns(cols=column_specs, padding=1)
        # simulate some data to snap columns on first print
        self._log_columns.info.simulate(
            "gptq", "13", "mlp.experts.110.down_proj", "(4096, 11008)",
            "int8: 11.5MB", "0.0000158448",
            "36616", "0.05000", "0.841", "7.984", "cuda:0=9.1GB","")
        return True

    def _format_log_value(self, key: str, value: Any, stat: Dict[str, Any]) -> str:
        """Formats one log cell, applying colors to loss and sample counts."""

        text = "" if value is None else str(value)

        if key == QUANT_LOG_LOSS and text:
            cleaned = text.strip().lower()
            try:
                color_code = self.loss_color(float(text))
            except (TypeError, ValueError):
                if cleaned.endswith("fallback") or cleaned.startswith("fallback("):
                    return color_text(text, ANSIColor.ORANGE)
                return text
            return color_text(text, color_code)

        if key == QUANT_LOG_NSAMPLES and text:
            try:
                samples_value = float(text)
            except (TypeError, ValueError):
                return text

            color_code = self._samples_color(samples_value, stat)
            if color_code is not None:
                return color_text(text, color_code)

        return text

    def _samples_color(self, samples_value: float, stat: Dict[str, Any]) -> Optional[ANSIColor]:
        """Colors sample counts relative to method-specific adequacy thresholds."""

        quant_method = str(stat.get(PROCESS_LOG_NAME, "")).lower()

        divisor = 10.0 if quant_method.startswith("awq") else 1.0

        threshold_green = 4096 / divisor
        threshold_dark_green = 1024 / divisor
        threshold_orange = 756 / divisor
        threshold_red = 512 / divisor

        if samples_value >= threshold_green:
            return ANSIColor.BRIGHT_GREEN
        if samples_value >= threshold_dark_green:
            return ANSIColor.GREEN
        if samples_value >= threshold_orange:
            return ANSIColor.ORANGE
        if samples_value < threshold_red:
            return ANSIColor.BRIGHT_RED
        return ANSIColor.RED

    def module_feature_summary(self, module: NamedModule) -> str:
        """Formats cached input/output feature sizes for log display."""

        in_features = module.state.get("in_features")
        out_features = module.state.get("out_features")

        if isinstance(in_features, int) and isinstance(out_features, int):
            return f"{in_features}, {out_features}"
        return ""

    def module_dtype_size_summary(self, module: NamedModule) -> str:
        """Formats dtype and total persistent tensor footprint for a module."""

        weight = getattr(module.module, "weight", None)
        dtype = getattr(weight, "dtype", None)
        total_bytes = 0

        if isinstance(weight, torch.Tensor):
            total_bytes += weight.numel() * weight.element_size()
        else:
            dtype = dtype or getattr(module, "module_dtype", None)
            in_features = module.state.get("in_features")
            out_features = module.state.get("out_features")
            if dtype is not None and isinstance(in_features, int) and isinstance(out_features, int):
                element_size = torch.empty((), dtype=dtype).element_size()
                total_bytes += in_features * out_features * element_size

        bias = getattr(module.module, "bias", None)
        if isinstance(bias, torch.Tensor):
            total_bytes += bias.numel() * bias.element_size()

        # account for persistent tensors captured in module.state (e.g., q_scales, adapters)
        total_bytes += self._state_tensor_bytes(module)

        dtype = dtype or getattr(module, "module_dtype", None)
        dtype_label = self._format_dtype(dtype)
        size_mb = total_bytes / (1024 * 1024)
        return f"{dtype_label}: {size_mb:.1f}MB"

    def _state_tensor_bytes(self, module: NamedModule) -> int:
        """Counts bytes held by tensor-like entries in `module.state`."""

        seen: Set[int] = set()
        total = 0
        for key, value in module.state.items():
            if key in {"in_features", "out_features"}:
                continue
            total += self._collect_tensor_bytes(value, seen)
        return total

    def _collect_tensor_bytes(self, obj: Any, seen: Set[int]) -> int:
        """Recursively sums tensor storage while avoiding double-counting aliases."""

        if isinstance(obj, torch.Tensor):
            obj_id = id(obj)
            if obj_id in seen:
                return 0
            seen.add(obj_id)
            return obj.numel() * obj.element_size()

        if isinstance(obj, (list, tuple, set)):
            return sum(self._collect_tensor_bytes(item, seen) for item in obj)

        if isinstance(obj, dict):
            return sum(self._collect_tensor_bytes(item, seen) for item in obj.values())

        # handle known adapter containers without traversing entire nn.Module graphs
        if hasattr(obj, "lora_A") and hasattr(obj, "lora_B"):
            return (
                self._collect_tensor_bytes(obj.lora_A, seen)
                + self._collect_tensor_bytes(obj.lora_B, seen)
            )

        return 0

    def _format_dtype(self, dtype: Optional[torch.dtype]) -> str:
        """Shortens dtype names for compact table output."""

        if dtype is None:
            return "n/a"

        dtype_str = str(dtype)
        if dtype_str.startswith("torch."):
            dtype_str = dtype_str.split(".", 1)[1]

        dtype_alias = {
            "bfloat16": "bf16",
            "float16": "f16",
            "float32": "f32",
        }

        return dtype_alias.get(dtype_str, dtype_str)

    def _ensure_device_smi_handles(self) -> None:
        """Open the Device-SMI handles on the first metric query (#4862).

        Every handle starts a 5 Hz daemon sampler thread. Opening them in
        ``__init__`` meant a processor that failed calibration validation, or
        whose run failed before ``loop()``, leaked those threads for the life
        of the process. Callers already hold ``_device_smi_lock``.
        """

        if self._device_smi_handles is not _DEVICE_SMI_UNINITIALIZED:
            return
        self._device_smi_handles = self._init_device_smi_handles()
        self._cpu_device_smi = self._init_cpu_device_handle()

    def _init_device_smi_handles(self) -> Dict[str, Device]:
        """Create Device-SMI handles except where ROCm VFs use Torch metrics."""

        handles: Dict[str, Device] = {}

        for device_id in self._discover_accelerator_devices():
            if device_id.startswith("rocm:"):
                try:
                    if torch.cuda.get_device_name(int(device_id[5:])).upper().endswith(" VF"):
                        self._torch_rocm_memory_devices.append(device_id)
                        continue
                except Exception as exc:  # pragma: no cover - defensive, external runtime
                    log.debug(f"Unable to determine ROCm device name for `{device_id}`: {exc}")

            if device_id in _DEVICE_SMI_UNUSABLE:
                continue

            try:
                handle = Device(device_id)
            except Exception as exc:  # pragma: no cover - defensive, external tool
                log.debug(f"Device-SMI initialisation failed for `{device_id}`: {exc}")
                _DEVICE_SMI_UNUSABLE.add(device_id)
                continue

            # A live handle starts a background sampler that shells out to the
            # vendor SMI tool for the whole run. Probe once and drop handles that
            # cannot report so a broken SMI install does not keep spawning the
            # tool (tens of ms per probe) during quantization.
            try:
                handle.metrics(fast=True)
            except Exception as exc:  # pragma: no cover - defensive, external tool
                log.debug(f"Device-SMI metrics unavailable for `{device_id}`: {exc}")
                _DEVICE_SMI_UNUSABLE.add(device_id)
                try:
                    _close_device_smi_handle(handle)
                except Exception:
                    log.debug("Failed to close an unusable device telemetry handle.", exc_info=True)
                continue

            _track_device_smi_handle(handle)
            handles[device_id] = handle

        return handles

    def _init_cpu_device_handle(self) -> Optional[Device]:
        """Creates the optional Device-SMI handle used for CPU memory tracking."""

        try:
            handle = Device("cpu")
        except Exception as exc:  # pragma: no cover - defensive, external tool
            log.debug(f"Device-SMI CPU initialisation failed: {exc}")
            return None
        _track_device_smi_handle(handle)
        return handle

    def _discover_accelerator_devices(self) -> List[str]:
        """Lists CUDA/ROCm/XPU device identifiers visible to the runtime."""

        devices: List[str] = []

        if hasattr(torch, "cuda"):
            try:
                if torch.cuda.is_available():
                    device_type = "rocm" if getattr(torch.version, "hip", None) else "cuda"
                    for idx in range(torch.cuda.device_count()):
                        devices.append(f"{device_type}:{idx}")
            except Exception:  # pragma: no cover - defensive, CUDA runtime differences
                pass

        xpu = getattr(torch, "xpu", None)
        if xpu is not None:
            try:
                if torch.xpu.is_available():
                    for idx in range(torch.xpu.device_count()):
                        devices.append(f"xpu:{idx}")
            except Exception:  # pragma: no cover - defensive, XPU runtime differences
                pass

        if HAS_NPU:
            try:
                for idx in range(torch.npu.device_count()):
                    devices.append(f"npu:{idx}")
            except Exception:  # pragma: no cover - defensive, NPU runtime differences
                pass

        return devices

    def _safe_query_metric(self, device_key: str, handle: Device):
        """Queries Device-SMI metrics once per device, suppressing repeated failures."""

        with self._device_smi_lock:
            # A device that already failed is not probed again: each probe shells
            # out to the vendor SMI tool (tens of milliseconds when it fails) and
            # the snapshots run once per layer and per log row.
            if device_key in self._device_metric_failures:
                return None
            try:
                return handle.metrics(fast=True)
            except Exception as exc:  # pragma: no cover - defensive, external tool
                log.debug(f"Device-SMI metrics failed for `{device_key}`: {exc}")
                self._device_metric_failures.add(device_key)
                return None

    def _snapshot_device_memory_gib(self) -> Dict[str, float]:
        """Captures current accelerator memory usage in GiB per device."""

        with self._device_smi_lock:
            self._ensure_device_smi_handles()
            snapshot: Dict[str, float] = {}
            for device_id in getattr(self, "_torch_rocm_memory_devices", ()):
                if device_id in self._device_metric_failures:
                    continue
                try:
                    free, total = torch.cuda.mem_get_info(int(device_id[5:]))
                except Exception as exc:
                    log.debug(f"Torch memory metrics unavailable for `{device_id}`: {exc}")
                    self._device_metric_failures.add(device_id)
                    continue
                snapshot[device_id] = (total - free) / (1024 ** 3)
            for device_id, handle in self._device_smi_handles.items():
                metrics = self._safe_query_metric(device_id, handle)
                if metrics is None:
                    continue
                snapshot[device_id] = metrics.memory_used / (1024 ** 3)
            return snapshot

    def _snapshot_cpu_memory_gib(self) -> Optional[float]:
        """Captures current CPU memory usage in GiB when supported."""

        with self._device_smi_lock:
            self._ensure_device_smi_handles()
            if self._cpu_device_smi is None:
                return None
            metrics = self._safe_query_metric("cpu", self._cpu_device_smi)
            if metrics is None:
                return None
            return metrics.memory_used / (1024 ** 3)

    def device_memory_report(self) -> str:
        """Formats current accelerator memory usage for processor log rows."""

        snapshot = self._snapshot_device_memory_gib()
        if not snapshot:
            return "n/a"

        grouped: Dict[str, List[Tuple[str, float, int]]] = {}
        for order, (device_id, value) in enumerate(snapshot.items()):
            family, _, index = device_id.partition(":")
            grouped.setdefault(family, []).append((index, value, order))

        segments: List[str] = []
        for family, entries in grouped.items():
            if not entries:
                continue

            def sort_key(item: Tuple[str, float, int]) -> Tuple[int, int]:
                """Sorts indexed devices numerically while preserving fallback order."""

                index, _, order = item
                try:
                    return 0, int(index)
                except (TypeError, ValueError):
                    return 1, order

            values = [_format_gib(value) for _, value, _ in sorted(entries, key=sort_key)]
            segment = f"{family} " + ", ".join(values)
            segments.append(segment)

        return " | ".join(segments)

    def _close_device_smi_handles(self) -> None:
        """Closes all Device-SMI handles owned by this processor."""

        with self._device_smi_lock:
            handles = self._device_smi_handles
            if handles is _DEVICE_SMI_UNINITIALIZED:
                # Never opened: nothing to close, and the processor stays
                # closed so a released processor cannot start a sampler later.
                handles = {}
            for handle in handles.values():
                try:
                    _close_device_smi_handle(handle)
                except Exception:
                    log.debug("Failed to close device telemetry handle during cleanup.", exc_info=True)
            self._device_smi_handles = {}

            if self._cpu_device_smi is not None:
                try:
                    _close_device_smi_handle(self._cpu_device_smi)
                except Exception:
                    log.debug("Failed to close CPU telemetry handle during cleanup.", exc_info=True)
                self._cpu_device_smi = None

    # Loop Procssor level scoped state data
    def result_save(self, key: str, value: Any):
        """Stores a processor-scoped result by module key."""

        with self._results_lock:
            #assert self.result_get(key) is None, f"key: {key} already exists in `self.result`"
            self._results[key] = value

    # Loop Procssor level scoped state data
    def result_get(self, key: str, default: Any = None) -> Any:
        """Fetches a processor-scoped result by key."""

        with self._results_lock:
            return self._results.get(key, default)

    # Loop Procssor level scoped state data
    def result_pop(self, key: str, default: Any = None):
        """Removes and returns a processor-scoped result by key."""

        with self._results_lock:
            return self._results.pop(key, default)

    # Loop Procssor level scoped state data
    def results(self):
        """Returns the full processor result mapping."""

        with self._results_lock:
            return dict(self._results)

    def continuation_state_dict(self):
        """Return boundary state, never live tasks, locks, or partial accumulators.

        The execution must be quiescent. Processors with additional persistent
        state extend this protocol instead of teaching the looper their internals.
        """
        with self.lock:
            return {
                "cache": self.inputs_cache.unwrap(),
                "log": self.log,
                "num_batches": self.num_batches,
                "total_calibration_tokens": self.total_calibration_tokens,
                "attention_sink_positions": getattr(self, "attn_sink_positions", None),
                "attention_sink_weight_specs": getattr(self, "attn_sink_weight_specs", None),
                "results": self.results(),
                "statistics": {
                    key: getattr(self, key)
                    for key in ("durations", "module_names", "gpu_memorys", "cpu_memorys", "log_call_count", "avg_losses")
                    if hasattr(self, key)
                },
            }

    def load_continuation_state_dict(self, state):
        """Restore completed work; unfinished tasks are created by normal replay."""
        with self.lock:
            cache = state["cache"]
            cache.reuse_captured_keep_masks(self.inputs_cache.unwrap())
            self.receive_input_cache(cache)
            self.log = state["log"]
            self.num_batches = state["num_batches"]
            self.total_calibration_tokens = state["total_calibration_tokens"]
            if "attention_sink_positions" in state:
                self.attn_sink_positions = state["attention_sink_positions"]
            if "attention_sink_weight_specs" in state:
                self.attn_sink_weight_specs = state["attention_sink_weight_specs"]
            with self._results_lock:
                self._results = dict(state["results"])
            for key in ("durations", "module_names", "gpu_memorys", "cpu_memorys", "log_call_count", "avg_losses"):
                if key in state.get("statistics", {}):
                    setattr(self, key, state["statistics"][key])

    def module_result_statistic(self, module: NamedModule) -> Optional[torch.Tensor]:
        """Return the calibration statistic process() consumes, or None to never cache."""
        return None

    def module_result_state_dict(self, module: NamedModule) -> Optional[Dict[str, Any]]:
        """Return everything process() left for finalization, or None if ineligible."""
        return None

    def load_module_result_state_dict(self, module: NamedModule, state: Dict[str, Any]) -> None:
        """Install a module_result_state_dict() result in place of process()."""
        raise NotImplementedError(f"{type(self).__name__} has no module results")

    def collect_memory_info(self, layer_index: int):
        """Records current accelerator and CPU memory snapshots for diagnostics."""

        device_snapshot = self._snapshot_device_memory_gib()
        if device_snapshot:
            total_gpu_memory = sum(device_snapshot.values())
            self.gpu_memorys.append(total_gpu_memory)

        cpu_memory = self._snapshot_cpu_memory_gib()
        if cpu_memory is not None:
            self.cpu_memorys.append(cpu_memory)

    def log_plotly(self):
        """Placeholder for future Plotly-based processor log visualizations."""

        pass

    def set_calibration_dataset(self, calibration_dataset):
        """Override point for processors that need to replace calibration data."""

        pass

    def adopt_previous_calibration(self, previous: "LoopProcessor") -> None:
        """Override point for a processor that verified no calibration dataset."""

    def on_named_module_created(self, named_module: NamedModule) -> None:
        """Override point for state a processor attaches to a new NamedModule."""

    def prewarm_runtime(self) -> None:
        """Override point for one-time runtime builds before the first layer."""

    def set_fwd_time(self, fwd_time: float):
        """Stores the latest forward-pass duration for logging."""

        with self._fwd_time_lock:
            self.fwd_time = fwd_time

    def formatted_fwd_time(self) -> str:
        """Returns the stored forward time as a fixed-width string."""

        with self._fwd_time_lock:
            fwd_time = self.fwd_time if self.fwd_time is not None else 0.0
            return f"{fwd_time:.3f}"

    # called first
    def preprocess(self, module: NamedModule, **kwargs):
        """Override point for per-module setup before forward capture/processing."""

        pass

    # after preproces, this process may be skipped due to dynamic override (lora adapter = None)
    def is_skipped(self, module: NamedModule) -> bool:
        """Override point for dynamic per-module skip decisions."""

        pass

    def receive_input_cache(self, input_cache: Any):
        """Injects the shared input cache for the current processor stage."""

        with self._input_cache_lock:
            current = getattr(self, "inputs_cache", None)
            if isinstance(current, _ThreadSafeInputCache):
                current.set_cache(input_cache)
            else:
                cache = input_cache.unwrap() if isinstance(input_cache, _ThreadSafeInputCache) else input_cache
                self.inputs_cache = _ThreadSafeInputCache(cache)

    # called after every module generate
    # may be called multiple times due to batch
    def receive_layer_inputs(self, layer_inputs: List[List[Tensor]]):
        """Replaces cached layer outputs that feed the next loop stage."""

        with self._input_cache_lock:
            self.inputs_cache.layer_inputs = layer_inputs

    def receive_layer_forward_context(
        self,
        *,
        layer_index: int,
        layer_inputs: List[List[Tensor]],
        layer_input_kwargs: List[Dict[str, Tensor]],
        layer_outputs: List[List[Tensor]],
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
        layer_module: Optional[Module] = None,
        position_ids: Optional[List[Tensor]] = None,
        attention_masks: Optional[List[Tensor]] = None,
    ) -> None:
        """Override point for processors that need original layer IO snapshots."""

        del (
            layer_index,
            layer_inputs,
            layer_input_kwargs,
            layer_outputs,
            subset_index,
            subset_total,
            layer_module,
            position_ids,
            attention_masks,
        )

    def clear_cache_data(self):
        """Drops transient task data and cached layer inputs after replay."""

        self.tasks.clear()
        with self._input_cache_lock:
            self.inputs_cache.layer_inputs = []

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Override point for per-module forward hooks used during capture."""

        pass

    def begin_shared_input_capture(
        self,
        model: Any,
        subset_names: List[str],
        is_lm_head_module: bool = False,
    ) -> Dict[str, str]:
        """Optionally elect one capture leader per explicit shared-input group in ``subset_names``.

        Called before capture hooks are registered for a subset pass. Returns
        ``{follower: leader}``; processors that do not dedup capture return ``{}``.
        """

        del model, subset_names, is_lm_head_module
        return {}

    def end_shared_input_capture(self, subset_names: List[str]) -> Optional[Dict[str, Any]]:
        """Propagate leader statistics and optionally return capture lifecycle telemetry."""

        del subset_names
        return None

    def complete_feed_capture(
        self,
        *,
        layer_module: Module,
        subset: Dict[str, Any],
        layer_index: Optional[int],
        model: Any,
    ) -> None:
        """Optionally add FEED synthetic rows after a subset's native forward."""

        del layer_module, subset, layer_index, model
        return None

    def register_moe_root_capture_hook(
        self,
        moe_block: Module,
        moe_block_name: str,
        handles: List[Any],
    ) -> bool:
        """Optionally register a processor-specific MoE-root capture hook.

        The generic subset executor invokes this lifecycle extension without
        knowing which processor owns the feature. Processors that do not need
        a shared MoE-root capture leave the default no-op unchanged.
        """

        del moe_block, moe_block_name, handles
        return False

    def install_residual_capture_hooks(self, layer_module, subset, handles) -> None:
        """Optionally capture residual inputs during this subset's forward."""

    def install_moe_affinity_hooks(
        self,
        layer_module: Module,
        subset: Dict[str, Any],
        handles: List[Any],
        *,
        model: BaseQModel,
    ) -> None:
        """Optionally install MoEQuant affinity-capture hooks for this subset.

        Processors that do not implement affinity weighting leave the default
        no-op unchanged.  The subset executor owns the handle list and removes
        every hook on exit, including cancellation and forward failures.
        """

        del layer_module, subset, handles, model
        return None

    # Optional stage hooks. Each default does what the stages did when a processor
    # lacked the hook. EXL3 overrides the capture/replay hooks, Paro and G2PTQ the
    # grouped-optimization hooks, and GPTQ the NVFP4 activation-scale probe.
    def bind_moe_quant_devices(self, devices) -> None:
        """Receive the looper's resolved routed-expert quantization devices."""

    def restore_subset_capture_frontier(self, *, layer_index, subset_index, subset_total, subset) -> bool:
        """Restore a durable subset capture. True skips the subset forward."""
        return False

    def restore_subset_capture_batches(
        self, *, layer_index, subset_index, subset_total, expected_batches, subset
    ) -> frozenset[int]:
        """Rebuild live capture state from durable batches before the subset forward."""
        return frozenset()

    def commit_subset_capture_frontier(self, *, layer_index, subset_index, subset_total, subset) -> None:
        """Durably commit the subset capture before quantization starts."""

    def validate_subset_capture_readiness(self, *, subset, layer_module) -> None:
        """Fail before quantization fan-out when a subset capture is incomplete."""

    def subset_forward_capture_context(self, *, layer_module, subset):
        """Return the context wrapped around the subset forward."""
        return nullcontext()

    def prepare_subset_forward_capture(
        self,
        *,
        layer_module,
        subset,
        run_forward_batches,
        shared_kv_cache_dict,
        reuse_kv,
    ):
        """Prepare capture state before a subset forward; default is a no-op."""
        del layer_module, subset, run_forward_batches, shared_kv_cache_dict, reuse_kv
        return None

    def capture_layer_forward_context_during_subset(self) -> bool:
        """Whether a ``capture_layer_context`` processor captures layer IO in subset forwards."""
        return True

    def begin_activation_scale_probe(self, subset, layer=None) -> bool:
        """Prepare a W4A NVFP4 activation-scale probe forward. False skips the probe."""
        return False

    def end_activation_scale_probe(self, subset, layer=None) -> None:
        """Finish the probe forward that ``begin_activation_scale_probe`` started."""

    def plan_subset_zero_route_recovery(self, *, subset, layer_module) -> tuple[str, ...]:
        """Name the subset tasks that need a zero-route recovery forward."""
        return ()

    def finish_subset_zero_route_recovery(self, *, subset, task_names) -> None:
        """Bind a completed recovery forward to the tasks ``plan_subset_zero_route_recovery`` named."""
        raise RuntimeError("EXL3 route-coverage top-up lost its completion validator")

    def forward_committed_batch_indices(self, *, layer_index) -> frozenset[int]:
        """Batches of ``layer_index`` already committed, which the forward skips."""
        return frozenset()

    def forward_batch_completed(self, *, layer_index, batch_index) -> None:
        """Called after every forward batch of a layer."""

    def prepare_runtime_weight_for_forward(self, *, module, target_device) -> Optional[Module]:
        """Materialize a deferred dense replay weight. None leaves the module unchanged."""
        return None

    def uses_grouped_optimization(self) -> bool:
        """Whether the processor optimizes grouped scopes against a float layer reference."""
        return False

    def needs_pristine_layer_clone(self) -> bool:
        """Whether grouped optimization needs a separate pristine copy of the layer."""
        return self.uses_grouped_optimization()

    def clean_group_layer_inputs(self, *, layer_index, layer_inputs):
        """Return the clean input stream for the grouped float reference replay."""
        return layer_inputs

    def receive_pristine_layer_module(self, *, layer_index, layer_module) -> None:
        """Receive the float layer before the stage quantizes it."""

    def receive_clean_layer_inputs(self, *, layer_index, layer_inputs) -> None:
        """Receive the float reference output of a grouped layer."""

    def prune_uncovered_module(self, module: NamedModule) -> None:
        """Forget a module the calibration-coverage policy removed from quantization.

        ``fallback=None`` prunes modules that never received calibration input
        (typically MoE experts no token was routed to). The subset executor
        removes the module from the subset, restores its dense source and
        records the dynamic exclusion; the processor must drop every per-module
        record it created in ``preprocess`` so the module is never quantized,
        never gates layer completion and never reaches ``submodule_finalize``.
        Processors that track more than ``tasks`` extend this.
        """

        tasks = getattr(self, "tasks", None)
        if tasks is not None:
            tasks.pop(module.name, None)

    # do work and return processor.self state which will updated/merged
    def process(
            self,
            module: NamedModule,
            device: torch.device = None,
            subset: Optional[Dict[str, NamedModule]] = None,
            previous_subset: Optional[Dict[str, NamedModule]] = None,
            subset_index: Optional[int] = None,
            subset_total: Optional[int] = None,
    ):
        """Override point for the main per-module quantization or capture step."""

        pass

    def prepare_layer_post_quantize(
        self,
        *,
        model: BaseQModel,
        layer_module: Module,
        layer_index: int,
        processed_modules: Dict[str, NamedModule],
        is_lm_head_module: bool,
    ) -> None:
        """Prepare processor-owned state for the containing module offload.

        Most processors leave ordinary materialized parameters behind, so the
        default is intentionally empty. Processors that defer dense runtime
        weights until propagation replay may use this boundary to make a final
        layer safe for generic model offload without reconstructing weights
        that will immediately be replaced by packed modules.
        """

        del (
            model,
            layer_module,
            layer_index,
            processed_modules,
            is_lm_head_module,
        )

    # last step, after all loop processor is called
    # submodule_finalize is called in reverse after all next sequential processes are called
    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Override point for per-module packing/finalization after processing."""

        pass
        #self.offload_to_disk(module=module)

    def parallel_prepack(self, tasks, model: BaseQModel) -> int:
        """Optionally encode one finalize batch's pack payloads out of process.

        ``tasks`` are ``(named_module, resolved_qcfg, target_device)`` triples.
        Returning ``0`` keeps the serial pack path.
        """

        return 0

    def parallel_prepack_layer(self, resolve, subsets, model: BaseQModel) -> int:
        """Optionally encode one layer's pack payloads before its subsets finalize.

        ``resolve(name)`` returns the layer's ``NamedModule`` for a declared
        module name; ``subsets`` are the layer's module-name lists. Returning
        ``0`` keeps the per-subset pack path.
        """

        return 0

    def finalize_deferred_runtime_weights(self, model: BaseQModel) -> None:
        """Publish deferred replay weights a cancelled run will not replay.

        A processor may pack a projection and leave the owning module holding a
        placement placeholder until the layer's next forward materializes the
        dense replay weight. A stopped or failed run never reaches that
        forward, so the in-session model keeps a parameter no forward can read.
        Processors that defer replay state override this hook and materialize
        it here, before the looper restores the in-flight layer and before the
        remaining-meta verdict (#5083). The default has nothing to publish.

        ``model`` is the wrapper the packed module is installed into, the same
        object ``submodule_finalize`` receives.
        """

        del model

    def release_run_workspace(self) -> None:
        """Release process-wide scratch that outlives individual modules.

        The looper calls this from its end-of-run cleanup on both success and
        failure, after every worker stream has drained. Processors that cache
        shared scratch tensors override it.
        """

        pass

    def release_failed_run(self) -> None:
        """Release run resources that ``finalize()`` would otherwise close.

        ``finalize()`` runs only after a successful loop, so a cancelled or
        failed run used to keep its Device-SMI handles -- and their 5 Hz sampler
        threads -- alive for the life of the process (#4813). Closing here is
        idempotent: ``finalize()`` may still run later and finds no handles or
        run data left, and a repeated release never raises. The calibration
        cache and unfinished task/result collections are equally run-owned. A
        held exception traceback keeps the processor chain reachable, so leaving
        the dense capture attached to the processor extends its lifetime.
        """

        self._close_device_smi_handles()
        self._release_run_data()
        # ``finalize`` also drops the process-wide Hessian workspace; a failed
        # run must not keep it pinned until the next successful one.
        from ..quantization.gptq import release_workspace_cache

        release_workspace_cache()

    def _release_run_data(self) -> None:
        """Drop processor-owned tensors and collections scoped to one run."""

        for name in ("inputs_cache", "_results", "tasks", "calibration_dataset"):
            if hasattr(self, name):
                delattr(self, name)

    # last step, after all loop processor is called
    # finalize is called in reverse after all next sequential processes are called
    def finalize(self, model: BaseQModel, **kwargs):
        """Releases shared processor resources after the full quantization loop."""

        self._close_device_smi_handles()
        # The Hessian workspace pool is process-wide and outlives the model, so
        # release it with the rest of the run's shared state.
        from ..quantization.gptq import release_workspace_cache

        release_workspace_cache()
        self._release_run_data()

        # Keep the log when the run failed: ``finalize`` only runs after the
        # loop completed, and a failed run is exactly when the log is useful.
        config = getattr(model, "quantize_config", None)
        keep = bool(getattr(config, "keep_processor_logs", True))
        remove_processor_log(getattr(self, "log_tmp_log_file_name", None), keep=keep)

    def release_calibration_dataset(self):
        """Drops the retained calibration dataset to free host memory."""

        if hasattr(self, "calibration_dataset"):
            del self.calibration_dataset

    def number_batches(self) -> int:
        """Returns the number of prepared calibration batches."""

        return self.num_batches

    def verify_calibration_dataset(self, processor_index: int) -> bool:
        """Raise when a processor that declares ``calibration_dataset_owner`` has no calibration data."""

        if self.calibration_dataset_owner is None:
            return None
        if self.calibration_dataset is None:
            raise ValueError(f"{self.calibration_dataset_owner}'s calibration_dataset must be provided.")
        return True

    def name(self) -> str:
        """Override point for the processor name shown in logs and reports."""

        pass


def rehome_failed_run_kernels(gptq_model) -> None:
    """Best-effort switch of a failed run's packed layers to a runnable kernel.

    The loop packs every finished layer with the calibration-time kernel, which
    may be accelerator-only (AWQ GEMM, QQQ, GGUF Triton). The success path
    rehomes them after the loop; a cancelled or failed run must do the same or
    the next in-session forward raises ``Could not run ... with arguments from
    the 'CPU' backend`` (#4947). Finished layers of a disk-offloaded run are
    meta shells, so resolve the device from the rest of the model instead of
    from their own tensors. Cleanup never masks the cancellation: a rehome
    failure (for example the save-and-reload guidance) is logged and ignored.
    """

    from ..models.base import rehome_quantized_kernel

    model = gptq_model.model
    if model is None:
        return

    device = None
    for module in model.modules():
        runtime_device = getattr(module, "runtime_device", None)
        if not callable(runtime_device):
            continue
        try:
            candidate = runtime_device()
        except Exception:  # pragma: no cover - defensive
            continue
        if candidate is not None and candidate.type != "meta":
            device = candidate
            break

    if device is None:
        for tensor in model.parameters():
            if tensor.device.type != "meta":
                device = tensor.device
                break
    if device is None:
        for tensor in model.buffers():
            if tensor.device.type != "meta":
                device = tensor.device
                break

    try:
        rehome_quantized_kernel(gptq_model, device=device)
    except Exception:
        log.warn(
            "failed to rehome the quantized kernels of a cancelled/failed run",
            exc_info=True,
        )


def release_failed_run_processors(processors) -> None:
    """Release every processor a failed run built, best effort (#4862).

    ``quantize()`` can fail while the processor chain is still being built or
    before a looper exists (calibration validation, checkpoint entry,
    ``ModuleLooper.__init__``). Nothing calls ``finalize()`` on that path, so
    the processors already constructed must release their per-run resources
    here. Each release is independent and must never mask the run failure.
    """

    for processor in processors or ():
        release = getattr(processor, "release_failed_run", None)
        if not callable(release):
            continue
        try:
            release()
        except Exception:
            log.warn(
                "failed to release processor resources while failing the quantization run",
                exc_info=True,
            )


def get_max_memory() -> str:
    """Returns current accelerator memory usage for the first one or two devices."""

    stats_0 = memory_stats_for_device(DEVICE_0)
    active_0 = stats_0.get("active_bytes.all.current", 0) / 1024 ** 2

    if DEVICE_1 != DEVICE_0:
        stats_1 = memory_stats_for_device(DEVICE_1)
        active_1 = stats_1.get("active_bytes.all.current", 0) / 1024 ** 2

        max_memory = f"{active_0:.2f}MB, {active_1:.2f}MB"
    else:
        max_memory = f"{active_0:.2f}MB"
    return max_memory
