# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import contextlib
import functools
import importlib
import inspect
import os
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from enum import Enum
from functools import lru_cache
from typing import Callable, List, Optional, Union

import torch
from packaging import version
from torch.cpu import StreamContext

from ..utils.logger import setup_logger
from ..utils.safe import GC
from . import gte_python_3_13_3, gte_python_3_14, has_gil_disabled, log_gil_requirements_for


# pytorch 2.6.0 fixes many compilation errors
TORCH_HAS_COMPILE = version.parse(torch.__version__).release >= version.Version('2.6').release
TORCH_GTE_28 = version.parse(torch.__version__).release >= version.Version('2.8').release
TORCH_GTE_210 = version.parse(torch.__version__).release >= version.Version('2.10').release

TORCH_HAS_FUSED_OPS = version.parse(torch.__version__).release >= version.Version('2.8').release

HAS_CUDA = False
HAS_XPU = False
HAS_MPS = False
HAS_MLX = False
HAS_NPU = False
HAS_XLA = False

CPU = torch.device("cpu")
META = torch.device("meta")


def as_torch_device(device_like) -> torch.device:
    """Resolve a device-like value without assigning an implicit ordinal.

    GPT-QModel's ``DEVICE`` enum names a kernel support family, and its
    ``DEVICE.ROCM`` member intentionally has the value ``"rocm"`` even though
    PyTorch exposes ROCm through the ``cuda`` namespace.  ``torch.device``
    therefore rejects it. Resolve enums through their runtime ``type`` while
    keeping families indexless, just like ``torch.device("cuda")``. Calling
    ``to_torch_device()`` here would pin family selectors to device 0 instead
    of honoring the caller's current CUDA/XPU/NPU device.
    """
    if isinstance(device_like, torch.device):
        return device_like
    resolver = getattr(device_like, "to_torch_device", None)
    if callable(resolver):
        return torch.device(device_like.type)
    return torch.device(device_like)


class BalanceStrategy(str, Enum):
    MEMORY = "memory", # make vram more spread out
    GPU = "gpu" # vram is less balanced (gpu0) but gpu0 is also used for quantization

DEFAULT_BALANCE_STRATEGY = BalanceStrategy.GPU

# TODO FIX ME...this should be removed
STREAM = None # cache

log = setup_logger()


def timed_gc_collect() -> int:
    """Run ``gc.collect`` and log the elapsed time along with reclaimed object count."""
    start = time.perf_counter()

    # Python 3.14 removed gen1 so there is only gen0 and gen2
    collected = GC.collect()

    duration = time.perf_counter() - start
    log.info(f"gc.collect() reclaimed {collected} objects in {duration:.3f}s")
    return collected

def configure_dynamo_cache(*, ensure_import: bool = False) -> bool:
    """
    Raise dynamo's recompile cache limit to the project minimum (128).

    `torch._dynamo` is imported lazily: pulling it in costs about a second of
    process startup because it drags `torch._inductor` (and its cudagraph
    machinery) along with it, and the cache limit only matters once something
    actually compiles. Callers that are about to compile pass `ensure_import=True`
    so the limit is in place before the first `torch.compile`.
    """
    dynamo = sys.modules.get("torch._dynamo")
    if dynamo is None:
        if not ensure_import:
            return False
        try:
            import torch._dynamo as dynamo
        except Exception:
            # triton built from source maybe incompatible with _dynamo private api
            return False

    try:
        # default of 8 is too low: ci loop model inference may exhaust the cache
        if dynamo.config.cache_size_limit < 128:
            dynamo.config.cache_size_limit = 128
        return True
    except Exception:
        # triton built from source maybe incompatible with _dynamo private api
        return False

try:
    HAS_CUDA = torch.cuda.is_available()
except Exception:
    HAS_CUDA = False

try:
    HAS_XPU = torch.xpu.is_available()
except Exception:
    HAS_XPU = False

try:
    HAS_MPS = torch.mps.is_available()
except Exception:
    HAS_MPS = False


def _ascend_runtime_env_ready() -> bool:
    # torch_npu may report available before the CANN environment is fully
    # sourced. Requiring the standard Ascend paths avoids import-time lazy
    # initialization failures when the Python package is installed but the
    # runtime is not usable in this shell.
    return any(
        os.environ.get(name)
        for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH")
    )


try:
    importlib.import_module("torch_npu")
    HAS_NPU = _ascend_runtime_env_ready() and torch.npu.is_available()
except Exception:
    HAS_NPU = False


def _xla_package_installed() -> bool:
    """Return whether the optional Torch/XLA package can be imported.

    This probe must remain lazy: importing ``torch_xla`` initializes its PJRT
    runtime and, with ``pjrt-plugin-tt``, opens every Tenstorrent device.  A
    plain ``import gptqmodel`` on an accelerator host must not claim hardware
    or contend with another process using those devices.
    """
    return importlib.util.find_spec("torch_xla") is not None


def require_xla_runtime():
    """Import and return ``torch_xla`` for an explicit XLA request.

    Callers use this only after selecting or constructing an ``xla`` device.
    The returned module is the authoritative owner of the PJRT runtime.
    """
    try:
        module = importlib.import_module("torch_xla")
    except Exception as exc:
        raise RuntimeError(
            "PyTorch/XLA was requested, but `torch_xla` could not be initialized. "
            "Install the pinned Tenstorrent environment from "
            "`requirements/tenstorrent-py312.txt` and check the active PJRT plugin."
        ) from exc
    return module


def xla_device_count() -> int:
    """Return the addressable XLA device count, recording that PJRT now owns them.

    ``addressable_device_count()`` is the call that actually initializes the
    PJRT plugin, and with ``pjrt-plugin-tt`` that opens every Tenstorrent chip.
    TT-Metal allows a single owner per chip, so the whole process becomes
    unable to use the native TTNN path from this point on. The flag recorded
    here is the only reliable signal of that state -- importing ``torch_xla``
    alone is inert, so a bare ``sys.modules`` check cannot tell the two apart.
    """

    runtime = require_xla_runtime()
    count = int(runtime.runtime.addressable_device_count())
    # Mark the claim only after the runtime answered, so a failed probe does not
    # leave a lingering "claimed" flag that blocks a later native TTNN attempt.
    try:
        runtime._gptqmodel_device_claimed = True
    except Exception:  # pragma: no cover - module objects always accept attributes
        pass
    return count


def is_xla_available() -> bool:
    """Probe XLA availability without initializing hardware at import time."""
    if not _xla_package_installed():
        return False
    try:
        return xla_device_count() > 0
    except Exception:
        return False


def xla_runtime_claimed() -> bool:
    """Whether this process has already initialized XLA and taken its devices.

    Importing ``torch_xla`` is inert, so a ``sys.modules`` check alone cannot
    distinguish "installed" from "in use". Only the flag set after
    ``addressable_device_count()`` answered means the runtime is live, which is
    what a generic barrier may synchronize. Anything else would discover and
    claim another runtime from a job that never selected it.
    """

    module = sys.modules.get("torch_xla")
    return bool(module is not None and getattr(module, "_gptqmodel_device_claimed", False))


# Availability is deliberately not probed here.  Use ``is_xla_available()``
# from an explicit device-resolution path; see ``require_xla_runtime``.
HAS_XLA = _xla_package_installed()


mlx = None


def _detect_mlx() -> bool:
    """Probe for a usable MLX install, binding the package on success.

    MLX is an optional accelerator: absence (or a broken native install) is
    expected on most hosts, so probe failures are reported as "unavailable".
    ``except Exception`` is deliberate -- ``KeyboardInterrupt``/``SystemExit``
    must stay visible rather than being reported as a missing dependency.

    ``mlx`` and ``HAS_MLX`` are updated together so callers guarded by
    ``if HAS_MLX: mlx.core.clear_cache()`` can never see one without the other.
    A partially-installed package binds ``mlx`` while ``mlx.core.metal`` raises,
    so the failure path clears it again.
    """
    global HAS_MLX, mlx

    try:
        import mlx.core  # type: ignore # noqa: F401
        import mlx.core.metal  # noqa: F401
    except Exception:
        HAS_MLX = False
        mlx = None
        return HAS_MLX

    HAS_MLX = True
    return HAS_MLX


# mlx check
HAS_MLX = _detect_mlx()

try:
    torch.backends.fp32_precision
    BACKENDS_HAS_FP32_PRECISION = True
except AttributeError:
    BACKENDS_HAS_FP32_PRECISION = False


def _set_tf32_state(enabled: bool) -> None:
    if BACKENDS_HAS_FP32_PRECISION:
        mode = "tf32" if enabled else "ieee"
        torch.backends.fp32_precision = mode
        torch.backends.cuda.matmul.fp32_precision = mode
        torch.backends.cudnn.fp32_precision = mode
        torch.backends.cudnn.conv.fp32_precision = mode
        torch.backends.cudnn.rnn.fp32_precision = mode
        return

    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def _snapshot_tf32_state():
    if BACKENDS_HAS_FP32_PRECISION:
        return (
            torch.backends.fp32_precision,
            torch.backends.cuda.matmul.fp32_precision,
            torch.backends.cudnn.fp32_precision,
            torch.backends.cudnn.conv.fp32_precision,
            torch.backends.cudnn.rnn.fp32_precision,
        )

    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )


def _restore_tf32_state(state) -> None:
    if BACKENDS_HAS_FP32_PRECISION:
        torch.backends.fp32_precision = state[0]
        torch.backends.cuda.matmul.fp32_precision = state[1]
        torch.backends.cudnn.fp32_precision = state[2]
        torch.backends.cudnn.conv.fp32_precision = state[3]
        torch.backends.cudnn.rnn.fp32_precision = state[4]
        return

    torch.backends.cuda.matmul.allow_tf32 = state[0]
    torch.backends.cudnn.allow_tf32 = state[1]


_TF32_GUARD_LOCK = threading.RLock()
_TF32_GUARD_DEPTH = 0
_TF32_GUARD_PREVIOUS = None


def torch_compile_disabled() -> bool:
    """Report whether torch compilation is switched off for this process.

    ``TORCHDYNAMO_DISABLE=1`` is PyTorch's own kill switch. Dynamo already turns
    ``torch.compile`` into a no-op for it; checking here keeps GPT-QModel from
    importing dynamo just to build a wrapper that would never trace.
    """
    return os.environ.get("TORCHDYNAMO_DISABLE", "").strip() == "1"


def _dynamo_exception(*names: str):
    """Resolve a dynamo exception class without importing ``torch._dynamo``."""
    dynamo = sys.modules.get("torch._dynamo")
    exc_module = getattr(dynamo, "exc", None)
    return tuple(
        cls for cls in (getattr(exc_module, name, None) for name in names)
        if isinstance(cls, type)
    )


def _is_compiler_failure(exc: BaseException, *, fullgraph: bool = False) -> bool:
    """Report whether ``exc`` came from the compiler instead of traced user code.

    ``torch.compile`` only builds the wrapper; inductor actually compiles on the
    first invocation, so the construction-time guard cannot observe these. A
    backend failure is always eligible for the eager fallback:
    ``torch._dynamo.exc.BackendCompilerFailed``, which also carries the
    ``RuntimeError: Attempting to use a closed pool`` raised by an inductor
    compile worker. Capture failures such as ``Unsupported`` are only eligible
    without ``fullgraph``: ``fullgraph=True`` is an explicit single-graph
    contract and must still fail closed.

    The remaining fallback is deliberately narrow: a ``RuntimeError`` raised
    inside PyTorch's compiler packages, a ``LookupError`` raised there (dynamo's
    guard bookkeeping raises ``KeyError`` from ``get_guard_fail_reason`` when a
    concurrent compile invalidates its state, issue #5127), or dynamo's
    guard-check ``AssertionError`` (``Guard failed on the same frame it was
    created ... GLOBAL_STATE changed``) which fires when another thread changes
    a process-global setting, such as ``torch.set_default_dtype``, during a
    concurrent first compile (issue #4094). Everything else belongs to the
    traced user code; retrying eagerly would run that code twice and hide the
    original error. The innermost frame is what matters: user code raising the
    same exception type has its own frame at the origin.
    """
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        return False
    if isinstance(exc, _dynamo_exception("BackendCompilerFailed", "TorchRuntimeError")):
        return True
    if fullgraph:
        return False
    chain = []
    current = exc
    while current is not None and len(chain) < 8:
        chain.append(current)
        current = current.__cause__ or current.__context__
    if any(isinstance(item, _dynamo_exception("TorchDynamoException")) for item in chain):
        return True
    # Dynamo's own frame sits between the caller and the traced body, so a
    # "contains a compiler frame" test would also match user code raising the
    # same exception. Only the innermost frame identifies where it came from:
    # compile workers and guard checks raise outside the traced frame.
    frames = traceback.extract_tb(exc.__traceback__)
    origin = (frames[-1].filename or "") if frames else ""
    if not any(
        token in origin
        for token in ("/torch/_dynamo/", "/torch/_inductor/", "/torch/_functorch/")
    ):
        return False
    if isinstance(exc, (RuntimeError, LookupError)):
        # Inductor compile workers raise RuntimeError outside the traced frame
        # (for example ``Attempting to use a closed pool``), and dynamo's guard
        # bookkeeping raises KeyError from ``get_guard_fail_reason`` when a
        # concurrent compile changed the process-global state (#5127).
        return True
    return isinstance(exc, AssertionError) and "Guard failed on the same frame it was created" in str(exc)


def _compile_label(target) -> str:
    """Describe the compiled unit in the one warning emitted on fallback."""
    name = getattr(target, "__qualname__", None) or getattr(target, "__name__", None)
    if name:
        return str(name)
    return type(target).__name__


def _describe_compile_failure(exc: BaseException) -> str:
    """Render the outermost and innermost compiler error on one line.

    Dynamo wraps backend errors (``BackendCompilerFailed``) around the real
    cause, for example ``RuntimeError: Attempting to use a closed pool``. The
    inner message is the actionable one, so both are reported.
    """
    def first_line(error):
        lines = str(error).strip().splitlines()
        return lines[0] if lines else ""

    root = exc
    seen = 0
    while (root.__cause__ is not None or root.__context__ is not None) and seen < 8:
        root = root.__cause__ or root.__context__
        seen += 1
    outer = f"{type(exc).__name__}: {first_line(exc)}"
    if root is exc:
        return outer
    return f"{outer} | root cause {type(root).__name__}: {first_line(root)}"


def _warn_compile_fallback(label: str, exc: BaseException) -> None:
    log.warn.once(
        f"`{label}` torch.compile failed at first use; staying on eager execution: "
        f"{_describe_compile_failure(exc)}"
    )


def _dynamo_config():
    """Return ``torch._dynamo.config`` without importing dynamo, or ``None``.

    Importing dynamo only to read one flag would force its side effects on a
    process that never compiled anything. ``torch_compile`` imports it
    (``configure_dynamo_cache(ensure_import=True)``) before a wrapper exists, so
    it is already present whenever this runs in practice.
    """
    dynamo = sys.modules.get("torch._dynamo")
    return getattr(dynamo, "config", None)


_IS_DYNAMO = getattr(getattr(torch, "compiler", None), "is_dynamo_compiling", None)
_IS_EXPORT = getattr(getattr(torch, "compiler", None), "is_exporting", None)


def dynamo_is_compiling() -> bool:
    """Return True when dynamo is already tracing this thread.

    ``torch.compiler.is_compiling()`` is not per-thread: it reads a module-level
    flag that the compile session sets for the whole process, so every eager
    thread sees ``True`` while *any* thread compiles (#5427). The constant
    ``is_dynamo_compiling()`` is ``False`` in eager code and folded to ``True``
    inside the traced frame, so another thread's session cannot leak in. Export
    is still process-scoped but single-threaded, so its flag is folded in.

    ``torch.compile`` is lazy, so the wrapper ``torch_compile`` installs can be
    entered from inside another ``torch.compile`` trace: transformers compiles
    ``generate``'s forward, and ``VPTQLinear.optimize()`` installs one of these
    wrappers on ``dequantize`` at post-init. ``suppress_errors`` is a ContextVar,
    so writing it there is a ``ContextVar mutation not supported`` graph break in
    the outer trace, which turns a cudagraph static-cache decode into
    overwritten-output corruption (#5224). Nested calls therefore stay
    read-only; the eager body is inlined into the outer graph instead.
    """
    if _IS_DYNAMO is not None:
        return bool(_IS_DYNAMO()) or (_IS_EXPORT is not None and bool(_IS_EXPORT()))
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if is_compiling is None:
        return False
    try:
        return bool(is_compiling())
    except Exception:
        return False


_PROBE_UNSET = object()


def dynamo_rejects_graph_breaks() -> bool:
    """Return True when the active trace fails closed on a graph break.

    A kernel sometimes has to choose between a traced fused path and a
    one-time eager setup step that dynamo cannot trace (a lock, a buffer
    rewrite, a ``torch.compiler.disable`` helper). Whether it may skip that
    step depends on the calling contract: ``torch.compile(fullgraph=True)``
    and export turn every graph break into an error, while the default
    ``torch.compile`` and an eager call simply execute it. Reading the flag
    lets a kernel stay on a traceable path under those strict traces and still
    install its layout on an eager or partial-graph call.

    Dynamo records the strict ("nopython") mode by starting its per-thread
    ``dynamo_tls.skip_reasons`` list; it is ``None`` whenever strict tracing is
    not active, including in eager code and under ``fullgraph=False``. The
    same read is constant-folded inside a traced frame, so it never forces a
    recompile, and export sets its own process-scoped flag. If a future torch
    removes the attribute the conservative answer is ``True``: a kernel then
    skips an untraceable setup step instead of failing the trace.
    """

    if _IS_EXPORT is not None and bool(_IS_EXPORT()):
        return True
    eval_frame = sys.modules.get("torch._dynamo.eval_frame")
    tls = getattr(eval_frame, "dynamo_tls", None)
    skip_reasons = getattr(tls, "skip_reasons", _PROBE_UNSET)
    if skip_reasons is _PROBE_UNSET:
        return True
    return skip_reasons is not None


def _call_with_dynamo_suppression(compiled: Callable, fullgraph: bool, args: tuple, kwargs: dict):
    """Invoke ``compiled`` with dynamo allowed to fall back for the failing frame.

    ``fullgraph=True`` is an explicit single-graph contract and stays
    fail-closed, so suppression is not enabled for it. The previous flag value
    is restored in a ``finally`` block: this is a per-call behaviour switch, not
    a process setting, and a concurrent compile in another thread must not see
    it (a GLOBAL_STATE guard failure from that race is issue #4094).

    A nested compile is already inside an outer trace, where the ContextVar
    write is untraceable; the caller normally short-circuits to the eager body
    before reaching here, and this guard keeps the helper safe on its own.
    """
    if fullgraph or dynamo_is_compiling():
        return compiled(*args, **kwargs)
    config = _dynamo_config()
    if config is None:
        return compiled(*args, **kwargs)
    previous = getattr(config, "suppress_errors", False)
    config.suppress_errors = True
    try:
        return compiled(*args, **kwargs)
    finally:
        config.suppress_errors = previous


class _ModelGlobalStateLock:
    """Process-wide reader/writer lock for torch's global default dtype.

    transformers' ``from_pretrained``/``from_config`` saves, sets and restores
    ``torch.set_default_dtype``; dynamo's ``preserve_global_state`` does the
    same around every trace, and its ``GLOBAL_STATE`` guard re-reads the dtype
    on every compiled call. A compiled call that re-traces inside a load's bf16
    window would restore bf16 after the load restored fp32 (or trip
    ``assert_loaded_model_state``, #5127/#5209), so it may not overlap that
    window.

    Compiled calls only read the process state: they take :meth:`reader` and
    run concurrently with each other. Model construction changes it: it takes
    the writer (also via ``with``), which excludes every in-flight compiled
    call but holds for the construction window only, not for the rest of a
    load. The lock is re-entrant on both sides for the owning thread: a load
    may execute compiled code while it owns the writer, and a compiled call may
    nest into another compiled call.

    A compiled call is not always read-only. Inductor traces lazily, on the
    first call for a shape, and AOTAutograd's ``make_fx`` patches
    ``torch.nn.Module.__call__``/``__getattr__`` process-wide for the duration
    of the trace. Such a call mutates process-global torch state, so it takes
    :meth:`exclusive` instead: the writer excludes every eager forward, whose
    model entry points hold :meth:`reader`. A call served from dynamo's cache
    stays on the shared side and keeps running concurrently.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._readers = 0
        self._writer = None
        self._writer_depth = 0
        self._waiting_writers = 0
        # Serializes reader-to-writer upgrades. Only the thread that owns it
        # waits for the writer; every other upgrader has already dropped its
        # readers before queueing here, so no two upgraders wait on each other.
        self._upgrade_lock = threading.Lock()
        self._local = threading.local()

    def __enter__(self):
        self.acquire_write()
        return self

    def __exit__(self, *_exc):
        self.release_write()
        return False

    def reader(self):
        """Return a context manager holding shared access for one compiled call."""

        return _ModelGlobalStateReader(self)

    def exclusive(self):
        """Return a context manager holding the writer for one possible trace.

        The caller may already hold the shared side, as a compiled call nested
        in a model forward does. The upgrade drops that hold first and restores
        it on exit, so the trace excludes every eager forward and the rest of
        the call stays concurrent.
        """

        return _ModelGlobalStateExclusive(self)

    def holds_reader(self) -> bool:
        """Whether the calling thread currently holds the shared side."""

        return bool(getattr(self._local, "read_depth", 0))

    def holds_writer(self) -> bool:
        """Whether the calling thread currently owns the exclusive side."""

        return self._writer == threading.get_ident()

    def _acquire_reader(self) -> bool:
        """Take the shared side; return False when this thread owns the writer."""

        ident = threading.get_ident()
        if self._writer == ident:
            # A load thread running compiled code is already exclusive; taking
            # a reader here would deadlock against its own writer.
            return False

        depth = getattr(self._local, "read_depth", 0)
        with self._condition:
            if depth == 0:
                # Writer preference: once a load is waiting, new calls queue
                # behind it instead of starving it with a stream of readers.
                while self._writer is not None or self._waiting_writers:
                    self._condition.wait()
            self._readers += 1
        self._local.read_depth = depth + 1
        return True

    def _release_reader(self) -> None:
        self._local.read_depth -= 1
        with self._condition:
            self._readers -= 1
            if self._readers == 0:
                self._condition.notify_all()

    def _acquire_writer_for_compile(self) -> int:
        """Take the writer for a call that may trace; return the readers dropped.

        A non-zero return value means the calling thread held that many shared
        holds. They are released before waiting: an upgrader that kept its
        reader while waiting for the writer would deadlock against another
        upgrader doing the same. They are restored when the writer is released.
        """

        ident = threading.get_ident()
        if self._writer == ident:
            self._writer_depth += 1
            return 0

        depth = getattr(self._local, "read_depth", 0)
        if depth == 0:
            self.acquire_write()
            return 0

        with self._condition:
            self._readers -= depth
            self._local.read_depth = 0
            if self._readers == 0:
                self._condition.notify_all()

        try:
            self._upgrade_lock.acquire()
            try:
                self.acquire_write()
            except BaseException:
                self._upgrade_lock.release()
                raise
        except BaseException:
            self._reacquire_readers(depth)
            raise
        return depth

    def _release_writer_for_compile(self, depth: int) -> None:
        """Release the compile writer and restore the readers it displaced."""

        if depth == 0:
            self.release_write()
            return

        # Drop the writer and re-add the readers in one critical section. A
        # separate release/re-acquire pair would let a load's dtype window slip
        # between them, and the restored reader would then run inside it.
        with self._condition:
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer = None
            self._readers += depth
            self._local.read_depth = depth
            self._condition.notify_all()
        self._upgrade_lock.release()

    def _reacquire_readers(self, depth: int) -> None:
        """Restore ``depth`` shared holds after a failed upgrade."""

        with self._condition:
            while self._writer is not None or self._waiting_writers:
                self._condition.wait()
            self._readers += depth
        self._local.read_depth = depth

    def acquire_write(self):
        ident = threading.get_ident()
        with self._condition:
            if self._writer == ident:
                self._writer_depth += 1
                return
            if getattr(self._local, "read_depth", 0):
                # Upgrading a reader to a writer can deadlock against another
                # reader; the compiled path never needs it, so fail loudly
                # instead of hanging a load.
                raise RuntimeError(
                    "model global-state lock cannot upgrade a reader to a writer"
                )
            self._waiting_writers += 1
            try:
                while self._writer is not None or self._readers:
                    self._condition.wait()
            finally:
                self._waiting_writers -= 1
            self._writer = ident
            self._writer_depth = 1

    def release_write(self):
        with self._condition:
            self._writer_depth -= 1
            if self._writer_depth == 0:
                self._writer = None
                self._condition.notify_all()


class _ModelGlobalStateReader:
    """One compiled call's shared hold on :class:`_ModelGlobalStateLock`.

    A plain object instead of a generator-based context manager: the compiled
    proxies enter this on every forward, so the per-call cost matters.
    """

    __slots__ = ("_lock", "_held")

    def __init__(self, lock: _ModelGlobalStateLock):
        self._lock = lock
        self._held = False

    def __enter__(self):
        self._held = self._lock._acquire_reader()
        return self

    def __exit__(self, *_exc):
        if self._held:
            self._held = False
            self._lock._release_reader()
        return False


class _ModelGlobalStateExclusive:
    """One possible trace's exclusive hold on :class:`_ModelGlobalStateLock`.

    ``__enter__`` upgrades a reader hold (or takes the writer when the caller
    has none) and ``__exit__`` puts the reader hold back.
    """

    __slots__ = ("_lock", "_read_depth")

    def __init__(self, lock: _ModelGlobalStateLock):
        self._lock = lock
        self._read_depth = 0

    def __enter__(self):
        self._read_depth = self._lock._acquire_writer_for_compile()
        return self

    def __exit__(self, *_exc):
        self._lock._release_writer_for_compile(self._read_depth)
        return False


_MODEL_GLOBAL_STATE_ACCESSOR = None


def model_global_state_lock():
    """Return the process-wide reader/writer lock for torch's global dtype.

    Loads and the save-side shell rebuild take the writer around the
    transformers construction call that saves, sets and restores
    ``torch.set_default_dtype``. Compiled calls take :meth:`reader`, so they
    overlap each other and the rest of a load, but never the dtype window.
    Look the lock up through the loader accessor so tests and callers share
    one object.
    """
    global _MODEL_GLOBAL_STATE_ACCESSOR

    accessor = _MODEL_GLOBAL_STATE_ACCESSOR
    if accessor is None:
        # Resolve lazily: the loader imports this module at import time. The
        # accessor is cached because a compiled call resolves this on every
        # forward; the accessor itself still returns the loader's current lock
        # object, so tests and callers that replace it keep working.
        from ..models.loader import model_global_state_lock as accessor

        _MODEL_GLOBAL_STATE_ACCESSOR = accessor

    return accessor()


@contextmanager
def model_global_state_write_guard():
    """Hold the global-state writer for one process-global torch switch.

    ``torch.backends.*.fp32_precision``, the CPU BF16x3 matmul precision and
    ``torch.set_num_threads`` are process-global, and dynamo's ``GLOBAL_STATE``
    guard snapshots them when a trace starts and writes them back when it ends.
    A switch that only takes its own lock can therefore be overwritten
    mid-window by a trace in another thread (#5390). Compiled calls hold the
    shared side for the whole call, including their traces, so the writer
    excludes every in-flight trace.

    A caller that is already inside a compiled call holds the reader and
    cannot upgrade without deadlocking; the trace it is running already spans
    the switch, so that caller skips the writer instead of raising. A switch
    that runs while the package itself is still importing (a pool worker's
    intra-op install) skips the writer too: the lock lives in the loader,
    which cannot be imported from that thread without deadlocking.
    """

    lock = _global_state_lock_for_write()
    if lock is None or lock.holds_reader():
        yield
        return
    with lock:
        yield


def _global_state_lock_for_write():
    """Return the lock to hold, or None when it cannot be resolved yet.

    ``gptqmodel.models.loader`` imports this module, so a pool worker that
    starts while the package is still importing must not resolve the accessor:
    that import blocks on the importing thread, which may itself be waiting
    for the worker. No compiled call can exist before the package is imported,
    so a switch in that window runs without the writer.
    """

    accessor = _MODEL_GLOBAL_STATE_ACCESSOR
    if accessor is not None:
        return accessor()
    module = sys.modules.get(f"{__name__.split('.')[0]}.models.loader")
    accessor = getattr(module, "model_global_state_lock", None)
    return accessor() if accessor is not None else None


_LOCAL_TORCH_DTYPE_GUARDED = False
_LOCAL_TORCH_DTYPE_GUARD_LOCK = threading.Lock()

_INIT_CONTEXT_GUARDED = False
_INIT_CONTEXT_GUARD_LOCK = threading.Lock()


def install_model_global_state_dtype_guard() -> None:
    """Hold the global-state writer for every transformers construction window.

    transformers builds a model inside a group of process-global contexts
    (``PreTrainedModel.get_init_context``): the ``local_torch_dtype`` window, a
    class-wide ``PreTrainedModel.tie_weights`` no-op (``init.no_tie_weights``)
    and the registered class swaps (``apply_patches``). Everything else in a
    load -- weight I/O, dtype casts, device placement, packing and kernel
    post-init -- leaves the process state alone and must not exclude compiled
    forwards (#5304): a warm compiled step was blocked for the whole duration
    of a concurrent dense ``GPTQModel.load``.

    Only the dtype window was exclusive, so a foreign ``from_pretrained`` in
    another thread could have tying disabled while a GPT-QModel shell ran
    ``post_init``; the shell then stayed untied and the checkpoint load failed
    on the missing ``lm_head.weight`` (#5421). The guards below close that:

    * ``local_torch_dtype`` itself holds the writer, so the dtype window stays
      exclusive even for a construction that does not use
      ``get_init_context``.
    * ``PreTrainedModel.get_init_context`` prepends the writer to the init
      contexts. ``ContextManagers`` enters them in order and exits through an
      ``ExitStack``, so the writer is acquired before every class-wide patch
      and released after all of them: two constructions -- GPT-QModel's or a
      caller's -- can never have one thread's patches active inside the other.
      ``PreTrainedModel._from_config`` takes the writer for the
      ``from_config`` construction, which opens ``apply_patches`` outside
      ``get_init_context`` and may have no dtype window at all.
    * ``init.no_tie_weights`` and ``apply_patches`` take the writer themselves,
      so a direct use of either patch is exclusive too, and a tie that
      GPT-QModel applies after a load cannot land inside another thread's
      window.

    Both patches are installed once per process. The writer is re-entrant, so
    nested constructions and a load that runs compiled code while it owns the
    writer keep working.
    """

    _install_local_torch_dtype_guard()
    _install_init_context_guard()
    _install_class_wide_patch_guards()


def _install_local_torch_dtype_guard() -> None:
    """Make transformers' ``local_torch_dtype`` window take the writer."""

    global _LOCAL_TORCH_DTYPE_GUARDED

    if _LOCAL_TORCH_DTYPE_GUARDED:
        return
    with _LOCAL_TORCH_DTYPE_GUARD_LOCK:
        if _LOCAL_TORCH_DTYPE_GUARDED:
            return
        from transformers import modeling_utils

        original = getattr(modeling_utils, "local_torch_dtype", None)
        if original is None:
            # transformers without the helper leaves nothing to guard; the
            # load lock still serializes construction.
            return
        if getattr(original, "_gptqmodel_global_state_guarded", False):
            _LOCAL_TORCH_DTYPE_GUARDED = True
            return

        def guarded_local_torch_dtype(dtype, model_class_name=None):
            with model_global_state_lock():
                with original(dtype, model_class_name=model_class_name):
                    yield

        guarded = contextmanager(guarded_local_torch_dtype)
        guarded._gptqmodel_global_state_guarded = True
        guarded._gptqmodel_original = original
        modeling_utils.local_torch_dtype = guarded
        _LOCAL_TORCH_DTYPE_GUARDED = True


def _install_init_context_guard() -> None:
    """Make every transformers model construction take the writer.

    ``get_init_context`` returns the list of process-global contexts a
    ``from_pretrained`` construction runs inside. Prepending the writer to that
    list makes the whole group exclusive, which is what the class-wide
    ``no_tie_weights`` / ``apply_patches`` monkeypatches need: a model built in
    one thread must not see the other thread's temporary patches (#5421).

    ``_from_config`` (the ``from_config`` construction path) opens
    ``apply_patches`` without ``get_init_context`` and only opens a dtype
    window when a dtype is given, so it takes the writer for its whole
    construction. Both wrappers are pass-through and preserve the original
    signatures.
    """

    global _INIT_CONTEXT_GUARDED

    if _INIT_CONTEXT_GUARDED:
        return
    with _INIT_CONTEXT_GUARD_LOCK:
        if _INIT_CONTEXT_GUARDED:
            return
        from transformers import modeling_utils

        model_cls = modeling_utils.PreTrainedModel

        original = getattr(model_cls.__dict__.get("get_init_context"), "__func__", None)
        if original is not None and not getattr(original, "_gptqmodel_global_state_guarded", False):

            @functools.wraps(original)
            def guarded_get_init_context(cls, *args, **kwargs):
                # First in the list, therefore entered before every context and
                # left after all of them (``ContextManagers`` uses an
                # ``ExitStack``).
                return [model_global_state_lock(), *original(cls, *args, **kwargs)]

            guarded_get_init_context._gptqmodel_global_state_guarded = True
            guarded_get_init_context._gptqmodel_original = original
            model_cls.get_init_context = classmethod(guarded_get_init_context)

        original_from_config = getattr(model_cls.__dict__.get("_from_config"), "__func__", None)
        if original_from_config is not None and not getattr(
            original_from_config, "_gptqmodel_global_state_guarded", False
        ):

            @functools.wraps(original_from_config)
            def guarded_from_config(cls, *args, **kwargs):
                with model_global_state_lock():
                    return original_from_config(cls, *args, **kwargs)

            guarded_from_config._gptqmodel_global_state_guarded = True
            guarded_from_config._gptqmodel_original = original_from_config
            model_cls._from_config = classmethod(guarded_from_config)

        _INIT_CONTEXT_GUARDED = True


def model_global_state_dtype_guard_installed() -> bool:
    """Whether transformers' default-dtype window takes the writer."""

    return _LOCAL_TORCH_DTYPE_GUARDED


def model_global_state_init_context_guard_installed() -> bool:
    """Whether every transformers model construction takes the writer."""

    return _INIT_CONTEXT_GUARDED


def _install_class_wide_patch_guards() -> None:
    """Hold the writer while a class-wide construction patch is installed.

    ``init.no_tie_weights`` replaces ``PreTrainedModel.tie_weights`` for every
    class and ``apply_patches`` swaps registered classes in every transformers
    module. Both are process-global, so a tie or a construction in another
    thread that runs inside the window sees the patch (#5421). Taking the
    writer here makes any use of either patch -- through ``get_init_context``
    or directly -- exclusive with a GPT-QModel construction or tie.
    """

    from transformers import initialization, modeling_utils

    for module, name in (
        (initialization, "no_tie_weights"),
        (modeling_utils, "apply_patches"),
    ):
        original = getattr(module, name, None)
        if original is None or getattr(original, "_gptqmodel_global_state_guarded", False):
            continue

        def make_guarded(original):
            @contextmanager
            def guarded(*args, **kwargs):
                with model_global_state_lock():
                    # ``apply_patches(mapping)`` takes the registered mapping as
                    # an argument; ``no_tie_weights()`` takes none. Forward both
                    # forms instead of calling every guard with no arguments.
                    with original(*args, **kwargs):
                        yield

            return guarded

        wrapper = make_guarded(original)
        wrapper._gptqmodel_global_state_guarded = True
        wrapper._gptqmodel_original = original
        setattr(module, name, wrapper)


_NO_BOUND_SELF = object()


def _dynamo_cache_entries(code):
    """Return dynamo's frame-cache entries for ``code``, or ``None``.

    The entries are what dynamo itself consults before tracing a frame. Reading
    them (and their guard managers) lets a compiled proxy tell a cache hit --
    which only reads process state -- from a call that may start a trace.
    ``None`` means this torch build does not expose the private query.
    """

    module = sys.modules.get("torch._dynamo.eval_frame")
    if module is None:
        return None
    getter = getattr(module, "_debug_get_cache_entry_list", None)
    if getter is None:
        return None
    try:
        return getter(code)
    except Exception:
        return None


class _CompileTraceGate:
    """Decide whether one compiled call may start a dynamo trace.

    ``torch.compile`` is lazy. Inductor's AOTAutograd stage traces the frame
    with ``make_fx``, and ``torch.fx.Tracer.trace()`` patches
    ``torch.nn.Module.__call__``/``__getattr__`` on the class itself for the
    duration of the trace. The patch is process-global, so an eager forward on
    another thread that runs inside that window raises ``NameError: module is
    not installed as a submodule`` (#6331). A call that dynamo serves from its
    frame cache runs the cached graph and never installs the patch.

    The gate asks dynamo's own guard managers whether any cached entry matches
    this call. A matching entry means the call is warm and may share the
    reader side; otherwise the call may trace and must own the writer. When the
    cache cannot be inspected (an opaque stand-in, an older torch), only the
    first call is treated as a possible trace.

    Dynamo's cache is per code object and is shared by every ``torch.compile``
    wrapper for that function. Entries compiled by another backend or mode are
    not reusable by this wrapper (dynamo would trace again), so they are
    filtered out before a call is treated as warm.
    """

    __slots__ = (
        "_code",
        "_positional",
        "_defaults",
        "_closure_names",
        "_closure_cells",
        "_bound_self",
        "_backend",
        "_mode",
        "_opaque_warm",
    )

    def __init__(self, original, backend=None, mode=None):
        func = getattr(original, "__func__", original)
        self._code = getattr(func, "__code__", None)
        self._positional = None
        self._defaults = None
        self._closure_names = ()
        self._closure_cells = ()
        self._bound_self = getattr(original, "__self__", _NO_BOUND_SELF)
        self._backend = backend
        self._mode = mode
        self._opaque_warm = False
        if self._code is None:
            return
        try:
            parameters = tuple(inspect.signature(func).parameters.values())
        except (TypeError, ValueError):
            return
        positional = []
        defaults = {}
        for parameter in parameters:
            if parameter.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                return
            if parameter.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                positional.append(parameter.name)
            if parameter.default is not inspect.Parameter.empty:
                defaults[parameter.name] = parameter.default
        self._positional = tuple(positional)
        self._defaults = defaults
        self._closure_names = tuple(self._code.co_freevars)
        self._closure_cells = tuple(getattr(func, "__closure__", None) or ())

    def may_trace(self, args, kwargs) -> bool:
        """Whether this call can install a trace (and therefore needs the writer)."""

        if self._code is None or self._positional is None:
            return self._opaque_may_trace()

        entries = _dynamo_cache_entries(self._code)
        if entries is None:
            return self._opaque_may_trace()
        if not entries:
            return True

        frame_locals = self._frame_locals(args, kwargs)
        if frame_locals is None:
            return True
        for entry in entries:
            if not self._entry_matches(entry):
                continue
            check = getattr(getattr(entry, "guard_manager", None), "check", None)
            if check is None:
                return True
            try:
                if check(frame_locals):
                    return False
            except Exception:
                # A guard this dict cannot satisfy may still be a cache hit
                # under dynamo; take the exclusive side instead of guessing.
                return True
        return True

    def _entry_matches(self, entry) -> bool:
        """Whether a cache entry was compiled by this wrapper's backend/mode."""

        wrapper = getattr(entry, "backend", None)
        if wrapper is None:
            return True
        if self._backend is not None:
            compiler_name = getattr(wrapper, "compiler_name", None)
            compiler_fn = getattr(wrapper, "compiler_fn", None)
            if isinstance(self._backend, str):
                if compiler_name != self._backend:
                    return False
            elif compiler_fn is not self._backend:
                # Dynamo compares the innermost backend by identity, so a
                # different callable is a different compile even when both
                # functions happen to share a name.
                return False
        kwargs = getattr(wrapper, "kwargs", None) or {}
        return kwargs.get("mode") == self._mode

    def _opaque_may_trace(self) -> bool:
        first = not self._opaque_warm
        self._opaque_warm = True
        return first

    def _frame_locals(self, args, kwargs):
        """Rebuild the traced frame's locals for dynamo's guard check."""

        positional = self._positional
        if self._bound_self is not _NO_BOUND_SELF:
            args = (self._bound_self, *args)
        if len(args) > len(positional):
            return None
        try:
            frame_locals = dict(zip(positional, args))
            frame_locals.update(kwargs)
        except (TypeError, ValueError):
            return None
        for name, default in self._defaults.items():
            frame_locals.setdefault(name, default)
        for name, cell in zip(self._closure_names, self._closure_cells):
            try:
                frame_locals.setdefault(name, cell.cell_contents)
            except ValueError:
                return None
        return frame_locals


def _compile_exclusive(lock):
    """Return the writer-side scope for a compiled call that may trace."""

    exclusive = getattr(lock, "exclusive", None)
    if exclusive is not None:
        return exclusive()
    # Test stand-ins (for example ``_SignallingLock``) expose only the writer
    # entry; they are re-entrant, so taking it while holding their reader works.
    return lock


def _run_compiled_with_global_state(gate, lock, args, kwargs, run):
    """Run one compiled call on the lock side dynamo will use.

    The reader is taken first so the gate's guard check cannot race a load's
    dtype window, and a call that may trace upgrades to the writer. Warm calls
    stay on the shared side and remain concurrent.
    """

    with lock.reader():
        if not gate.may_trace(args, kwargs):
            return run()
        with _compile_exclusive(lock):
            return run()


def _install_callable_compile_fallback(
    original: Callable,
    compiled: Callable,
    fullgraph: bool,
    backend=None,
    mode=None,
) -> Callable:
    """Return a callable that degrades to eager after a compile failure.

    The failure is never retried by re-running ``original`` from the start. With
    ``fullgraph=False`` dynamo executes the forward as compiled fragments plus
    resume frames, so a compiler failure can arrive after earlier frames already
    mutated state (the KV cache in ``generate()``, Mamba/SSM state, offload
    hooks). Re-running there applies those side effects twice -- the first
    ``generate()`` after ``optimize()`` appended every KV entry a second time and
    died on the mask length (#5119).

    ``torch._dynamo.config.suppress_errors`` makes dynamo skip only the failing
    frame and run that frame eagerly, which executes nothing twice. The flag is
    scoped to this call and restored afterwards; the skip dynamo installs is
    sticky, so later calls stay eager without it. For ``fullgraph=True`` nothing
    has executed yet when the compiler fails, so the eager retry is exact.
    """
    label = _compile_label(original)
    state = {"fallback": False}
    gate = _CompileTraceGate(original, backend=backend, mode=mode)

    def call(*args, **kwargs):
        if dynamo_is_compiling():
            # An outer torch.compile is already tracing this frame. Its trace
            # owns error handling; mutate no dynamo config and inline the eager
            # body instead of opening a redundant nested compile (#5224).
            return original(*args, **kwargs)
        if state["fallback"]:
            # The compile already failed; the eager body cannot trace, so it
            # only needs the shared side.
            with model_global_state_lock().reader():
                return original(*args, **kwargs)

        def run_compiled():
            try:
                return _call_with_dynamo_suppression(
                    compiled, fullgraph, args, kwargs
                )
            except Exception as exc:
                if not _is_compiler_failure(exc, fullgraph=fullgraph):
                    raise
                state["fallback"] = True
                _warn_compile_fallback(label, exc)
                return original(*args, **kwargs)

        def locked_call():
            if state["fallback"]:
                return original(*args, **kwargs)
            return run_compiled()

        # Dynamo saves/restores the process-global default dtype around every
        # trace and its GLOBAL_STATE guard re-reads it on every call. Any call
        # can re-trace when a guard changes -- not just the first -- so a call
        # may not overlap a load's dtype window; otherwise the window is
        # captured by a re-trace and restored after the load restored fp32
        # (#5127, #5209). A call that dynamo will trace also installs make_fx's
        # process-global ``nn.Module.__call__`` patch, so it takes the writer
        # and excludes eager forwards; a cache hit keeps the shared reader and
        # stays concurrent (#6331). Nested calls from this thread are
        # re-entrant.
        return _run_compiled_with_global_state(
            gate, model_global_state_lock(), args, kwargs, locked_call
        )

    functools.update_wrapper(call, original)
    # Keep the dynamo wrapper chain truthful: this proxy really does forward to
    # `original`, and `_torchdynamo_wrapper_id` must name this wrapper. Kernels
    # and the fusion lifecycle use the presence of the chain to know that a
    # trace may have run.
    call._torchdynamo_orig_callable = original
    call._torchdynamo_wrapper_id = id(call)
    for attr in ("_is_torch_compile", "_isolate_recompiles_id", "aot_compile",
                 "get_compiler_config"):
        call.__dict__.pop(attr, None)
    return call


def _install_module_compile_fallback(
    module: torch.nn.Module,
    compiled,
    fullgraph: bool,
    backend=None,
    mode=None,
):
    """Install the same fallback on a compiled module's ``forward``.

    ``torch.compile(nn.Module)`` returns an ``OptimizedModule`` that callers keep
    because it is still an ``nn.Module`` (attribute delegation, ``modules()`` and
    hooks depend on it). Replacing ``forward`` leaves that identity intact while
    a deferred compile failure runs the original module instead.
    """
    if not isinstance(compiled, torch.nn.Module):
        # Callers assign the result back to an nn.Module attribute
        # (``BaseQModel.optimize`` does ``self.model = torch_compile(...)``), so
        # never return a plain callable for a module input. Keep the eager module
        # and report the unusable compiled object once.
        log.warn.once(
            f"`{_compile_label(module)}` torch.compile returned "
            f"{type(compiled).__name__} instead of nn.Module; using eager execution."
        )
        return module
    label = _compile_label(module)
    compiled_forward = compiled.forward
    state = {"fallback": False}
    gate = _CompileTraceGate(module.forward, backend=backend, mode=mode)

    def forward(*args, **kwargs):
        if dynamo_is_compiling():
            # See `_install_callable_compile_fallback.call`: a nested module
            # forward is inlined into the outer graph without a config write.
            return module(*args, **kwargs)
        if state["fallback"]:
            with model_global_state_lock().reader():
                return module(*args, **kwargs)

        def run_compiled():
            try:
                return _call_with_dynamo_suppression(
                    compiled_forward, fullgraph, args, kwargs
                )
            except Exception as exc:
                if not _is_compiler_failure(exc, fullgraph=fullgraph):
                    raise
                state["fallback"] = True
                _warn_compile_fallback(label, exc)
                return module(*args, **kwargs)

        def locked_call():
            if state["fallback"]:
                return module(*args, **kwargs)
            return run_compiled()

        # Every forward can re-trace and mutate the process-global default
        # dtype (see the callable proxy above), so it may not overlap a load's
        # dtype window. A forward that dynamo will trace also installs
        # make_fx's process-global ``nn.Module.__call__`` patch, so it takes
        # the writer; a cache hit stays on the shared reader and forwards from
        # different threads keep running concurrently (#6331).
        return _run_compiled_with_global_state(
            gate, model_global_state_lock(), args, kwargs, locked_call
        )

    compiled.forward = forward
    return compiled


def dynamo_traced_frames() -> int:
    """Number of frames ``torch.compile`` has traced in this process.

    Dynamo traces a frame lazily on its first call and traces another one for
    every new shape or code path, so a change in this count means the compiled
    call that just returned produced fresh trace state (#5020).
    """

    dynamo = sys.modules.get("torch._dynamo")
    if dynamo is None:
        return 0
    counters = getattr(getattr(dynamo, "utils", None), "counters", None)
    if counters is None:
        return 0
    try:
        return int(counters["frames"]["total"])
    except (KeyError, TypeError, ValueError):
        return 0


def release_compile_trace_garbage() -> int:
    """Break the reference cycles that a compiled call leaves behind.

    Every frame dynamo traces builds ``VariableTracker`` objects. A graph break
    leaves an ``UnspecializedNNModuleVariable`` -> ``SideEffectsProxyDict`` ->
    ``DunderDictVariable`` cycle that keeps the traced module reachable. The
    cycle is unreachable garbage, but reference counting cannot reclaim it, so a
    compiled model - with all of its weights and VRAM - survives the last user
    reference until a full cyclic ``gc.collect()`` (#4937, #5020).

    Only those cycles are collected. Dynamo's compiled-frame cache is left
    intact, so the next call still takes the compiled path instead of
    recompiling. Returns the number of unreachable objects reclaimed.
    """

    return GC.collect()


def torch_compile(module: Union[torch.nn.Module, Callable], backend:str ="inductor", mode: str = None, fullgraph=False):
    # requires torch >2.8 for proper torch.compile + Python 3.13.3t (freethreading)
    if has_gil_disabled() and not gte_python_3_13_3():
        log_gil_requirements_for("Torch Compile")
        return module

    if gte_python_3_14() and not TORCH_GTE_210:
        log_gil_requirements_for("Torch Compile")
        return module

    if not TORCH_HAS_COMPILE:
        return module
    if torch_compile_disabled():
        log.info.once("Optimize: torch.compile disabled; using eager execution.")
        return module
    configure_dynamo_cache(ensure_import=True)
    if HAS_MPS and not TORCH_GTE_28:
        if not torch._dynamo.config.suppress_errors:
            log.warn("To use compile() with MPS, you need to have torch version >= 2.8.0, "
                     "please upgrade it by `pip install -U torch torchaudio torchvision`")
            torch._dynamo.config.suppress_errors = True
        return module
    try:
        compiled = torch.compile(module, backend=backend, mode=mode, fullgraph=fullgraph)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as e:
        log.warn.once(f"Failed to compile `{module}`, {e}")
        return module
    if compiled is module:
        return module
    # Inductor compiles on the first call, not here. Keep the eager path
    # reachable so a compile-worker failure degrades instead of aborting.
    if isinstance(module, torch.nn.Module):
        return _install_module_compile_fallback(
            module, compiled, fullgraph, backend=backend, mode=mode
        )
    return _install_callable_compile_fallback(
        module, compiled, fullgraph, backend=backend, mode=mode
    )


def torch_new_stream():
    global STREAM
    if STREAM is not None:
        return STREAM

    if HAS_CUDA:
        STREAM = torch.cuda.Stream()
        return STREAM
    if HAS_XPU:
        STREAM = torch.xpu.Stream()
        return STREAM
    if HAS_NPU:
        STREAM = torch.npu.Stream()
        return STREAM
    if is_xla_available():
        # Torch/XLA supplies its own lazy execution and synchronization model.
        return None
    return None

def torch_new_stream_ctx():
    if HAS_CUDA:
        return torch.cuda.stream(torch_new_stream())
    if HAS_XPU:
        return torch.xpu.stream(torch_new_stream())
    if HAS_NPU:
        return torch.npu.stream(torch_new_stream())
    if is_xla_available():
        return contextlib.nullcontext()
    return contextlib.nullcontext()

def cuda_primary_context_claimed(index: int) -> Optional[bool]:
    """Report whether this process already created the primary context on ``index``.

    ``torch.cuda.synchronize(index)`` implicitly creates a full CUDA/HIP primary
    context when the process never touched that device, which reserves hundreds
    of MiB on a GPU the run was told to stay off (issue #4653).

    The query reads the driver's primary-context state without creating it, so
    callers can decide whether a synchronize is a no-op. ``None`` means the
    running torch build does not expose the query; callers must then fall back to
    their historical behavior instead of assuming the context is absent. HIP
    exposes the same primary-context model, so the CUDA-namespaced query is also
    valid on ROCm builds.
    """

    query = getattr(torch._C, "_cuda_hasPrimaryContext", None)
    if query is None:
        return None
    try:
        return bool(query(int(index)))
    except Exception:  # pragma: no cover - driver/runtime edge cases
        return None


def accelerator_context_claimed(device_type: str, index: Optional[int] = None) -> bool:
    """Best-effort "this process already initialized that accelerator device".

    CUDA/HIP answers per index through :func:`cuda_primary_context_claimed`.
    XPU/NPU only expose a process-wide ``is_initialized()``; when that hook is
    missing, the historical "assume initialized" answer keeps the old behavior
    instead of silently dropping a needed barrier.
    """

    if device_type == "cuda":
        claimed = cuda_primary_context_claimed(0 if index is None else index)
        return True if claimed is None else claimed

    runtime = getattr(torch, device_type, None)
    is_initialized = getattr(runtime, "is_initialized", None)
    if not callable(is_initialized):
        return True
    try:
        return bool(is_initialized())
    except Exception:  # pragma: no cover - runtime edge cases
        return True


_ACCELERATOR_DEVICE_TYPES = frozenset({"cuda", "xpu", "npu", "mps"})


def _first_accelerator_tensor_device(value) -> Optional[torch.device]:
    """The first accelerator tensor device in ``value`` (one nesting level)."""

    if isinstance(value, torch.Tensor):
        device = value.device
        return device if device.type in _ACCELERATOR_DEVICE_TYPES else None
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return None
    for item in values:
        device = _first_accelerator_tensor_device(item)
        if device is not None:
            return device
    return None


def _module_accelerator_device(module) -> Optional[torch.device]:
    """The first accelerator device held by ``module``'s parameters or buffers."""

    for source in (getattr(module, "parameters", None), getattr(module, "buffers", None)):
        if not callable(source):
            continue
        for tensor in source():
            device = getattr(tensor, "device", None)
            if device is not None and device.type in _ACCELERATOR_DEVICE_TYPES:
                return device
    return None


def model_execution_device(model, *inputs) -> Optional[torch.device]:
    """The accelerator device a model call executes on, or ``None`` for CPU.

    A multi-device map is not pinned to one GPU: the first accelerator input
    wins, then the input embedding, then the first accelerator parameter or
    buffer. The inputs are the call's positional values (nested tuples, lists
    and dicts are inspected one level deep), so a device map's first stage is
    used for that stage's call.
    """

    for value in inputs:
        device = _first_accelerator_tensor_device(value)
        if device is not None:
            return device

    embedding = None
    try:
        get_input_embeddings = getattr(model, "get_input_embeddings", None)
        if callable(get_input_embeddings):
            embedding = get_input_embeddings()
    except Exception:  # pragma: no cover - exotic module trees
        embedding = None
    for candidate in (embedding, model):
        if candidate is None:
            continue
        device = _module_accelerator_device(candidate)
        if device is not None:
            return device
    return None


@contextmanager
def model_execution_device_scope(model, *inputs):
    """Enter the device a compiled model call executes on, then restore the caller's.

    Inductor initializes its lazy graph patterns from the traced frame's input
    device (``torch/_inductor/fx_passes/joint_graph.py::joint_graph_passes`` ->
    ``lazy_init`` -> ``fuse_attention._sfdp_init``). A quantized-kernel graph
    break can leave that frame without a device-bearing input, and
    ``_get_sfdp_patterns`` then falls back to ``"cuda"`` -- the *current*
    device. A compiled model loaded on ``cuda:1`` therefore claimed the primary
    context of ``cuda:0`` when a later shape recompiled (#5101).

    Entering the model's execution device for the compiled call makes those
    device-less defaults resolve to the GPU that holds the model. Only the
    current device changes; tensor placement is untouched. The previous current
    device is restored on exit, including when the call raises. A CPU model, or
    a model with no accelerator tensor, runs the call unchanged.
    """

    device = model_execution_device(model, *inputs)
    if device is None or device.type not in _ACCELERATOR_DEVICE_TYPES:
        yield
        return

    if device.type == "cuda":
        # Also the ROCm spelling: HIP exposes the CUDA device namespace.
        with torch.cuda.device(device):
            yield
        return

    runtime = getattr(torch, device.type, None)
    device_context = getattr(runtime, "device", None)
    if callable(device_context):
        with device_context(device):
            yield
        return
    yield


def torch_sync(device: torch.device = None):
    """Synchronize accelerator queues.

    When no device is provided we synchronize every detected accelerator index so
    replication work staged on multiple GPUs/NPUs completes before issuing more
    kernels.

    Only devices this process already initialized are synchronized. A
    ``synchronize`` on an untouched index creates a full primary context there, so
    a run that excluded a GPU (``compute_device_filter`` or
    ``device=("cuda:1",)``) used to claim the excluded GPU merely to wait for work
    it never submitted (issue #4653). Skipping such a device cannot lose a
    barrier: enqueueing work is what creates the context.
    """

    if device is None:
        synchronized_any = False

        if HAS_CUDA:
            dev_count = torch.cuda.device_count()
            if dev_count:
                synchronized_any = True
                for idx in range(dev_count):
                    if not accelerator_context_claimed("cuda", idx):
                        continue
                    torch.cuda.synchronize(idx)

        if HAS_XPU:
            dev_count = torch.xpu.device_count()
            if dev_count and accelerator_context_claimed("xpu"):
                synchronized_any = True
                for idx in range(dev_count):
                    torch.xpu.synchronize(idx)

        if HAS_MPS:
            synchronized_any = True
            torch.mps.synchronize()

        if HAS_NPU:
            dev_count = torch.npu.device_count()
            if dev_count and accelerator_context_claimed("npu"):
                synchronized_any = True
                for idx in range(dev_count):
                    torch.npu.synchronize(idx)

        # Only synchronize XLA if this process already initialized it. Probing
        # availability here would import the runtime and request addressable
        # devices, so an ordinary CUDA/CPU barrier would claim the Tenstorrent
        # chips (or fail on an unrelated XLA error) from a job that never
        # selected that backend.
        if xla_runtime_claimed():
            synchronized_any = True
            require_xla_runtime().sync(wait=True)

        if not synchronized_any:
            torch.cpu.synchronize()
        return

    if device.type == "cuda":
        torch.cuda.synchronize(device=device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device=device)
    elif device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "npu":
        torch.npu.synchronize(device=device)
    elif device.type == "xla":
        require_xla_runtime().sync(wait=True)
    elif device.type == "cpu":
        torch.cpu.synchronize()

def _normalize_device(device: Union[torch.device, str, int, None]) -> Optional[torch.device]:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    if isinstance(device, int):
        if HAS_CUDA and torch.cuda.device_count() > device:
            return torch.device("cuda", device)
        if HAS_XPU and torch.xpu.device_count() > device:
            return torch.device("xpu", device)
        if HAS_NPU and torch.npu.device_count() > device:
            return torch.device("npu", device)
        if is_xla_available() and xla_device_count() > device:
            return torch.device("xla", device)
        raise ValueError(f"Unable to map integer `{device}` to a known accelerator device.")
    raise TypeError(f"Unsupported device specifier type: {type(device)}")


@lru_cache(maxsize=12)
def resolve_empty_cache_callable(device_type: str) -> Optional[Callable[[], None]]:
    try:
        if device_type == "cuda" and HAS_CUDA:
            candidate = torch.cuda.empty_cache
        elif device_type == "xpu" and HAS_XPU:
            candidate = torch.xpu.empty_cache
        elif device_type == "mps" and HAS_MPS:
            candidate = torch.mps.empty_cache
        elif device_type == "npu" and HAS_NPU:
            candidate = torch.npu.empty_cache
        elif device_type == "xla" and is_xla_available():
            candidate = getattr(require_xla_runtime(), "empty_cache", None)
        else:
            candidate = None
    except Exception:
        candidate = None

    if callable(candidate):
        return candidate

    return None


def empty_cache_for_device(device: torch.device) -> bool:
    if device.type == "cuda":
        fn = resolve_empty_cache_callable("cuda")
        if fn is None:
            return False
        target = device if device.index is not None else torch.device("cuda")
        with torch.cuda.device(target):
            fn()
        return True

    if device.type == "xpu":
        fn = resolve_empty_cache_callable("xpu")
        if fn is None:
            return False
        target = device if device.index is not None else torch.device("xpu")
        with torch.xpu.device(target):
            fn()
        return True

    if device.type == "mps":
        fn = resolve_empty_cache_callable("mps")
        if fn is None:
            return False
        fn()
        if HAS_MLX:
            mlx.core.clear_cache()
        return True

    if device.type == "npu":
        fn = resolve_empty_cache_callable("npu")
        if fn is None:
            return False
        target = device if device.index is not None else torch.device("npu")
        with torch.npu.device(target):
            fn()
        return True

    if device.type == "cpu" and HAS_MLX:
        mlx.core.clear_cache()
        return True
    return False


@lru_cache(maxsize=12)
def resolve_memory_stats_callable(device_type: str) -> Optional[Callable[[torch.device], dict]]:
    """Return the allocator-stats callable for `device_type`, or None when absent.

    Mirrors ``resolve_empty_cache_callable``: allocator diagnostics should ask the
    active accelerator, because ``torch.cuda`` only reports CUDA allocations and
    stays empty on NPU/XPU/CPU-only builds.
    """

    try:
        if device_type == "cuda" and HAS_CUDA:
            candidate = torch.cuda.memory_stats
        elif device_type == "xpu" and HAS_XPU:
            candidate = torch.xpu.memory_stats
        elif device_type == "npu" and HAS_NPU:
            candidate = torch.npu.memory_stats
        else:
            candidate = None
    except Exception:
        candidate = None

    if callable(candidate):
        return candidate

    return None


def memory_stats_for_device(device: torch.device) -> dict:
    """Return allocator statistics for `device`, or an empty mapping when unsupported.

    Best-effort telemetry uses this instead of ``torch.cuda.memory_stats``. The
    CUDA call reports nothing for a non-CUDA device, so accelerator memory log
    rows silently read zero on NPU/XPU/CPU-only builds even while the device is
    holding allocations.
    """

    fn = resolve_memory_stats_callable(device.type)
    if fn is None:
        return {}

    try:
        return fn(device)
    except Exception:
        return {}


def torch_empty_cache_any(
    device: Union[torch.device, str, int, None] = None,
    gc: bool = True,
    sync: bool = False,
) -> bool:
    normalized = _normalize_device(device)

    if gc:
        timed_gc_collect()

    if sync:
        torch_sync(device=normalized)

    success = False

    if normalized is None:
        if HAS_CUDA:
            fn = resolve_empty_cache_callable("cuda")
            if fn is not None:
                fn()
                success = True
        if HAS_XPU:
            fn = resolve_empty_cache_callable("xpu")
            if fn is not None:
                fn()
                success = True
        if HAS_MPS:
            fn = resolve_empty_cache_callable("mps")
            if fn is not None:
                fn()
                success = True
        if HAS_NPU:
            fn = resolve_empty_cache_callable("npu")
            if fn is not None:
                fn()
                success = True
        if HAS_MLX:
            mlx.core.clear_cache()
            success = True
        return success

    return empty_cache_for_device(normalized)


def torch_empty_cache(device: torch.device = None, gc: bool = True, sync: bool = False) -> bool:
    return torch_empty_cache_any(device=device, gc=gc, sync=sync)


def release_pinned_host_cache() -> bool:
    """Return PyTorch's cached pinned-host blocks to the operating system.

    ``torch.empty(..., pin_memory=True)`` (used by layer offload) and
    checkpoint staging allocate non-swappable host memory. Deleting
    the tensor only returns the block to PyTorch's process-wide pinned cache, so
    ``RssShmem`` stays resident for the life of the process. Call this after the
    staging copies are dead; blocks still owned by live tensors are untouched.

    Returns ``False`` when the Torch build exposes no host cache to empty.
    """

    empty = getattr(torch._C, "_host_emptyCache", None)
    if empty is None:
        return False
    empty()
    return True


def resolve_torch_device(device: Union[torch.device, str, int, None] = None):
    """Resolve ``auto`` or a concrete device without assuming CUDA exists."""
    if device is None or (isinstance(device, str) and device.lower() == "auto"):
        return auto_select_torch_device()
    return _normalize_device(device)


def auto_select_torch_device(index: int = 0):
    """Return the fastest available Torch accelerator, with CUDA precedence.

    The ordering preserves existing multi-GPU defaults while allowing the same
    callers to run on Apple MPS and CPU-only machines.
    """
    assert index >= 0, f"device index should be a positive integer: actual = `{index}`"

    if HAS_CUDA:
        # defensive check
        if index > 0 and torch.cuda.device_count() <= index :
            index = 0
        device = torch.device(f"cuda:{index}")
    elif HAS_XPU:
        # defensive check
        if index > 0 and torch.xpu.device_count() <= index:
            index = 0
        device = torch.device(f"xpu:{index}")
    elif HAS_NPU:
        # defensive check
        if index > 0 and torch.npu.device_count() <= index:
            index = 0
        device = torch.device(f"npu:{index}")
    elif is_xla_available():
        count = xla_device_count()
        if index >= count:
            index = 0
        device = torch.device(f"xla:{index}")
    elif HAS_MPS:
        device = torch.device("mps") # mps has no index
    else:
        device = CPU # cpu has no index

    return device


def auto_select_torch_device_unprobed(index: int = 0):
    """Choose an indexable device without initializing an optional runtime.

    ``torch_xla`` is deliberately absent: asking whether it is usable calls
    ``addressable_device_count()``, which initializes the PJRT plugin and claims
    every Tenstorrent chip for the rest of the process. Package presence is not
    evidence that a device exists either -- an installed XLA runtime with zero
    devices would otherwise turn a CPU job into ``xla:0``. Callers that want XLA
    resolve it explicitly through :func:`is_xla_available` and
    :func:`xla_device_count`, which are allowed to pay that cost.
    """
    if HAS_CUDA:
        # Clamp against the visible count: a caller asking for index 1 on a
        # single-GPU host would otherwise get ``cuda:1``, which fails later with
        # "invalid device ordinal" instead of falling back to the device that
        # exists. CUDA is safe to probe here; XLA is not.
        count = torch.cuda.device_count()
        if count > 0:
            return torch.device(f"cuda:{index if index < count else 0}")
    if HAS_XPU:
        count = torch.xpu.device_count()
        if count > 0:
            return torch.device(f"xpu:{index if index < count else 0}")
    if HAS_NPU:
        count = torch.npu.device_count()
        if count > 0:
            return torch.device(f"npu:{index if index < count else 0}")
    if HAS_MPS:
        return torch.device("mps")
    return CPU

# some device types can have multiple gpus cuda/rocm + xpu
def torch_devices() -> List[torch.device]:
    if HAS_CUDA:
        return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    elif HAS_XPU:
        return [torch.device(f"xpu:{i}") for i in range(torch.xpu.device_count())]
    elif HAS_NPU:
        return [torch.device(f"npu:{i}") for i in range(torch.npu.device_count())]
    elif is_xla_available():
        count = xla_device_count()
        return [torch.device(f"xla:{i}") for i in range(count)]
    elif HAS_MPS:
        return [torch.device("mps")]
    else:
        return [CPU]


def npu_devices_by_pci_bus_order() -> List[torch.device]:
    """Return visible NPU devices in torch runtime order.

    Ascend exposes process-level NPU visibility through ASCEND_RT_VISIBLE_DEVICES.
    torch-npu remaps that visible set to logical indices, so callers should set
    the env var before process start and then use the resulting torch order.
    """

    if not HAS_NPU:
        return []

    try:
        count = int(torch.npu.device_count())
    except Exception:
        return []
    if count <= 0:
        return []

    devices: List[torch.device] = []
    for logical_index in range(count):
        try:
            devices.append(torch.device("npu", logical_index))
        except (RuntimeError, ValueError):
            return []
    return devices


def last_npu_device_by_pci_bus_order() -> Optional[torch.device]:
    """Return the last visible NPU in torch runtime order, or None when unavailable."""

    devices = npu_devices_by_pci_bus_order()
    if not devices:
        return None
    return devices[-1]

def all_torch_devices() -> List[torch.device]:
    """Discover the active accelerator set only when a caller requests it.

    ``torch_devices()`` is an explicit runtime probe. In particular, instantiating
    ``torch_xla`` opens every Tenstorrent device owned by the PJRT plugin. A
    plain ``import gptqmodel`` therefore must not cache the result in
    ``ALL_DEVICES``.
    """
    return torch_devices()


class _LazyAcceleratorStreams:
    """Create accelerator streams only when a caller actually needs them."""

    def __init__(self, devices: List[torch.device]):
        self._devices = devices
        self._streams: List[Optional[object]] = [None] * len(devices)

    def __len__(self):
        return max(1, len(self._devices))

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int):
        if not self._devices:
            if index == 0:
                return contextlib.nullcontext()
            raise IndexError(index)

        stream = self._streams[index]
        if stream is not None:
            return stream

        device = self._devices[index]
        if device.type == "cuda":
            stream = torch.cuda.Stream(device=device)
        elif device.type == "xpu":
            stream = torch.xpu.Stream(device=device)
        elif device.type == "npu":
            stream = torch.npu.Stream(device=device)
        else:
            stream = contextlib.nullcontext()
        self._streams[index] = stream
        return stream


class _LazyAcceleratorStreamRef:
    """Reference one lazy stream without materializing it at import time."""

    def __init__(self, streams: _LazyAcceleratorStreams, index: int):
        self._streams = streams
        self._index = index

    def get(self):
        return self._streams[self._index]


ALL_STREAMS = _LazyAcceleratorStreams([auto_select_torch_device_unprobed(index=0)])

DEVICE_0 = auto_select_torch_device_unprobed(index=0)
# device_1 may be same as device_0 if there is only 1 visible/active device
DEVICE_1 = auto_select_torch_device_unprobed(index=1)

DEVICE_0_STREAM = _LazyAcceleratorStreamRef(ALL_STREAMS, 0)

NEXT_DEVICE_INDEX = 0

# def device_next_reset():
#     global NEXT_DEVICE_INDEX
#     NEXT_DEVICE_INDEX = 0
#
# def device_next(balance_strategy: BalanceStrategy = DEFAULT_BALANCE_STRATEGY) -> torch.device:
#     global NEXT_DEVICE_INDEX
#
#     devices = all_torch_devices()
#     if len(devices) <= 1:
#         return devices[0]
#
#     device = devices[NEXT_DEVICE_INDEX]
#     if NEXT_DEVICE_INDEX < len(devices) - 1:
#         NEXT_DEVICE_INDEX += 1
#     else:
#         if balance_strategy == BalanceStrategy.MEMORY:
#             NEXT_DEVICE_INDEX = 1
#         else:
#             NEXT_DEVICE_INDEX = 0
#
#     return device

def torch_streamCtx(stream) -> StreamContext:
    if isinstance(stream, _LazyAcceleratorStreamRef):
        stream = stream.get()
    if HAS_CUDA:
        return torch.cuda.stream(stream)
    if HAS_XPU:
        return torch.xpu.stream(stream)
    if HAS_NPU:
        return torch.npu.stream(stream)
    return contextlib.nullcontext()


@contextmanager
def tf32_high_precision_guard():
    """Run with TF32 disabled, reference-counted across concurrent callers.

    ``torch.backends.fp32_precision`` (or ``allow_tf32`` on older builds) is
    process-global. The quantization loop enters this guard per model, so two
    concurrent ``quantize()`` calls used to overwrite each other: the first
    run to finish restored the user's setting while the other run still needed
    IEEE math. The count under a lock keeps the override until the last caller
    exits and restores exactly the setting captured by the first caller
    (issue #4094).

    A trace in another thread is the other overwriter: dynamo snapshots the
    precision when a trace starts and writes it back when the trace ends, and
    it does not take this guard's lock. The depth-0 transitions therefore also
    take the model-global-state writer, which excludes in-flight compiled
    calls and their traces, so no trace can straddle a switch (#5390). Only
    the switches take the writer, not the whole quantization.

    A *raw* ``torch.compile`` call is the residual case. Only the package's
    ``torch_compile()`` wrapper holds the shared side, so a trace started by
    a caller's own ``torch.compile`` runs outside it. A raw trace that started
    before this guard writes the pre-guard precision back when it ends, while
    the guard is still active: the writer cannot exclude a trace that never
    takes the lock, and dynamo exposes no in-flight-trace signal to wait on.
    Callers that quantize while another thread runs a raw compile must
    coordinate: let that trace finish before ``quantize()``, or compile
    through ``torch_compile()`` so the call holds the reader (#5612).
    """

    global _TF32_GUARD_DEPTH, _TF32_GUARD_PREVIOUS

    if not HAS_CUDA:
        yield
        return

    with _TF32_GUARD_LOCK:
        if _TF32_GUARD_DEPTH == 0:
            with model_global_state_write_guard():
                _TF32_GUARD_PREVIOUS = _snapshot_tf32_state()
                _set_tf32_state(False)
        _TF32_GUARD_DEPTH += 1
    try:
        yield
    finally:
        with _TF32_GUARD_LOCK:
            _TF32_GUARD_DEPTH -= 1
            if _TF32_GUARD_DEPTH == 0:
                previous_state = _TF32_GUARD_PREVIOUS
                _TF32_GUARD_PREVIOUS = None
                if previous_state is not None:
                    with model_global_state_write_guard():
                        _restore_tf32_state(previous_state)


@contextmanager
def tf32_disable_guard():
    if not HAS_CUDA:
        yield
        return

    previous_state = _snapshot_tf32_state()
    _set_tf32_state(False)
    try:
        yield
    finally:
        _restore_tf32_state(previous_state)


@contextmanager
def tf32_enable_guard():
    if not HAS_CUDA:
        yield
        return

    previous_state = _snapshot_tf32_state()
    _set_tf32_state(True)
    try:
        yield
    finally:
        _restore_tf32_state(previous_state)
