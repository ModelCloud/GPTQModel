# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import traceback


try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX hosts fall back to process-local locking
    fcntl = None

from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional, Sequence

import pcre
import torch
from torch.utils.cpp_extension import CUDA_HOME, _get_build_directory, _get_cuda_arch_flags, load

from .arch import normalize_arch
from .cache import gptqmodel_cache_dir
from .env import env_flag
from .jit_compile_baselines import get_jit_compile_baseline_seconds
from .kernel import get_kernel_config
from .logger import setup_logger
from .rocm import IS_ROCM


log = logging.getLogger(__name__)

# One process-local lock serializes every torch.ops JIT cache mutation and
# compile so concurrent startup paths never overlap toolchain work across
# different extensions.
_TORCH_OPS_JIT_LOCK = threading.Lock()

_PACK_BLOCK_EXTENSION: Optional[bool] = None
_PACK_BLOCK_EXTENSION_INITIALISED = False

_PACK_BLOCK_TORCH_OPS_EXTENSION = None
_FLOATX_CPU_TORCH_OPS_EXTENSION = None
_INT4_QZERO_GROUP_SCALED_CPU_TORCH_OPS_EXTENSION = None

_cpp_ext_lock = _TORCH_OPS_JIT_LOCK

# Used to track whether cleanup has been done already
_cpp_ext_initialized = False

_SHARED_LIBRARY_SUFFIXES = (".so", ".pyd", ".dylib", ".dll")
_COMPILE_PROGRESS_TOTAL_STEPS = 100
_COMPILE_PROGRESS_INTERVAL_SECONDS = 1.0
_SOURCE_INCLUDE_PATTERN = pcre.compile(
    r'^\s*#\s*include\s+([<"])([^">]+)[">]',
    flags=pcre.Flag.MULTILINE,
)
_TORCH_INCLUDE_PATTERN = pcre.compile(
    r'^\s*#\s*include\s+[<"]([^">]+)[">]',
    flags=pcre.Flag.MULTILINE,
)
_TORCH_ACCELERATOR_LOCAL_TAG_PATTERN = pcre.compile(r"^(?:cpu|cu\d+|rocm[\d.]+|xpu)$")
_C_COMMENT_PATTERN = pcre.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_PYTHON_ABI_USAGE_PATTERN = pcre.compile(r"\b(?:Py[A-Z]\w*|PYBIND11_\w+)\b|\bpy::")
_REGISTER_EXTENSION_PATTERN = pcre.compile(r"(?m)\bREGISTER_EXTENSION\s*\(")
_STABLE_TORCH_REGISTRATION_PATTERN = pcre.compile(r"\bSTABLE_TORCH_LIBRARY(?:_[A-Z]+)?\s*\(")
_NVCC_RELEASE_PATTERN = pcre.compile(r"release\s+(\d+)\.(\d+)")
_NVCC_VERSION_LOCK = threading.Lock()
_NVCC_VERSION_CACHE: tuple[int, int] | None = None
# Default NVCC internal threading for JIT builds. This is based on clean-build
# timings collected on an AMD Zen 3 CPU running at 2.2 GHz, where 8 threads was
# the best overall tradeoff across Marlin, AWQ, QQQ, ExLlama, and Paro.
_DEFAULT_NVCC_THREADS = "8"
_GLOBAL_KERNEL_REBUILD_ENV = "GPTQMODEL_KERNEL_REBUILD"
_TORCH_OPS_BUILD_ROOT_ENV = "GPTQMODEL_TORCH_EXTENSIONS_DIR"
_CUDA_BUILD_SCHEDULING_FLAGS_WITH_VALUE = frozenset(("--threads", "--split-compile"))
_CUDA_BUILD_SCHEDULING_FLAG_PREFIXES = ("--threads=", "--split-compile=")
# Cross-process JIT build lock tuning. The lock itself is a kernel-released
# flock, so a killed holder can never leave the cache permanently locked; the
# timeout only bounds how long a process waits for another's in-flight build.
_TORCH_OPS_FILE_LOCK_TIMEOUT_ENV = "GPTQMODEL_TORCH_OPS_LOCK_TIMEOUT"
_TORCH_OPS_FILE_LOCK_TIMEOUT_DEFAULT_SECONDS = 600.0
_TORCH_OPS_FILE_LOCK_POLL_SECONDS = 0.1
# torch's opt-out for the ccache/sccache launcher it prepends to the compiler.
_TORCH_NO_COMPILER_WRAPPER_ENV = "TORCH_NO_COMPILER_WRAPPER"
# A failed JIT build is recorded in its fingerprinted build root so later
# processes take the fallback path at once instead of paying the full failed
# compile again. The record only holds while the build environment is the one
# that failed and for this long, so a transient failure is eventually retried.
_BUILD_FAILURE_MARKER = ".gptqmodel_build_failed.json"
_BUILD_FAILURE_RETRY_SECONDS = 24 * 60 * 60.0


def _torch_compiler_wrapper() -> str | None:
    """Return the ccache/sccache launcher torch will prepend to the compiler, if any.

    Mirrors `torch.utils.cpp_extension._wrap_compiler` (torch >= 2.13). Older
    torch has no such hook and never wraps the compiler.
    """

    if not hasattr(torch.utils.cpp_extension, "_wrap_compiler"):
        return None
    if os.environ.get(_TORCH_NO_COMPILER_WRAPPER_ENV) or sys.platform == "win32" or torch.version.hip is not None:
        return None
    for wrapper in ("ccache", "sccache"):
        if shutil.which(wrapper):
            return wrapper
    return None


@contextmanager
def _without_torch_compiler_wrapper():
    """Make torch invoke the compiler directly for the duration of one build."""

    previous = os.environ.get(_TORCH_NO_COMPILER_WRAPPER_ENV)
    os.environ[_TORCH_NO_COMPILER_WRAPPER_ENV] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_TORCH_NO_COMPILER_WRAPPER_ENV, None)
        else:
            os.environ[_TORCH_NO_COMPILER_WRAPPER_ENV] = previous


# GPT-QModel never compiles through sccache older than 0.18.0. sccache
# rebuilds an nvcc compile from `nvcc --dryrun` and, before 0.18.0, found
# cicc's input by position (third argument from the end). CUDA 13.3 appends
# `--simt-only` after that input, so the lookup misses and sccache silently
# drops the cicc (CUDA C++ -> PTX) and ptxas (PTX -> cubin) steps; `fatbinary`
# then fails on the missing `.cubin`. Fixed upstream in mozilla/sccache#2722,
# released in 0.18.0.
_SCCACHE_MIN_VERSION = (0, 18, 0)
_SCCACHE_VERSION_PATTERN = pcre.compile(r"sccache\s+(\d+)\.(\d+)\.(\d+)")


@lru_cache(maxsize=8)
def _sccache_version(executable: str) -> tuple[int, int, int] | None:
    try:
        proc = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    match = _SCCACHE_VERSION_PATTERN.search((proc.stdout or "") + (proc.stderr or ""))
    return tuple(int(part) for part in match.groups()) if match else None


def _disallowed_launcher_reason(wrapper: str) -> str | None:
    """Why GPT-QModel will not compile through `wrapper`, or None when it may.

    Only sccache older than 0.18.0 is disallowed (see above). An sccache whose
    version cannot be read is disallowed too: skipping it costs only the
    compile cache. ccache runs the compiler whole and is always allowed.
    """

    if wrapper != "sccache":
        return None
    executable = shutil.which(wrapper)
    version = _sccache_version(executable) if executable else None
    minimum = ".".join(map(str, _SCCACHE_MIN_VERSION))
    if version is None:
        return f"cannot read the version of `{executable or wrapper}`; sccache >= {minimum} is required"
    if version < _SCCACHE_MIN_VERSION:
        found = ".".join(map(str, version))
        return (
            f"`{executable}` is sccache {found}; sccache < {minimum} drops the cicc/ptxas steps "
            f"of CUDA 13.3+ nvcc builds. Upgrade to sccache >= {minimum}"
        )
    return None


def _torch_jit_lock_is_file_baton() -> bool:
    """True when torch's JIT build lock is a FileBaton whose mere existence blocks.

    torch >= 2.14 holds a kernel-released `FileLock` instead, so the `lock` file
    it leaves behind after every build is inert.
    """

    return "FileBaton" in vars(torch.utils.cpp_extension)


def _build_environment_key() -> str:
    """Hash the host build inputs a failed build depends on but the cache fingerprint does not.

    Installing a missing tool, fixing PATH, pointing CUDA_HOME elsewhere, or
    changing the compiler-launcher policy (`TORCH_NO_COMPILER_WRAPPER` or
    `RuntimeConfig.compiler_cache`) changes this key and invalidates a
    recorded build failure.
    """

    parts = [
        f"{name}={os.environ.get(name, '')}"
        for name in ("PATH", "CC", "CXX", "CUDA_HOME", "CUDA_PATH", "ROCM_PATH", _TORCH_NO_COMPILER_WRAPPER_ENV)
    ]
    parts.append(f"compiler_cache={get_kernel_config().compiler_cache}")
    tools = ["ninja", "cmake", "ccache", "sccache", "c++", "g++", "nvcc"]
    if CUDA_HOME:
        tools.append(str(Path(CUDA_HOME) / "bin" / "nvcc"))
    for tool in tools:
        path = shutil.which(tool)
        try:
            stamp = os.stat(path).st_mtime_ns if path else ""
        except OSError:
            stamp = ""
        parts.append(f"{tool}={path or ''}@{stamp}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


class JitCacheWriteError(RuntimeError):
    """A JIT kernel cache needs a write but the cache is not writable."""


def _python_abi_tag() -> str:
    """Return the interpreter's extension-module ABI tag."""

    soabi = sysconfig.get_config_var("SOABI")
    if soabi:
        return str(soabi)
    # ``sys.abiflags`` is a Unix-only attribute on some supported Python
    # builds (for example, Windows).  The SOABI fallback must still produce a
    # stable key there instead of raising while constructing the cache path.
    return f"cpython-{sys.version_info.major}.{sys.version_info.minor}{getattr(sys, 'abiflags', '')}"


def _torch_cpu_cache_version() -> str:
    """Return torch.__version__ with only accelerator-wheel local tags removed."""

    version = torch.__version__
    public, sep, local = version.partition("+")
    if sep and _TORCH_ACCELERATOR_LOCAL_TAG_PATTERN.match(local):
        return public
    return version


def torch_stable_abi_target_define(major: int, minor: int) -> str:
    """Return the stable-ABI target define for a minimum torch major/minor version."""

    encoded_version = (int(major) << 56) | (int(minor) << 48)
    return f"-DTORCH_TARGET_VERSION=0x{encoded_version:016X}"


# Torch 2.10 is the oldest stable-ABI release that exposes every symbol the
# GPT-QModel JIT kernels need (torch::stable::Tensor, mutable_data_ptr,
# header-only array refs and the CUDA stream/device shims). A binary built
# against this floor is forward-compatible with every newer torch release, so
# one cached artifact replaces a per-torch-version rebuild.
_TORCH_STABLE_ABI_TARGET = (2, 10)


def torch_stable_compat_include_path() -> str:
    """Return the directory that contains ``torch_stable_compat.h``."""

    return str(Path(__file__).resolve().parents[2] / "gptqmodel_ext")


def _cuda_cache_relevant_flags(flags: Sequence[str]) -> list[str]:
    """Drop NVCC scheduling knobs that cannot change generated device code."""

    relevant: list[str] = []
    skip_value = False
    for flag in flags:
        if skip_value:
            skip_value = False
            continue
        if flag in _CUDA_BUILD_SCHEDULING_FLAGS_WITH_VALUE:
            skip_value = True
            continue
        if flag.startswith(_CUDA_BUILD_SCHEDULING_FLAG_PREFIXES):
            continue
        relevant.append(flag)
    return relevant


def _log_cache_clear_callsite(*, reason: str, target_path: str | Path) -> None:
    stack_text = "".join(traceback.format_stack(limit=32))
    log.warning(
        "[jit-cache-clear] reason=%s pid=%s path=%s\ncallstack:\n%s",
        reason,
        os.getpid(),
        target_path,
        stack_text,
    )


def _nvcc_path() -> Optional[str]:
    # Prefer the CUDA toolkit that PyTorch will use for compilation.
    if CUDA_HOME:
        candidate = os.path.join(CUDA_HOME, "bin", "nvcc")
        if os.path.isfile(candidate):
            return candidate
    path = shutil.which("nvcc")
    if path:
        return path
    for env in ("CUDA_HOME", "CUDAHOME"):
        home = os.environ.get(env)
        if home:
            candidate = os.path.join(home, "bin", "nvcc")
            if os.path.isfile(candidate):
                return candidate
    candidate = "/usr/local/cuda/bin/nvcc"
    if os.path.isfile(candidate):
        return candidate
    return None


def cuda_toolkit_available() -> bool:
    """Whether a CUDA toolkit ``nvcc`` is resolvable for a JIT build.

    Mirrors the resolution the extension builder uses (``CUDA_HOME``, then
    ``PATH``, then the conventional install location), so callers can gate on
    the same toolkit the library will actually compile with instead of a
    stricter ``PATH``-only probe.
    """

    return _nvcc_path() is not None


def _nvcc_text(*args: str) -> str:
    nvcc_path = _nvcc_path()
    if not nvcc_path:
        return ""

    try:
        result = subprocess.run(
            [nvcc_path, *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""

    return ((result.stdout or "") + "\n" + (result.stderr or "")).strip()


def _nvcc_version() -> tuple[int, int]:
    global _NVCC_VERSION_CACHE

    with _NVCC_VERSION_LOCK:
        if _NVCC_VERSION_CACHE is not None:
            return _NVCC_VERSION_CACHE

        version_text = _nvcc_text("--version")
        match = _NVCC_RELEASE_PATTERN.search(version_text)
        if match:
            _NVCC_VERSION_CACHE = (int(match.group(1)), int(match.group(2)))
        else:
            _NVCC_VERSION_CACHE = (0, 0)
        return _NVCC_VERSION_CACHE


def nvcc_version_at_least(major: int, minor: int) -> bool:
    return _nvcc_version() >= (major, minor)


def is_nvcc_compatible() -> bool:
    """Return whether nvcc is new enough for required JIT kernel flags."""

    return nvcc_version_at_least(12, 8)


def _format_compile_duration_seconds(seconds: float) -> str:
    """Format one duration compactly for user-facing compile progress text."""

    seconds_value = max(0.0, float(seconds))
    if seconds_value < 10.0:
        return f"{seconds_value:.1f}s"
    return f"{seconds_value:.0f}s"


def _compile_progress_ratio(elapsed_seconds: float, baseline_seconds: float) -> float:
    """Map elapsed compile time onto a progress ratio that never reaches 100% early."""

    baseline = max(float(baseline_seconds), 0.0)
    elapsed = max(float(elapsed_seconds), 0.0)
    if baseline <= 0.0 or elapsed <= 0.0:
        return 0.0
    if elapsed <= baseline:
        return min(0.95 * (elapsed / baseline), 0.95)

    overrun = elapsed - baseline
    tail_ratio = 1.0 - math.exp(-overrun / max(baseline, 1.0))
    return min(0.95 + (0.04 * tail_ratio), 0.99)


def _compile_progress_step(
    elapsed_seconds: float,
    baseline_seconds: float,
    *,
    total_steps: int = _COMPILE_PROGRESS_TOTAL_STEPS,
) -> int:
    """Convert one elapsed/baseline pair into a bounded manual progress step."""

    if total_steps <= 1:
        return 0
    ratio = _compile_progress_ratio(elapsed_seconds, baseline_seconds)
    return max(0, min(total_steps - 1, int(math.floor(ratio * (total_steps - 1)))))


def _compile_progress_subtitle(elapsed_seconds: float, baseline_seconds: float) -> str:
    """Describe compile elapsed time against the recorded reference baseline."""

    elapsed = max(float(elapsed_seconds), 0.0)
    baseline = max(float(baseline_seconds), 0.0)
    if baseline <= 0.0:
        return f"elapsed {_format_compile_duration_seconds(elapsed)}"
    if elapsed <= baseline:
        return (
            f"elapsed {_format_compile_duration_seconds(elapsed)} / "
            f"estimated ~{_format_compile_duration_seconds(baseline)}"
        )
    return (
        f"elapsed {_format_compile_duration_seconds(elapsed)} / "
        f"estimated ~{_format_compile_duration_seconds(baseline)} "
        f"(+{_format_compile_duration_seconds(elapsed - baseline)})"
    )


def _compile_baseline_summary(elapsed_seconds: float, baseline_seconds: Optional[float]) -> str:
    """Format a concise compile-vs-baseline summary for durable log lines."""

    elapsed = _format_compile_duration_seconds(elapsed_seconds)
    if baseline_seconds is None or baseline_seconds <= 0:
        return f"in {elapsed}"

    baseline = _format_compile_duration_seconds(baseline_seconds)
    delta = elapsed_seconds - baseline_seconds
    delta_text = _format_compile_duration_seconds(abs(delta))
    if abs(delta) < 0.05:
        return f"in {elapsed} (estimated ~{baseline})"
    sign = "+" if delta >= 0 else "-"
    return f"in {elapsed} (estimated ~{baseline}, {sign}{delta_text})"


class _CompileProgressDisplay:
    """Render either a baseline-backed progress bar or a fallback spinner."""

    def __init__(
        self,
        *,
        logger,
        title: str,
        baseline_seconds: Optional[float],
    ) -> None:
        self._logger = logger
        self._title = title
        self._baseline_seconds = (
            None if baseline_seconds is None or baseline_seconds <= 0 else float(baseline_seconds)
        )
        self._started = time.perf_counter()
        self._stop_event: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None
        self._progress = None
        self._spinner = None
        self._render_lock = threading.Lock()
        self._closed = False

        if self._baseline_seconds is None:
            self._spinner = logger.spinner(title=title, interval=_COMPILE_PROGRESS_INTERVAL_SECONDS)
            return

        progress = logger.pb(range(_COMPILE_PROGRESS_TOTAL_STEPS)).manual().set(show_left_steps=False)
        progress.title(title)
        progress.subtitle(_compile_progress_subtitle(0.0, self._baseline_seconds))
        progress.draw(force=True)
        self._progress = progress
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._refresh_loop,
            name=f"jit-compile-progress-{title}",
            daemon=True,
        )
        self._thread.start()

    def elapsed_seconds(self) -> float:
        return max(0.0, time.perf_counter() - self._started)

    def _refresh_loop(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.wait(_COMPILE_PROGRESS_INTERVAL_SECONDS):
            self._draw_current(force=False)

    def _draw_current(self, *, force: bool) -> None:
        if self._progress is None or self._baseline_seconds is None:
            return
        if self._closed:
            return
        with self._render_lock:
            if self._closed:
                return
            elapsed = self.elapsed_seconds()
            self._progress.current_iter_step = _compile_progress_step(elapsed, self._baseline_seconds)
            self._progress.subtitle(_compile_progress_subtitle(elapsed, self._baseline_seconds))
            self._progress.draw(force=force)

    def close(self, *, succeeded: bool, elapsed_seconds: Optional[float] = None) -> None:
        elapsed = self.elapsed_seconds() if elapsed_seconds is None else max(0.0, float(elapsed_seconds))
        if self._spinner is not None:
            self._spinner.close()
            return
        if self._stop_event is not None:
            self._stop_event.set()
        if self._progress is None or self._baseline_seconds is None:
            return
        # Completion is driven by the actual build result and elapsed time, not
        # by the estimated baseline. A faster-than-expected compile should exit
        # immediately and force the bar to its final state.
        self._closed = True
        with self._render_lock:
            self._progress.current_iter_step = (
                _COMPILE_PROGRESS_TOTAL_STEPS if succeeded else _compile_progress_step(elapsed, self._baseline_seconds)
            )
            self._progress.subtitle(_compile_progress_subtitle(elapsed, self._baseline_seconds))
            self._progress.draw(force=True)
            self._progress.close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.05)


def default_torch_ops_build_root(subdir: str) -> Path:
    """Return the default on-disk cache root for torch.ops JIT extensions."""

    override_root = os.getenv(_TORCH_OPS_BUILD_ROOT_ENV)
    if override_root:
        return Path(override_root).expanduser() / subdir
    return gptqmodel_cache_dir() / "torch_extensions" / subdir


def _source_checkout_root() -> Path:
    """Root of the checkout whose tracked sources must never be hipified in place."""

    return Path(__file__).resolve().parents[2]


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _replace_staged_tree(source_root: Path, target_root: Path) -> None:
    """Replace *target_root* with an exact copy of *source_root*.

    A merge copy (``dirs_exist_ok=True``) refreshes files that still exist but
    never removes files deleted from the authoritative tree. A deleted header
    therefore stayed visible to the staged compiler and its obsolete contents
    stayed in the cache fingerprint. Build the copy aside and swap it in so the
    staged generation is exactly the current source tree.
    """

    target_root.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=f".{target_root.name}.tmp-", dir=target_root.parent))
    try:
        shutil.copytree(source_root, temp_root, dirs_exist_ok=True)
        shutil.rmtree(target_root, ignore_errors=True)
        os.replace(temp_root, target_root)
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def _torch_ops_file_lock_timeout_seconds() -> float:
    """Resolve how long one process waits on another's in-flight JIT build."""

    raw_timeout = os.getenv(_TORCH_OPS_FILE_LOCK_TIMEOUT_ENV)
    if raw_timeout is None:
        return _TORCH_OPS_FILE_LOCK_TIMEOUT_DEFAULT_SECONDS
    try:
        return max(0.0, float(raw_timeout))
    except ValueError:
        return _TORCH_OPS_FILE_LOCK_TIMEOUT_DEFAULT_SECONDS


@contextmanager
def _flock_build_lock(lock_fd: int, timeout_seconds: float):
    """Hold an exclusive `flock` on an already-open build-lock descriptor."""

    acquired = False
    try:
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(_TORCH_OPS_FILE_LOCK_POLL_SECONDS)
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:  # pragma: no cover - closing the fd still releases the lock
                pass
        os.close(lock_fd)


def _cross_process_build_lock(
    lock_path: Path,
    *,
    timeout_seconds: float,
    display_name: str = "JIT extension",
    cache_root: Path | None = None,
):
    """Return a context manager that serializes on-disk JIT cache mutation.

    The process-local `_TORCH_OPS_JIT_LOCK` cannot see other interpreters, so
    two independent processes sharing one cache directory can race the same
    build. This holds an exclusive `flock` on `lock_path` instead. The lock
    belongs to this process's open file descriptor, so the kernel releases it
    automatically when the holder exits or is killed — a dead process can
    never leave the cache permanently locked.

    The lock file is opened eagerly, before the caller enters the context, so
    an unwritable cache fails with an actionable `JitCacheWriteError` instead
    of a bare `OSError`. The returned context manager yields True when the
    lock was acquired within `timeout_seconds`, else False so the caller can
    degrade loudly instead of blocking forever. Hosts without `fcntl` keep
    the existing process-local-only behavior and yield True.
    """

    if fcntl is None:
        return nullcontext(True)

    writable_root = cache_root if cache_root is not None else lock_path.parent
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    except OSError as exc:
        raise JitCacheWriteError(
            f"{display_name}: the JIT kernel cache `{writable_root}` is not writable, so the "
            f"cross-process build lock `{lock_path}` cannot be created: {exc}. "
            f"Pre-build the kernels while the cache is writable (for example "
            f"`python -c \"from gptqmodel import extension; extension.load('all')\"`), "
            f"point `{_TORCH_OPS_BUILD_ROOT_ENV}` at a writable directory, or make the cache writable."
        ) from exc
    # The descriptor's ownership transfers to `_flock_build_lock`, whose
    # `finally` closes it on every path (acquired, timed out, or raised).
    # Opening eagerly here is what turns an unwritable cache into the
    # actionable `JitCacheWriteError` above instead of a later bare `OSError`.
    return _flock_build_lock(lock_fd, timeout_seconds)


def _dedupe_path_strings(paths: Sequence[str]) -> list[str]:
    """Normalize and deduplicate include/library path strings while preserving order."""

    deduped: list[str] = []
    seen: set[str] = set()
    for raw_path in paths:
        normalized = str(Path(raw_path).expanduser())
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


# Directory that contains the ``gptqmodel`` package.  In editable installs this
# is the repository root; in wheel installs it is the site-packages root.
# Fingerprint paths below this root are emitted as relative POSIX strings so the
# cache key does not depend on checkout location or unrelated sibling files.
_FINGERPRINT_ROOT = Path(__file__).resolve().parents[2]


def _fingerprint_path_key(path: Path) -> str:
    """Return a stable, location-independent key for *path*.

    Paths inside the package/project root are returned relative to that root so
    the cache key is not tied to where the repository is cloned or installed.
    Paths outside the project root (system CUDA headers, third-party wheels,
    etc.) are kept absolute because they are toolchain/dependency inputs.
    """

    normalized = path.expanduser().resolve(strict=False)
    try:
        relative = normalized.relative_to(_FINGERPRINT_ROOT)
    except ValueError:
        return str(normalized)
    return relative.as_posix()


@lru_cache(maxsize=None)
def _system_include_roots() -> tuple[Path, ...]:
    """Return system/dependency include directories used by the toolchain.

    These roots identify headers (e.g. ``torch/``, ``ATen/``, ``c10/``,
    ``Python.h``, ``cuda*.h``) whose contents are captured by the ABI/toolchain
    portion of the cache key rather than by hashing the header files directly.
    """

    roots: list[Path] = []
    try:
        from torch.utils.cpp_extension import include_paths as _torch_include_paths

        roots.extend(Path(p).expanduser().resolve(strict=False) for p in _torch_include_paths())
    except Exception as exc:
        log.debug("Torch include roots unavailable; continuing without them: %s", exc, exc_info=True)
    try:
        import sysconfig

        roots.append(Path(sysconfig.get_paths()["include"]).expanduser().resolve(strict=False))
    except Exception as exc:
        log.debug("Python include root unavailable; continuing without it: %s", exc, exc_info=True)
    try:
        roots.extend(Path(p).expanduser().resolve(strict=False) for p in detected_local_cuda_include_paths())
    except Exception as exc:
        log.debug("Local CUDA include roots unavailable; continuing without them: %s", exc, exc_info=True)
    try:
        roots.extend(Path(p).expanduser().resolve(strict=False) for p in detected_cuda_wheel_include_paths())
    except Exception as exc:
        log.debug("CUDA wheel include roots unavailable; continuing without them: %s", exc, exc_info=True)

    seen: set[Path] = set()
    deduped: list[Path] = []
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        deduped.append(root)
    return tuple(deduped)


def _is_system_or_dependency_header(include_name: str) -> bool:
    """Return True if *include_name* names a system/dependency header.

    The check is conservative: only headers that actually exist under a known
    system include directory (torch, Python, CUDA, etc.) are skipped. This lets
    legitimate local angle-bracket headers (e.g. ``<wrapper.h>`` under an
    extension-specific include root) still be hashed while preventing files
    dropped by unrelated kernels (e.g. ``gptqmodel_ext/torch/all.h``) from
    leaking into an extension's cache key.
    """

    for root in _system_include_roots():
        if (root / include_name).is_file():
            return True
    return False


def detected_cuda_wheel_include_paths() -> list[str]:
    """Discover CUDA developer headers shipped via NVIDIA Python wheels.

    NVIDIA wheel headers are for `nvcc` only. A ROCm host can still have the
    `nvidia` namespace packages installed (for example through a
    `torchao`/`vllm` dependency), but adding those `vector_types.h` and
    `cuda_runtime.h` copies to a hipcc command line makes HIP and CUDA type
    aliases (``uint1``, ``int2``, ...) collide. Never offer them on ROCm.
    """

    if IS_ROCM:
        return []

    try:
        import nvidia  # type: ignore
    except Exception:
        return []

    include_paths: list[str] = []
    for base_text in getattr(nvidia, "__path__", []):
        base_path = Path(base_text)
        candidate_paths = list(base_path.glob("cu*/include"))
        candidate_paths.extend(base_path.glob("*/include"))
        for candidate in sorted(candidate_paths):
            if candidate.is_dir():
                include_paths.append(str(candidate))
    return _dedupe_path_strings(include_paths)


def detected_cuda_wheel_library_paths() -> list[str]:
    """Discover CUDA runtime libraries shipped via NVIDIA Python wheels.

    CUDA 13 moved the math libraries out of the toolkit into per-component
    wheels (``nvidia/cu13/lib/libcublas.so.13``). A host that installs CUDA
    that way has the library but not the unversioned ``libcublas.so``
    development symlink, so ``-lcublas`` fails to link even though the kernel
    is buildable.
    """

    if IS_ROCM:
        return []

    try:
        import nvidia  # type: ignore
    except Exception:
        return []

    library_paths: list[str] = []
    for base_text in getattr(nvidia, "__path__", []):
        base_path = Path(base_text)
        candidate_paths = list(base_path.glob("cu*/lib"))
        candidate_paths.extend(base_path.glob("*/lib"))
        for candidate in sorted(candidate_paths):
            if candidate.is_dir():
                library_paths.append(str(candidate))
    return _dedupe_path_strings(library_paths)


def resolve_cuda_library(name: str) -> Optional[str]:
    """Absolute path of a CUDA math library, or ``None`` when it is not found.

    ``-l<name>`` only links when the development symlink (``libcublas.so``)
    exists. Prefer the toolkit copy when it is complete, then the NVIDIA wheel
    copy, and accept the versioned ``lib<name>.so.<major>`` when that is all
    the host installed.
    """

    search_roots: list[Path] = []
    if CUDA_HOME:
        search_roots.extend(
            [Path(CUDA_HOME) / "lib64", Path(CUDA_HOME) / "lib"]
        )
    search_roots.extend(Path(path) for path in detected_cuda_wheel_library_paths())

    for root in search_roots:
        candidate = root / f"lib{name}.so"
        if candidate.is_file():
            return str(candidate)
    for root in search_roots:
        for candidate in sorted(root.glob(f"lib{name}.so.*")):
            if candidate.is_file():
                return str(candidate)
    return None


def _resolve_local_include_path(
    include_name: str,
    *,
    including_path: Path,
    include_search_roots: Sequence[Path],
) -> Optional[Path]:
    """Resolve one quoted local include against the current file and explicit include roots."""

    include_path = Path(include_name).expanduser()
    if include_path.is_absolute():
        resolved = include_path.resolve(strict=False)
        return resolved if resolved.exists() else None

    search_roots = [including_path.parent, *include_search_roots]
    for root in search_roots:
        candidate = (root / include_path).resolve(strict=False)
        if candidate.exists():
            return candidate
    return None


def detected_local_cuda_include_paths() -> list[str]:
    """Discover CUDA developer headers from the active local CUDA toolkit."""

    include_paths: list[str] = []

    if CUDA_HOME:
        candidate = Path(CUDA_HOME).expanduser() / "include"
        if candidate.is_dir():
            include_paths.append(str(candidate))

    cuda_path = os.getenv("CUDA_PATH")
    if cuda_path:
        candidate = Path(cuda_path).expanduser() / "include"
        if candidate.is_dir():
            include_paths.append(str(candidate))

    return _dedupe_path_strings(include_paths)


_ROCM_TOOLKIT_ROOT_ENV_VARS = ("ROCM_PATH", "HIP_PATH", "ROCM_HOME")
_ROCM_DEFAULT_ROOT = Path("/opt/rocm")
_ROCM_DEVICE_BITCODE = Path("lib") / "llvm" / "amdgcn" / "bitcode"


def _rocm_toolkit_version_names() -> tuple[str, ...]:
    """Return the directory names a version-matched full SDK may use.

    TheRock installs full core SDKs as ``/opt/rocm/core-<major>.<minor>`` while
    ``torch.version.rocm`` reports the full ``<major>.<minor>.<patch>`` version.
    """

    version = getattr(torch.version, "rocm", None)
    if not version:
        return ()
    parts = str(version).split(".")
    names = [f"core-{version}"]
    if len(parts) >= 2:
        names.append(f"core-{parts[0]}.{parts[1]}")
    names.append(f"core-{parts[0]}")
    return tuple(dict.fromkeys(names))


def _rocm_core_root_sort_key(root: Path) -> tuple[int, ...]:
    """Return a numeric sort key for a ``/opt/rocm/core-<version>`` directory."""

    suffix = root.name[len("core-"):] if root.name.startswith("core-") else root.name
    key: list[int] = []
    for token in suffix.replace("-", ".").split("."):
        key.append(int(token) if token.isdigit() else -1)
    return tuple(key)


def _rocm_core_roots() -> list[Path]:
    """Return full ROCm SDK roots installed as ``/opt/rocm/core-<version>``.

    TheRock keeps the pip runtime ``_rocm_sdk_core`` sparse (HIP headers only)
    and installs the matching development headers, unversioned libraries and
    device bitcode in a versioned ``core-*`` directory. Prefer the version torch
    was built against, then the newest available version.
    """

    try:
        candidates = [entry for entry in _ROCM_DEFAULT_ROOT.glob("core-*") if entry.is_dir()]
    except OSError:  # pragma: no cover - unreadable /opt/rocm
        return []

    ordered = sorted(candidates, key=_rocm_core_root_sort_key, reverse=True)
    preferred: list[Path] = []
    for name in _rocm_toolkit_version_names():
        candidate = _ROCM_DEFAULT_ROOT / name
        if candidate in ordered:
            preferred.append(candidate)
    return [*preferred, *(root for root in ordered if root not in preferred)]


def _rocm_sdk_devel_roots() -> list[Path]:
    """Return the TheRock pip ROCm SDK devel tree when it is expanded.

    The pip ROCm SDK layout keeps ``_rocm_sdk_core`` (what PyTorch reports as
    ``ROCM_HOME``) and ``_rocm_sdk_devel`` side by side in site-packages. The
    devel wheel stores its headers in an archive that ``rocm-sdk init`` expands
    in place; until that happens the tree has no ``include`` directory.
    """

    try:
        from torch.utils import cpp_extension as _cpp_extension
    except Exception:  # pragma: no cover - torch is always importable here
        return []

    rocm_home = getattr(_cpp_extension, "ROCM_HOME", None)
    if not rocm_home:
        return []

    parent = Path(rocm_home).expanduser().parent
    return [
        candidate
        for candidate in (parent / "_rocm_sdk_devel", parent / "rocm_sdk_devel")
        if candidate.is_dir()
    ]


def _rocm_development_roots() -> list[Path]:
    """Return ROCm development roots in resolution order.

    Prefer the version-matched pip devel tree, then explicit toolkit
    environment variables, then a versioned ``/opt/rocm/core-*`` SDK, then the
    legacy install roots. Each consumer below filters this list for the artifact
    it needs, so a sparse runtime root is skipped instead of selected.
    """

    roots: list[Path] = []
    roots.extend(_rocm_sdk_devel_roots())
    for env_name in _ROCM_TOOLKIT_ROOT_ENV_VARS:
        value = os.getenv(env_name)
        if value:
            roots.append(Path(value).expanduser())
    roots.extend(_rocm_core_roots())
    roots.extend((_ROCM_DEFAULT_ROOT, Path("/usr")))

    deduped: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        normalized = str(root)
        if normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(root)
    return deduped


def _rocm_include_roots() -> list[Path]:
    """Return roots that provide the ROCm template libraries torch needs."""

    return [
        root
        for root in _rocm_development_roots()
        if (root / "include" / "thrust" / "complex.h").is_file()
    ]


def _rocm_toolkit_root() -> Path | None:
    """Return the first root with both template headers and ``libamdhip64.so``.

    Include and link flags must come from the same tree. A legacy ``/opt/rocm``
    install can carry the unversioned library without the thrust/hipsparse
    headers, so resolving each artifact independently would pair a newer
    ``core-*`` include tree with an older library.
    """

    include_roots = set(_rocm_include_roots())
    for root in _rocm_library_roots():
        if root in include_roots:
            return root
    return None


def detected_rocm_include_paths() -> list[str]:
    """Discover ROCm template-library headers (thrust/rocprim) for HIP builds.

    The pip-packaged ROCm SDK that PyTorch reports as ``ROCM_HOME`` ships the
    HIP runtime headers but not the thrust/rocprim template libraries that some
    kernel sources pull in through torch headers (``thrust/complex.h``). Prefer
    the version-matched pip devel tree, then the standard environment
    variables, then a versioned ``/opt/rocm/core-*`` SDK and the legacy install
    roots. The chosen tree must also provide ``libamdhip64.so`` so include and
    link flags cannot come from two different ROCm versions; only when no such
    tree exists does the first header-only root apply.
    """

    root = _rocm_toolkit_root()
    if root is not None:
        return [str(root / "include")]
    include_roots = _rocm_include_roots()
    if not include_roots:
        return []
    return [str(include_roots[0] / "include")]


def _detected_local_cuda_has_required_headers(required_header_names: Sequence[str]) -> bool:
    """Return whether the detected local CUDA toolkit exposes every required header."""

    local_cuda_include_paths = detected_local_cuda_include_paths()
    if not local_cuda_include_paths:
        return False
    return all(
        any((Path(include_path) / header_name).is_file() for include_path in local_cuda_include_paths)
        for header_name in required_header_names
    )


def cuda_include_paths_with_fallback(
    include_paths: Sequence[str],
    *,
    required_header_names: Sequence[str] = (),
) -> list[str]:
    """Append NVIDIA wheel headers when the local CUDA toolkit is absent or incomplete.

    The fallback exists for `nvcc` builds that have no local CUDA toolkit. On
    ROCm the only valid headers are the HIP/torch ones, so NVIDIA wheel headers
    are never appended; mixing them breaks hipcc with conflicting CUDA/HIP
    vector types.
    """

    resolved_include_paths = _dedupe_path_strings(include_paths)
    if not IS_ROCM and not _detected_local_cuda_has_required_headers(required_header_names):
        resolved_include_paths.extend(detected_cuda_wheel_include_paths())
    return _dedupe_path_strings(resolved_include_paths)


def rocm_supplemental_include_cflags() -> list[str]:
    """Return ``-I`` flags for ROCm headers that torch's default include set misses.

    Torch reports the pip ROCm SDK as ``ROCM_HOME``; that layout ships the HIP
    runtime headers but not the thrust/rocprim template libraries that some
    kernel sources pull in through torch headers (``thrust/complex.h``). These
    directories must be passed as compiler flags rather than through
    ``extra_include_paths``: torch hipifies every file below an extra include
    path outside ``ROCM_HOME``, which would copy and rewrite the whole ROCm
    header tree on every JIT build.
    """

    if not IS_ROCM:
        return []
    return [f"-I{include_path}" for include_path in detected_rocm_include_paths()]


def _rocm_library_roots() -> list[Path]:
    """Return ROCm roots that carry the unversioned ``libamdhip64.so`` symlink."""

    return [
        root
        for root in _rocm_development_roots()
        if (root / "lib" / "libamdhip64.so").is_file()
    ]


def rocm_supplemental_ldflags() -> list[str]:
    """Return ``-L`` flags for ROCm development libraries missing from ``ROCM_HOME``.

    Torch adds ``-lamdhip64`` to every HIP JIT extension, but the pip ROCm
    runtime package behind ``ROCM_HOME`` only ships ``libamdhip64.so.7``, so the
    link fails with ``cannot find -lamdhip64`` unless a version-matched devel
    tree's ``lib`` directory is on the search path. Only the first matching
    tree is used so two ROCm versions cannot be mixed.
    """

    if not IS_ROCM:
        return []
    root = _rocm_toolkit_root()
    if root is None:
        return []
    return [f"-L{root / 'lib'}"]


def rocm_supplemental_device_lib_flags() -> list[str]:
    """Return the device-library flag hipcc needs for the pip ROCm SDK layout.

    TheRock's ``hipcc`` wrapper does not translate ``ROCM_PATH``/``HIP_PATH``
    into ``--rocm-path``, so clang++ falls back to its compiled-in install root
    and reports ``cannot find ROCm device library``. Pass the device bitcode
    directory explicitly. ``ROCM_HOME`` is preferred because its bitcode is
    guaranteed to match the runtime torch loaded; the toolkit root selected
    for both headers and libraries is the only fallback. An unrelated
    bitcode-only SDK must not be paired with that toolkit.
    """

    if not IS_ROCM:
        return []

    candidate_roots: list[Path] = []
    try:
        from torch.utils import cpp_extension as _cpp_extension
    except Exception:  # pragma: no cover - torch is always importable here
        _cpp_extension = None
    rocm_home = getattr(_cpp_extension, "ROCM_HOME", None) if _cpp_extension else None
    if rocm_home:
        candidate_roots.append(Path(rocm_home).expanduser())
    toolkit_root = _rocm_toolkit_root()
    if toolkit_root is not None and toolkit_root not in candidate_roots:
        candidate_roots.append(toolkit_root)

    for root in candidate_roots:
        bitcode = root / _ROCM_DEVICE_BITCODE
        if (bitcode / "hip.bc").is_file():
            return [f"--rocm-device-lib-path={bitcode}"]
    return []


_CUDA_ARCH_TOKEN_RE = pcre.compile(r"^(?P<major>\d+)\.(?P<minor>\d+)(?:\+PTX)?$")
_CUDA_ARCH_FLAG_TOKEN_RE = pcre.compile(
    r"^(?P<major>\d+)\.(?P<minor>\d+)(?P<suffix>a?)(?P<ptx>\+PTX)?$"
)


def _supported_cuda_arch_pairs() -> list[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for arch in getattr(torch.cuda, "get_arch_list", lambda: [])():
        if not isinstance(arch, str) or not arch.startswith("sm_"):
            continue
        sm = arch.split("_", 1)[1].rstrip("af")
        if not sm.isdigit() or len(sm) < 2:
            continue
        pairs.add((int(sm[:-1]), int(sm[-1])))
    return sorted(pairs)


def _clamp_visible_cuda_capability(capability: tuple[int, int]) -> tuple[int, int]:
    supported = _supported_cuda_arch_pairs()
    if not supported:
        return capability
    return min(max(supported), capability)


def _visible_cuda_arch_tokens() -> list[str]:
    if not torch.cuda.is_available():
        return []

    tokens: list[str] = []
    seen: set[str] = set()
    for device_index in range(torch.cuda.device_count()):
        major, minor = _clamp_visible_cuda_capability(torch.cuda.get_device_capability(device_index))
        token = f"{major}.{minor}"
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def _merge_cuda_arch_override_with_visible_caps(raw_override: str) -> str:
    requested_tokens: list[str] = []
    requested_bases: set[str] = set()
    for token in pcre.split(r"[;\s,]+", raw_override.strip()):
        if not token:
            continue
        requested_tokens.append(token)
        match = _CUDA_ARCH_TOKEN_RE.match(token)
        if match:
            requested_bases.add(f"{int(match.group('major'))}.{int(match.group('minor'))}")

    for token in _visible_cuda_arch_tokens():
        if token not in requested_bases:
            requested_tokens.append(token)
            requested_bases.add(token)

    return ";".join(requested_tokens)


def _cuda_arch_flags_for_list(arch_list: str) -> list[str]:
    """Translate a ``TORCH_CUDA_ARCH_LIST`` string into explicit NVCC flags."""

    flags: list[str] = []
    seen: set[str] = set()
    for token in pcre.split(r"[;\s,]+", arch_list.strip()):
        if not token or token == "native":
            continue
        match = _CUDA_ARCH_FLAG_TOKEN_RE.match(token)
        if not match:
            continue
        sm = f"{int(match.group('major'))}{int(match.group('minor'))}{match.group('suffix')}"
        gencode = f"-gencode=arch=compute_{sm},code=sm_{sm}"
        if gencode not in seen:
            flags.append(gencode)
            seen.add(gencode)
        if match.group("ptx"):
            ptx = f"-gencode=arch=compute_{sm},code=compute_{sm}"
            if ptx not in seen:
                flags.append(ptx)
                seen.add(ptx)
    return flags


def _merged_cuda_arch_flags(*, merge_visible_caps: bool) -> list[str]:
    """Return explicit flags for a merged override, or ``[]`` when Torch owns it.

    Passing these flags through ``extra_cuda_cflags`` makes Torch skip its own
    ``TORCH_CUDA_ARCH_LIST`` expansion, so the build never has to mutate the
    process environment while another thread may be compiling.
    """

    override = os.getenv("TORCH_CUDA_ARCH_LIST")
    if not override or not merge_visible_caps:
        return []
    merged_override = _merge_cuda_arch_override_with_visible_caps(override)
    if merged_override == override:
        return []
    return _cuda_arch_flags_for_list(merged_override)


def _effective_cuda_arch_flags(*, merge_visible_caps: bool) -> list[str]:
    """Return the effective NVCC arch flags Torch will emit for this host."""

    override = os.getenv("TORCH_CUDA_ARCH_LIST")
    try:
        if override and merge_visible_caps:
            merged_override = _merge_cuda_arch_override_with_visible_caps(override)
            if merged_override != override:
                return _cuda_arch_flags_for_list(merged_override)
        return list(_get_cuda_arch_flags())
    except Exception:
        return []


def resolved_cuda_arch_flags() -> list[str]:
    """Return the effective NVCC arch flags Torch will emit for this host."""

    return _effective_cuda_arch_flags(merge_visible_caps=True)


def _normalize_rocm_arch_list(value: str) -> list[str]:
    """Canonicalize a ``PYTORCH_ROCM_ARCH`` value.

    Torch turns spaces into ``;`` and splits on ``;`` before emitting one
    ``--offload-arch`` per entry, so mirror that split and sort/dedupe the
    result. Target feature suffixes (``:xnack+``/``:sramecc-``) are preserved:
    torch passes them to hipcc verbatim, so they change the emitted code
    objects and must not collapse two builds onto one cache key.
    """

    targets = {
        token.strip().lower()
        for token in value.replace(" ", ";").split(";")
        if token.strip()
    }
    return sorted(targets)


def _visible_rocm_arch_list() -> list[str]:
    """Return the sorted, suffix-stripped ``gcnArchName`` of the visible devices.

    This mirrors torch's ``_get_rocm_arch_flags`` fallback when
    ``PYTORCH_ROCM_ARCH`` is unset. A host without a visible GPU, or a device
    that cannot report properties, contributes nothing instead of raising: the
    cache key must still be computable.
    """

    try:
        if not torch.cuda.is_available():
            return []
        device_count = torch.cuda.device_count()
    except Exception:
        return []

    targets: set[str] = set()
    for device_index in range(device_count):
        try:
            properties = torch.cuda.get_device_properties(device_index)
        except Exception:
            continue
        arch = normalize_arch(getattr(properties, "gcnArchName", None))
        if arch:
            targets.add(arch)
    return sorted(targets)


def _hip_cache_fingerprint_payload(hip_version: str) -> list[str]:
    """Return the HIP target payload for the JIT cache key.

    ``PYTORCH_ROCM_ARCH`` wins because torch passes it to hipcc verbatim;
    otherwise torch compiles for every visible device's ``gcnArchName``. The
    payload is sorted so device enumeration order cannot fork the cache, and it
    replaces the CUDA capability pair, which cannot tell ROCm targets apart.
    """

    payload = ["cuda_ext=1", f"hip={hip_version}"]
    override = os.getenv("PYTORCH_ROCM_ARCH")
    if override:
        targets = _normalize_rocm_arch_list(override)
    else:
        targets = _visible_rocm_arch_list()

    if targets:
        payload.append(f"rocm_arch_list={';'.join(targets)}")
    else:
        # Keep a stable marker so a key built without a target is never
        # mistaken for a key built for a real one.
        payload.append("rocm_arch_list=none")
    return payload


def torch_cxx11_abi_flag() -> int:
    """Return the ABI mode local JIT extensions must match for this torch build."""

    return int(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", 1))


def torch_cxx11_abi_define() -> str:
    """Return the compiler define that keeps local extensions ABI-compatible."""

    return f"-D_GLIBCXX_USE_CXX11_ABI={torch_cxx11_abi_flag()}"


def resolved_jit_opt_level(opt_level: str | None = "O3") -> str | None:
    """Resolve the effective JIT optimization level, honoring the global env override."""

    override = os.getenv("GPTQMODEL_NVCC_COMPILE_LEVEL")
    raw_level = override if override is not None else opt_level
    if raw_level is None:
        return None

    normalized = str(raw_level).strip()
    if not normalized:
        return None
    if normalized.startswith("-"):
        normalized = normalized[1:]
    normalized = normalized.upper()

    if normalized in {"NONE", "NOOPT", "NO_OPT", "OFF", "DISABLE", "0"}:
        return None
    if normalized in {"O0", "O1", "O2", "O3"}:
        return normalized
    raise ValueError(
        "GPTQMODEL_NVCC_COMPILE_LEVEL must be one of O0/O1/O2/O3 or NONE/NOOPT/OFF."
    )


def _jit_cxx_standard() -> str:
    """Return the C++ standard required by the installed PyTorch headers."""

    try:
        import re

        match = re.match(r"(\d+)\.(\d+)", torch.__version__)
        major, minor = int(match.group(1)), int(match.group(2)) if match else (0, 0)
        return "c++20" if (major, minor) >= (2, 14) else "c++17"
    except Exception:
        return "c++17"


_STABLE_ABI_STD_FINGERPRINT = "-std=stable-abi"


def _stable_abi_fingerprint_flags(flags: Sequence[str]) -> list[str]:
    """Fold the torch-version-dependent C++ standard out of a cache key.

    Installed headers ask for c++17 before torch 2.14 and c++20 after, but the
    standard is a compile-time choice: it does not change the stable runtime
    ABI. Folding it keeps one stable-ABI artifact valid across torch releases.
    """

    return [
        _STABLE_ABI_STD_FINGERPRINT if flag.startswith("-std=c++") else flag
        for flag in flags
    ]


def default_jit_cflags(
    *,
    opt_level: str | None = "O3",
    enable_bf16: bool = False,
    include_abi: bool = True,
) -> list[str]:
    """Return the common C++ compiler flags for torch.ops JIT extensions."""

    resolved_opt_level = resolved_jit_opt_level(opt_level)
    flags = [f"-std={_jit_cxx_standard()}"]
    if resolved_opt_level is not None:
        flags.insert(0, f"-{resolved_opt_level}")
    if enable_bf16:
        flags.append("-DENABLE_BF16")
    if include_abi:
        flags.append(torch_cxx11_abi_define())
    return flags


def default_jit_cuda_cflags(
    *,
    opt_level: str | None = "O3",
    enable_bf16: bool = False,
    include_abi: bool = True,
    include_lineinfo: bool = False,
    include_nvcc_threads: bool = True,
    include_ptxas_optimizations: bool = False,
    include_ptxas_verbosity: bool = True,
    include_fatbin_compression: bool = False,
    include_diag_suppress: bool = False,
    nvcc_threads: str | int | None = None,
) -> list[str]:
    """Return the common device-compiler flags for torch.ops JIT CUDA/ROCm extensions."""

    resolved_opt_level = resolved_jit_opt_level(opt_level)
    flags = default_jit_cflags(
        opt_level=resolved_opt_level,
        enable_bf16=enable_bf16,
        include_abi=include_abi,
    )

    if IS_ROCM:
        if include_lineinfo:
            flags.append("-gline-tables-only")
        return flags

    if include_nvcc_threads:
        resolved_nvcc_threads = str(nvcc_threads) if nvcc_threads is not None else os.getenv("NVCC_THREADS", _DEFAULT_NVCC_THREADS)
        flags.extend(["--threads", resolved_nvcc_threads])
        if resolved_opt_level is not None:
            optimization_level = (
                resolved_opt_level[1:] if resolved_opt_level.startswith("O") else resolved_opt_level
            )
            flags.append(f"--optimize={optimization_level}")
    if include_ptxas_optimizations:
        ptxas_flags = ["-v"] if include_ptxas_verbosity else []
        if resolved_opt_level is not None:
            ptxas_flags.append(f"-{resolved_opt_level}")
        ptxas_flags.append("-dlcm=ca")
        flags.extend(["-Xptxas", ",".join(ptxas_flags)])
    if include_lineinfo:
        flags.append("-lineinfo")
    if include_fatbin_compression:
        flags.extend(["-Xfatbin", "-compress-all"])
    if include_diag_suppress:
        flags.append("-diag-suppress=179,39,177")
    return flags


def jit_disable_fma_contraction_flag() -> str:
    """Return the toolchain flag that disables FMA contraction for JIT kernels.

    ``--fmad=false`` is an NVCC-only spelling; hipcc/clang uses the generic
    ``-ffp-contract=off``. Kernels that request this flag depend on the
    contraction being disabled to match the Torch reference numerics, so the
    request must translate rather than disappear on ROCm.
    """

    return "-ffp-contract=off" if IS_ROCM else "--fmad=false"


class TorchOpsJitExtension:
    """Manage one torch.ops JIT extension with shared cache and rebuild policy."""

    def __init__(
        self,
        *,
        name: str,
        namespace: str,
        required_ops: Sequence[str],
        sources: Sequence[str] | Callable[[], Sequence[str]],
        build_root_env: Optional[str],
        default_build_root: Path | str | Callable[[], Path | str],
        display_name: str,
        extra_cflags: Optional[Sequence[str] | Callable[[], Sequence[str]]] = None,
        extra_cuda_cflags: Optional[Sequence[str] | Callable[[], Sequence[str]]] = None,
        extra_include_paths: Optional[Sequence[str] | Callable[[], Sequence[str]]] = None,
        extra_ldflags: Optional[Sequence[str] | Callable[[], Sequence[str]]] = None,
        force_rebuild_env: Optional[str] = None,
        verbose_env: Optional[str] = None,
        requires_cuda: bool = False,
        with_cuda: bool | None = None,
        merge_visible_cuda_arch_override: bool = True,
        build_env_scope: Optional[Callable[[], AbstractContextManager]] = None,
        binary_names: Optional[Sequence[str]] = None,
        python_abi_dependent: bool | None = None,
        torch_stable_abi_target: tuple[int, int] | None = None,
        prebuilt_library_env: Optional[str] = None,
        stage_hip_sources: bool = True,
    ) -> None:
        self.name = name
        self.namespace = namespace
        self.required_ops = tuple(required_ops)
        self.sources = sources
        self.build_root_env = build_root_env
        self.default_build_root = default_build_root
        self.display_name = display_name
        self.extra_cflags = extra_cflags
        self.extra_cuda_cflags = extra_cuda_cflags
        self.extra_include_paths = extra_include_paths
        self.extra_ldflags = extra_ldflags
        self.force_rebuild_env = force_rebuild_env
        self.verbose_env = verbose_env
        self.requires_cuda = bool(requires_cuda)
        # `None` keeps torch's own inference (any `.cu` source enables CUDA).
        # A host-only `.cpp` that includes CUDA headers must set this so torch
        # adds the CUDA include paths and links the CUDA runtime libraries.
        self.with_cuda = with_cuda
        self.merge_visible_cuda_arch_override = bool(merge_visible_cuda_arch_override)
        # Optional process-environment scope installed only around the
        # torch cpp_extension.load() call, so an extension can pass build
        # overrides without leaking them to other JIT extensions.
        self.build_env_scope = build_env_scope
        self.binary_names = tuple(binary_names or (name,))
        self.python_abi_dependent = python_abi_dependent
        self.torch_stable_abi_target = tuple(torch_stable_abi_target) if torch_stable_abi_target else None
        self.prebuilt_library_env = prebuilt_library_env
        # torch's HIP loader hipifies out-of-tree sources next to the
        # originals, which mutates (or fails on) a read-only install. Staging
        # is the default for every HIP build; a caller may only opt out when
        # the sources live outside the checkout (see ``_stage_hip_sources``).
        self.stage_hip_sources = bool(stage_hip_sources)
        self.compile_baseline_seconds = get_jit_compile_baseline_seconds(name)
        self._load_attempted = False
        self._load_result = False
        self._last_error = ""
        self._loaded_prebuilt_library: Optional[Path] = None
        self._namespace_cache: Optional[object] = None
        self._op_cache: dict[str, object] = {}
        self._source_abi_detection_cache: dict[
            tuple[tuple[tuple[str, str], ...], tuple[str, ...]],
            tuple[bool, bool, tuple[str, ...]],
        ] = {}
        self._lock = self._get_shared_lock()

    @classmethod
    def _get_shared_lock(cls) -> threading.Lock:
        """Reuse the single process-local lock for every JIT extension."""
        return _TORCH_OPS_JIT_LOCK

    def _resolve_path(self, value: Path | str | Callable[[], Path | str]) -> Path:
        resolved = value() if callable(value) else value
        return Path(resolved).expanduser()

    def _resolve_sequence(
        self,
        value: Optional[Sequence[str] | Callable[[], Sequence[str]]],
    ) -> list[str]:
        if value is None:
            return []
        resolved = value() if callable(value) else value
        return [str(item) for item in resolved]

    def _resolved_extra_include_paths(self) -> list[str]:
        """Resolve explicit include paths and append CUDA wheel headers when needed."""

        include_paths = self._resolve_sequence(self.extra_include_paths)
        if not self.requires_cuda:
            return _dedupe_path_strings(include_paths)
        return cuda_include_paths_with_fallback(include_paths)

    def _staging_root(self) -> Path:
        """Writable directory that receives a copy of the HIP kernel sources.

        The path is shared by every fingerprint of this extension, so it is
        written only while holding the cross-process build lock (see
        ``_stage_hip_sources``).
        """

        return self.base_build_root() / "_src"

    def _stage_hip_sources(
        self,
        sources: Sequence[str],
        include_paths: Sequence[str],
    ) -> tuple[list[str], list[str]]:
        """Copy the source tree into the build cache before hipification.

        torch's ROCm loader writes ``<name>_hip.{hip,cpp}`` next to each source
        it hipifies. Passing checkout paths directly therefore mutates the
        shipped ``gptqmodel_ext`` tree -- hipify also rewrites ``cuda`` to
        ``hip`` in output paths, so a CUDA-only kernel can overwrite a tracked
        hand-written ``*.hip`` source -- and fails when site-packages is
        read-only. Every HIP build stages by default; a caller may only opt out
        when none of its sources or include roots live inside the checkout,
        because hipifying those in place is always a source-tree mutation.

        The staged tree keeps every generated file under the writable cache and
        preserves the relative layout so local ``#include`` directives and the
        caller's include paths keep resolving. Include roots inside the
        checkout but outside the staged source root (for example Machete's
        ``gptqmodel_ext`` headers) are staged too, because hipify rewrites
        every header under its include roots.

        The staged tree is replaced with an exact copy of the authoritative
        tree, never merged into it, so a deleted header disappears from the
        staged generation. Callers must run this only while holding the
        cross-process build lock: another process sharing the cache must not
        overwrite ``_src`` while a build is compiling it.
        """

        resolved_sources = [str(source) for source in sources]
        resolved_includes = [str(path) for path in include_paths]
        if not IS_ROCM or not resolved_sources:
            return resolved_sources, resolved_includes

        source_paths = [Path(source).expanduser().resolve(strict=False) for source in resolved_sources]
        include_paths_resolved = [Path(include).expanduser().resolve(strict=False) for include in resolved_includes]
        checkout = _source_checkout_root()
        in_checkout_sources = [path for path in source_paths if _path_is_within(path, checkout)]

        if not self.stage_hip_sources:
            unsafe = [path for path in [*source_paths, *include_paths_resolved] if _path_is_within(path, checkout)]
            if unsafe:
                raise RuntimeError(
                    f"{self.display_name}: refusing to hipify `{unsafe[0]}` in place inside the "
                    f"source checkout `{checkout}`; HIP builds must stage their sources. Remove "
                    f"`stage_hip_sources=False` or choose a build root outside the checkout."
                )
            return resolved_sources, resolved_includes

        # Sources that live outside the checkout (for example a downloaded
        # CUTLASS/Machete generated tree) are already writable and not tracked;
        # staging them would only copy an unrelated tree. Stage the tracked
        # sources, or every source when none is inside the checkout (tests and
        # third-party callers use a scratch tree).
        staging_root = self._staging_root()
        # A loader may already stage its own sources (NF12 HIP does). Staging
        # them again would copy the cache into itself.
        if all(_path_is_within(path, staging_root) for path in source_paths):
            source_root = staging_root
        else:
            staged_inputs = in_checkout_sources or source_paths
            source_root = Path(os.path.commonpath([str(path.parent) for path in staged_inputs]))
            if source_root == Path(source_root.anchor):
                raise RuntimeError(
                    f"{self.display_name}: HIP sources span unrelated filesystem roots and cannot be "
                    f"staged together; move them under one build tree."
                )
            if staging_root == source_root or _path_is_within(staging_root, source_root):
                raise RuntimeError(
                    f"{self.display_name}: the JIT build root `{staging_root}` is inside the "
                    f"source tree `{source_root}`; choose a build root outside the checkout."
                )
            _replace_staged_tree(source_root, staging_root)

        def staged(path: Path) -> Path | None:
            try:
                relative = path.relative_to(source_root)
            except ValueError:
                return None
            return staging_root / relative

        staged_sources: list[str] = []
        for path in source_paths:
            target = staged(path)
            staged_sources.append(str(target) if target is not None else str(path))

        staged_includes: list[str] = []
        for include, resolved in zip(resolved_includes, include_paths_resolved):
            target = staged(resolved) if resolved.exists() else None
            if target is not None:
                staged_includes.append(str(target))
                continue
            if resolved.exists() and _path_is_within(resolved, checkout):
                # An include root inside the checkout outside the staged source
                # root is still hipified in place; stage it under the cache.
                # The cache fingerprint hashes the authoritative tree, so this
                # exact replacement keeps the staged headers (including
                # deletions) aligned with the key that selected this build.
                external = staging_root / "_checkout" / resolved.relative_to(checkout)
                _replace_staged_tree(resolved, external)
                staged_includes.append(str(external))
                continue
            staged_includes.append(include)
        return staged_sources, _dedupe_path_strings(staged_includes)

    def _resolved_source_inputs(self) -> tuple[list[str], list[str]]:
        """Resolve sources and includes without writing a staged copy."""

        sources = self._resolve_sequence(self.sources)
        include_paths = self._resolved_extra_include_paths()
        return sources, include_paths

    def _resolved_sources_and_include_paths(self) -> tuple[list[str], list[str]]:
        """Resolve sources and includes, staging HIP sources when requested.

        This writes the shared staging directory and must therefore run while
        holding the cross-process build lock.
        """

        sources, include_paths = self._resolved_source_inputs()
        return self._stage_hip_sources(sources, include_paths)

    def _with_stable_abi_target(self, flags: Sequence[str]) -> list[str]:
        resolved = list(flags)
        if self.torch_stable_abi_target is not None:
            target_define = torch_stable_abi_target_define(*self.torch_stable_abi_target)
            if target_define not in resolved:
                resolved.append(target_define)
        return resolved

    def _resolved_extra_cflags(self) -> list[str]:
        flags = self._with_stable_abi_target(self._resolve_sequence(self.extra_cflags))
        if self.requires_cuda:
            # The stable compatibility header keys its CUDA shims off USE_CUDA;
            # only stable-ABI extensions need the define.
            if self.torch_stable_abi_target is not None and not any(
                flag == "-DUSE_CUDA" for flag in flags
            ):
                flags.append("-DUSE_CUDA")
            flags.extend(rocm_supplemental_include_cflags())
        return flags

    def _resolved_extra_cuda_cflags(self) -> list[str]:
        flags = self._with_stable_abi_target(self._resolve_sequence(self.extra_cuda_cflags))
        if self.requires_cuda:
            if self.torch_stable_abi_target is not None and not any(
                flag == "-DUSE_CUDA" for flag in flags
            ):
                flags.append("-DUSE_CUDA")
            for flag in rocm_supplemental_device_lib_flags():
                if flag not in flags:
                    flags.append(flag)
        return flags

    def _resolved_extra_ldflags(self) -> list[str]:
        flags = list(self._resolve_sequence(self.extra_ldflags))
        if self.requires_cuda:
            for flag in rocm_supplemental_ldflags():
                if flag not in flags:
                    flags.append(flag)
        return flags

    def base_build_root(self) -> Path:
        """Return the user-visible cache root before applying the loader fingerprint."""

        override = os.getenv(self.build_root_env) if self.build_root_env else None
        if override:
            return Path(override).expanduser()
        return self._resolve_path(self.default_build_root)

    def _build_lock_timeout_seconds(self) -> float:
        """Resolve the cross-process build lock wait, honoring the env override.

        Without an explicit override the wait scales with this extension's
        recorded compile baseline so a waiter never gives up on a slower host
        while the builder is still legitimately compiling.
        """

        if os.getenv(_TORCH_OPS_FILE_LOCK_TIMEOUT_ENV) is not None:
            return _torch_ops_file_lock_timeout_seconds()
        baseline_seconds = self.compile_baseline_seconds or 0.0
        return max(_TORCH_OPS_FILE_LOCK_TIMEOUT_DEFAULT_SECONDS, 5.0 * baseline_seconds)

    def _cross_process_lock_path(self) -> Path:
        """Return the flock path, kept outside the directory cache clears delete."""

        base_build_root = self.base_build_root()
        return base_build_root.parent / f"{base_build_root.name}.lock"

    def _remove_stale_torch_build_lock(self, build_root: Path) -> None:
        """Drop a leftover torch FileBaton lock file so a dead build cannot hang new ones.

        Before torch 2.14, `_jit_compile` waits on `<build_root>/lock` with no
        timeout and no owner check, so a lock file left behind by a killed
        process would otherwise block every later build in this directory
        forever. Newer torch holds a kernel-released `FileLock` on that path
        and leaves the file behind after every build; there it is inert and is
        left alone. Only safe while holding the exclusive cross-process build
        lock, which proves no live process is compiling here.
        """

        baton_path = build_root / "lock"
        if not _torch_jit_lock_is_file_baton() or not baton_path.exists():
            return
        # The baton is an empty file: the process that left it is not recorded.
        log.warning(
            "%s: removing a torch JIT build lock left by an earlier build that did not finish: path=%s",
            self.display_name,
            baton_path,
        )
        try:
            baton_path.unlink()
        except FileNotFoundError:  # pragma: no cover - already gone
            pass

    def _recorded_build_failure(self, build_root: Path) -> str | None:
        """Return the error of a recent failed build in this environment, else None."""

        marker = build_root / _BUILD_FAILURE_MARKER
        try:
            record = json.loads(marker.read_text(encoding="utf-8"))
            failed_at = float(record["failed_at"])
            environment_key = str(record["environment_key"])
            error = str(record.get("error", ""))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if environment_key != _build_environment_key():
            return None
        if not 0.0 <= time.time() - failed_at < _BUILD_FAILURE_RETRY_SECONDS:
            return None
        return error or f"{self.display_name}: an earlier torch.ops JIT build failed."

    def _record_build_failure(self, build_root: Path, error: str) -> None:
        """Remember a failed build so other processes skip the same doomed compile."""

        record = {"failed_at": time.time(), "environment_key": _build_environment_key(), "error": error}
        try:
            marker = build_root / _BUILD_FAILURE_MARKER
            staged = marker.with_name(f"{marker.name}.{os.getpid()}.tmp")
            staged.write_text(json.dumps(record), encoding="utf-8")
            os.replace(staged, marker)
        except OSError as exc:  # pragma: no cover - cache write races/permissions
            log.debug("%s: could not record JIT build failure: %s", self.display_name, exc)

    def _clear_recorded_build_failure(self, build_root: Path) -> None:
        try:
            (build_root / _BUILD_FAILURE_MARKER).unlink()
        except OSError:
            pass

    def _skip_recorded_build_failure(self, build_root: Path) -> bool:
        """Take the fallback path when this exact build already failed here recently."""

        error = self._recorded_build_failure(build_root)
        if error is None:
            return False
        self._load_attempted = True
        self._load_result = False
        self._last_error = error
        rebuild_env = self.force_rebuild_env or _GLOBAL_KERNEL_REBUILD_ENV
        setup_logger().info(
            f"{self.display_name}: torch.ops JIT build failed earlier in this environment; "
            f"using fallback path. Set `{rebuild_env}=1` to retry now."
        )
        return True

    def _invoke_torch_build(self, kwargs: dict, logger) -> None:
        """Run torch's JIT build under the `RuntimeConfig.compiler_cache` policy.

        torch >= 2.13 silently routes every compile through ccache/sccache when
        either is on PATH. sccache < 0.18 drops the `cicc`/`ptxas` steps of a
        CUDA 13.3+ nvcc compile (see `_disallowed_launcher_reason`), so
        `fatbinary` fails with `Could not open input file '<x>.cubin'` on a
        source plain nvcc compiles. The launcher only speeds up rebuilds, so
        it is not worth losing the kernel over:

        - ``None`` (default): never use sccache < 0.18 (or one whose version
          cannot be read); use any other launcher, and retry once without it
          when a build through it fails.
        - ``False``: never use the launcher.
        - ``True``: always use torch's launcher; a failure is final.
        """

        wrapper = _torch_compiler_wrapper()
        if wrapper is None:
            load(**kwargs)
            return

        policy = get_kernel_config().compiler_cache
        if policy is False:
            log.debug("%s: compiler launcher `%s` disabled by RuntimeConfig", self.display_name, wrapper)
            with _without_torch_compiler_wrapper():
                load(**kwargs)
            return
        disallowed = _disallowed_launcher_reason(wrapper) if policy is None else None
        if disallowed is not None:
            logger.info(
                f"{self.display_name}: not compiling through `{wrapper}`: {disallowed}. "
                "Set `RuntimeConfig(compiler_cache=True)` to use it anyway."
            )
            with _without_torch_compiler_wrapper():
                load(**kwargs)
            return

        try:
            load(**kwargs)
            return
        except Exception as exc:
            if policy is True:
                raise
            log.debug("%s: build through `%s` failed: %s", self.display_name, wrapper, exc, exc_info=True)
            logger.info(
                f"{self.display_name}: torch.ops JIT build through compiler launcher `{wrapper}` failed; "
                f"retrying without it. Set `RuntimeConfig(compiler_cache=False)` to skip it."
            )
        # torch records the build inputs before compiling and treats an
        # unchanged record as "already built", so the retry would skip the
        # compile and load a library that was never produced. The launcher is
        # not part of that record; forget it so the retry really builds.
        versioner_entries = getattr(
            getattr(torch.utils.cpp_extension, "JIT_EXTENSION_VERSIONER", None), "entries", None
        )
        if isinstance(versioner_entries, dict):
            versioner_entries.pop(kwargs["name"], None)
        with _without_torch_compiler_wrapper():
            load(**kwargs)

    def _source_cache_fingerprint_payload(self, source: str, include_paths: Sequence[str]) -> list[str]:
        """Hash one source file plus recursively discovered local includes."""

        payload: list[str] = []
        visited: set[Path] = set()
        include_search_roots = [Path(path).expanduser().resolve(strict=False) for path in include_paths]

        def visit(path: Path) -> None:
            normalized = path.expanduser().resolve(strict=False)
            if normalized in visited:
                return
            visited.add(normalized)
            payload.append(_fingerprint_path_key(normalized))

            if not normalized.exists():
                payload.append("missing")
                return

            try:
                source_bytes = normalized.read_bytes()
            except OSError as exc:
                payload.append(f"read_error={type(exc).__name__}")
                return

            payload.append(hashlib.sha256(source_bytes).hexdigest())

            source_text = source_bytes.decode("utf-8", errors="ignore")
            for delimiter, include_name in _SOURCE_INCLUDE_PATTERN.findall(source_text):
                if delimiter == '"':
                    included_path = _resolve_local_include_path(
                        include_name,
                        including_path=normalized,
                        include_search_roots=include_search_roots,
                    )
                    if included_path is None:
                        payload.append(f"missing_include={_fingerprint_path_key(normalized)}:{include_name}")
                        continue
                    visit(included_path)
                else:
                    # Angle-bracket headers name system/dependency headers whose
                    # contents are captured by ABI/toolchain flags. Do not hash
                    # them when they are part of the installed toolchain; only
                    # follow local angle-bracket headers that are not shadowing
                    # a system header (e.g. the synthetic ``<wrapper.h>`` in tests).
                    if _is_system_or_dependency_header(include_name):
                        continue
                    included_path = _resolve_local_include_path(
                        include_name,
                        including_path=normalized,
                        include_search_roots=include_search_roots,
                    )
                    if included_path is not None:
                        visit(included_path)

        visit(Path(source))
        return payload

    def _source_texts(self, source: str, include_paths: Sequence[str]) -> list[tuple[Path, str]]:
        """Collect source text and recursively discovered local includes."""

        texts: list[tuple[Path, str]] = []
        visited: set[Path] = set()
        include_search_roots = [Path(path).expanduser().resolve(strict=False) for path in include_paths]

        def visit(path: Path) -> None:
            normalized = path.expanduser().resolve(strict=False)
            if normalized in visited or not normalized.exists():
                return
            visited.add(normalized)
            try:
                source_text = normalized.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                return
            texts.append((normalized, source_text))
            for delimiter, include_name in _SOURCE_INCLUDE_PATTERN.findall(source_text):
                # ABI detection only needs the extension's own source graph.
                # Installed system/dependency headers are captured by the
                # ABI/toolchain flags rather than by reading their contents.
                if delimiter != '"' and _is_system_or_dependency_header(include_name):
                    continue
                included_path = _resolve_local_include_path(
                    include_name,
                    including_path=normalized,
                    include_search_roots=include_search_roots,
                )
                if included_path is not None:
                    visit(included_path)

        visit(Path(source))
        return texts

    def _source_abi_details(
        self,
        sources: Sequence[str],
        include_paths: Sequence[str],
    ) -> tuple[bool, bool, tuple[str, ...]]:
        """Detect ABI requirements and report non-stable headers."""

        source_texts = [
            item
            for source in sources
            for item in self._source_texts(source, include_paths)
        ]
        source_key = tuple(
            (_fingerprint_path_key(path), hashlib.sha256(text.encode("utf-8")).hexdigest())
            for path, text in source_texts
        )
        cache_key = (source_key, tuple(include_paths))
        cached = self._source_abi_detection_cache.get(cache_key)
        if cached is not None:
            return cached

        python_dependent = False
        stable_registration = False
        stable_torch_headers = True
        non_stable_headers: set[str] = set()
        for _, source_text in source_texts:
            marker_text = _C_COMMENT_PATTERN.sub("", source_text)
            if _PYTHON_ABI_USAGE_PATTERN.search(marker_text) or _REGISTER_EXTENSION_PATTERN.search(marker_text):
                python_dependent = True
            if _STABLE_TORCH_REGISTRATION_PATTERN.search(marker_text):
                stable_registration = True
            for include_name in _TORCH_INCLUDE_PATTERN.findall(marker_text):
                python_include = (
                    include_name == "Python.h"
                    or include_name.startswith("pybind11/")
                    or include_name in {"torch/extension.h", "torch/python.h"}
                )
                if python_include:
                    python_dependent = True
                is_non_stable = (
                    include_name.startswith("ATen/")
                    or include_name.startswith("c10/")
                    or include_name.startswith("caffe2/")
                    or (
                        include_name.startswith("torch/")
                        and not (
                            include_name.startswith("torch/csrc/stable/")
                            or include_name.startswith("torch/headeronly/")
                            # AOTInductor's C shims are the stable C surface
                            # used by torch::stable for stream/device access.
                            or include_name.startswith("torch/csrc/inductor/aoti_torch/")
                        )
                    )
                )
                if is_non_stable:
                    stable_torch_headers = False
                    non_stable_headers.add(include_name)

        detected = (
            python_dependent,
            stable_registration and stable_torch_headers,
            tuple(sorted(non_stable_headers)),
        )
        self._source_abi_detection_cache[cache_key] = detected
        return detected

    def _source_abi_flags(self, sources: Sequence[str], include_paths: Sequence[str]) -> tuple[bool, bool]:
        """Detect Python and torch ABI requirements from sources and local includes."""

        detected = self._source_abi_details(sources, include_paths)
        return detected[:2]

    def _resolved_abi_flags(self, sources: Sequence[str], include_paths: Sequence[str]) -> tuple[bool, bool]:
        detected_python_abi_dependent, _, non_stable_headers = self._source_abi_details(
            sources,
            include_paths,
        )
        if self.torch_stable_abi_target is not None and non_stable_headers:
            raise RuntimeError(
                f"{self.display_name} explicitly requests the Torch stable ABI but uses non-stable header "
                f"{non_stable_headers[0]!r}"
            )
        return (
            self.python_abi_dependent
            if self.python_abi_dependent is not None
            else detected_python_abi_dependent,
            self.torch_stable_abi_target is not None,
        )

    def _cache_fingerprint(self) -> str:
        """Hash the effective op surface and authoritative source graph.

        This is read-only: it never stages sources. Hashing the authoritative
        tree (rather than a mutable staged copy) means a deleted include changes
        the key, and computing a fingerprint cannot overwrite another process's
        in-flight staged build.
        """

        payload: list[str] = [self.name, self.namespace, *self.required_ops]
        sources, include_paths = self._resolved_source_inputs()
        extra_cflags = self._resolved_extra_cflags()
        extra_cuda_cflags = self._resolved_extra_cuda_cflags()
        python_abi_dependent, torch_stable_abi = self._resolved_abi_flags(sources, include_paths)
        if python_abi_dependent:
            payload.append(f"python_abi={_python_abi_tag()}")
        else:
            payload.append("python_abi=agnostic")
        if torch_stable_abi:
            major, minor = self.torch_stable_abi_target
            payload.append(f"torch_abi=stable-{major}.{minor}")
            extra_cflags = _stable_abi_fingerprint_flags(extra_cflags)
            extra_cuda_cflags = _stable_abi_fingerprint_flags(extra_cuda_cflags)
        else:
            torch_version = torch.__version__ if self.requires_cuda else _torch_cpu_cache_version()
            payload.append(f"torch={torch_version}")
        if self.requires_cuda:
            payload.append(f"torch_cuda={torch.version.cuda or 'none'}")
        payload.extend(self._cuda_cache_fingerprint_payload())
        for source in sources:
            payload.extend(self._source_cache_fingerprint_payload(source, include_paths))

        payload.extend(extra_cflags)
        payload.extend(_cuda_cache_relevant_flags(extra_cuda_cflags))
        payload.extend(_fingerprint_path_key(Path(include_path)) for include_path in include_paths)
        payload.extend(self._resolved_extra_ldflags())
        digest = hashlib.sha256("\0".join(payload).encode("utf-8")).hexdigest()
        return digest[:16]

    def _cuda_cache_fingerprint_payload(self) -> list[str]:
        """Capture the effective CUDA/ROCm target set so cached binaries stay device-compatible."""

        if not self.requires_cuda:
            return ["cuda_ext=0"]

        hip_version = getattr(torch.version, "hip", None)
        if hip_version:
            # hipcc ignores ``TORCH_CUDA_ARCH_LIST`` and the coarse
            # ``get_device_capability()`` pair cannot distinguish gfx1200 from
            # gfx1201 (or gfx908 from gfx90a). ``PYTORCH_ROCM_ARCH``, else the
            # visible devices' ``gcnArchName``, is what torch compiles for, so
            # it has to identify the cached binary (#4815).
            return _hip_cache_fingerprint_payload(str(hip_version))

        payload = ["cuda_ext=1"]
        override = os.getenv("TORCH_CUDA_ARCH_LIST")
        if override:
            payload.append(f"arch_list={override}")
            arch_flags = _effective_cuda_arch_flags(
                merge_visible_caps=self.merge_visible_cuda_arch_override
            )
            if arch_flags:
                payload.append(f"resolved_arch_flags={','.join(arch_flags)}")
            return payload

        if not torch.cuda.is_available():
            payload.append("cuda_available=0")
            return payload

        capabilities: set[str] = set()
        for device_index in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(device_index)
            capabilities.add(f"{major}.{minor}")

        if not capabilities:
            payload.append("visible_caps=none")
        else:
            payload.append(f"visible_caps={','.join(sorted(capabilities))}")

        arch_flags = resolved_cuda_arch_flags()
        if arch_flags:
            payload.append(f"resolved_arch_flags={','.join(arch_flags)}")
        return payload

    def build_root(self) -> Path:
        """Return the fingerprinted filesystem directory that caches this JIT extension."""

        return self.base_build_root() / self._cache_fingerprint()

    def force_rebuild_enabled(self) -> bool:
        """Check whether this extension should ignore and replace cached binaries."""

        if env_flag(_GLOBAL_KERNEL_REBUILD_ENV, default=False):
            return True
        if not self.force_rebuild_env:
            return False
        return env_flag(self.force_rebuild_env, default=False)

    def _ops_available(self) -> bool:
        namespace = getattr(torch.ops, self.namespace, None)
        return namespace is not None and all(hasattr(namespace, op_name) for op_name in self.required_ops)

    def loadable_without_build(self) -> bool:
        """Whether a load can succeed without compiling a new binary.

        Mirrors the pre-build stages of :meth:`load`: registered operators and an
        existing cached binary are authoritative, and a configured prebuilt
        library disables the source build, so it must exist. Callers use this as
        a capability probe before selecting a native-only path.
        """

        configured_prebuilt = self._configured_prebuilt_library()
        if configured_prebuilt is not None:
            return configured_prebuilt.is_file()
        if self._ops_available():
            return True
        return any(path.is_file() for path in self._candidate_binary_paths(self.build_root()))

    def configured_prebuilt_library(self) -> Optional[Path]:
        """Return the explicitly configured prebuilt library, if any."""

        return self._configured_prebuilt_library()

    def cuda_source_build_available(self) -> bool:
        """Whether torch's CUDA JIT can compile this extension on this host.

        torch's extension loader raises when ``CUDA_HOME`` is unset and needs
        ``nvcc`` under it plus ``ninja``. A CUDA runtime wheel installed without
        a toolkit provides neither, so a first-use build is guaranteed to fail;
        callers use this to keep the portable fallback instead of running
        native-only assertions.
        """

        if not self.requires_cuda or not torch.cuda.is_available():
            return False
        if not CUDA_HOME:
            return False
        if not (Path(CUDA_HOME) / "bin" / "nvcc").is_file():
            return False
        return shutil.which("ninja") is not None

    def _refresh_runtime_cache(self) -> bool:
        namespace = getattr(torch.ops, self.namespace, None)
        if namespace is None:
            self._namespace_cache = None
            self._op_cache = {}
            return False
        missing = [op_name for op_name in self.required_ops if not hasattr(namespace, op_name)]
        if missing:
            self._namespace_cache = None
            self._op_cache = {}
            return False
        self._namespace_cache = namespace
        self._op_cache = {op_name: getattr(namespace, op_name) for op_name in self.required_ops}
        return True

    def _toolchain_diagnostic_lines(self) -> list[str]:
        """Report the build tools torch will actually find.

        torch's JIT build shells out to `ninja` and `cmake` through PATH. The
        common failure is a conda env whose `ninja` lives in
        `$CONDA_PREFIX/bin` while PATH omits it: the build dies in under a
        second with `Ninja is required to load C++ extensions`, which does not
        name the real cause. Surface what was found, where, and the versions.
        """

        lines: list[str] = []
        for tool in ("ninja", "cmake"):
            path = shutil.which(tool)
            if path is None:
                lines.append(f"{tool}=<not on PATH>")
                continue
            try:
                proc = subprocess.run(
                    [path, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                version = (proc.stdout or proc.stderr or "").strip().splitlines()
                first_line = version[0].strip() if version else f"exit={proc.returncode}"
            except Exception as exc:  # pragma: no cover - host toolchain dependent
                first_line = f"<version probe failed: {exc}>"
            lines.append(f"{tool}={path} ({first_line})")

        conda_prefix = os.getenv("CONDA_PREFIX")
        if conda_prefix:
            env_bin = Path(conda_prefix) / ("Scripts" if os.name == "nt" else "bin")
            lines.append(f"CONDA_PREFIX={conda_prefix}")
            if env_bin.is_dir() and str(env_bin) not in os.getenv("PATH", "").split(os.pathsep):
                hint = f"{env_bin} is not on PATH"
                if (env_bin / "ninja").exists():
                    hint += f"; `ninja` exists at {env_bin / 'ninja'}"
                lines.append(f"PATH_hint={hint}")

        if shutil.which("ninja") is None:
            lines.append(
                "hint=torch JIT needs `ninja` on PATH; install it or add the "
                "environment's bin directory (see PATH_hint) to PATH"
            )
        return lines

    def _candidate_binary_paths(self, build_root: Path) -> list[Path]:
        seen: set[Path] = set()
        candidates: list[Path] = []
        for binary_name in self.binary_names:
            for suffix in _SHARED_LIBRARY_SUFFIXES:
                exact = build_root / f"{binary_name}{suffix}"
                if exact not in seen:
                    seen.add(exact)
                    candidates.append(exact)
                for match in sorted(build_root.glob(f"{binary_name}*{suffix}")):
                    if match not in seen:
                        seen.add(match)
                        candidates.append(match)
        return candidates

    def _configured_prebuilt_library(self) -> Optional[Path]:
        if not self.prebuilt_library_env:
            return None
        configured = os.getenv(self.prebuilt_library_env)
        if not configured:
            return None
        return Path(configured).expanduser().resolve(strict=False)

    def _load_configured_prebuilt_library(self, library_path: Path) -> bool:
        """Load an explicitly configured library without evaluating JIT callbacks."""

        if (
            self._loaded_prebuilt_library == library_path
            and self._load_result
            and library_path.is_file()
        ):
            return True
        if not library_path.is_file():
            self._last_error = (
                f"{self.display_name}: configured prebuilt library `{library_path}` does not exist. "
                f"Unset `{self.prebuilt_library_env}` to enable JIT compilation, or provide a compatible file."
            )
            self._load_attempted = True
            self._load_result = False
            return False
        if self._ops_available() and self._loaded_prebuilt_library != library_path:
            loaded_detail = (
                f" from `{self._loaded_prebuilt_library}`"
                if self._loaded_prebuilt_library is not None
                else ""
            )
            self._last_error = (
                f"{self.display_name}: required torch.ops are already registered{loaded_detail}; cannot verify "
                f"that configured prebuilt library `{library_path}` provides them. PyTorch cannot unload operator "
                "registrations in-process, so start a new process before selecting a different prebuilt library."
            )
            self._load_attempted = True
            self._load_result = False
            return False
        try:
            torch.ops.load_library(str(library_path))
        except Exception as exc:
            self._last_error = (
                f"{self.display_name}: configured prebuilt library `{library_path}` is incompatible: {exc}. "
                f"Unset `{self.prebuilt_library_env}` to enable JIT compilation, or provide a compatible file."
            )
            self._load_attempted = True
            self._load_result = False
            return False
        if not self._refresh_runtime_cache():
            self._last_error = (
                f"{self.display_name}: configured prebuilt library `{library_path}` loaded but did not register "
                f"required torch.ops ({', '.join(self.required_ops)}). Unset `{self.prebuilt_library_env}` to "
                "enable JIT compilation, or provide a compatible file."
            )
            self._load_attempted = True
            self._load_result = False
            return False
        self._load_attempted = True
        self._load_result = True
        self._loaded_prebuilt_library = library_path
        self._last_error = ""
        return True

    def _try_load_prebuilt_library(self, build_root: Path) -> bool:
        for library_path in self._candidate_binary_paths(build_root):
            if not library_path.is_file():
                continue
            try:
                torch.ops.load_library(str(library_path))
                if self._ops_available():
                    return True
            except Exception as exc:  # pragma: no cover - binary/runtime mismatch depends on host
                log.debug("%s: failed to load cached torch.ops library %s: %s", self.display_name, library_path, exc)
        return False

    def clear_cache(self) -> None:
        """Best-effort cache clear for the next process-local JIT load attempt."""

        with self._lock:
            self._load_attempted = False
            self._load_result = False
            self._last_error = ""
            # torch.ops registrations cannot be unloaded. Keep the artifact
            # identity so a later environment-path switch cannot claim the
            # existing namespace as registrations from a different library.
            self._namespace_cache = None
            self._op_cache = {}
            if self._configured_prebuilt_library() is not None:
                return
            build_root = self.base_build_root()
            if build_root.exists():
                lock_timeout_seconds = self._build_lock_timeout_seconds()
                with _cross_process_build_lock(
                    self._cross_process_lock_path(),
                    timeout_seconds=lock_timeout_seconds,
                    display_name=self.display_name,
                    cache_root=build_root,
                ) as build_lock_acquired:
                    if not build_lock_acquired:
                        log.warning(
                            "%s: skipping on-disk cache clear; timed out after %.0fs waiting for the "
                            "cross-process JIT build lock (another process may be building here).",
                            self.display_name,
                            lock_timeout_seconds,
                        )
                        return
                    _log_cache_clear_callsite(
                        reason=f"{self.display_name}.clear_cache",
                        target_path=build_root,
                    )
                    shutil.rmtree(build_root, ignore_errors=True)

    def last_error_message(self) -> str:
        """Return the most recent human-readable load failure."""

        return self._last_error

    def _stable_abi_runtime_error(self) -> str:
        if self.torch_stable_abi_target is None:
            return ""
        torch_public = torch.__version__.partition("+")[0]
        try:
            torch_major_minor = tuple(int(part) for part in torch_public.split(".")[:2])
        except (TypeError, ValueError):
            major, minor = self.torch_stable_abi_target
            return (
                f"{self.display_name}: cannot verify torch stable ABI requirement >= {major}.{minor}; "
                f"unrecognized torch version {torch.__version__!r}"
            )
        if torch_major_minor < self.torch_stable_abi_target:
            major, minor = self.torch_stable_abi_target
            return (
                f"{self.display_name}: requires torch >= {major}.{minor} "
                f"(compiled against the torch {major}.{minor} stable ABI); found torch {torch.__version__}"
            )
        return ""

    def load(self, *, verbose: bool | None = None) -> bool:
        """Load the extension from cache or JIT-compile it on first use."""

        stable_abi_error = self._stable_abi_runtime_error()
        if stable_abi_error:
            self._load_attempted = True
            self._load_result = False
            self._last_error = stable_abi_error
            return False

        # This check intentionally precedes every build_root(), sources, and
        # include-path callback. An explicit prebuilt artifact is authoritative:
        # a missing or incompatible file must never silently trigger a source build.
        configured_prebuilt = self._configured_prebuilt_library()
        if configured_prebuilt is not None:
            with self._lock:
                return self._load_configured_prebuilt_library(configured_prebuilt)

        if self._load_attempted and self._load_result and not self.force_rebuild_enabled():
            return True

        if self._namespace_cache is not None and not self.force_rebuild_enabled():
            self._load_attempted = True
            self._load_result = True
            self._last_error = ""
            return True

        if self._ops_available():
            self._refresh_runtime_cache()
            self._load_attempted = True
            self._load_result = True
            self._last_error = ""
            return True

        if self.requires_cuda and not torch.cuda.is_available():
            self._load_attempted = True
            self._load_result = False
            self._last_error = f"{self.display_name}: CUDA is not available."
            return False

        with self._lock:
            force_rebuild = self.force_rebuild_enabled()
            if self._load_attempted and self._load_result and not force_rebuild:
                return True
            if self._namespace_cache is not None and not force_rebuild:
                self._load_attempted = True
                self._load_result = True
                self._last_error = ""
                return True
            if self._ops_available():
                self._refresh_runtime_cache()
                self._load_attempted = True
                self._load_result = True
                self._last_error = ""
                return True
            if self._load_attempted and not force_rebuild:
                return self._load_result
            base_build_root = self.base_build_root()

            # Read-only fast path: a complete cached binary needs no cache
            # mutation, so it must be usable without creating a lock file or
            # any other directory. Only a build takes the cross-process lock.
            if not force_rebuild:
                try:
                    cached_build_root = self.build_root()
                except JitCacheWriteError as exc:
                    self._load_attempted = True
                    self._load_result = False
                    self._last_error = str(exc)
                    log.warning("%s", self._last_error)
                    setup_logger().info(
                        f"{self.display_name}: kernel cache is not writable; using fallback path."
                    )
                    return False
                if self._try_load_prebuilt_library(cached_build_root):
                    self._load_attempted = True
                    self._load_result = True
                    self._last_error = ""
                    return True
                if self._skip_recorded_build_failure(cached_build_root):
                    return False

            lock_timeout_seconds = self._build_lock_timeout_seconds()
            try:
                build_lock = _cross_process_build_lock(
                    self._cross_process_lock_path(),
                    timeout_seconds=lock_timeout_seconds,
                    display_name=self.display_name,
                    cache_root=base_build_root,
                )
            except JitCacheWriteError as exc:
                self._load_attempted = True
                self._load_result = False
                self._last_error = str(exc)
                log.warning("%s", self._last_error)
                setup_logger().info(
                    f"{self.display_name}: kernel cache is not writable; using fallback path."
                )
                return False

            with build_lock as build_lock_acquired:
                if not build_lock_acquired:
                    self._load_attempted = True
                    self._load_result = False
                    self._last_error = (
                        f"{self.display_name}: timed out after {lock_timeout_seconds:.0f}s waiting for the "
                        f"cross-process JIT build lock `{self._cross_process_lock_path()}`; another process "
                        f"may be stuck building this extension. Adjust via `{_TORCH_OPS_FILE_LOCK_TIMEOUT_ENV}`."
                    )
                    log.warning("%s", self._last_error)
                    setup_logger().info(f"{self.display_name}: JIT build lock wait timed out; using fallback path.")
                    return False

                # Recompute the fingerprint after the lock is held so the
                # build directory and the staged sources compiled below name
                # the same source snapshot.
                build_root = self.build_root()

                if force_rebuild and base_build_root.exists():
                    setup_logger().info(f"{self.display_name}: clearing cached JIT extension at `{base_build_root}`.")
                    _log_cache_clear_callsite(
                        reason=f"{self.display_name}.force_rebuild",
                        target_path=base_build_root,
                    )
                    shutil.rmtree(base_build_root, ignore_errors=True)

                build_root.mkdir(parents=True, exist_ok=True)

                if not force_rebuild and self._try_load_prebuilt_library(build_root):
                    self._load_attempted = True
                    self._load_result = True
                    self._last_error = ""
                    return True
                # Another process may have failed this build while we waited.
                if not force_rebuild and self._skip_recorded_build_failure(build_root):
                    return False
                self._clear_recorded_build_failure(build_root)

                self._remove_stale_torch_build_lock(build_root)

                logger = setup_logger()
                logger.info(f"{self.display_name}: compiling torch.ops JIT extension in `{build_root}`.")
                progress_display = _CompileProgressDisplay(
                    logger=logger,
                    title=f"Compiling extension: {self.display_name}...",
                    baseline_seconds=self.compile_baseline_seconds,
                )
                started = time.perf_counter()
                build_invocation_succeeded = False
                try:
                    resolved_sources, extra_include_paths = self._resolved_sources_and_include_paths()
                    kwargs = {
                        "name": self.name,
                        "sources": resolved_sources,
                        "build_directory": str(build_root),
                        "is_python_module": False,
                        "verbose": (
                            bool(verbose)
                            if verbose is not None
                            else (env_flag(self.verbose_env, default=False) if self.verbose_env else False)
                        ),
                    }
                    if self.with_cuda is not None:
                        kwargs["with_cuda"] = self.with_cuda
                    extra_cflags = self._resolved_extra_cflags()
                    if extra_cflags:
                        kwargs["extra_cflags"] = extra_cflags
                    extra_cuda_cflags = self._resolved_extra_cuda_cflags()
                    if extra_cuda_cflags:
                        kwargs["extra_cuda_cflags"] = extra_cuda_cflags
                    if extra_include_paths:
                        kwargs["extra_include_paths"] = extra_include_paths
                    extra_ldflags = self._resolved_extra_ldflags()
                    if extra_ldflags:
                        kwargs["extra_ldflags"] = extra_ldflags
                    arch_flags = _merged_cuda_arch_flags(
                        merge_visible_caps=self.merge_visible_cuda_arch_override
                    )
                    if arch_flags:
                        # Explicit arch flags make Torch skip its own env-based
                        # expansion; never mutate TORCH_CUDA_ARCH_LIST for the
                        # duration of a multi-minute JIT build.
                        kwargs["extra_cuda_cflags"] = [*extra_cuda_cflags, *arch_flags]
                    build_env_scope = self.build_env_scope
                    with build_env_scope() if build_env_scope is not None else nullcontext():
                        self._invoke_torch_build(kwargs, logger)
                    build_invocation_succeeded = True
                except Exception as exc:  # pragma: no cover - build depends on host toolchain
                    elapsed = time.perf_counter() - started
                    self._load_attempted = True
                    self._load_result = False
                    diagnostic_lines = [
                        f"{self.display_name}: failed to build torch.ops JIT extension: {exc}",
                        f"build_root={build_root}",
                        f"base_build_root={base_build_root}",
                        f"python={platform.python_version()}",
                        f"pid={os.getpid()}",
                        f"TORCH_EXTENSIONS_DIR={os.getenv('TORCH_EXTENSIONS_DIR', '')}",
                        f"GPTQMODEL_TORCH_EXTENSIONS_DIR={os.getenv('GPTQMODEL_TORCH_EXTENSIONS_DIR', '')}",
                    ]
                    diagnostic_lines.extend(self._toolchain_diagnostic_lines())
                    candidate_paths = self._candidate_binary_paths(build_root)
                    if candidate_paths:
                        diagnostic_lines.append(
                            "candidate_binaries="
                            + ", ".join(f"{path}:{'exists' if path.exists() else 'missing'}" for path in candidate_paths)
                        )
                    try:
                        entries = sorted(build_root.iterdir())
                        preview = ", ".join(entry.name for entry in entries[:24])
                        if len(entries) > 24:
                            preview += f", ... (+{len(entries) - 24} more)"
                        diagnostic_lines.append(f"build_root_entries=[{preview}]")
                    except OSError as snapshot_exc:
                        diagnostic_lines.append(f"build_root_entries=<unavailable: {snapshot_exc}>")
                    self._last_error = " | ".join(diagnostic_lines)
                    self._record_build_failure(build_root, self._last_error)
                    log.debug("%s", self._last_error, exc_info=True)
                    logger.info(
                        f"{self.display_name}: torch.ops JIT compilation failed "
                        f"{_compile_baseline_summary(elapsed, self.compile_baseline_seconds)}; using fallback path."
                    )
                    return False
                finally:
                    elapsed = time.perf_counter() - started
                    progress_display.close(succeeded=build_invocation_succeeded, elapsed_seconds=elapsed)

                elapsed = time.perf_counter() - started
                ready = self._refresh_runtime_cache() or self._try_load_prebuilt_library(build_root)
                self._load_attempted = True
                self._load_result = ready
                if ready:
                    self._refresh_runtime_cache()
                    self._last_error = ""
                    logger.info(
                        f"{self.display_name}: torch.ops JIT extension ready "
                        f"{_compile_baseline_summary(elapsed, self.compile_baseline_seconds)}."
                    )
                    return True

                self._last_error = f"{self.display_name}: build completed but required torch.ops were not registered."
                logger.info(f"{self.display_name}: torch.ops JIT build finished without registering required ops.")
                return False

    def namespace_object(self) -> object:
        """Return the cached torch.ops namespace after loading this extension."""

        if self._namespace_cache is not None:
            return self._namespace_cache
        if not self.load():
            raise RuntimeError(self.last_error_message() or f"{self.display_name}: runtime unavailable.")
        if self._refresh_runtime_cache():
            return self._namespace_cache
        raise RuntimeError(f"{self.display_name}: required torch.ops namespace `{self.namespace}` is unavailable.")

    def op(self, op_name: str) -> object:
        """Return a cached torch.ops handle for one registered op."""

        cached = self._op_cache.get(op_name)
        if cached is not None:
            return cached
        namespace = self.namespace_object()
        if not hasattr(namespace, op_name):
            raise AttributeError(f"{self.display_name}: torch.ops `{self.namespace}.{op_name}` is unavailable.")
        op = getattr(namespace, op_name)
        self._op_cache[op_name] = op
        return op


def loaded_op(extension: "TorchOpsJitExtension", op_name: str):
    """Return a handle from an already-loaded extension without touching the loader.

    The dispatch wrappers call this on the hot path so a forward does not pay
    for extension-name normalization, two ``import_module`` calls, the build
    lock, support probes, or ``os.environ`` rebuild checks. ``None`` means the
    extension has no live torch.ops namespace yet (or the op is not part of the
    loaded library), and the caller must fall back to the loader.

    ``TorchOpsJitExtension.clear_cache()`` resets ``_namespace_cache`` and
    ``_op_cache``, so every ``clear_*_extension_cache()`` invalidates this fast
    path as well.
    """

    namespace = getattr(extension, "_namespace_cache", None)
    if namespace is None:
        return None
    op = extension._op_cache.get(op_name)
    if op is not None:
        return op
    op = getattr(namespace, op_name, None)
    if op is None:
        return None
    extension._op_cache[op_name] = op
    return op


def safe_load_cpp_ext(
        name,
        build_directory=None,
        verbose=False,
        **kwargs
):
    """
    A safe wrapper for torch.utils.cpp_extension.load() that removed old cached kernel on first load. Pytorch has a bug where it does not check previous cached kernel for current pytorch compatibility as it
    only does it a naive name check based on pytorch/cuda version but same pytorch version can have multiple variants (cpu, cuda, etc) which are not cross compatible resulting in hidden errors.
    """
    global _cpp_ext_initialized

    with _cpp_ext_lock:
        # First-time initialization cleanup
        if not _cpp_ext_initialized:
            build_directory = build_directory or _get_build_directory(name, verbose=verbose)
            if os.path.exists(build_directory):
                try:
                    _log_cache_clear_callsite(
                        reason="safe_load_cpp_ext.first_init_cleanup",
                        target_path=build_directory,
                    )
                    shutil.rmtree(build_directory)
                    if verbose:
                        log.debug(f"[safe_cpp_extension_load] Removed old build directory: {build_directory}")
                except Exception as e:
                    log.error(f"[safe_cpp_extension_load] Failed to remove build directory: {e}")

            if not os.path.exists(build_directory):
                if verbose:
                    log.debug('Creating extension directory %s...', build_directory)
                # This is like mkdir -p, i.e. will also create parent directories.
                os.makedirs(build_directory, exist_ok=True)

            # Load the extension (JIT)
            load(
                name=name,
                build_directory=build_directory,
                **kwargs
            )

            _cpp_ext_initialized = True

        return


def _pack_block_source_path() -> Path:
    """Resolve the pack_block custom-op source file from source or editable installs."""

    project_root = Path(__file__).resolve().parents[2]
    source_path = project_root / "pack_block_cpu.cpp"
    if source_path.exists():
        return source_path
    return project_root / "gptqmodel_ext" / "pack_block_cpu.cpp"


def _floatx_cpu_source_path() -> Path:
    """Resolve the floatx CPU custom-op source file from source or editable installs."""

    project_root = Path(__file__).resolve().parents[2]
    source_path = project_root / "floatx_cpu.cpp"
    if source_path.exists():
        return source_path
    return project_root / "gptqmodel_ext" / "floatx_cpu.cpp"


def _int4_qzero_group_scaled_cpu_source_dir() -> Path:
    """Resolve the shared INT4 qzero/group-scaled CPU kernel source directory."""

    project_root = Path(__file__).resolve().parents[2]
    source_dir = project_root / "gptqmodel_ext" / "int4_qzero_group_scaled_cpu"
    if source_dir.is_dir():
        return source_dir
    return project_root / "int4_qzero_group_scaled_cpu"


def _int4_qzero_group_scaled_cpu_sources() -> list[str]:
    source_dir = _int4_qzero_group_scaled_cpu_source_dir()
    return [
        str(source_dir / "binding.cpp"),
        str(source_dir / "int4_qzero_group_scaled_torch.cpp"),
        str(source_dir / "int4_qzero_group_scaled.cpp"),
        str(source_dir / "int4_qzero_group_scaled_avx512.cpp"),
        str(source_dir / "int4_qzero_group_scaled_pack.cpp"),
        str(source_dir / "qqq_cpu.cpp"),
    ]


def _pack_block_extension() -> TorchOpsJitExtension:
    """Build the shared pack_block torch.ops loader on first use."""

    global _PACK_BLOCK_TORCH_OPS_EXTENSION
    if _PACK_BLOCK_TORCH_OPS_EXTENSION is None:
        _PACK_BLOCK_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
            name="gptqmodel_pack_block_cpu",
            namespace="gptqmodel",
            required_ops=("pack_block_cpu",),
            sources=lambda: [str(_pack_block_source_path())],
            build_root_env="GPTQMODEL_EXT_BUILD",
            default_build_root=lambda: default_torch_ops_build_root("pack_block_cpu"),
            display_name="pack_block_cpu",
            extra_cflags=["-O3", f"-std={_jit_cxx_standard()}"],
            extra_ldflags=[],
            verbose_env="GPTQMODEL_EXT_VERBOSE",
            requires_cuda=False,
            python_abi_dependent=False,
            torch_stable_abi_target=_TORCH_STABLE_ABI_TARGET,
        )
    return _PACK_BLOCK_TORCH_OPS_EXTENSION


def _floatx_cpu_extension() -> TorchOpsJitExtension:
    """Build the shared floatx CPU torch.ops loader on first use."""

    global _FLOATX_CPU_TORCH_OPS_EXTENSION
    if _FLOATX_CPU_TORCH_OPS_EXTENSION is None:
        _FLOATX_CPU_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
            name="gptqmodel_floatx_cpu",
            namespace="gptqmodel_floatx",
            required_ops=("dequantize_fp8_cpu", "dequantize_fp4_cpu"),
            sources=lambda: [str(_floatx_cpu_source_path())],
            build_root_env="GPTQMODEL_EXT_BUILD",
            default_build_root=lambda: default_torch_ops_build_root("floatx_cpu"),
            display_name="floatx_cpu",
            extra_cflags=["-O3", f"-std={_jit_cxx_standard()}"],
            extra_ldflags=[],
            verbose_env="GPTQMODEL_EXT_VERBOSE",
            requires_cuda=False,
            python_abi_dependent=False,
            torch_stable_abi_target=_TORCH_STABLE_ABI_TARGET,
        )
    return _FLOATX_CPU_TORCH_OPS_EXTENSION


def _int4_qzero_group_scaled_cpu_extension() -> TorchOpsJitExtension:
    """Build the shared INT4 qzero/group-scaled CPU torch.ops loader."""

    global _INT4_QZERO_GROUP_SCALED_CPU_TORCH_OPS_EXTENSION
    if _INT4_QZERO_GROUP_SCALED_CPU_TORCH_OPS_EXTENSION is None:
        source_dir = _int4_qzero_group_scaled_cpu_source_dir()
        _INT4_QZERO_GROUP_SCALED_CPU_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
            name="gptqmodel_int4_qzero_group_scaled_cpu",
            namespace="gptqmodel_int4_qzero_group_scaled_cpu",
            required_ops=(
                "gemm_int4_qzero_group_scaled_cpu_forward",
                "pack_gptq_int4",
                "pack_awq_int4",
                "qqq_int4",
            ),
            sources=_int4_qzero_group_scaled_cpu_sources,
            build_root_env="GPTQMODEL_EXT_BUILD",
            default_build_root=lambda: default_torch_ops_build_root("int4_qzero_group_scaled_cpu"),
            display_name="int4_qzero_group_scaled_cpu",
            extra_cflags=[
                "-O3",
                f"-std={_jit_cxx_standard()}",
                "-fopenmp",
                "-mfma",
                "-mf16c",
                "-mavx512f",
                "-mavx512bf16",
                "-mavx512vl",
                "-mavx512dq",
                "-mavx512bw",
                "-mavx512vbmi",
            ],
            extra_include_paths=[str(source_dir)],
            extra_ldflags=["-fopenmp"],
            verbose_env="GPTQMODEL_EXT_VERBOSE",
            requires_cuda=False,
            python_abi_dependent=False,
            torch_stable_abi_target=_TORCH_STABLE_ABI_TARGET,
        )
    return _INT4_QZERO_GROUP_SCALED_CPU_TORCH_OPS_EXTENSION


def load_pack_block_extension(*, verbose: bool = False) -> Optional[object]:
    """Ensure the pack_block CPU extension is built and loaded."""

    global _PACK_BLOCK_EXTENSION, _PACK_BLOCK_EXTENSION_INITIALISED

    if hasattr(torch.ops.gptqmodel, "pack_block_cpu"):
        _PACK_BLOCK_EXTENSION_INITIALISED = True
        _PACK_BLOCK_EXTENSION = True
        return _PACK_BLOCK_EXTENSION

    if _PACK_BLOCK_EXTENSION_INITIALISED and _PACK_BLOCK_EXTENSION:
        return _PACK_BLOCK_EXTENSION

    source_path = _pack_block_source_path()
    if not source_path.exists():
        log.debug("pack_block_cpu extension source not found at %s", source_path)
        _PACK_BLOCK_EXTENSION = None
        _PACK_BLOCK_EXTENSION_INITIALISED = True
        return None

    try:
        from gptqmodel import extension as extension_api

        # Pass verbosity explicitly instead of rewriting the process-wide
        # environment for the duration of a JIT build.
        _PACK_BLOCK_EXTENSION = extension_api.load(
            name="pack_block_cpu", verbose=True if verbose else None
        )["pack_block_cpu"]
        log.debug("pack_block_cpu extension loaded from %s", source_path)
    except Exception as exc:  # pragma: no cover - environment-specific
        log.debug("pack_block_cpu extension build failed: %s", exc)
        _PACK_BLOCK_EXTENSION = None
    _PACK_BLOCK_EXTENSION_INITIALISED = True
    return _PACK_BLOCK_EXTENSION


def load_floatx_cpu_extension(*, verbose: bool = False) -> Optional[object]:
    """Ensure the floatx CPU extension is built and loaded."""

    namespace = getattr(torch.ops, "gptqmodel_floatx", None)
    if namespace is not None and hasattr(namespace, "dequantize_fp8_cpu") and hasattr(namespace, "dequantize_fp4_cpu"):
        return namespace

    source_path = _floatx_cpu_source_path()
    if not source_path.exists():
        log.debug("floatx_cpu extension source not found at %s", source_path)
        return None

    try:
        from gptqmodel import extension as extension_api

        extension = extension_api.load(
            name="floatx_cpu", verbose=True if verbose else None
        )["floatx_cpu"]
        log.debug("floatx_cpu extension loaded from %s", source_path)
        return extension
    except Exception as exc:  # pragma: no cover - environment-specific
        log.debug("floatx_cpu extension build failed: %s", exc)
    return None
