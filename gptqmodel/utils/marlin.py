# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from shutil import which
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .._file_lock import FileLock
from ..utils.logger import setup_logger
from .cache import gptqmodel_cache_dir
from .cpp import (
    JitCacheWriteError,
    TorchOpsJitExtension,
    cuda_include_paths_with_fallback,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
    detected_cuda_wheel_include_paths,
    is_nvcc_compatible,
    loaded_op,
)
from .marlin_scalar_type import ScalarType
from .marlin_scratch import active_marlin_scratch_context
from .rocm import IS_ROCM


log = setup_logger()

_MARLIN_FP16_OPS_NAME = "gptqmodel_marlin_fp16_ops"
_MARLIN_FP16_NAMESPACE = "gptqmodel_marlin_fp16"
_MARLIN_BF16_OPS_NAME = "gptqmodel_marlin_bf16_ops"
_MARLIN_BF16_NAMESPACE = "gptqmodel_marlin_bf16"
_MARLIN_REQUIRED_CUDA_HEADERS = (
    "cuda_runtime_api.h",
    "cusparse.h",
    "cublas_v2.h",
    "cublasLt.h",
    "cusolverDn.h",
)
_MARLIN_GENERATED_CACHE_VERSION = 1
_MARLIN_GENERATED_CACHE_LOCK_TIMEOUT_SECONDS = 600


def _marlin_capability_supported(major: int, minor: int) -> bool:
    return major >= 8


def _marlin_all_visible_devices_supported(min_capability: Tuple[int, int]) -> bool:
    # PyTorch resolves CUDA_VISIBLE_DEVICES, including UUID and MIG entries.
    device_count = torch.cuda.device_count()
    return device_count > 0 and all(
        torch.cuda.get_device_capability(index) >= min_capability
        for index in range(device_count)
    )


def marlin_validate_runtime_device(
        device: torch.device,
        *,
        min_capability: Tuple[int, int],
        backend_name: str,
) -> Tuple[int, int]:
    """Validate the CUDA device that owns one Marlin module's weights."""
    device = torch.device(device)
    if IS_ROCM:
        raise ValueError(f"{backend_name} is not supported on ROCm.")
    if device.type != "cuda":
        raise ValueError(f"{backend_name} requires CUDA tensors, got `{device}`.")

    try:
        capability = torch.cuda.get_device_capability(device)
    except Exception as exc:  # pragma: no cover - depends on the CUDA runtime
        raise ValueError(
            f"{backend_name} failed to query CUDA device `{device}` capability: {exc}"
        ) from exc

    if capability < min_capability:
        minimum = ".".join(str(part) for part in min_capability)
        detected = ".".join(str(part) for part in capability)
        raise ValueError(
            f"{backend_name} requires compute capability >= {minimum}, "
            f"got {detected} on `{device}`."
        )
    return capability


def _marlin_build_environment_error() -> str:
    if IS_ROCM:
        return "Marlin kernel is not supported on ROCm."
    if not torch.cuda.is_available():
        return "Marlin kernel requires CUDA."
    return ""


def _marlin_environment_error() -> str:
    build_error = _marlin_build_environment_error()
    if build_error:
        return build_error
    try:
        major, minor = torch.cuda.get_device_capability()
    except Exception as exc:  # pragma: no cover - depends on host CUDA runtime
        return f"Marlin kernel failed to query CUDA device capability: {exc}"
    if not _marlin_capability_supported(major, minor):
        return f"Marlin kernel requires compute capability >= 8.0, got {major}.{minor}."
    return ""


# Import/JIT availability must not freeze the capability of whichever device
# happened to be current. Exact capability checks run in validate_device().
marlin_import_exception = _marlin_build_environment_error() or None


def _marlin_root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "marlin"


def _marlin_cache_dir() -> Path:
    """Return the per-user cache root, following the repo's XDG convention."""

    return gptqmodel_cache_dir()


def _marlin_generated_dir(fingerprint: str | None = None) -> Path:
    root = _marlin_cache_dir() / "marlin" / "generated"
    return root if fingerprint is None else root / fingerprint


def _marlin_generation_fingerprint(generator: Path) -> str:
    """Fingerprint the inputs that determine the generated kernel sources."""

    from tokenicer.chat_template import renderer_fingerprint

    payload = {
        "cache_version": _MARLIN_GENERATED_CACHE_VERSION,
        "generator_sha256": hashlib.sha256(generator.read_bytes()).hexdigest(),
        "renderer_sha256": renderer_fingerprint(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _marlin_generation_lock() -> FileLock:
    lock_path = _marlin_cache_dir() / "locks" / "marlin-generated.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(
        lock_path,
        timeout=_MARLIN_GENERATED_CACHE_LOCK_TIMEOUT_SECONDS,
    )


@contextmanager
def _marlin_generation_guard():
    """Acquire the generation lock only when the generated sources need writing."""

    lock_path = _marlin_cache_dir() / "locks" / "marlin-generated.lock"
    try:
        lock = _marlin_generation_lock()
        lock.acquire()
    except OSError as exc:
        raise JitCacheWriteError(
            f"Marlin: the generated kernel cache `{_marlin_cache_dir()}` is not writable, so the "
            f"generation lock `{lock_path}` cannot be created: {exc}. "
            f"Pre-generate the kernels while the cache is writable (for example "
            f"`python -c \"from gptqmodel import extension; extension.load('marlin')\"`), "
            f"point `GPTQMODEL_CACHE_DIR` (or `XDG_CACHE_HOME`) at a writable directory, "
            f"or make the cache writable."
        ) from exc
    try:
        yield
    finally:
        lock.release()


def _run_marlin_generator(
    generator: Path,
    source_root: Path,
    output_dir: Path | None = None,
    *,
    check: bool = False,
) -> subprocess.CompletedProcess:
    args = [sys.executable, str(generator)]
    if output_dir is not None:
        args.extend(["--output-dir", str(output_dir)])
    if check:
        args.append("--check")
    return subprocess.run(
        args,
        cwd=str(source_root),
        capture_output=True,
        text=True,
        check=False,
    )


def _marlin_cuda_extra_name() -> str | None:
    raw = getattr(torch.version, "cuda", None)
    if not raw:
        return None
    try:
        major = int(str(raw).split(".", maxsplit=1)[0])
    except (TypeError, ValueError):  # pragma: no cover - depends on torch build metadata
        return None
    if major >= 13:
        return "marlin-cuda"
    if major == 12:
        return "marlin-cuda12"
    return None


def _marlin_missing_header_names(error_text: str) -> list[str]:
    return [
        header_name for header_name in _MARLIN_REQUIRED_CUDA_HEADERS
        if f"{header_name}: No such file or directory" in error_text
    ]


def _marlin_header_install_hint(error_text: str) -> str:
    missing_headers = _marlin_missing_header_names(error_text)
    if not missing_headers:
        return ""

    if detected_cuda_wheel_include_paths():
        return ""

    extra_name = _marlin_cuda_extra_name()
    missing_headers_text = ", ".join(missing_headers)
    if extra_name is not None:
        install_text = (
            f"Install the wheel-provided CUDA headers with "
            f"`pip install \"gptqmodel[{extra_name}]\"`."
        )
    else:
        install_text = (
            "Install the CUDA runtime/developer headers that match your Torch CUDA build."
        )

    nvcc_text = (
        "A local `nvcc` on PATH is still required for Marlin JIT."
        if which("nvcc")
        else "Marlin JIT also requires a local `nvcc` on PATH."
    )
    return (
        f"Missing CUDA developer headers for Marlin JIT ({missing_headers_text}). "
        f"{install_text} {nvcc_text}"
    )


def _ensure_generated_marlin_kernels() -> Path:
    source_root = _marlin_root()
    generator = source_root / "generate_kernels.py"
    fingerprint = _marlin_generation_fingerprint(generator)
    generated_dir = _marlin_generated_dir(fingerprint)

    # A read-only probe must run before the lock: a populated, read-only cache
    # needs no write, so it must not create or open a lock file. The
    # installed package tree may be read-only (system/shared venv, Docker
    # image), and generated instantiations belong in the per-user cache.
    check_result = _run_marlin_generator(
        generator,
        source_root,
        generated_dir,
        check=True,
    )
    if check_result.returncode == 0:
        return generated_dir

    # Sources need (re)generation. Only now take the cross-process lock, and
    # re-check under it in case another process finished generating first.
    with _marlin_generation_guard():
        check_result = _run_marlin_generator(
            generator,
            source_root,
            generated_dir,
            check=True,
        )
        if check_result.returncode == 0:
            return generated_dir

        generated_root = generated_dir.parent
        generated_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            dir=generated_root,
            prefix=f".{fingerprint}.tmp-",
        ) as temp_dir:
            result = _run_marlin_generator(generator, source_root, Path(temp_dir))
            if result.returncode != 0:
                details = (
                    result.stderr
                    or result.stdout
                    or check_result.stderr
                    or check_result.stdout
                    or ""
                ).strip()
                raise RuntimeError(
                    "Marlin kernel generation failed"
                    + (f": {details}" if details else ".")
                )
            if not list(Path(temp_dir).glob("kernel_*.cu")):
                raise RuntimeError(
                    "Marlin kernel generation produced no CUDA sources."
                )

            stale = generated_dir.with_name(f".{generated_dir.name}.stale-{os.getpid()}")
            if stale.exists():
                shutil.rmtree(stale, ignore_errors=True)
            if generated_dir.exists():
                os.replace(generated_dir, stale)
            try:
                os.replace(temp_dir, generated_dir)
            except Exception:
                if stale.exists() and not generated_dir.exists():
                    os.replace(stale, generated_dir)
                raise
            if stale.exists():
                shutil.rmtree(stale, ignore_errors=True)
    return generated_dir


def _marlin_sources(dtype_tag: str) -> list[str]:
    root = _marlin_root()
    generated_root = _ensure_generated_marlin_kernels()
    sources = [
        str(root / f"marlin_torch_{dtype_tag}.cpp"),
        str(root / f"gptq_marlin_{dtype_tag}.cu"),
        str(root / "gptq_marlin_repack.cu"),
        str(root / "awq_marlin_repack.cu"),
    ]
    generated_sources = sorted(generated_root.glob(f"kernel_{dtype_tag}_*.cu"))
    if not generated_sources:
        raise RuntimeError(
            f"Marlin {dtype_tag} generated sources are incomplete under `{generated_root}`."
        )
    sources.extend(str(path) for path in generated_sources)
    return sources


def _marlin_include_paths() -> list[str]:
    return cuda_include_paths_with_fallback(
        [str(_marlin_root())],
        required_header_names=_MARLIN_REQUIRED_CUDA_HEADERS,
    )


def _marlin_extra_cflags() -> list[str]:
    return default_jit_cflags(enable_bf16=True)


def _marlin_extra_cuda_cflags() -> list[str]:
    flags = default_jit_cuda_cflags(
        enable_bf16=True,
        include_lineinfo=True,
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
        include_ptxas_verbosity=False,
        include_fatbin_compression=True,
        include_diag_suppress=True,
    )
    # This flag is parsed by the local nvcc, not by the Torch wheel metadata.
    # A ROCm host can still have an nvcc on PATH; hipcc rejects the flag.
    if not IS_ROCM and is_nvcc_compatible():
        flags.insert(0, "-static-global-template-stub=false")
    return flags


_MARLIN_FP16_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
    name=_MARLIN_FP16_OPS_NAME,
    namespace=_MARLIN_FP16_NAMESPACE,
    required_ops=(
        "gptq_marlin_gemm_fp16",
        "marlin_scratch_sizes",
        "gptq_marlin_repack",
        "awq_marlin_repack",
    ),
    sources=lambda: _marlin_sources("fp16"),
    build_root_env="GPTQMODEL_MARLIN_FP16_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("marlin_fp16"),
    display_name="Marlin fp16",
    extra_cflags=_marlin_extra_cflags,
    extra_cuda_cflags=_marlin_extra_cuda_cflags,
    extra_include_paths=_marlin_include_paths,
    force_rebuild_env="GPTQMODEL_MARLIN_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


_MARLIN_BF16_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
    name=_MARLIN_BF16_OPS_NAME,
    namespace=_MARLIN_BF16_NAMESPACE,
    required_ops=(
        "gptq_marlin_gemm_bf16",
        "marlin_scratch_sizes",
        "gptq_marlin_repack",
        "awq_marlin_repack",
    ),
    sources=lambda: _marlin_sources("bf16"),
    build_root_env="GPTQMODEL_MARLIN_BF16_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("marlin_bf16"),
    display_name="Marlin bf16",
    extra_cflags=_marlin_extra_cflags,
    extra_cuda_cflags=_marlin_extra_cuda_cflags,
    extra_include_paths=_marlin_include_paths,
    force_rebuild_env="GPTQMODEL_MARLIN_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def _extension_api():
    from gptqmodel import extension as extension_api

    return extension_api


# Identity guard for the dispatch fast path: tests replace ``_extension_api``
# with a fake, and the memoised torch.ops handles must not shadow that fake.
_MARLIN_EXTENSION_API = _extension_api


def _marlin_runtime_dtype(dtype: Optional[torch.dtype]) -> torch.dtype:
    return torch.bfloat16 if dtype == torch.bfloat16 else torch.float16


def _marlin_kernel_name_for_dtype(dtype: Optional[torch.dtype]) -> str:
    return "marlin_bf16" if _marlin_runtime_dtype(dtype) == torch.bfloat16 else "marlin_fp16"


def clear_marlin_extension_cache() -> None:
    _MARLIN_FP16_TORCH_OPS_EXTENSION.clear_cache()
    _MARLIN_BF16_TORCH_OPS_EXTENSION.clear_cache()


def marlin_runtime_available(dtype: Optional[torch.dtype] = None) -> bool:
    if marlin_import_exception is not None:
        return False
    return _extension_api().is_available(_marlin_kernel_name_for_dtype(dtype))


def marlin_runtime_error(dtype: Optional[torch.dtype] = None) -> str:
    if marlin_import_exception is not None:
        return marlin_import_exception

    extension_name = _marlin_kernel_name_for_dtype(dtype)
    extension_api = _extension_api()
    if extension_api.is_available(extension_name):
        return ""
    error_text = extension_api.error(extension_name) or "Marlin runtime unavailable."
    install_hint = _marlin_header_install_hint(error_text)
    if install_hint:
        return f"{error_text} {install_hint}"
    return error_text


def prewarm_marlin_extension(dtype: Optional[torch.dtype]) -> bool:
    extension_name = _marlin_kernel_name_for_dtype(dtype)
    return _extension_api().load(name=extension_name)[extension_name]


def _marlin_resolve_op(
    *,
    dtype: Optional[torch.dtype],
    op_name: str,
):
    extension_name = _marlin_kernel_name_for_dtype(dtype)
    if _extension_api is _MARLIN_EXTENSION_API:
        extension = (
            _MARLIN_BF16_TORCH_OPS_EXTENSION
            if extension_name == "marlin_bf16"
            else _MARLIN_FP16_TORCH_OPS_EXTENSION
        )
        op = loaded_op(extension, op_name)
        if op is not None:
            return op
    return _extension_api().op(extension_name, op_name)


def marlin_scratch_sizes(
        a: torch.Tensor,
        size_m: int,
        size_k: int,
        use_fp32_reduce: bool,
        has_act_order: bool,
) -> Tuple[int, int]:
    """Return ``(c_tmp_elements, a_tmp_elements)`` for one Marlin shape."""
    op = _marlin_resolve_op(dtype=a.dtype, op_name="marlin_scratch_sizes")
    sizes = op(a, size_m, size_k, use_fp32_reduce, has_act_order)
    if hasattr(sizes, "tolist"):
        sizes = sizes.tolist()
    if not isinstance(sizes, (tuple, list)) or len(sizes) != 2:
        raise RuntimeError(f"Marlin scratch size op returned invalid value: {sizes!r}")
    return int(sizes[0]), int(sizes[1])


MARLIN_DEVICE_PROFILE_FIELDS = (
    "sms",
    "max_shared_mem",
    "capability_major",
    "capability_minor",
    "l2_cache_size",
    "max_threads_per_sm",
    "has_tensor_memory",
)


def marlin_device_profile(
        device: Optional[Union[int, str, torch.device]] = None,
        dtype: torch.dtype = torch.float16,
) -> Dict[str, int]:
    """Return the cached device profile Marlin uses to pick a kernel.

    Probed once per device inside the extension, so repeated calls are cheap.
    ``has_tensor_memory`` reports tcgen05 tensor memory, which the datacenter
    Blackwell parts have and the consumer ones do not.
    """
    if IS_ROCM or not torch.cuda.is_available():
        raise RuntimeError("Marlin device profile requires CUDA.")
    if device is None:
        target = torch.device("cuda", torch.cuda.current_device())
    else:
        # Torch narrows device indices and wraps values such as
        # `cuda:256` to device 0. Retain the original ordinal before parsing.
        raw_index = device if isinstance(device, int) and not isinstance(device, bool) else None
        if isinstance(device, str) and device.startswith("cuda:"):
            ordinal = device[5:]
            if ordinal.isdecimal() or (ordinal.startswith("-") and ordinal[1:].isdecimal()):
                raw_index = int(ordinal)
        if raw_index is not None and raw_index < 0:
            count = torch.cuda.device_count()
            raise ValueError(
                f"Marlin device profile: device index {raw_index} is out of range "
                f"[0, {count})."
            )
        # A bare ordinal names a CUDA device here. ``torch.device(int)`` instead
        # resolves it against the current accelerator, which raises when torch
        # sees no accelerator and picks another backend on a mixed host.
        target = torch.device("cuda", raw_index) if isinstance(device, int) and not isinstance(device, bool) else torch.device(device)
        if target.type != "cuda":
            raise ValueError(
                f"Marlin device profile requires a CUDA device, got {target!r}."
            )
        explicit_index = raw_index if raw_index is not None else target.index
        if explicit_index is not None:
            count = torch.cuda.device_count()
            if explicit_index < 0 or explicit_index >= count:
                raise ValueError(
                    f"Marlin device profile: device index {explicit_index} is out of range "
                    f"[0, {count})."
                )
    # An explicit index must survive as-is: `0` is falsy, and treating it as
    # "unset" silently profiles whatever device happens to be current. `cuda`
    # without an index follows torch's own convention and means the current one.
    index = target.index if target.index is not None else torch.cuda.current_device()
    op = _marlin_resolve_op(dtype=dtype, op_name="marlin_device_profile")
    values = op(index)
    if hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (tuple, list)) or len(values) != len(MARLIN_DEVICE_PROFILE_FIELDS):
        raise RuntimeError(f"Marlin device profile op returned invalid value: {values!r}")
    return dict(zip(MARLIN_DEVICE_PROFILE_FIELDS, (int(value) for value in values)))


# Validate marlin support
def _validate_marlin_device_support(device: Optional[torch.device] = None) -> bool:
    """
    Validates if the current device is compatible for Marlin.
    ref: https://github.com/IST-DASLab/marlin?tab=readme-ov-file#requirements

    Returns:
        bool: indicates if CUDA device is compatible for Marlin
    """
    if IS_ROCM or not torch.cuda.is_available():
        return False
    target = torch.device(device) if device is not None else None
    major, minor = (
        torch.cuda.get_device_capability(target)
        if target is not None
        else torch.cuda.get_device_capability()
    )
    return _marlin_capability_supported(major, minor)


def marlin_is_k_full(act_order: bool, is_row_parallel: bool) -> bool:
    return (not act_order) or (act_order and not is_row_parallel)


def marlin_repeat_scales_on_all_ranks(act_order: bool, group_size: int,
                                      is_row_parallel: bool) -> bool:
    # Need to repeat scales on every rank if act_ordering or
    # channelwise and RowParallelLinear
    is_channelwise = group_size == -1
    return act_order or (is_channelwise and is_row_parallel)


def marlin_make_workspace_new(device: torch.device,
                              max_blocks_per_sm: int = 1) -> torch.Tensor:
    # In the new marlin kernel, we use the num of threadblocks as workspace
    # size. The num of threadblocks is sms_count * max_blocks_per_sm.
    # Some kernels require a larger fixed minimum than the SM count on
    # lower-SM but still-supported GPUs, so clamp to that floor.
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    workspace_blocks = max(sms * max_blocks_per_sm, 128)
    return torch.zeros(workspace_blocks,
                       dtype=torch.int,
                       device=device,
                       requires_grad=False)


_CUDA_GET_CURRENT_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def marlin_stream_key(device: torch.device) -> int:
    """Identify the CUDA stream currently active on ``device``.

    ``torch.cuda.current_stream()`` builds a Python wrapper on every call
    (~6 us), which is a large fraction of a decode-sized Marlin launch. The
    raw handle is the same identity the kernel sees and costs a C call.
    """

    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    if _CUDA_GET_CURRENT_RAW_STREAM is not None:
        try:
            return int(_CUDA_GET_CURRENT_RAW_STREAM(index))
        except Exception:  # pragma: no cover - fallback for other torch builds
            pass
    return int(torch.cuda.current_stream(index).cuda_stream)


def marlin_stream_workspace(module) -> torch.Tensor:
    """Return the Marlin lock workspace that belongs to the calling stream.

    ``gptq_marlin.cu`` spins on, advances, and resets the ``int32`` counters in
    this buffer (``locks_off = blockIdx.x``). One buffer per module therefore
    lets two streams serving the same module consume each other's counter
    values: the launches either deadlock in ``barrier_acquire`` or fold a
    partial sum, so an identical input can return a different result depending
    on what else is running (#4683). ``QQQLinear._split_k_locks`` allocates per
    call for the same reason (#4665); Marlin keeps one buffer per stream, so
    the steady state costs a dictionary lookup instead of an allocation.

    Every launch returns the counters to zero, so a cached buffer is reused
    as-is. ``module.workspace`` stays the canonical, checkpoint-visible buffer
    (``models/fusion.py`` validates and clones it); it is simply no longer the
    one a launch borrows.
    """

    workspace = getattr(module, "workspace", None)
    if workspace is None or workspace.numel() == 0:
        # ``forward`` asserts on this with an actionable message.
        return workspace

    device = workspace.device
    key = marlin_stream_key(device)
    cache = getattr(module, "_marlin_stream_workspaces", None)
    if cache is None:
        cache = {}
        module._marlin_stream_workspaces = cache

    cached = cache.get(key)
    if (
        cached is not None
        and cached.device == device
        and cached.numel() == workspace.numel()
    ):
        return cached

    # A fresh zeroed buffer on this stream: the memset and the launch are
    # ordered on the same stream, so the counters are visible as zero.
    cached = torch.zeros_like(workspace)
    cache[key] = cached
    return cached


def _round_up(value: int, multiple: int) -> int:
    """Round value up to the next multiple."""
    return ((value + multiple - 1) // multiple) * multiple


# Marlin accepts either orientation of its 64 x 128 thread tile.
def marlin_is_tile_aligned(size_n: int, size_k: int) -> bool:
    return (
        size_n % 64 == 0 and size_k % 128 == 0
    ) or (
        size_n % 128 == 0 and size_k % 64 == 0
    )


def marlin_padded_nk(size_n: int, size_k: int,
                     group_size: int = -1) -> Tuple[int, int]:
    """Return the smallest N/K pair supported by a Marlin thread tile.

    Padded K consumes zero activations; padded N uses zero scales, so neither
    region changes the logical output.
    """
    group = group_size if group_size > 0 else 1
    # Try both tile orientations and keep the one with the least padded work.
    candidates = (
        (_round_up(size_n, 64), _round_up(size_k, math.lcm(128, group))),
        (_round_up(size_n, 128), _round_up(size_k, math.lcm(64, group))),
    )
    padded_nk = min(candidates, key=lambda nk: (nk[0] * nk[1], nk[0] + nk[1]))
    if padded_nk != (size_n, size_k):
        log.warn.once(
            "Marlin is padding a tile-misaligned weight shape. Activations "
            "and outputs for this layer are padded and sliced on each forward; "
            "performance may be degraded."
        )
    return padded_nk


def marlin_pad_qweight(qweight: torch.Tensor, size_n: int, size_k: int,
                       padded_n: int, padded_k: int) -> torch.Tensor:
    """Zero-pad a GPTQ-layout packed weight before Marlin repacking."""
    if (padded_n, padded_k) == (size_n, size_k):
        return qweight
    # Each packed row stores pack_factor consecutive K values.
    pack_factor = size_k // qweight.size(0)
    return torch.nn.functional.pad(
        qweight,
        (0, padded_n - size_n, 0, (padded_k - size_k) // pack_factor),
    )


def marlin_pad_awq_qweight(qweight: torch.Tensor, size_n: int, size_k: int,
                           padded_n: int, padded_k: int,
                           num_bits: int) -> torch.Tensor:
    """Zero-pad an AWQ-layout packed weight before Marlin repacking."""
    pack_factor = 32 // num_bits
    expected_shape = (size_k, size_n // pack_factor)
    if tuple(qweight.shape) != expected_shape:
        raise ValueError(
            f"AWQ qweight shape must be {expected_shape}, got {tuple(qweight.shape)}."
        )
    if (padded_n, padded_k) == (size_n, size_k):
        return qweight
    return torch.nn.functional.pad(
        qweight,
        (0, (padded_n - size_n) // pack_factor, 0, padded_k - size_k),
    )


def marlin_pad_packed_qzeros(qzeros: torch.Tensor, size_n: int, size_k: int,
                             padded_n: int, padded_k: int, group_size: int,
                             num_bits: int, *,
                             layout: str = "Packed") -> torch.Tensor:
    """Zero-pad packed zero-point words to the padded group and N extents.

    GPTQ and AWQ both store ``pack_factor`` consecutive output lanes per int32
    word along N, so one helper pads either checkpoint layout before the Marlin
    zero-point permutation. ``size_k`` is the logical input width and the group
    count follows ``group_size`` (``-1`` is one channelwise group). Zero
    padding keeps padded columns and groups inert once the matching weights and
    scales are also zero.
    """
    pack_factor = 32 // num_bits
    groups = size_k // group_size if group_size > 0 else 1
    padded_groups = padded_k // group_size if group_size > 0 else 1
    expected_shape = (groups, size_n // pack_factor)
    if tuple(qzeros.shape) != expected_shape:
        raise ValueError(
            f"{layout} qzeros shape must be {expected_shape}, got {tuple(qzeros.shape)}."
        )
    if (padded_n, padded_k) == (size_n, size_k):
        return qzeros
    return torch.nn.functional.pad(
        qzeros,
        (0, (padded_n - size_n) // pack_factor, 0, padded_groups - groups),
    )


def marlin_pad_awq_qzeros(qzeros: torch.Tensor, size_n: int, size_k: int,
                          padded_n: int, padded_k: int, group_size: int,
                          num_bits: int) -> torch.Tensor:
    """Zero-pad AWQ packed zero-points to the padded group and N extents."""
    return marlin_pad_packed_qzeros(
        qzeros,
        size_n,
        size_k,
        padded_n,
        padded_k,
        group_size,
        num_bits,
        layout="AWQ",
    )


def marlin_pad_scales(scales: torch.Tensor, size_n: int, size_k: int,
                      padded_n: int, padded_k: int,
                      group_size: int) -> torch.Tensor:
    """Zero-pad scale rows and columns to the padded Marlin shape."""
    if (padded_n, padded_k) == (size_n, size_k):
        return scales
    # Extra K groups need zero scales so padded weights stay inactive.
    pad_rows = padded_k // group_size - scales.size(0) if group_size > 0 else 0
    if pad_rows < 0:
        raise ValueError("Padded Marlin K cannot contain fewer scale groups.")
    return torch.nn.functional.pad(
        scales, (0, padded_n - size_n, 0, pad_rows)
    )


def marlin_pad_dim(x: torch.Tensor, size: int, padded: int) -> torch.Tensor:
    """Zero-pad the last tensor dimension when a Marlin tile requires it."""
    if padded == size:
        return x
    return torch.nn.functional.pad(x, (0, padded - size))


def marlin_unpad_output(output: torch.Tensor, size_n: int,
                        padded_n: int) -> torch.Tensor:
    """Slice a padded Marlin result back to its logical output width."""
    if padded_n == size_n:
        return output
    return output[..., :size_n].contiguous()


def update_tensor_inplace(dst: torch.Tensor, src: torch.Tensor):
    assert dst.dtype == src.dtype, "Tensors must have the same dtype"

    with torch.no_grad():
        # Mutating a registered Parameter must bypass autograd bookkeeping.
        dst.as_strided_(src.shape, src.stride())

        # If not the same underlying storage move tensor data
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
            del src


# Newly generated tensors need to replace existing tensors that are
# already registered as parameters by vLLM (and won't be freed)
def replace_parameter(mod: torch.nn.Module, name: str,
                      new: Union[torch.Tensor, torch.nn.Parameter]) -> None:
    old = getattr(mod, name)
    if type(old) is type(new) and old.dtype == new.dtype and \
            old.untyped_storage().nbytes() == new.untyped_storage().nbytes():
        # If we can just update in-place to avoid re-registering
        #   can be faster if the underlying storage is the same
        update_tensor_inplace(old, new)
    else:
        # Fallback re-register parameter, convert to Parameter if necessary
        # this not only ensures we don't register a tensor as a parameter, but
        # also ensures that all parameter subclasses get re-registered as
        # parameters for `torch.compile` compatibility
        if not isinstance(new, torch.nn.Parameter):
            new = torch.nn.Parameter(new, requires_grad=False)
        mod.register_parameter(name,
                               torch.nn.Parameter(new, requires_grad=False))


def _transform_param(layer: torch.nn.Module, name: Optional[str],
                     fn: Callable) -> None:
    if name is not None and getattr(layer, name, None) is not None:
        old_param = getattr(layer, name)
        new_param = fn(old_param)
        # replace the parameter with torch.nn.Parameter for TorchDynamo
        # compatibility
        replace_parameter(
            layer, name,
            torch.nn.Parameter(new_param.data, requires_grad=False))


def marlin_sort_g_idx(
        g_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    g_idx_sort_indices = torch.argsort(g_idx, stable=True).to(torch.int)
    return g_idx[g_idx_sort_indices], g_idx_sort_indices


def marlin_make_empty_g_idx(device: torch.device) -> torch.Tensor:
    return torch.nn.Parameter(torch.empty(0, dtype=torch.int, device=device),
                              requires_grad=False)


# Newly generated tensors need to replace existing tensors that are
# already registered as parameters by vLLM (and won't be freed)
def replace_tensor(layer: torch.nn.Module, name: str,
                   new_t: torch.Tensor) -> None:
    # It is important to use resize_() here since it ensures
    # the same buffer is reused
    getattr(layer, name).resize_(new_t.shape)
    getattr(layer, name).copy_(new_t)
    del new_t


def marlin_permute_scales(s: torch.Tensor, size_k: int, size_n: int,
                          group_size: int) -> torch.Tensor:
    scale_perm, scale_perm_single = _get_scale_perm_tensors(s.device)
    if group_size < size_k and group_size != -1:
        s = s.reshape((-1, len(scale_perm))).index_select(1, scale_perm)
    else:
        s = s.reshape((-1, len(scale_perm_single))).index_select(1, scale_perm_single)
    s = s.reshape((-1, size_n)).contiguous()

    return s


def marlin_interleave_8bit_scales(marlin_scales: torch.Tensor) -> torch.Tensor:
    """Pack Marlin-permuted 8-bit group scales into the kernel's paired layout.

    ``marlin_template.h`` reads 8-bit scales (``is_8bit_scale``: E8M0 for
    MXFP4/MXFP8, E4M3 for NVFP4) two groups at a time. One 16-bit slot holds the
    scales of two adjacent groups, and each thread's 8 scales are reordered for
    ``dequant_fp8_scales``. The input is the output of ``marlin_permute_scales``
    as a ``(groups, size_n)`` tensor of any 1-byte dtype; the result keeps that
    dtype and shape.
    """

    if marlin_scales.element_size() != 1:
        raise ValueError("marlin_interleave_8bit_scales expects a 1-byte scale tensor")
    if marlin_scales.size(0) % 2 != 0:
        raise ValueError("8-bit Marlin scales need an even number of groups along K")
    groups = marlin_scales.size(0)
    # Each thread consumes 8 scales; pair groups (2g, 2g+1) per 8-scale chunk.
    s = marlin_scales.view(groups // 2, 2, -1, 8).permute(0, 2, 1, 3).reshape(groups, -1)
    # Match the byte order dequant_fp8_scales expands into scalar_t2 pairs.
    return s.view(-1, 4)[:, [0, 2, 1, 3]].reshape(groups, -1).contiguous()


def pack_fp8_to_int32(fp8_weight: torch.Tensor) -> torch.Tensor:
    """Pack an ``(N, K)`` float8_e4m3fn weight into the ``(K // 4, N)`` int32 GPTQ layout."""

    if fp8_weight.dtype != torch.float8_e4m3fn or fp8_weight.ndim != 2:
        raise ValueError("pack_fp8_to_int32 expects a 2-D float8_e4m3fn (N, K) weight")
    if fp8_weight.shape[1] % 4 != 0:
        raise ValueError("pack_fp8_to_int32 needs K divisible by 4")
    return fp8_weight.contiguous().view(torch.int32).T.contiguous()


MXFP8_GROUP_SIZE = 32


def _microscaling_marlin_prepare(
    packed: torch.Tensor, scales: torch.Tensor, size_k: int, size_n: int, num_bits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    scale_shape = (size_n, size_k // MXFP8_GROUP_SIZE)
    if scales.dtype != torch.float8_e8m0fnu or scales.shape != scale_shape:
        raise ValueError(
            f"MXFP{num_bits} scales must be float8_e8m0fnu with shape {scale_shape}, "
            f"got {scales.dtype} {tuple(scales.shape)}"
        )
    if size_k % MXFP8_GROUP_SIZE != 0:
        raise ValueError(f"MXFP{num_bits} needs in_features divisible by {MXFP8_GROUP_SIZE}, got {size_k}")

    qweight = gptq_marlin_repack(
        packed,
        perm=torch.empty(0, dtype=torch.int32, device=packed.device),
        size_k=size_k,
        size_n=size_n,
        num_bits=num_bits,
        dtype=torch.bfloat16,
    )
    # Permute the raw exponent bytes so no float round trip can touch them.
    marlin_scales = marlin_permute_scales(
        scales.view(torch.uint8).T.contiguous(), size_k=size_k, size_n=size_n,
        group_size=MXFP8_GROUP_SIZE,
    )
    marlin_scales = marlin_interleave_8bit_scales(marlin_scales)
    return qweight, marlin_scales.view(torch.float8_e8m0fnu)


def mxfp4_marlin_prepare(
    weight: torch.Tensor, scales: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Repack low-nibble-first FP4 weights and per-row E8M0 scales for Marlin."""
    if weight.ndim != 2 or weight.dtype not in (torch.uint8, torch.int8) or weight.size(1) % 4:
        raise ValueError("MXFP4 expects a 2-D byte tensor holding eight FP4 values per int32 word")
    size_n, packed_k = weight.shape
    packed = weight.contiguous().view(torch.int32).T.contiguous()
    return _microscaling_marlin_prepare(packed, scales, 2 * packed_k, size_n, 4)


def mxfp8_marlin_prepare(
    weight: torch.Tensor, scales: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert an OCP MXFP8 weight into Marlin's bf16 ``kFE4M3fn`` + ``kFE8M0fnu`` operands.

    ``weight`` is ``(N, K)`` float8_e4m3fn and ``scales`` is ``(N, K // 32)``
    float8_e8m0fnu, so the dequantized weight is ``weight * 2 ** (scale - 127)``.
    Returns ``(marlin_qweight, marlin_scales)`` for ``gptq_marlin_gemm`` with
    ``b_q_type = scalar_types.float8_e4m3fn`` and bfloat16 activations.
    """

    packed = pack_fp8_to_int32(weight)
    size_n, size_k = weight.shape
    return _microscaling_marlin_prepare(packed, scales, size_k, size_n, 8)


def get_scale_perms():
    scale_perm: List[int] = []
    for i in range(8):
        scale_perm.extend([i + 8 * j for j in range(8)])
    scale_perm_single: List[int] = []
    for i in range(4):
        scale_perm_single.extend(
            [2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
    return scale_perm, scale_perm_single


# Cache pre-materialized permutation index tensors per device to avoid
# converting the constant Python lists on every Marlin scales/bias call.
_SCALE_PERM_TENSOR_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}
_SCALE_PERM_TENSOR_LOCK = threading.Lock()


def _get_scale_perm_tensors(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (scale_perm, scale_perm_single) index tensors on `device`."""
    cache = _SCALE_PERM_TENSOR_CACHE.get(device)
    if cache is not None:
        return cache

    with _SCALE_PERM_TENSOR_LOCK:
        cache = _SCALE_PERM_TENSOR_CACHE.get(device)
        if cache is None:
            scale_perm, scale_perm_single = get_scale_perms()
            perm_t = torch.tensor(scale_perm, device=device, dtype=torch.long)
            perm_single_t = torch.tensor(scale_perm_single, device=device, dtype=torch.long)
            cache = (perm_t, perm_single_t)
            _SCALE_PERM_TENSOR_CACHE[device] = cache
    return cache

def maybe_warn_marlin_atomic_add_env():
    if torch.compiler.is_dynamo_compiling():
        return

    # log.info_once(
    #     "Marlin kernel can achieve better performance for small size_n "
    #     "with experimental use_atomic_add feature.")


def maybe_warn_marlin_atomic_add(device, dtype):
    if torch.compiler.is_dynamo_compiling():
        return
    device_capability = torch.cuda.get_device_capability(device)
    if device_capability[0] < 9 and dtype == torch.bfloat16:
        log.info_once(
            "You are running Marlin kernel with bf16 on GPUs before SM90. "
            "You can consider change to fp16 to achieve better performance "
            "if possible.")


def should_use_atomic_add_reduce(m: int, n: int, k: int, device: torch.device,
                                 dtype: torch.dtype) -> bool:
    # the performance of atomicAdd is better than global reduce
    # only when m*n is small and k is large
    if n >= 2048 or k < 2048 or device.type != "cuda":
        return False

    # sm8x doesn't support atomicAdd + bfloat16 natively
    device_capability = torch.cuda.get_device_capability(device)
    if device_capability[0] < 9 and dtype == torch.bfloat16:
        maybe_warn_marlin_atomic_add(device, dtype)
        return False

    return True


def apply_gptq_marlin_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zp: torch.Tensor,
        g_idx: torch.Tensor,
        g_idx_sort_indices: torch.Tensor,
        workspace: torch.Tensor,
        wtype: ScalarType,
        output_size_per_partition: int,
        input_size_per_partition: int,
        is_k_full: bool,
        bias: Optional[torch.Tensor] = None,
        use_fp32_reduce: bool = True,
        use_atomics: bool = False,

) -> torch.Tensor:
    # Source projections can be column views into fused packed storage.
    # Materialize only for this separate call; never retain the copies.
    weight = weight.contiguous()
    weight_scale = weight_scale.contiguous()
    weight_zp = weight_zp.contiguous()
    # Marlin's GEMM requires a unit stride on the contraction axis. A
    # transposed prefill view (for example Mamba's ``scan_output``) collapses
    # to a 2-D view with stride(-1) > 1; copy only in that case.
    if input.stride(-1) != 1:
        input = input.contiguous()
    reshaped_x = input.reshape(-1, input.shape[-1])
    out_shape = input.shape[:-1] + (output_size_per_partition,)

    use_atomics = use_atomics and should_use_atomic_add_reduce(m=reshaped_x.size(0),
                                                  n=output_size_per_partition,
                                                  k=reshaped_x.size(1),
                                                  device=input.device,
                                                  dtype=input.dtype)

    output = gptq_marlin_gemm(reshaped_x,
                              None,
                              weight,
                              bias,
                              weight_scale,
                              None,
                              weight_zp,
                              g_idx,
                              g_idx_sort_indices,
                              workspace,
                              wtype,
                              size_m=reshaped_x.shape[0],
                              size_n=output_size_per_partition,
                              size_k=input_size_per_partition,
                              is_k_full=is_k_full,
                              use_atomic_add=use_atomics,
                              use_fp32_reduce=use_fp32_reduce,
                              is_zp_float=False)

    return output.reshape(out_shape)


def apply_gptq_marlin_linear_padded(
        *,
        tile_padding: Tuple[int, int],
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zp: torch.Tensor,
        g_idx: torch.Tensor,
        g_idx_sort_indices: torch.Tensor,
        workspace: torch.Tensor,
        wtype: ScalarType,
        output_size_per_partition: int,
        input_size_per_partition: int,
        is_k_full: bool,
        bias: Optional[torch.Tensor] = None,
        use_fp32_reduce: bool = True,
        use_atomics: bool = False,
) -> torch.Tensor:
    """Pad one tile-misaligned GEMM around the unchanged Marlin hot path."""
    padded_n, padded_k = tile_padding
    padded_input = marlin_pad_dim(input, input_size_per_partition, padded_k)
    output = apply_gptq_marlin_linear(
        input=padded_input,
        weight=weight,
        weight_scale=weight_scale,
        weight_zp=weight_zp,
        g_idx=g_idx,
        g_idx_sort_indices=g_idx_sort_indices,
        workspace=workspace,
        wtype=wtype,
        output_size_per_partition=padded_n,
        input_size_per_partition=padded_k,
        is_k_full=is_k_full,
        bias=bias,
        use_fp32_reduce=use_fp32_reduce,
        use_atomics=use_atomics,
    )
    return marlin_unpad_output(output, output_size_per_partition, padded_n)


def apply_awq_marlin_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zp: torch.Tensor,
        g_idx: torch.Tensor,
        g_idx_sort_indices: torch.Tensor,
        workspace: torch.Tensor,
        quant_type: ScalarType,
        output_size_per_partition: int,
        input_size_per_partition: int,
        bias: Optional[torch.Tensor] = None,
        use_fp32_reduce: bool = True) -> torch.Tensor:
    weight = weight.contiguous()
    weight_scale = weight_scale.contiguous()
    weight_zp = weight_zp.contiguous()
    # Marlin's GEMM requires a unit stride on the contraction axis. A
    # transposed prefill view (for example Mamba's ``scan_output``) collapses
    # to a 2-D view with stride(-1) > 1; copy only in that case.
    if input.stride(-1) != 1:
        input = input.contiguous()
    reshaped_x = input.reshape(-1, input.shape[-1])
    out_shape = input.shape[:-1] + (output_size_per_partition,)

    use_atomic_add = not use_fp32_reduce and should_use_atomic_add_reduce(m=reshaped_x.size(0),
                                                  n=output_size_per_partition,
                                                  k=reshaped_x.size(1),
                                                  device=input.device,
                                                  dtype=input.dtype)

    output = gptq_marlin_gemm(reshaped_x,
                              None,
                              weight,
                              bias,
                              weight_scale,
                              None,
                              weight_zp,
                              g_idx,
                              g_idx_sort_indices,
                              workspace,
                              quant_type,
                              size_m=reshaped_x.shape[0],
                              size_n=output_size_per_partition,
                              size_k=input_size_per_partition,
                              use_atomic_add=use_atomic_add,
                              use_fp32_reduce=use_fp32_reduce,
                              is_zp_float=False)

    return output.reshape(out_shape)


def apply_awq_marlin_linear_padded(
        *,
        tile_padding: Tuple[int, int],
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zp: torch.Tensor,
        g_idx: torch.Tensor,
        g_idx_sort_indices: torch.Tensor,
        workspace: torch.Tensor,
        quant_type: ScalarType,
        output_size_per_partition: int,
        input_size_per_partition: int,
        bias: Optional[torch.Tensor] = None,
        use_fp32_reduce: bool = True,
) -> torch.Tensor:
    """Pad one AWQ GEMM around the unchanged Marlin call path."""
    padded_n, padded_k = tile_padding
    padded_input = marlin_pad_dim(input, input_size_per_partition, padded_k)
    output = apply_awq_marlin_linear(
        input=padded_input,
        weight=weight,
        weight_scale=weight_scale,
        weight_zp=weight_zp,
        g_idx=g_idx,
        g_idx_sort_indices=g_idx_sort_indices,
        workspace=workspace,
        quant_type=quant_type,
        output_size_per_partition=padded_n,
        input_size_per_partition=padded_k,
        bias=bias,
        use_fp32_reduce=use_fp32_reduce,
    )
    return marlin_unpad_output(output, output_size_per_partition, padded_n)


def gptq_marlin_gemm(a: torch.Tensor,
                     c: Optional[torch.Tensor],
                     b_q_weight: torch.Tensor,
                     b_bias: Optional[torch.Tensor],
                     b_scales: torch.Tensor,
                     global_scale: Optional[torch.Tensor],
                     b_zeros: Optional[torch.Tensor],
                     g_idx: Optional[torch.Tensor],
                     perm: Optional[torch.Tensor],
                     workspace: torch.Tensor,
                     b_q_type: ScalarType,
                     size_m: int,
                     size_n: int,
                     size_k: int,
                     is_k_full: bool = True,
                     use_atomic_add: bool = False,
                     use_fp32_reduce: bool = False,
                     is_zp_float: bool = False,
                     c_tmp: Optional[torch.Tensor] = None,
                     a_tmp: Optional[torch.Tensor] = None,
                     thread_k: int = -1,
                     thread_n: int = -1,
                     num_threads: int = -1) -> torch.Tensor:
    """Launch the Marlin GEMM.

    ``thread_k``/``thread_n``/``num_threads`` select an explicit thread tile
    instead of the shape planner; the defaults keep auto selection. They exist
    so tests and tuning can compare two tiles on the same operands.
    """
    # The context owns the lock workspace as well as the optional
    # reduction/activation buffers for the duration of this call.
    context = active_marlin_scratch_context()
    context_borrowed = False
    if context is not None:
        if c_tmp is not None or a_tmp is not None:
            raise ValueError(
                "Explicit Marlin scratch cannot be mixed with MarlinScratchContext"
            )
        # The backend's empty-M short circuit must remain untouched.  This
        # also avoids capacity queries and manager allocations for M == 0.
        if a.ndim < 2 or a.shape[0] == 0 or a.shape[1] == 0:
            context._check_owner()
            use_owned_scratch = False
        else:
            has_act_order = bool(
                g_idx is not None
                and perm is not None
                and g_idx.numel() > 0
                and perm.numel() > 0
            )
            c_tmp, a_tmp, context_workspace = context.acquire(
                a,
                size_m=size_m,
                size_k=size_k,
                use_fp32_reduce=use_fp32_reduce,
                has_act_order=has_act_order,
            )
            workspace = context_workspace
            context_borrowed = True
            use_owned_scratch = c_tmp is not None or a_tmp is not None
    else:
        use_owned_scratch = c_tmp is not None or a_tmp is not None

    try:
        if _marlin_runtime_dtype(a.dtype) == torch.bfloat16:
            op_name = "gptq_marlin_gemm_bf16"
        else:
            op_name = "gptq_marlin_gemm_fp16"

        op = _marlin_resolve_op(
            dtype=a.dtype,
            op_name=op_name,
        )
        tile_override = thread_k != -1 or thread_n != -1 or num_threads != -1
        if not use_owned_scratch and not tile_override:
            return op(
                a, c, b_q_weight, b_bias, b_scales, global_scale, b_zeros,
                g_idx, perm, workspace, b_q_type.id, size_m, size_n, size_k,
                is_k_full, use_atomic_add, use_fp32_reduce, is_zp_float,
            )
        arguments = (
            a,
            c,
            b_q_weight,
            b_bias,
            b_scales,
            global_scale,
            b_zeros,
            g_idx,
            perm,
            workspace,
            b_q_type.id,
            size_m,
            size_n,
            size_k,
            is_k_full,
            use_atomic_add,
            use_fp32_reduce,
            is_zp_float,
        )
        if use_owned_scratch and tile_override:
            return op(*arguments, c_tmp, a_tmp, thread_k, thread_n, num_threads)
        if use_owned_scratch:
            # Keep the historical 20-argument caller-owned scratch ABI.
            return op(*arguments, c_tmp, a_tmp)
        # An explicit tile is appended after the optional scratch pair.
        return op(*arguments, None, None, thread_k, thread_n, num_threads)
    finally:
        if context_borrowed:
            context.release()


# gptq_marlin
def gptq_marlin_repack(b_q_weight: torch.Tensor, perm: torch.Tensor,
                       size_k: int, size_n: int,
                       num_bits: int,
                       dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    op = _marlin_resolve_op(
        dtype=dtype,
        op_name="gptq_marlin_repack",
    )
    return op(b_q_weight, perm, size_k, size_n, num_bits)


def awq_marlin_repack(b_q_weight: torch.Tensor,
                      size_k: int,
                      size_n: int,
                      num_bits: int,
                      dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    op = _marlin_resolve_op(
        dtype=dtype,
        op_name="awq_marlin_repack",
    )
    return op(b_q_weight, size_k, size_n, num_bits)


def get_pack_factor(num_bits):
    assert 32 % num_bits == 0, f"Unsupported num_bits = {num_bits}"
    return 32 // num_bits


def _argsort(values):
    """Return the indices that sort ``values`` (NumPy ``argsort`` equivalent)."""
    return sorted(range(len(values)), key=values.__getitem__)


def pack_cols(
        q_w: torch.Tensor,
        num_bits: int,
        size_k: int,
        size_n: int,
):
    assert q_w.shape == (size_k, size_n)

    pack_factor = get_pack_factor(num_bits)
    assert size_n % pack_factor == 0

    orig_device = q_w.device

    # Pack on CPU in int32 words. A left shift of a signed int32 wraps exactly
    # like NumPy's uint32 shift, and the fields are disjoint, so summing the
    # shifted views equals OR-ing them. One reshape replaces the per-field loop.
    q_w = q_w.detach().to(device="cpu", dtype=torch.int32).contiguous()
    fields = q_w.view(size_k, size_n // pack_factor, pack_factor)
    shifts = torch.arange(pack_factor, dtype=torch.int32) * num_bits
    q_res = (fields << shifts).sum(dim=2, dtype=torch.int32)

    return q_res.to(orig_device).contiguous()


_MARLIN_SCALE_CAST_CHECK_BYTES = 2 << 20


def marlin_scale_cast_is_exact(scales: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether Marlin's activation-matched scale dtype preserves the checkpoint values.

    The round-trip check runs in bounded row chunks so a large FP32 scale
    tensor does not allocate two full-width temporary casts at once.
    """
    if scales.dtype == dtype or scales.numel() == 0:
        return True
    if scales.ndim == 0:
        return torch.equal(scales, scales.to(dtype).to(scales.dtype))

    rows = scales.shape[0]
    row_elements = scales.numel() // rows
    row_bytes = max(1, row_elements * scales.element_size())
    rows_per_chunk = max(1, _MARLIN_SCALE_CAST_CHECK_BYTES // row_bytes)
    for start in range(0, rows, rows_per_chunk):
        chunk = scales[start:start + rows_per_chunk]
        if not torch.equal(chunk, chunk.to(dtype).to(scales.dtype)):
            return False
    return True


def unpack_cols(
        packed_q_w: torch.Tensor,
        num_bits: int,
        size_k: int,
        size_n: int,
):
    pack_factor = get_pack_factor(num_bits)
    assert size_n % pack_factor == 0
    assert packed_q_w.shape == (
        size_k, size_n // pack_factor
    ), "packed_q_w.shape = {} size_k = {}, size_n = {} pack_Factor = {}".format(
        packed_q_w.shape, size_k, size_n, pack_factor)

    orig_device = packed_q_w.device

    # Decode every field of every word at once. An arithmetic int32 shift can
    # sign-extend for the topmost field, but ``& mask`` discards those bits, so
    # the result matches the old uint32 loop exactly.
    packed_q_w_cpu = packed_q_w.detach().to(device="cpu", dtype=torch.int32).contiguous()
    mask = (1 << num_bits) - 1
    shifts = torch.arange(pack_factor, dtype=torch.int32) * num_bits
    words = packed_q_w_cpu.view(size_k, size_n // pack_factor, 1)
    q_res = ((words >> shifts) & mask).view(size_k, size_n)

    return q_res.to(orig_device).contiguous()


_MARLIN_ZERO_POINT_CPU_CHUNK_BYTES = 4 << 20
_MARLIN_ZERO_POINT_GPU_CHUNK_BYTES = 256 << 10


def _marlin_zero_point_source_map(num_bits: int, *, awq: bool) -> Tuple[int, ...]:
    """Map a Marlin zero-point lane to its source column inside a 64 block."""
    if num_bits == 4:
        interleave = (0, 2, 4, 6, 1, 3, 5, 7)
    elif num_bits == 8:
        interleave = (0, 2, 1, 3)
    else:
        raise Exception("num_bits must be 4 or 8, got {}".format(num_bits))

    scale_perm, _ = get_scale_perms()
    pack_factor = 32 // num_bits
    logical = [
        scale_perm[(column // pack_factor) * pack_factor + interleave[column % pack_factor]]
        for column in range(len(scale_perm))
    ]
    if awq and num_bits == 4:
        # Undo AWQ's interleave inside each 8-lane word.
        undo_interleave = _argsort([0, 2, 4, 6, 1, 3, 5, 7])
        return tuple(
            (source // 8) * 8 + undo_interleave[source % 8] for source in logical
        )
    return tuple(logical)


def _marlin_zero_point_chunk_rows(size_k: int, size_n: int) -> int:
    row_bytes = max(1, size_n * 4)
    return max(1, min(size_k, _MARLIN_ZERO_POINT_CPU_CHUNK_BYTES // row_bytes))


def _marlin_zero_point_gpu_chunk_rows(size_k: int, size_n: int) -> int:
    row_bytes = max(1, size_n * 4)
    return max(1, min(size_k, _MARLIN_ZERO_POINT_GPU_CHUNK_BYTES // row_bytes))


def _marlin_zero_point_source_index_torch(
        size_n: int, num_bits: int, *, awq: bool, device: torch.device
) -> torch.Tensor:
    if size_n % 64 != 0:
        raise ValueError(f"Marlin zero points need size_n divisible by 64, got {size_n}.")
    source_map = torch.tensor(
        _marlin_zero_point_source_map(num_bits, awq=awq),
        dtype=torch.long,
        device=device,
    )
    columns = torch.arange(size_n, dtype=torch.long, device=device)
    return (columns // 64) * 64 + source_map[columns % 64]


def _marlin_zero_point_source_index(
        size_n: int, num_bits: int, *, awq: bool
) -> np.ndarray:
    """Return the source column index for every output column."""
    if size_n % 64 != 0:
        raise ValueError(f"Marlin zero points need size_n divisible by 64, got {size_n}.")
    source_map = _marlin_zero_point_source_map(num_bits, awq=awq)
    columns = np.arange(size_n, dtype=np.intp)
    return (
        (columns // 64) * 64
        + np.asarray(source_map, dtype=np.intp)[columns % 64]
    )


def _pack_marlin_zero_points_numpy(
        logical: np.ndarray,
        source_index: np.ndarray,
        shifts: np.ndarray,
        pack_factor: int,
) -> np.ndarray:
    """Permute logical zero-point codes and pack them into int32 words."""
    rows = logical.shape[0]
    words = logical.shape[1] // pack_factor
    permuted = logical[:, source_index].reshape(rows, words, pack_factor)
    return np.bitwise_or.reduce(permuted << shifts, axis=2)


def marlin_zero_points(zp: torch.Tensor, size_k: int, size_n: int,
                       num_bits: int) -> torch.Tensor:
    """Permute and pack logical Marlin zero points without device staging.

    The old path permuted the unpacked tensor twice on the GPU and then
    round-tripped the full result through CPU for packing.  Packing now runs
    on bounded row chunks, so only the final packed tensor is allocated on
    the input device.
    """
    pack_factor = 32 // num_bits
    if tuple(zp.shape) != (size_k, size_n):
        raise AssertionError(
            f"marlin_zero_points expects shape {(size_k, size_n)}, got {tuple(zp.shape)}"
        )
    if size_n % pack_factor != 0:
        raise AssertionError(f"size_n={size_n} must be divisible by {pack_factor}")

    device = zp.device
    if device.type == "cuda":
        source_index = _marlin_zero_point_source_index_torch(
            size_n, num_bits, awq=False, device=device
        )
        shifts = torch.arange(
            pack_factor, dtype=torch.int32, device=device
        ) * num_bits
        words = size_n // pack_factor
        packed = torch.empty((size_k, words), dtype=torch.int32, device=device)
        rows_per_chunk = _marlin_zero_point_gpu_chunk_rows(size_k, size_n)
        for start in range(0, size_k, rows_per_chunk):
            stop = min(start + rows_per_chunk, size_k)
            permuted = zp[start:stop].index_select(1, source_index)
            permuted = permuted.reshape(stop - start, words, pack_factor)
            packed[start:stop] = (permuted << shifts).sum(dim=2, dtype=torch.int32)
        return packed

    source_index = _marlin_zero_point_source_index(size_n, num_bits, awq=False)
    shifts = np.arange(pack_factor, dtype=np.uint32) * np.uint32(num_bits)
    words = size_n // pack_factor
    packed = np.empty((size_k, words), dtype=np.uint32)
    rows_per_chunk = _marlin_zero_point_chunk_rows(size_k, size_n)
    for start in range(0, size_k, rows_per_chunk):
        stop = min(start + rows_per_chunk, size_k)
        logical_tensor = (
            zp[start:stop]
            .detach()
            .to(device="cpu", dtype=torch.int32)
            .contiguous()
        )
        logical = logical_tensor.numpy().view(np.uint32)
        packed[start:stop] = _pack_marlin_zero_points_numpy(
            logical, source_index, shifts, pack_factor
        )
    return torch.from_numpy(packed.view(np.int32)).to(device)


def awq_to_marlin_zero_points(q_zp_packed: torch.Tensor, size_k: int,
                              size_n: int, num_bits: int) -> torch.Tensor:
    # AWQ zero-points are quantized and packed on the column dim.  Undoing the
    # AWQ interleave and applying Marlin's permutation are both folded into one
    # source-column map, so the packed checkpoint never expands on the GPU.
    pack_factor = 32 // num_bits
    if tuple(q_zp_packed.shape) != (size_k, size_n // pack_factor):
        raise AssertionError(
            f"packed_q_w.shape = {tuple(q_zp_packed.shape)} size_k = {size_k}, "
            f"size_n = {size_n}, pack_factor = {pack_factor}"
        )

    device = q_zp_packed.device
    words = size_n // pack_factor
    if device.type == "cuda":
        source_index = _marlin_zero_point_source_index_torch(
            size_n, num_bits, awq=True, device=device
        ).reshape(words, pack_factor)
        source_word = source_index // pack_factor
        source_bit = (source_index % pack_factor) * num_bits
        shifts = torch.arange(
            pack_factor, dtype=torch.int32, device=device
        ) * num_bits
        mask = (1 << num_bits) - 1
        packed = torch.empty((size_k, words), dtype=torch.int32, device=device)
        rows_per_chunk = _marlin_zero_point_gpu_chunk_rows(size_k, size_n)
        for start in range(0, size_k, rows_per_chunk):
            stop = min(start + rows_per_chunk, size_k)
            chunk = q_zp_packed[start:stop].to(torch.int32)
            values = (chunk[:, source_word] >> source_bit) & mask
            packed[start:stop] = (values << shifts).sum(dim=2, dtype=torch.int32)
        return packed

    source_index = _marlin_zero_point_source_index(size_n, num_bits, awq=True)
    packed_cpu = (
        q_zp_packed.detach().to(device="cpu", dtype=torch.int32).contiguous()
    )
    words_cpu = packed_cpu.numpy().view(np.uint32)
    source = np.asarray(source_index, dtype=np.intp).reshape(words, pack_factor)
    source_word = (source // pack_factor).astype(np.intp)
    source_bit = ((source % pack_factor) * num_bits).astype(np.uint32)
    shifts = np.arange(pack_factor, dtype=np.uint32) * np.uint32(num_bits)
    mask = np.uint32((1 << num_bits) - 1)
    packed = np.empty((size_k, words), dtype=np.uint32)
    rows_per_chunk = _marlin_zero_point_chunk_rows(size_k, size_n)
    for start in range(0, size_k, rows_per_chunk):
        stop = min(start + rows_per_chunk, size_k)
        words_chunk = words_cpu[start:stop]
        gathered = words_chunk[:, source_word]
        values = (gathered >> source_bit) & mask
        packed[start:stop] = np.bitwise_or.reduce(values << shifts, axis=2)
    return torch.from_numpy(packed.view(np.int32)).to(device)


def marlin_permute_bias(s: torch.Tensor) -> torch.Tensor:
    origin_shape = s.shape
    _, scale_perm_single = _get_scale_perm_tensors(s.device)
    s = s.reshape((-1, len(scale_perm_single))).index_select(1, scale_perm_single)
    return s.reshape(*origin_shape).contiguous()
