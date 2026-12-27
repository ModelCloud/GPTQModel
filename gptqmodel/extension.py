# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING, Callable

import torch

from .utils.logger import setup_logger


if TYPE_CHECKING:
    from .utils.cpp import TorchOpsJitExtension


log = setup_logger()


@dataclass(frozen=True)
class _ExtensionSpec:
    name: str
    aliases: tuple[str, ...]
    resolve: Callable[[], TorchOpsJitExtension]
    supported: Callable[[], bool] | None = None
    unsupported_error: Callable[[], str] | None = None


def _resolve_attr(module_name: str, attr_name: str):
    return getattr(import_module(module_name), attr_name)


def _resolve_extension_attr(module_name: str, attr_name: str) -> TorchOpsJitExtension:
    return _resolve_attr(module_name, attr_name)


def _resolve_extension_factory(module_name: str, attr_name: str) -> TorchOpsJitExtension:
    return _resolve_attr(module_name, attr_name)()


def _host_is_rocm() -> bool:
    """Return whether the process runs on an AMD ROCm host."""

    try:
        return bool(_resolve_attr("gptqmodel.utils.rocm", "IS_ROCM"))
    except Exception:
        return False


def _native_cuda_extension_supported() -> bool:
    """CUDA-only JIT extensions cannot be built by hipcc."""

    return not _host_is_rocm()


_EXTENSION_SPECS = (
    _ExtensionSpec(
        name="pack_block_cpu",
        aliases=("pack_block", "pack"),
        resolve=lambda: _resolve_extension_factory("gptqmodel.utils.cpp", "_pack_block_extension"),
    ),
    _ExtensionSpec(
        name="floatx_cpu",
        aliases=("floatx", "quant_dtype_cpu"),
        resolve=lambda: _resolve_extension_factory("gptqmodel.utils.cpp", "_floatx_cpu_extension"),
    ),
    _ExtensionSpec(
        name="int4_qzero_group_scaled_cpu",
        aliases=(),
        resolve=lambda: _resolve_extension_factory(
            "gptqmodel.utils.cpp", "_int4_qzero_group_scaled_cpu_extension"
        ),
        supported=lambda: _resolve_attr("gptqmodel.utils.cpu_features", "has_avx512_bf16")(),
        unsupported_error=lambda: _resolve_attr("gptqmodel.utils.cpu_features", "avx512_bf16_error")(),
    ),
    _ExtensionSpec(
        name="awq",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.awq", "_AWQ_TORCH_OPS_EXTENSION"),
        supported=_native_cuda_extension_supported,
        unsupported_error=lambda: (
            "The native AWQ JIT extension is CUDA-only and cannot be built by hipcc. "
            "On ROCm use BACKEND.AWQ_GEMM_TRITON (FORMAT.GEMM) or "
            "BACKEND.AWQ_GEMV_TRITON (FORMAT.GEMV), which run the same packed "
            "layouts in Triton; FORMAT.GEMV_FAST/LLM_AWQ run through their "
            "portable Torch readers."
        ),
    ),
    _ExtensionSpec(
        name="qqq",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.qqq", "_QQQ_TORCH_OPS_EXTENSION"),
        supported=_native_cuda_extension_supported,
        unsupported_error=lambda: _resolve_attr(
            "gptqmodel.nn_modules.qlinear.qqq", "QQQ_ROCM_UNSUPPORTED"
        ),
    ),
    _ExtensionSpec(
        name="fitq",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.fitq", "_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.fitq", "host_supported")(),
        unsupported_error=lambda: "FITQ native kernels require CUDA SM80+ or ROCm gfx1200/gfx1201.",
    ),
    _ExtensionSpec(
        name="fitq_cpu",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.fitq_cpu", "_EXTENSION"),
    ),
    _ExtensionSpec(
        name="cptc_cpu",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.cptc_cpu", "_EXTENSION"),
    ),
    _ExtensionSpec(
        name="cptc",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.cptc", "_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.cptc", "host_supported")(),
        unsupported_error=lambda: "CPTC native kernels require CUDA SM80+ or ROCm gfx1200/gfx1201.",
    ),
    _ExtensionSpec(
        name="vptq",
        aliases=("vptq_cuda",),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.vptq_cuda", "_VPTQ_TORCH_OPS_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.vptq_cuda", "_validate_vptq_build_support")(),
        unsupported_error=lambda: _resolve_attr("gptqmodel.utils.vptq_cuda", "vptq_cuda_build_error")(),
    ),
    _ExtensionSpec(
        name="exllamav2",
        aliases=("exllama2", "exllama_v2", "exllamav2_gptq"),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.exllamav2", "_EXLLAMAV2_GPTQ_TORCH_OPS_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.exllamav2", "exllamav2_gptq_supported")(),
        unsupported_error=lambda: _resolve_attr("gptqmodel.utils.exllamav2", "exllamav2_gptq_runtime_error")(),
    ),
    _ExtensionSpec(
        name="exllamav2_awq",
        aliases=("exllama2_awq", "exllama_v2_awq"),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.exllamav2", "_EXLLAMAV2_AWQ_TORCH_OPS_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.exllamav2", "exllamav2_awq_supported")(),
        unsupported_error=lambda: _resolve_attr("gptqmodel.utils.exllamav2", "exllamav2_awq_runtime_error")(),
    ),
    _ExtensionSpec(
        name="exllamav3",
        aliases=("exllama3", "exllama_v3"),
        resolve=lambda: _resolve_extension_attr("gptqmodel.exllamav3.ext", "_EXLLAMAV3_TORCH_OPS_EXTENSION"),
    ),
    _ExtensionSpec(
        name="machete",
        aliases=("gptq_machete", "awq_machete"),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.machete", "_MACHETE_TORCH_OPS_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.machete", "_validate_machete_build_support")(),
        unsupported_error=lambda: _resolve_attr("gptqmodel.utils.machete", "machete_runtime_error")(),
    ),
    _ExtensionSpec(
        name="marlin_fp16",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.marlin", "_MARLIN_FP16_TORCH_OPS_EXTENSION"),
        supported=_native_cuda_extension_supported,
        unsupported_error=lambda: _resolve_attr(
            "gptqmodel.utils.marlin", "_marlin_build_environment_error"
        )(),
    ),
    _ExtensionSpec(
        name="marlin_bf16",
        aliases=(),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.marlin", "_MARLIN_BF16_TORCH_OPS_EXTENSION"),
        supported=_native_cuda_extension_supported,
        unsupported_error=lambda: _resolve_attr(
            "gptqmodel.utils.marlin", "_marlin_build_environment_error"
        )(),
    ),
    _ExtensionSpec(
        name="swordfish",
        aliases=("gptq_swordfish", "awq_swordfish"),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.swordfish", "_SWORDFISH_TORCH_OPS_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.swordfish", "_validate_swordfish_build_support")(),
        unsupported_error=lambda: _resolve_attr("gptqmodel.utils.swordfish", "swordfish_runtime_error")(),
    ),
    _ExtensionSpec(
        name="paro",
        aliases=("paro_rotation",),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.paro", "_PARO_ROTATION_EXTENSION"),
    ),
    _ExtensionSpec(
        name="hadamard",
        aliases=("fast_hadamard_transform",),
        resolve=lambda: _resolve_extension_attr("gptqmodel.utils.hadamard", "_HADAMARD_TORCH_OPS_EXTENSION"),
        supported=lambda: _resolve_attr("gptqmodel.utils.hadamard", "hadamard_supported")(),
        unsupported_error=lambda: _resolve_attr("gptqmodel.utils.hadamard", "hadamard_runtime_error")(),
    ),
)

_EXTENSION_SPECS_BY_NAME = {spec.name: spec for spec in _EXTENSION_SPECS}

# Serialize same-extension API calls so free-threaded callers do not race
# clear/load cycles. The complete extension set is known at import time, so
# lock ownership is fixed rather than created dynamically by API calls.
_EXTENSION_API_LOCKS = {spec.name: threading.Lock() for spec in _EXTENSION_SPECS}

_EXTENSION_GROUPS = {
    "marlin": ("marlin_fp16", "marlin_bf16"),
}

_EXTENSION_ALIASES = {
    alias: spec.name
    for spec in _EXTENSION_SPECS
    for alias in (spec.name, *spec.aliases)
}


def _normalize_extension_name(name: str) -> str:
    return "_".join(str(name).strip().lower().replace("-", "_").split())


def available_extensions() -> tuple[str, ...]:
    """Return the concrete extension names accepted by `load()`."""

    return tuple(spec.name for spec in _EXTENSION_SPECS)


def _spec_supported(spec: _ExtensionSpec) -> bool:
    if spec.supported is None:
        return True
    try:
        return bool(spec.supported())
    except Exception:
        return False


def _resolve_requested_extensions(name: str) -> tuple[str, ...]:
    normalized = _normalize_extension_name(name or "all")
    if normalized == "all":
        return tuple(spec.name for spec in _EXTENSION_SPECS if _spec_supported(spec))
    if normalized in _EXTENSION_GROUPS:
        return _EXTENSION_GROUPS[normalized]
    concrete = _EXTENSION_ALIASES.get(normalized)
    if concrete is not None:
        return (concrete,)

    allowed = sorted((*available_extensions(), *_EXTENSION_GROUPS.keys()))
    raise ValueError(
        f"Unknown extension `{name}`. Expected one of: {', '.join(allowed)}."
    )


def _spec_unsupported_error(spec: _ExtensionSpec) -> str:
    if spec.unsupported_error is None:
        return f"{spec.name} is not supported on this host."
    try:
        return spec.unsupported_error() or f"{spec.name} is not supported on this host."
    except Exception:
        return f"{spec.name} is not supported on this host."


def _process_loaded(extension: TorchOpsJitExtension) -> bool:
    return extension._ops_available()


def _resolve_single_extension_name(name: str) -> str:
    resolved = _resolve_requested_extensions(name)
    if len(resolved) != 1:
        raise ValueError(
            f"Extension `{name}` resolves to multiple extensions: {', '.join(resolved)}. "
            "Use one concrete extension name for this operation."
        )
    return resolved[0]


def _extension_for_name(name: str) -> TorchOpsJitExtension:
    return _EXTENSION_SPECS_BY_NAME[_resolve_single_extension_name(name)].resolve()


def _load_one(name: str, *, use_cache: bool, verbose: bool | None = None) -> TorchOpsJitExtension:
    extension_name = _resolve_single_extension_name(name)
    spec = _EXTENSION_SPECS_BY_NAME[extension_name]
    if not _spec_supported(spec):
        raise RuntimeError(_spec_unsupported_error(spec))
    with _EXTENSION_API_LOCKS[extension_name]:
        extension = spec.resolve()

        if not use_cache:
            if _process_loaded(extension):
                raise RuntimeError(
                    f"{extension.display_name}: already loaded in this Python process. "
                    "Restart Python to force recompilation."
                )
            extension.clear_cache()

        loaded = extension.load() if verbose is None else extension.load(verbose=verbose)
        if not loaded:
            raise RuntimeError(
                extension.last_error_message()
                or f"{extension.display_name}: failed to compile torch.ops JIT extension."
            )
        return extension


def is_available(name: str, *, use_cache: bool = True) -> bool:
    """Return whether one concrete extension can be loaded through the shared API."""

    try:
        _load_one(name, use_cache=use_cache)
        return True
    except RuntimeError:
        return False


def error(name: str) -> str:
    """Return the last human-readable error captured for one concrete extension."""

    return _extension_for_name(name).last_error_message()


def op(name: str, op_name: str, *, use_cache: bool = True) -> object:
    """Return one torch.ops handle after ensuring the selected extension is loaded."""

    return _load_one(name, use_cache=use_cache).op(op_name)


_FAKE_REGISTERED: set[str] = set()


def register_fake(
    name: str,
    op_name: str,
    fake: Callable,
    *,
    use_cache: bool = True,
) -> None:
    """Register a FakeTensor/meta implementation for one extension op.

    The JIT extensions register CPU-only kernels with ``TORCH_LIBRARY`` and a
    ``torch::kCPU`` implementation but no Meta kernel, so dynamo refuses to
    trace through them ("Operator does not support running with fake tensors").
    A fake impl only reports the output shape/dtype; inductor still emits the
    real CPU call as an extern kernel. Registering is idempotent per process.
    """

    handle = op(name, op_name, use_cache=use_cache)
    key = str(handle)
    if key in _FAKE_REGISTERED:
        return
    torch.library.register_fake(key.replace(".", "::", 1))(fake)
    _FAKE_REGISTERED.add(key)


def namespace(name: str, *, use_cache: bool = True) -> object:
    """Return the torch.ops namespace object after ensuring the extension is loaded."""

    return _load_one(name, use_cache=use_cache).namespace_object()


def load(name: str = "all", *, use_cache: bool = True, verbose: bool | None = None) -> dict[str, bool]:
    """Build one or more GPT-QModel torch.ops JIT extensions ahead of first use.

    Args:
        name: One concrete extension name, `marlin` for both Marlin dtype
            variants, or `all` to build every managed JIT extension. Default:
            `all`.
        use_cache: Reuse any compatible cached build artifact when available.
            Set `False` to clear cached on-disk build artifacts before
            compiling. This only works before the selected extension has been
            loaded in the current Python process. Once a torch.ops library is
            registered, a fresh interpreter is required for a true rebuild.
        verbose: Explicit build verbosity for this call. When omitted, the
            extension's own verbose setting is used. Passing it avoids mutating
            process-wide environment variables for the duration of a build.

    Returns:
        A mapping of concrete extension names to their build/load result.

    Raises:
        ValueError: The requested extension name is unknown.
        RuntimeError: One or more selected extensions failed to compile or
            `use_cache=False` was requested after an extension was already loaded
            in the current process.
    """

    selected = _resolve_requested_extensions(name)
    results: dict[str, bool] = {}
    errors: dict[str, str] = {}

    log.info(
        "Extension load requested for `%s`: %s%s",
        name,
        ", ".join(selected),
        "" if use_cache else " (use_cache=False)",
    )

    for extension_name in selected:
        try:
            if verbose is None:
                _load_one(extension_name, use_cache=use_cache)
            else:
                _load_one(extension_name, use_cache=use_cache, verbose=verbose)
            results[extension_name] = True
        except RuntimeError as exc:
            results[extension_name] = False
            errors[extension_name] = str(exc)

    if errors:
        summary = "\n".join(f"- {name}: {message}" for name, message in errors.items())
        raise RuntimeError(f"Extension load failed:\n{summary}")

    log.info("Extension load finished successfully: %s", ", ".join(results))
    return results


__all__ = ["available_extensions", "error", "is_available", "load", "namespace", "op"]
