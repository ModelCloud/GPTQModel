# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Typed backend selection. Import the public API from :mod:`gptqmodel.backend`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields, replace
from typing import ClassVar, Optional, Union

from ..capabilities import ATTN
from .backend import BACKEND, normalize_backend
from .kernel import KernelConfig, _coerce_kernel_config


class _KernelSettings:
    _kernel_fields: ClassVar[dict[str, str]] = {}

    def to_kernel_config(self) -> KernelConfig:
        """Build a fresh, validated adapter for the existing kernel consumers."""
        return KernelConfig(**self.kernel_options())

    def kernel_options(self) -> dict:
        return {
            self._kernel_fields.get(field.name, field.name): getattr(self, field.name)
            for field in fields(self)
        }

    def __post_init__(self):
        self.to_kernel_config()


@dataclass(frozen=True)
class BackendConfig(_KernelSettings, ABC):
    """Base for immutable backend-specific settings with a fixed identity.

    Subclasses declare ``backend`` as a class constant and only expose options
    consumed by that backend. The base itself cannot be instantiated.
    """

    @property
    @abstractmethod
    def backend(self) -> BACKEND:
        raise NotImplementedError


@dataclass(frozen=True)
class MarlinConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.MARLIN
    _kernel_fields: ClassVar[dict[str, str]] = {"fp32": "marlin_fp32"}
    fp32: bool = True


@dataclass(frozen=True)
class TorchConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.GPTQ_TORCH
    _kernel_fields: ClassVar[dict[str, str]] = {
        name: f"torch_{name}"
        for name in ("streaming", "stream_tile", "triton_dequant", "rocm_gemv", "rocm_gemm", "cache_weights", "lookahead")
    }
    streaming: bool = False
    stream_tile: int = 512
    triton_dequant: Optional[bool] = None
    rocm_gemv: bool = True
    rocm_gemm: bool = True
    cache_weights: bool = False
    lookahead: bool = False


@dataclass(frozen=True)
class AwqTorchConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.AWQ_TORCH


@dataclass(frozen=True)
class AwqGemmConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.AWQ_GEMM
    _kernel_fields: ClassVar[dict[str, str]] = {"fused_splitk_reduce": "awq_fused_splitk_reduce"}
    fp32_accum: bool = True
    fused_splitk_reduce: bool = True


@dataclass(frozen=True)
class AwqTritonConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.AWQ_GEMM_TRITON
    _kernel_fields: ClassVar[dict[str, str]] = {"schedule": "awq_triton_schedule"}
    fp32_accum: bool = True
    schedule: str = "auto"


@dataclass(frozen=True)
class SwordfishConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.SWORDFISH
    _kernel_fields: ClassVar[dict[str, str]] = {
        "deterministic": "swordfish_deterministic", "dense_m": "swordfish_dense_m",
    }
    deterministic: bool = False
    dense_m: int = 0


@dataclass(frozen=True)
class GGUFTorchConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.GGUF_TORCH
    _kernel_fields: ClassVar[dict[str, str]] = {
        name: f"gguf_{name}" for name in (
            "fused_cuda_max_rows", "fused_cuda_min_matrix_elements", "fused_cpu_max_rows",
            "fused_cpu_min_matrix_elements", "fused_chunk_blocks", "fused_chunk_bytes",
        )
    }
    fused_cuda_max_rows: int = 32
    fused_cuda_min_matrix_elements: int = 8_388_608
    fused_cpu_max_rows: int = 64
    fused_cpu_min_matrix_elements: int = 0
    fused_chunk_blocks: int = 0
    fused_chunk_bytes: int = 32 * 1024 * 1024


@dataclass(frozen=True)
class GGUFCPPConfig(GGUFTorchConfig):
    backend: ClassVar[BACKEND] = BACKEND.GGUF_CPP_CPU
    _kernel_fields: ClassVar[dict[str, str]] = {
        **GGUFTorchConfig._kernel_fields,
        "native_matmul": "gguf_cpp_native_matmul", "threads": "gguf_cpp_threads",
    }
    native_matmul: Optional[bool] = None
    threads: Optional[int] = None


@dataclass(frozen=True)
class GGUFCUDAConfig(BackendConfig):
    """ggml-cuda runs every GGUF matmul; the Torch fused-forward gates do not apply."""

    backend: ClassVar[BACKEND] = BACKEND.GGUF_CPP_CUDA


@dataclass(frozen=True)
class EXL3CUDAConfig(BackendConfig):
    """Native EXL3 CUDA policy. INT8 uses 0 (off), 1 (residual), or 2 (plain)."""

    backend: ClassVar[BACKEND] = BACKEND.EXL3_EXLLAMA_V3
    _kernel_fields: ClassVar[dict[str, str]] = {
        "exact_decode": "exl3_exact_decode",
        "fp16_gemv": "exl3_fp16_gemv",
        "fused_gemm": "exl3_fused_gemm",
        "int8_gemv": "exl3_int8_gemv",
        "tile_batch": "exl3_tile_batch",
    }
    exact_decode: bool = False
    fp16_gemv: bool = False
    fused_gemm: bool = False
    int8_gemv: int = 0
    tile_batch: Optional[int] = None


@dataclass(frozen=True)
class ParoCUDAConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.PARO_CUDA
    _kernel_fields: ClassVar[dict[str, str]] = {
        "fused_splitk_reduce": "awq_fused_splitk_reduce",
        **{
            name: f"paro_{name}" for name in (
                "cache_runtime_dtype", "auto_cache_bf16_runtime_dtype", "cache_rotation_dtype",
                "auto_cache_bf16_rotation_dtype", "cpu_avx512", "rotate_autotune", "rotate_cta_m",
                "rotate_row_pad", "autotune_cache", "sym_ste_cuda", "affine_ste_cuda", "affine_ste_cuda_backward",
            )
        },
    }
    fp32_accum: bool = True
    fused_splitk_reduce: bool = True
    cache_runtime_dtype: bool = False
    auto_cache_bf16_runtime_dtype: bool = True
    cache_rotation_dtype: bool = False
    auto_cache_bf16_rotation_dtype: bool = True
    cpu_avx512: bool = True
    rotate_autotune: bool = True
    rotate_cta_m: Optional[int] = None
    rotate_row_pad: Optional[int] = None
    autotune_cache: bool = True
    sym_ste_cuda: bool = True
    affine_ste_cuda: bool = True
    affine_ste_cuda_backward: bool = False


@dataclass(frozen=True)
class ParoTritonConfig(ParoCUDAConfig):
    backend: ClassVar[BACKEND] = BACKEND.PARO_TRITON
    _kernel_fields: ClassVar[dict[str, str]] = {
        **ParoCUDAConfig._kernel_fields,
        **{name: f"paro_triton_{name}" for name in (
            "autotune", "autotune_warmup", "autotune_iters", "autotune_margin", "decode_max_rows",
        )},
    }
    autotune: bool = True
    autotune_warmup: int = 2
    autotune_iters: int = 4
    autotune_margin: float = 0.05
    decode_max_rows: int = 8


@dataclass(frozen=True)
class BitsAndBytesConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.BITSANDBYTES
    _kernel_fields: ClassVar[dict[str, str]] = {
        "cpu_packed": "bitsandbytes_cpu_packed", "cpu_int8_dense": "bitsandbytes_cpu_int8_dense",
        "triton": "bitsandbytes_triton",
    }
    cpu_packed: bool = False
    cpu_int8_dense: bool = True
    triton: bool = False


@dataclass(frozen=True)
class TTBlockFloatConfig(BackendConfig):
    backend: ClassVar[BACKEND] = BACKEND.TT_BLOCKFLOAT
    _kernel_fields: ClassVar[dict[str, str]] = {"cublas": "blockfloat_cublas"}
    cublas: bool = True


@dataclass(frozen=True)
class AttnConfig:
    """Select an attention implementation supported by the model."""

    backend: ATTN
    sdpa_force_gqa: bool = field(default=False, kw_only=True)
    flash_deterministic: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        if type(self.sdpa_force_gqa) is not bool or type(self.flash_deterministic) is not bool:
            raise TypeError("AttnConfig dispatch flags must be bool")
        if not isinstance(self.backend, str):
            raise TypeError("AttnConfig.backend must be an ATTN member")
        object.__setattr__(self, "backend", ATTN(self.backend))

    @property
    def implementation(self) -> str:
        """String used by the local port configuration ABI."""
        return self.backend.value


@dataclass(frozen=True)
class AutoAttn(AttnConfig):
    backend: ATTN = field(default=ATTN.AUTO, init=False)


@dataclass(frozen=True)
class SDPAttn(AttnConfig):
    backend: ATTN = field(default=ATTN.SDPA, init=False)


@dataclass(frozen=True)
class EagerAttn(AttnConfig):
    backend: ATTN = field(default=ATTN.EAGER, init=False)


@dataclass(frozen=True)
class Flash2Attn(AttnConfig):
    backend: ATTN = field(default=ATTN.FLASH2, init=False)


@dataclass(frozen=True)
class Flash3Attn(AttnConfig):
    backend: ATTN = field(default=ATTN.FLASH3, init=False)


@dataclass(frozen=True)
class Flash4Attn(AttnConfig):
    backend: ATTN = field(default=ATTN.FLASH4, init=False)


@dataclass(frozen=True)
class FlexAttn(AttnConfig):
    backend: ATTN = field(default=ATTN.FLEX, init=False)


@dataclass(frozen=True)
class RuntimeConfig(_KernelSettings):
    """Worker, host memory, staging and compilation resources."""

    cpu_workers: Optional[int] = None
    cuda_workers: Optional[int] = None
    cpu_pack_workers: Optional[int] = None
    pool_intraop_threads: Optional[int] = None
    floatx_cpu_threads: Optional[int] = None
    gguf_native_quantized_loader: bool = True
    gguf_dequant_device: Optional[str] = None
    gguf_dequant_chunk_bytes: int = 256 * 1024 * 1024
    # ccache/sccache launcher that torch >= 2.13 prepends to JIT kernel
    # compiles when one is on PATH. ``None`` uses it except sccache < 0.18.0
    # (which breaks CUDA 13.3+ nvcc builds) and retries a failed build
    # without it; ``False`` never uses it; ``True`` always does, with no
    # retry. See docs/jit-kernel-builds.md.
    compiler_cache: Optional[bool] = None
    exl3_host_rss_limit_bytes: int = 0
    exl3_cuda_allocation_limit_bytes: int = 0
    exl3_memory_telemetry_interval_batches: int = 0
    exl3_capture_batch_spool: Optional[str] = None
    exl3_capture_batch_checkpoint_interval: int = 1
    exl3_capture_frontier: Optional[str] = None
    # Shared numerical, build and resource controls without a backend-specific owner.
    gptq_fused_block_update: bool = True
    npu_cholesky_block_size: int = 64
    floatx_cpu_native_fp8: bool = False
    floatx_cpu_simd_level: int = 2
    fp8_scaled_mm: Optional[bool] = None
    cpu_bf16x3_matmul: bool = True
    disable_bitblas: bool = False
    bitblas_enable_tuning: Optional[bool] = None
    gsq_disable_cuda_relaxation: bool = False
    gsq_disable_hip_relaxation: bool = False
    fitq_cpu_isa: Optional[int] = None
    rocm_quant_blas: Optional[str] = None
    metal_linalg: bool = True
    mlx_grid_fit: bool = True
    mlx_gptq_block: bool = True
    cpu_pack_start_method: Optional[str] = None
    linear_prewarm: bool = True
    quantize_prewarm: bool = True
    pool_prewarm: bool = True
    machete_offline: bool = False
    nf12_hip_force_dot_fallback: bool = False
    tt_cooldown_secs: Optional[float] = None
    tt_gddr_soft_limit_c: Optional[float] = None
    tt_gddr_max_wait_secs: Optional[float] = None
    image_fetch_max_bytes: Optional[int] = None
    image_fetch_max_pixels: Optional[int] = None
    kernel_rebuild: bool = False
    nvcc_compile_level: Optional[str] = None
    torch_ops_lock_timeout: Optional[float] = None
    qqq_chunked_fallback: bool = False


Backend = Union[str, BACKEND, BackendConfig]


def resolve_backend_config(
    backend: Backend | None,
    kernel=None,
    runtime: RuntimeConfig | None = None,
) -> tuple[BACKEND | None, KernelConfig | None]:
    """Compose independent controls into a validated, caller-independent snapshot."""
    if runtime is not None and not isinstance(runtime, RuntimeConfig):
        raise TypeError("runtime must be a RuntimeConfig or None")
    typed = isinstance(backend, BackendConfig)
    selected = normalize_backend(backend.backend if typed else backend)
    options = runtime.kernel_options() if runtime is not None else {}
    if typed:
        options.update(backend.kernel_options())
    if kernel is None:
        return selected, KernelConfig(**options) if typed or options else None
    policy = _coerce_kernel_config(kernel)
    # Legacy KernelConfig includes defaults for every owner. Only settings
    # differing from those defaults can express a competing request.
    defaults = KernelConfig()
    for key, value in options.items():
        current = getattr(policy, key)
        default = getattr(defaults, key)
        if current != default and current != value:
            if value != default:
                raise ValueError(f"Conflicting settings for `{key}` in kernel and typed controls")
            options[key] = current
    return selected, replace(policy, **options)


def inherited_quantize_backend(qcfg, backend):
    """The dense-load selection ``quantize(backend=AUTO)`` would inherit.

    ``None`` means "nothing to inherit": either the caller named a backend for
    this call, or the load recorded no selection. One owner for the rule keeps
    ``resolve_quantize_backend`` and its callers from disagreeing about which
    requests are inherited.
    """

    if isinstance(backend, BackendConfig) or normalize_backend(backend) != BACKEND.AUTO:
        return None
    inherited = getattr(qcfg, "_backend_config", None)
    if inherited is None:
        inherited = getattr(qcfg, "_load_backend", None)
    return inherited


def resolve_quantize_backend(backend, qcfg, kernel=None, runtime=None, *, inherit=False):
    """Resolve a quantization config's backend and policy at an API boundary.

    ``qcfg.kernel`` and ``qcfg.runtime`` hold only caller-supplied settings:
    those given on the config itself and the loader's ``kernel=`` /
    ``runtime=`` arguments, which must agree with explicit config settings. The
    policy derived from them and a typed backend is kept in
    ``qcfg._resolved_kernel``, never written back to ``qcfg.kernel``, so a
    later call cannot mistake it for a caller-supplied legacy policy.

    With inherit=True, quantize(backend=AUTO) keeps the dense load's selection.
    """
    if qcfg is None:
        return resolve_backend_config(backend, kernel, runtime)
    if inherit:
        # Typed choices carry their options in `_backend_config`; an explicit
        # enum/string load choice is recorded in `_load_backend`. Both must
        # survive into quantize(backend=AUTO).
        inherited = inherited_quantize_backend(qcfg, backend)
        backend = inherited or backend
    if kernel is not None:
        kernel = _coerce_kernel_config(kernel)
    if runtime is not None and not isinstance(runtime, RuntimeConfig):
        raise TypeError("runtime must be a RuntimeConfig or None")
    if kernel is not None and qcfg.kernel is not None and kernel != qcfg.kernel:
        raise ValueError("Conflicting kernel settings on load and quant")
    if runtime is not None and qcfg.runtime is not None and runtime != qcfg.runtime:
        raise ValueError("Conflicting runtime settings on load and quant")
    effective_kernel = kernel if kernel is not None else qcfg.kernel
    effective_runtime = runtime if runtime is not None else qcfg.runtime
    selected, policy = resolve_backend_config(backend, effective_kernel, effective_runtime)
    # Record caller settings only once they validated together.
    if kernel is not None:
        qcfg.kernel = kernel
    if runtime is not None:
        qcfg.runtime = runtime
    if isinstance(backend, BackendConfig):
        qcfg._backend_config = backend
        qcfg._load_backend = None
    else:
        qcfg._backend_config = None
        if not inherit:
            # Record the loader's explicit enum/string choice. A quantize()
            # argument is a one-shot override, so it does not replace it.
            resolved_backend = normalize_backend(backend)
            qcfg._load_backend = (
                None if resolved_backend in (None, BACKEND.AUTO) else resolved_backend
            )
    qcfg._resolved_kernel = policy
    return selected, policy


__all__ = [
    "BackendConfig", "MarlinConfig", "TorchConfig", "AwqTorchConfig", "AwqGemmConfig",
    "AwqTritonConfig", "SwordfishConfig", "GGUFTorchConfig", "GGUFCPPConfig", "GGUFCUDAConfig",
    "ParoCUDAConfig", "ParoTritonConfig", "BitsAndBytesConfig", "TTBlockFloatConfig",
    "EXL3CUDAConfig", "RuntimeConfig",
    "AttnConfig", "AutoAttn", "EagerAttn", "Flash2Attn", "Flash3Attn", "Flash4Attn", "FlexAttn", "SDPAttn",
]
