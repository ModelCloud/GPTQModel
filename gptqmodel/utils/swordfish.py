# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Swordfish Blackwell (sm100/sm110) weight-quantized GEMM extension loader.

Swordfish is vendored into gptqmodel_ext/swordfish under the GNU AGPL v3.0+
(see that directory's LICENSE and the top-level licenses/SWORDFISH).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pcre
import torch

from .cpp import (
    TorchOpsJitExtension,
    cuda_include_paths_with_fallback,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)
from .logger import setup_logger
from .machete import _ensure_cutlass_source
from .marlin_scalar_type import ScalarType, scalar_types
from .rocm import IS_ROCM


log = setup_logger()

_SWORDFISH_OPS_NAME = "gptqmodel_swordfish_ops"
_SWORDFISH_OPS_NAMESPACE = "gptqmodel_swordfish"
_SWORDFISH_TORCH_STABLE_ABI_TARGET = (2, 10)

_SWORDFISH_GENCODE_SM_RE = pcre.compile(r"code=sm_(\d+)([a-z]?)")
_SWORDFISH_GENCODE_PTX_RE = pcre.compile(r"code=compute_(\d+)([a-z]?)")

_SWORDFISH_ARCH_FLAGS = (
    # Blackwell TMA/tcgen05 features require the "a" (all) architecture suffix.
    # The B300 in this environment reports compute capability 10.3 (sm_103a).
    # Emit native cubins for the common Blackwell datacenter variants plus a
    # same-architecture PTX fallback.  The 'a' suffix is architecture-specific,
    # so PTX from compute_103a only JITs to sm_103a, not to future chips.
    "-gencode=arch=compute_100a,code=sm_100a",
    "-gencode=arch=compute_103a,code=sm_103a",
    "-gencode=arch=compute_110a,code=sm_110a",
    "-gencode=arch=compute_103a,code=compute_103a",
)

_SWORDFISH_JIT_NVCC_THREADS = "16"

_SWORDFISH_REQUIRED_TORCH_NVCC_UNDEFINES = (
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
)

_SWORDFISH_REQUIRED_CUDA_HEADERS = (
    "cuda_runtime_api.h",
    "cublas_v2.h",
    "cublasLt.h",
    "cusolverDn.h",
)

SWORDFISH_PREPACKED_BLOCK_SHAPE = (64, 64)


def _swordfish_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _swordfish_source_root() -> Path:
    return _swordfish_project_root() / "gptqmodel_ext" / "swordfish"


def _swordfish_sources() -> List[str]:
    root = _swordfish_source_root()
    return [
        str(root / "swordfish_bindings.cpp"),
        str(root / "libtorch_stable" / "quantization" / "marlin" / "gptq_marlin_repack.cu"),
        str(root / "libtorch_stable" / "quantization" / "swordfish" / "swordfish_prepack.cu"),
        str(root / "libtorch_stable" / "quantization" / "swordfish" / "swordfish_mm.cu"),
        str(root / "libtorch_stable" / "quantization" / "swordfish" / "swordfish_dense_tier.cu"),
        str(root / "libtorch_stable" / "quantization" / "swordfish" / "swordfish_prefill.cu"),
        str(root / "libtorch_stable" / "quantization" / "swordfish" / "swordfish_prefill_f16.cu"),
        str(root / "libtorch_stable" / "quantization" / "swordfish" / "swordfish_moe.cu"),
    ]


def _swordfish_include_paths() -> List[str]:
    cutlass_root = _ensure_cutlass_source()
    include_paths = [
        str(_swordfish_source_root().resolve()),
        str((cutlass_root / "include").resolve()),
        str((cutlass_root / "tools" / "library" / "include").resolve()),
        str((cutlass_root / "examples" / "common" / "include").resolve()),
        str((cutlass_root / "tools" / "util" / "include").resolve()),
    ]
    # Only keep existing directories.
    include_paths = [p for p in include_paths if Path(p).is_dir()]
    return cuda_include_paths_with_fallback(
        include_paths,
        required_header_names=_SWORDFISH_REQUIRED_CUDA_HEADERS,
    )


def _swordfish_extra_cflags() -> List[str]:
    return default_jit_cflags(enable_bf16=True)


def _swordfish_extra_cuda_cflags() -> List[str]:
    if _swordfish_static_runtime_error():
        return []

    # Only emit the sm100f/sm110f family gencodes when the local host could
    # plausibly build them (CUDA 13+). The kernel targets these fixed Blackwell
    # variants, so we do not merge a user-provided TORCH_CUDA_ARCH_LIST here.
    arch_flags: Tuple[str, ...] = _SWORDFISH_ARCH_FLAGS

    return [
        "-DUSE_CUDA",
        # CUTLASS 4.4 does not set CUDA_ARCH_FAMILY(1000) for the sm_100f
        # target on all nvcc builds, which leaves TMA/tcgen05 feature macros
        # disabled. Force-include an arch-macro shim that enables the family
        # macros only in the device-code pass (__CUDA_ARCH__ is not defined
        # during host compilation, so host-side paths keep their stubs).
        "-include",
        str(_swordfish_source_root() / "swordfish_arch_macros.cuh"),
        *_SWORDFISH_REQUIRED_TORCH_NVCC_UNDEFINES,
        *default_jit_cuda_cflags(
            enable_bf16=True,
            include_lineinfo=True,
            include_nvcc_threads=True,
            include_ptxas_optimizations=True,
            include_ptxas_verbosity=False,
            include_fatbin_compression=True,
            include_diag_suppress=True,
            nvcc_threads=_SWORDFISH_JIT_NVCC_THREADS,
        ),
        *arch_flags,
    ]


def _swordfish_extra_ldflags() -> List[str]:
    return ["-lcuda", "-lcublas", "-lcublasLt"]


_SWORDFISH_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
    name=_SWORDFISH_OPS_NAME,
    namespace=_SWORDFISH_OPS_NAMESPACE,
    required_ops=(
        "swordfish_prepack_B",
        "swordfish_prepack_awq_B",
        "swordfish_mm",
        "swordfish_dequant_dense",
        "swordfish_moe_mm",
        "swordfish_prefill_mm",
    ),
    sources=_swordfish_sources,
    build_root_env="GPTQMODEL_SWORDFISH_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("swordfish"),
    display_name="Swordfish",
    extra_cflags=_swordfish_extra_cflags,
    extra_cuda_cflags=_swordfish_extra_cuda_cflags,
    extra_include_paths=_swordfish_include_paths,
    extra_ldflags=_swordfish_extra_ldflags,
    force_rebuild_env="GPTQMODEL_SWORDFISH_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    torch_stable_abi_target=_SWORDFISH_TORCH_STABLE_ABI_TARGET,
    # The kernel targets sm100f/sm110f family; do not let PyTorch merge the
    # visible sm103 capability into the arch list and drop the family flag.
    merge_visible_cuda_arch_override=False,
)


def _extension_api():
    from gptqmodel import extension as extension_api

    return extension_api


def _swordfish_supported_compute_capabilities() -> Tuple[
    set[Tuple[int, int]], Dict[int, int], set[Tuple[int, int]]
]:
    """Parse _SWORDFISH_ARCH_FLAGS and return the supported capability sets.

    Returns:
        exact_caps: native cubin targets (`code=sm_*`) plus architecture-specific
            PTX targets (`code=compute_*` with an 'a' suffix).
        ptx_forward_min_minor: mapping from major version to the minimum minor
            for forward-compatible (non-'a') PTX targets, if any.
        ptx_exact_caps: architecture-specific PTX targets that only JIT to the
            exact matching compute capability.
    """
    exact_caps: set[Tuple[int, int]] = set()
    ptx_forward_min_minor: Dict[int, int] = {}
    ptx_exact_caps: set[Tuple[int, int]] = set()
    for flag in _SWORDFISH_ARCH_FLAGS:
        for match in _SWORDFISH_GENCODE_SM_RE.finditer(flag):
            cap = int(match.group(1))
            exact_caps.add((cap // 10, cap % 10))
        for match in _SWORDFISH_GENCODE_PTX_RE.finditer(flag):
            cap = int(match.group(1))
            suffix = match.group(2)
            major, minor = cap // 10, cap % 10
            if suffix:
                # Architecture-specific PTX (e.g. compute_103a) only JITs to the
                # exact matching sm.
                ptx_exact_caps.add((major, minor))
            else:
                # Forward-compatible PTX covers same-major devices with a minor
                # greater than or equal to the PTX target minor.
                prev = ptx_forward_min_minor.get(major)
                if prev is None or minor < prev:
                    ptx_forward_min_minor[major] = minor
    if not exact_caps and not ptx_forward_min_minor and not ptx_exact_caps:
        # Fallback in case the gencode format ever changes unexpectedly.
        exact_caps = {(10, 0), (10, 3), (11, 0)}
    return exact_caps, ptx_forward_min_minor, ptx_exact_caps


_SWORDFISH_SUPPORTED_CAPABILITIES: Tuple[
    set[Tuple[int, int]], Dict[int, int], set[Tuple[int, int]]
] = _swordfish_supported_compute_capabilities()


def _swordfish_static_runtime_error(
    device: Optional[torch.device] = None,
    *,
    check_capability: bool = True,
) -> str:
    if IS_ROCM:
        return "Swordfish kernel is not supported on ROCm."
    torch_public = torch.__version__.partition("+")[0]
    try:
        torch_major_minor = tuple(int(part) for part in torch_public.split(".")[:2])
    except (TypeError, ValueError):
        major, minor = _SWORDFISH_TORCH_STABLE_ABI_TARGET
        return (
            f"Swordfish kernel cannot verify torch stable ABI requirement >= {major}.{minor}; "
            f"unrecognized torch version {torch.__version__}."
        )
    if torch_major_minor < _SWORDFISH_TORCH_STABLE_ABI_TARGET:
        major, minor = _SWORDFISH_TORCH_STABLE_ABI_TARGET
        return (
            f"Swordfish kernel requires torch >= {major}.{minor} "
            f"(compiled against the torch {major}.{minor} stable ABI); "
            f"found torch {torch.__version__}."
        )
    if not torch.cuda.is_available():
        return "Swordfish kernel requires CUDA."
    if not check_capability:
        return ""
    target = torch.device(device) if device is not None else None
    major, minor = (
        torch.cuda.get_device_capability(target)
        if target is not None
        else torch.cuda.get_device_capability()
    )
    exact_caps, ptx_forward, ptx_exact = _SWORDFISH_SUPPORTED_CAPABILITIES
    if (
        (major, minor) in exact_caps
        or (major, minor) in ptx_exact
        or (major in ptx_forward and minor >= ptx_forward[major])
    ):
        return ""
    supported = ", ".join(
        f"sm{mj}{mn}"
        for mj, mn in sorted(exact_caps | ptx_exact)
    )
    return (
        f"Swordfish kernel only supports Blackwell variants "
        f"({supported}); found compute capability {major}.{minor}."
    )


def _validate_swordfish_device_support(device: Optional[torch.device] = None) -> bool:
    return _swordfish_static_runtime_error(device) == ""


def _validate_swordfish_build_support() -> bool:
    if _swordfish_static_runtime_error(check_capability=False):
        return False
    return any(
        _swordfish_static_runtime_error(torch.device(f"cuda:{index}")) == ""
        for index in range(torch.cuda.device_count())
    )


def swordfish_extension_available() -> bool:
    """Return extension availability without consulting the current GPU."""
    return _extension_api().is_available("swordfish")


def swordfish_extension_error() -> str:
    extension_api = _extension_api()
    if extension_api.is_available("swordfish"):
        return ""
    return extension_api.error("swordfish") or "Swordfish runtime unavailable."


def swordfish_runtime_available(device: Optional[torch.device] = None) -> bool:
    static_error = _swordfish_static_runtime_error(device)
    if static_error:
        return False
    return swordfish_extension_available()


def swordfish_runtime_error(device: Optional[torch.device] = None) -> str:
    static_error = _swordfish_static_runtime_error(device)
    if static_error:
        return static_error

    return swordfish_extension_error()


def clear_swordfish_extension_cache() -> None:
    _SWORDFISH_TORCH_OPS_EXTENSION.clear_cache()


def prewarm_swordfish_extension() -> bool:
    return _extension_api().load(name="swordfish")["swordfish"]


def swordfish_prepack_B(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int = 4,
    perm: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _extension_api().op("swordfish", "swordfish_prepack_B")(
        b_q_weight, perm, size_k, size_n, num_bits
    )


def swordfish_prepack_awq_B(
    b_q_weight: torch.Tensor,
    size_k: int,
    size_n: int,
    num_bits: int = 4,
) -> torch.Tensor:
    return _extension_api().op("swordfish", "swordfish_prepack_awq_B")(
        b_q_weight, size_k, size_n, num_bits
    )


_SWORDFISH_DENSE_PANEL_BUDGET_BYTES = 16 << 20
_SWORDFISH_DENSE_PANEL_MIN_COLS = 512


def _swordfish_dense_panel_plan(k: int, n: int, w8: bool) -> int:
    """Return the dense-tier dequant panel width for a ``(K, N)`` layer.

    The dense tier is only reached for large prefills. Column tiling bounds
    the transient ``[K, panel]`` weight plane, but narrower cuBLAS shapes
    changed latency on the measured matrix: K-heavy layers (``K >= 2N``) and
    4-bit wide-N layers (``N > 2K``) were measured faster or within noise,
    while square/near-square layers and 8-bit wide-N layers regressed. Those
    regimes keep the full ``N`` width. Panel widths are powers of two at least
    512 columns (or the full N when narrower), so every tile is block aligned
    and the final tile is a multiple of the 64-column Swordfish block.
    """
    if k <= 0 or n <= 0:
        return n
    k_heavy = k >= 2 * n
    wide_n = n > 2 * k
    if not k_heavy and (not wide_n or w8):
        return n
    max_cols = _SWORDFISH_DENSE_PANEL_BUDGET_BYTES // (k * 2)
    max_cols = (max_cols // 64) * 64
    cols = max(_SWORDFISH_DENSE_PANEL_MIN_COLS, 64)
    while cols * 2 <= max_cols and cols * 2 <= n:
        cols *= 2
    return n if cols >= n else cols


def swordfish_mm(
    a: torch.Tensor,
    b_packed: torch.Tensor,
    group_scales: torch.Tensor,
    group_size: int,
    size_k: int,
    size_n: int,
    group_zps: Optional[torch.Tensor] = None,
    num_bits: int = 4,
    dense_m_override: Optional[int] = None,
    deterministic: Optional[bool] = None,
) -> torch.Tensor:
    """Swordfish w4a16/w8a16 GEMM.

    ``dense_m_override`` and ``deterministic`` select the decode dispatch. They
    are explicit kernel options from ``KernelConfig`` so the same shape takes
    the same path on the same host; ``None`` keeps the measured defaults.
    """

    from .kernel import get_kernel_config

    kernel = get_kernel_config()
    if dense_m_override is None:
        dense_m_override = kernel.swordfish_dense_m
    if deterministic is None:
        deterministic = kernel.swordfish_deterministic
    panel_cols = _swordfish_dense_panel_plan(size_k, size_n, num_bits == 8)
    return _extension_api().op("swordfish", "swordfish_mm")(
        a,
        b_packed,
        group_scales,
        group_zps,
        num_bits,
        group_size,
        size_k,
        size_n,
        int(dense_m_override or 0),
        bool(deterministic),
        panel_cols,
    )


def swordfish_dequant_dense(
    b_packed: torch.Tensor,
    group_scales: torch.Tensor,
    group_zps: Optional[torch.Tensor],
    num_bits: int,
    group_size: int,
    size_k: int,
    size_n: int,
    transpose: bool = False,
) -> torch.Tensor:
    return _extension_api().op("swordfish", "swordfish_dequant_dense")(
        b_packed,
        group_scales,
        group_zps,
        num_bits,
        group_size,
        size_k,
        size_n,
        transpose,
    )


def swordfish_moe_mm(
    a: torch.Tensor,
    b_packed: torch.Tensor,
    group_scales: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    moe_block_size: int,
    top_k: int,
    mul_topk_weights: bool,
    num_bits: int,
    group_size: int,
    size_k: int,
    size_n: int,
) -> torch.Tensor:
    return _extension_api().op("swordfish", "swordfish_moe_mm")(
        a,
        b_packed,
        group_scales,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size,
        top_k,
        mul_topk_weights,
        num_bits,
        group_size,
        size_k,
        size_n,
    )


def swordfish_prefill_mm(
    a: torch.Tensor,
    b_packed: torch.Tensor,
    group_scales: torch.Tensor,
    group_size: int,
    size_k: int,
    size_n: int,
    group_zps: Optional[torch.Tensor] = None,
    num_bits: int = 4,
) -> torch.Tensor:
    return _extension_api().op("swordfish", "swordfish_prefill_mm")(
        a,
        b_packed,
        group_scales,
        group_zps,
        num_bits,
        group_size,
        size_k,
        size_n,
    )


def query_swordfish_supported_quant_types(zero_points: bool) -> List[ScalarType]:
    # AWQ-style zero points are only supported for 4-bit weights; the kernel
    # rejects zero points with 8-bit weights.
    if zero_points:
        return [scalar_types.uint4]
    return [scalar_types.uint4b8, scalar_types.uint8b128]


def query_swordfish_supported_act_types(_zero_points: bool) -> List[torch.dtype]:
    return [torch.float16, torch.bfloat16]


def query_swordfish_supported_group_sizes(_act_type: torch.dtype) -> List[int]:
    return [-1, 32, 64, 128]


def check_swordfish_supports_shape(
    in_features: int,
    out_features: int,
) -> tuple[bool, Optional[str]]:
    if in_features % SWORDFISH_PREPACKED_BLOCK_SHAPE[0] != 0:
        return (
            False,
            f"Input features size must be divisible by {SWORDFISH_PREPACKED_BLOCK_SHAPE[0]}",
        )
    if out_features % SWORDFISH_PREPACKED_BLOCK_SHAPE[1] != 0:
        return (
            False,
            f"Output features size must be divisible by {SWORDFISH_PREPACKED_BLOCK_SHAPE[1]}",
        )
    return (True, None)


__all__ = [
    "check_swordfish_supports_shape",
    "clear_swordfish_extension_cache",
    "prewarm_swordfish_extension",
    "query_swordfish_supported_act_types",
    "query_swordfish_supported_group_sizes",
    "query_swordfish_supported_quant_types",
    "swordfish_dequant_dense",
    "swordfish_extension_available",
    "swordfish_extension_error",
    "swordfish_mm",
    "swordfish_moe_mm",
    "swordfish_prepack_B",
    "swordfish_prepack_awq_B",
    "swordfish_prefill_mm",
    "swordfish_runtime_available",
    "swordfish_runtime_error",
]
