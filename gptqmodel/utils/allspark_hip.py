# SPDX-FileCopyrightText: 2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JIT loader for the AllSpark HIP/RDNA4 W8A16 fused GEMM.

Port of ``gptqmodel/utils/allspark.py`` to AMD RDNA4 (gfx1200 / gfx1201).
The CUDA AllSpark kernel relies on cp.async, ldmatrix and ``mma.sync``
m16n8k16, none of which exist on RDNA4; this module builds the HIP port in
``gptqmodel_ext/allspark_hip`` instead.

Supported configuration: bits=8 with fp16 or bf16 activations, for both
GPTQ 8-bit (neutral zero point) and AWQ 8-bit.  Per-channel (``group_size=-1``
or ``K``) and grouped (``32``/``64``/``128``) scales and zero points are
stored group-major with the output axis padded to a multiple of 128.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch

from .cpp import TorchOpsJitExtension, default_jit_cuda_cflags, default_torch_ops_build_root


_ALLSPARK_HIP_OPS_NAME = "gptqmodel_allspark_hip_ops"
_ALLSPARK_HIP_NAMESPACE = "gptqmodel_allspark_hip"

# The HIP repack pads N to a multiple of 128 so every launch block owns a full
# 128-column tile; the CUDA kernel only needed 32.
ALLSPARK_HIP_N_ALIGN = 128
ALLSPARK_HIP_K_ALIGN = 16
# The native register-resident kernel wins for small/medium batches and for
# narrow outputs at any batch size; only large-M prefill with a wide output
# falls back to the dense BLAS path, where rocBLAS reaches higher throughput.
ALLSPARK_HIP_MAX_M = 256
ALLSPARK_HIP_FALLBACK_MIN_N = 8192
ALLSPARK_HIP_FALLBACK_SCRATCH_BUDGET_BYTES = 48 * 1024 * 1024
_ALLSPARK_HIP_TILE_ALIGN = 32


def _root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "allspark_hip"


def _sources() -> list[str]:
    root = _root()
    return [
        str(root / "allspark_torch_hip.cpp"),
        str(root / "allspark_hip.cu"),
    ]


def _rocm_root() -> Path | None:
    """Locate a ROCm root that has the development layout hipcc needs.

    The pip ROCm wheels split the toolkit: torch's ``ROCM_HOME`` points at
    ``_rocm_sdk_core``, which carries the runtime soname (``libamdhip64.so.7``)
    but no unversioned ``libamdhip64.so`` symlink, and the device bitcode lives
    under a separate ``core-*`` package. A system install (``/opt/rocm``) has
    both, so prefer the first candidate that looks complete.
    """
    from torch.utils import cpp_extension

    candidates = [
        os.environ.get("ROCM_PATH"),
        os.environ.get("ROCM_HOME"),
        getattr(cpp_extension, "ROCM_HOME", None),
        "/opt/rocm",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate)
        if (root / "lib" / "libamdhip64.so").exists():
            return root
    return None


def _cuda_cflags() -> list[str]:
    flags = default_jit_cuda_cflags(
        enable_bf16=True,
        include_lineinfo=True,
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
    )
    flags += [
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        # torch's HIP build defines these; the kernel relies on ordinary
        # float <-> half/bfloat16 conversions.
        "-U__HIP_NO_HALF_OPERATORS__",
        "-U__HIP_NO_HALF_CONVERSIONS__",
        "-U__HIP_NO_BFLOAT16_CONVERSIONS__",
    ]
    # The pip ROCm runtime wheel ships no device bitcode; point hipcc at the
    # full toolkit so the gfx1201 device library resolves.
    rocm_root = _rocm_root()
    if rocm_root is not None:
        flags.append(f"--rocm-path={rocm_root}")
    return flags


def _ldflags() -> list[str]:
    # Torch adds -lamdhip64 for every HIP extension, but ROCM_HOME (the pip
    # runtime wheel) only carries the versioned soname. /opt/rocm/lib has the
    # development symlink.
    rocm_root = _rocm_root()
    return [f"-L{rocm_root / 'lib'}"] if rocm_root is not None else []


_EXTENSION = TorchOpsJitExtension(
    name=_ALLSPARK_HIP_OPS_NAME,
    namespace=_ALLSPARK_HIP_NAMESPACE,
    required_ops=(
        "allspark_w8a16_gemm",
        "rearrange_kn_weight_as_n32k16_order",
        "allspark_hip_unpack",
        "allspark_hip_selftest",
    ),
    sources=_sources,
    build_root_env="GPTQMODEL_ALLSPARK_HIP_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("allspark_hip"),
    display_name="AllSpark W8A16 (HIP/RDNA4)",
    extra_cuda_cflags=_cuda_cflags,
    extra_ldflags=_ldflags,
    force_rebuild_env="GPTQMODEL_ALLSPARK_HIP_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
    stage_hip_sources=True,
)

_SELFTESTED = False


def prewarm_allspark_hip_extension() -> bool:
    global _SELFTESTED
    if not allspark_hip_supported():
        return False
    if not _EXTENSION.load():
        return False
    if not _SELFTESTED:
        # Proves the device code ran: the kernel stamps a sentinel word. An
        # empty kernel body (the `#if __CUDA_ARCH__` failure mode) would leave
        # it untouched.
        ref = torch.zeros(1, dtype=torch.float16, device="cuda")
        if not torch.ops.gptqmodel_allspark_hip.allspark_hip_selftest(ref):
            raise RuntimeError(
                "allspark_hip: kernel did not execute (sentinel missing) - "
                "device code was compiled empty or the wrong arch was targeted"
            )
        _SELFTESTED = True
    return True


def _device_arch(device: torch.device | None = None) -> str:
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "") or ""


def allspark_hip_supported(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is None:
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    arch = _device_arch(device).split(":", 1)[0]
    return arch in ("gfx1200", "gfx1201")


def validate_allspark_hip_device(device: str | torch.device) -> None:
    """Check the selected device(s), not just the process's current GPU.

    A string/DEVICE family selects all visible accelerators; a torch.device or
    indexed string selects that target. Call after the kernel's family gate.
    """
    targets = (
        tuple(torch.device("cuda", index) for index in range(torch.cuda.device_count()))
        if isinstance(device, str) and ":" not in device
        else (torch.device(device),)
    )
    if not targets or any(not allspark_hip_supported(target) for target in targets):
        raise NotImplementedError(f"AllSpark on ROCm requires an RDNA4 device (gfx1200/gfx1201): target={device}")


def allspark_hip_available() -> bool:
    """Whether the runtime contains a usable GPU; placement is checked separately."""
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and any(allspark_hip_supported(torch.device("cuda", i)) for i in range(torch.cuda.device_count()))
    )


def _n32(n: int) -> int:
    return (n + ALLSPARK_HIP_N_ALIGN - 1) // ALLSPARK_HIP_N_ALIGN * ALLSPARK_HIP_N_ALIGN


def allspark_hip_repack(
    qweight_codes: torch.Tensor,
    scales: torch.Tensor,
    n: int,
    k: int,
    zeros: torch.Tensor | None = None,
    group_size: int = -1,
):
    """Repack (K, N) uint8 codes into the RDNA4 WMMA fragment order.

    ``scales`` is ``(N,)`` for per-channel or ``(groups, N)`` for grouped
    layouts; ``group_size=-1`` is the per-channel alias for ``K``. ``zeros``
    has the same shape and holds the zero-point **codes** (AWQ qzeros), so the
    weight is ``(code - zero) * scale``.

    The returned scale/zero arrays keep the one-dimensional shape for a single
    group and use ``(groups, N128)`` for grouped layouts.
    """
    if group_size == -1:
        group_size = k
    if group_size <= 0 or k % group_size:
        raise ValueError(f"AllSpark HIP requires group_size to be -1 or a positive divisor of K={k}, got {group_size}")
    if group_size != k and group_size % 32:
        raise ValueError(
            f"AllSpark HIP grouped metadata advances in 16-K tiles; group_size "
            f"must be K or a multiple of 32 dividing K={k}, got {group_size}"
        )
    groups = k // group_size
    n32 = _n32(n)
    packed = torch.empty((n32 // 4, k * 4), dtype=torch.uint8, device=qweight_codes.device)
    scales_2d = scales.reshape(groups, n)
    scales_packed = torch.empty((groups, n32), dtype=scales.dtype, device=scales.device)
    if zeros is not None:
        zeros_packed = torch.empty((groups, n32), dtype=scales.dtype, device=scales.device)
        zeros_2d = zeros.reshape(groups, n).to(scales.dtype)
    else:
        zeros_packed = None
        zeros_2d = None
    torch.ops.gptqmodel_allspark_hip.rearrange_kn_weight_as_n32k16_order(
        qweight_codes,
        scales_2d,
        zeros_2d,
        zeros_2d is not None,
        packed,
        scales_packed,
        zeros_packed,
        k,
        n,
        n32,
        group_size,
    )
    if groups == 1:
        scales_packed = scales_packed[0]
        if zeros_packed is not None:
            zeros_packed = zeros_packed[0]
    return packed.view(n32, k), scales_packed, zeros_packed


def allspark_hip_repack_awq(
    qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor, n: int, k: int, group_size: int
):
    """AWQ 8-bit (qweight, qzeros, scales) -> RDNA4 WMMA layout.

    AWQ packs along the output axis (``qweight`` is ``(K, ceil(N*8/32))`` and
    ``qzeros`` is ``(K/group, ceil(N*8/32))``), which is a different layout from
    GPTQ 8-bit. Both are unpacked here with the shared AWQ helpers, so the
    kernel only ever sees ``(K, N)`` codes plus one scale/zero row per N.

    ``group_size`` may be -1 (or K) for a single full-K group, or a multiple of
    32 dividing K (the supported grouped layouts are 32/64/128).
    """
    # bits=8 means ``_pack_contiguous`` was used, which is a plain little-endian
    # 4-codes-per-int32 stream; AWQ_ORDER only applies to the 4-bit layout.
    if group_size == -1:
        group_size = k
    if group_size <= 0 or k % group_size:
        raise ValueError(
            f"AllSpark HIP AWQ requires group_size to be -1 or a positive divisor of K={k}, got {group_size}"
        )
    if group_size != k and group_size % 32:
        raise ValueError(
            f"AllSpark HIP AWQ grouped metadata advances in 16-K tiles; "
            f"group_size must be K or a multiple of 32 dividing K={k}, got "
            f"{group_size}"
        )
    groups = k // group_size
    if k <= 0 or k % 16 or n <= 0 or n % 16:
        raise ValueError("K and N must be positive multiples of 16")
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError("AWQ qweight and qzeros must be int32")
    if qweight.shape != (k, n // 4) or qzeros.shape != (groups, n // 4):
        raise ValueError(f"AWQ needs (K, N/4) qweight and a ({groups}, N/4) zero block")
    if scales.numel() != groups * n or not allspark_hip_dtype_supported(scales.dtype):
        raise ValueError(f"AWQ needs {groups} fp16/bf16 scale row(s) per output channel")
    if qweight.device != qzeros.device or qweight.device != scales.device:
        raise ValueError("AWQ weights, scales and zeros must be on the same device")
    # Four little-endian 8-bit codes are stored per int32, so the byte view is
    # the unpacked (K, N) / (groups, N) code matrix without int64 scratch.
    codes = qweight.contiguous().view(torch.uint8)
    zeros = qzeros.contiguous().view(torch.uint8).reshape(-1, n)
    scales_2d = scales.reshape(-1, n)
    if zeros.shape[0] != groups or scales_2d.shape[0] != groups:
        raise ValueError(
            f"AWQ AllSpark needs {groups} scale/zero row(s) for "
            f"group_size={group_size}, got {scales_2d.shape[0]} scale rows and "
            f"{zeros.shape[0]} zero rows"
        )
    return allspark_hip_repack(codes, scales_2d, n, k, zeros=zeros, group_size=group_size)


def _validate_group_size(group_size: int, k: int) -> None:
    if group_size == -1 or group_size == k:
        return
    if group_size not in (32, 64, 128) or k % group_size:
        raise ValueError(f"AllSpark HIP supports group_size in {{-1, 32, 64, 128}} or K={k}, got {group_size}")


def _validate_activation(a: torch.Tensor, group_size: int) -> int:
    if a.ndim != 2 or a.shape[-1] <= 0 or a.shape[-1] % ALLSPARK_HIP_K_ALIGN:
        raise ValueError("a must be a matrix with positive K divisible by 16")
    if a.device.type != "cuda" or not a.is_contiguous():
        raise ValueError("a must be a contiguous CUDA tensor")
    if not allspark_hip_dtype_supported(a.dtype):
        raise ValueError("a dtype must be fp16 or bf16")
    _validate_group_size(group_size, a.shape[-1])
    if not allspark_hip_supported(a.device):
        raise ValueError("AllSpark HIP requires gfx1200/gfx1201")
    return a.shape[-1]


def _prepare_bias(a: torch.Tensor, bias: torch.Tensor | None, n: int) -> torch.Tensor | None:
    """Validate the bias and give the kernel a matching or FP32 buffer.

    The kernel reads either the activation dtype or FP32 (``bias32``). A
    mismatched 16-bit bias is widened to FP32, which is lossless and keeps the
    addition in the FP32 epilogue. A caller that wants the half-precision
    prefill branch (``torch.addmm``) passes the bias in the activation dtype;
    :func:`gptqmodel.utils.allspark_bias.narrow_bias_for_kernel` decides
    whether that narrowing is lossless.
    """
    if bias is None:
        return None
    if bias.device != a.device:
        raise ValueError("bias must be on the activation device")
    if bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("bias must be float16, bfloat16 or float32")
    if bias.dim() != 1 or bias.numel() != n:
        raise ValueError("bias must hold one element per output channel")
    if bias.dtype != a.dtype and bias.dtype != torch.float32:
        bias = bias.to(torch.float32)
    return bias


@lru_cache(maxsize=256)
def _min_tile_widths(n: int, allowed: tuple[int, ...]) -> tuple[int, ...]:
    """Return a minimum-count tile-width sequence summing exactly to ``n``.

    Widths in ``allowed`` are multiples of 32. ``n`` is a multiple of 16, so a
    possible 16-column remainder is placed last, keeping every other start
    offset aligned to 32 for the unpack kernel.
    """
    tail = 16 if n % 32 else 0
    units = (n - tail) // 32
    if units == 0:
        return (n,)
    widths = [width // 32 for width in allowed if width <= n]
    infinity = units + 1
    counts = [infinity] * (units + 1)
    choices = [0] * (units + 1)
    counts[0] = 0
    for total in range(1, units + 1):
        for width in widths:
            if width <= total and counts[total - width] + 1 < counts[total]:
                counts[total] = counts[total - width] + 1
                choices[total] = width
    if counts[units] == infinity:
        raise ValueError(f"cannot tile N={n} with widths {allowed}")
    plan = []
    total = units
    while total:
        width = choices[total]
        plan.append(width * 32)
        total -= width
    plan.reverse()
    if tail:
        plan.append(tail)
    return tuple(plan)


def _fallback_tile_widths(k: int, n: int, m: int, elem_size: int, max_scratch_bytes: int) -> tuple[int, ...]:
    """Split N into bounded, rocBLAS-friendly output-column tiles.

    The candidate widths avoid the narrow-N rocBLAS performance cliffs measured
    on RDNA4: 5504 is used for small and large batches, while mid batches keep
    the 3712 path that stays below the 4096-column cliff. Every tile stays
    inside the caller's scratch budget, and every start offset except the final
    tail is a multiple of 32.
    """
    if k <= 0 or n <= 0 or m <= 0 or elem_size <= 0 or max_scratch_bytes <= 0:
        raise ValueError("fallback tiling requires positive dimensions and budget")
    row_bytes = k * elem_size
    budget_cols = max_scratch_bytes // row_bytes
    budget_cols = budget_cols // _ALLSPARK_HIP_TILE_ALIGN * _ALLSPARK_HIP_TILE_ALIGN
    budget_cols = max(budget_cols, _ALLSPARK_HIP_TILE_ALIGN)
    if budget_cols >= n:
        return (n,)
    if m <= 1025 or m >= 4096:
        candidates = (5504, 4096, 2048, 1024, 768, 512, 256, 128, 64, 32)
    else:
        candidates = (
            3712,
            3584,
            3072,
            2816,
            2048,
            1536,
            1024,
            768,
            512,
            256,
            128,
            64,
            32,
        )
    allowed = tuple(width for width in candidates if width <= budget_cols)
    return _min_tile_widths(n, allowed)


def _validate_scratch_budget(max_scratch_bytes: int | None) -> int:
    if max_scratch_bytes is None:
        return ALLSPARK_HIP_FALLBACK_SCRATCH_BUDGET_BYTES
    if not isinstance(max_scratch_bytes, int) or isinstance(max_scratch_bytes, bool):
        raise TypeError("max_scratch_bytes must be an integer or None")
    if max_scratch_bytes <= 0:
        raise ValueError("max_scratch_bytes must be positive")
    return max_scratch_bytes


def _fallback_gemm(
    a: torch.Tensor,
    b_qweight: torch.Tensor,
    b_scales: torch.Tensor,
    n: int,
    b_qzeros: torch.Tensor | None,
    group_size: int,
    bias: torch.Tensor | None,
    max_scratch_bytes: int,
) -> torch.Tensor:
    """Dense prefill fallback with bounded dequantized-weight column tiles."""
    k = a.shape[-1]
    m = a.shape[0]
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    if m == 0:
        return out
    op = torch.ops.gptqmodel_allspark_hip.allspark_hip_unpack
    col0 = 0
    for cols in _fallback_tile_widths(k, n, m, a.element_size(), max_scratch_bytes):
        w_tile = op(b_qweight, b_scales, n, k, b_qzeros, group_size, col0, cols)
        destination = out[:, col0 : col0 + cols]
        if bias is None:
            torch.mm(a, w_tile, out=destination)
        else:
            torch.addmm(bias[col0 : col0 + cols], a, w_tile, out=destination)
        del w_tile
        col0 += cols
    return out


def allspark_hip_gemm(
    a: torch.Tensor,
    b_qweight: torch.Tensor,
    b_scales: torch.Tensor,
    n: int,
    b_qzeros: torch.Tensor | None = None,
    group_size: int = -1,
    bias: torch.Tensor | None = None,
    max_scratch_bytes: int | None = None,
):
    """W8A16 GEMM against weights already in the HIP packed layout.

    ``b_qzeros`` is the packed zero-point buffer (AWQ). Scale and zero are
    per-channel (``group_size`` -1 or K) or grouped (32/64/128).
    ``bias`` is added inside the FP32 epilogue before the single cast to the
    activation dtype, so a partial sum that only the bias brings back into range
    never overflows the low-precision output first.

    The kernel reads either an activation-dtype or an FP32 bias buffer.

    Large prefills with a wide output use a bounded dense fallback: the weight
    is unpacked one output-column tile at a time, sized to stay within
    ``max_scratch_bytes`` (default 48 MiB). A bias wider than the activation
    dtype instead uses the native fused epilogue so the weight is never widened
    to FP32. ``max_scratch_bytes=1 << 40`` restores a single full-RHS GEMM.
    """
    max_scratch_bytes = _validate_scratch_budget(max_scratch_bytes)
    _validate_activation(a, group_size)
    if n <= 0 or n % 16:
        raise ValueError("n must be positive and a multiple of 16")
    if b_scales.device != a.device or b_scales.dtype != a.dtype:
        raise ValueError("activation and scale devices/dtypes must match")
    bias = _prepare_bias(a, bias, n)
    props = torch.cuda.get_device_properties(a.device)
    m = a.shape[0]
    if m <= ALLSPARK_HIP_MAX_M or n <= ALLSPARK_HIP_FALLBACK_MIN_N or (bias is not None and bias.dtype != a.dtype):
        return torch.ops.gptqmodel_allspark_hip.allspark_w8a16_gemm(
            a,
            b_qweight,
            b_scales,
            b_qzeros,
            n,
            group_size,
            props.multi_processor_count,
            props.major * 10 + props.minor,
            1024,
            b_qzeros is not None,
            True,
            bias,
        )
    return _fallback_gemm(
        a,
        b_qweight,
        b_scales,
        n,
        b_qzeros,
        group_size,
        bias,
        max_scratch_bytes,
    )


def allspark_hip_gemm_f32(
    a: torch.Tensor,
    b_qweight: torch.Tensor,
    b_scales: torch.Tensor,
    n: int,
    b_qzeros: torch.Tensor | None = None,
    group_size: int = -1,
):
    """fp32-accumulator output (test/diagnostic path)."""
    _validate_activation(a, group_size)
    props = torch.cuda.get_device_properties(a.device)
    return torch.ops.gptqmodel_allspark_hip.allspark_hip_gemm_f32(
        a,
        b_qweight,
        b_scales,
        n,
        props.multi_processor_count,
        b_qzeros,
        group_size,
    )


def allspark_hip_dtype_supported(dtype: torch.dtype) -> bool:
    return dtype in (torch.float16, torch.bfloat16)


__all__ = [
    "ALLSPARK_HIP_FALLBACK_MIN_N",
    "ALLSPARK_HIP_FALLBACK_SCRATCH_BUDGET_BYTES",
    "ALLSPARK_HIP_K_ALIGN",
    "ALLSPARK_HIP_MAX_M",
    "ALLSPARK_HIP_N_ALIGN",
    "allspark_hip_dtype_supported",
    "allspark_hip_gemm",
    "allspark_hip_gemm_f32",
    "allspark_hip_repack",
    "allspark_hip_repack_awq",
    "allspark_hip_supported",
    "prewarm_allspark_hip_extension",
]
