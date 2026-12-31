# SPDX-FileCopyrightText: 2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JIT loader for the AllSpark Ampere W8A16 fused GEMM (bits=8, grouped CUDA).

Kernel sources are vendored from vLLM (vllm-project/vllm#12931, Apache-2.0) and
live in ``gptqmodel_ext/allspark``.  Upstream gates the kernel to Ampere
(compute capability 80..89); the CUDA code itself only requires
``__CUDA_ARCH__ >= 800`` and is numerically correct on sm_120, so the runtime
check below allows 80..120. Select it explicitly with ``BACKEND.ALLSPARK``;
the backend routes GPTQ and AWQ checkpoints to their matching linear module.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .cpp import (
    TorchOpsJitExtension,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
    resolve_cuda_library,
)


_ALLSPARK_OPS_NAME = "gptqmodel_allspark_ops"
_ALLSPARK_NAMESPACE = "gptqmodel_allspark"

# Kernel requires K % 16 == 0 and N % 16 == 0 (see allspark_repack.cu) and the
# GEMM path pads N up to a multiple of 32.
ALLSPARK_N_ALIGN = 16
ALLSPARK_K_ALIGN = 16
ALLSPARK_M_CUBLAS_THRESHOLD = 1024
ALLSPARK_MIN_CAPABILITY = 80
ALLSPARK_MAX_CAPABILITY = 120
# Default ceiling for the cuBLAS fallback's dequantized-RHS workspace. The
# native kernel tiles the output columns so one call never allocates more than
# this budget (rounded to the 32-column dequant block, and at least one block).
ALLSPARK_CUBLAS_SCRATCH_BUDGET_BYTES = 32 * 1024 * 1024


def _allspark_root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "allspark"


def _allspark_sources() -> list[str]:
    root = _allspark_root()
    return [
        str(root / "allspark_torch.cpp"),
        str(root / "allspark_qgemm_w8a16.cu"),
        str(root / "allspark_repack.cu"),
    ]


def _allspark_cuda_cflags() -> list[str]:
    flags = default_jit_cuda_cflags(
        enable_bf16=True,
        include_lineinfo=True,
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
    )
    # Torch's cpp_extension defines these to keep its own headers strict; the
    # AllSpark sources rely on implicit float -> half/bfloat16 conversions.
    flags += [
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    return flags


def _allspark_ldflags() -> list[str]:
    """Link cuBLAS by absolute path when the host has no development symlink.

    The kernel calls ``cublasHgemm`` for its cuBLAS fallback. ``-lcublas`` is
    correct on a full toolkit install, but a CUDA 13 wheel host ships only
    ``libcublas.so.13`` and the link then fails with "cannot find -lcublas".
    """

    resolved = resolve_cuda_library("cublas")
    if resolved is not None:
        return [resolved]
    return ["-lcublas"]


_ALLSPARK_EXTENSION = TorchOpsJitExtension(
    name=_ALLSPARK_OPS_NAME,
    namespace=_ALLSPARK_NAMESPACE,
    required_ops=(
        "allspark_w8a16_gemm",
        "rearrange_kn_weight_as_n32k16_order",
        "rearrange_gptq_packed_weight_as_n32k16_order",
    ),
    sources=_allspark_sources,
    build_root_env="GPTQMODEL_ALLSPARK_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("allspark"),
    display_name="AllSpark W8A16",
    extra_cuda_cflags=_allspark_cuda_cflags,
    extra_ldflags=_allspark_ldflags,
    force_rebuild_env="GPTQMODEL_ALLSPARK_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def prewarm_allspark_extension() -> bool:
    return _ALLSPARK_EXTENSION.load()


def allspark_supported(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    # ROCm reports a fake compute capability (gfx1201 -> 12.0), which would fall
    # inside the Ampere..Blackwell window and send the loader to this CUDA-only
    # kernel. The RDNA4 path lives in gptqmodel/utils/allspark_hip.py.
    if torch.version.hip is not None:
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    capability = torch.cuda.get_device_capability(device)
    return ALLSPARK_MIN_CAPABILITY <= capability[0] * 10 + capability[1] <= ALLSPARK_MAX_CAPABILITY


def _validate_group_size(group_size: int, k: int) -> int:
    """Normalize and validate a CUDA AllSpark K-group size.

    The MMA pipeline consumes 32 K elements per tile and loads the group
    metadata once per tile, so a grouped layout must start on a 32-K boundary.
    A single group over all of K is always valid, including K not divisible by
    32.
    """
    if group_size == -1:
        group_size = k
    if group_size <= 0 or k % group_size:
        raise ValueError(
            f"AllSpark requires group_size to be -1 or a positive divisor of K={k}, "
            f"got {group_size}"
        )
    if group_size != k and group_size % 32:
        raise ValueError(
            f"AllSpark grouped metadata advances in 32-K tiles; group_size must be "
            f"K or a multiple of 32 dividing K={k}, got {group_size}"
        )
    return group_size


def _allspark_repack_buffers(qweight, scales, n, k, zeros, group_size):
    group_size = _validate_group_size(group_size, k)
    groups = k // group_size
    n_32align = (n + 32 - 1) // 32 * 32
    qweight_reordered = torch.empty(
        (n_32align // 4, k * 4), dtype=torch.uint8, device=qweight.device
    )
    scales_2d = scales.reshape(groups, n).to(scales.dtype)
    scales_reordered = torch.empty(
        (groups, n_32align), dtype=scales.dtype, device=scales.device
    )
    if zeros is not None:
        zeros_2d = zeros.reshape(groups, n).to(scales.dtype)
        zeros_reordered = torch.empty(
            (groups, n_32align), dtype=scales.dtype, device=scales.device
        )
    else:
        zeros_2d = None
        zeros_reordered = None
    return (
        group_size,
        groups,
        n_32align,
        qweight_reordered,
        scales_2d,
        scales_reordered,
        zeros_2d,
        zeros_reordered,
    )


def _allspark_repack_result(groups, n_32align, k, qweight_reordered,
                            scales_reordered, zeros_reordered):
    if groups == 1:
        scales_reordered = scales_reordered[0]
        if zeros_reordered is not None:
            zeros_reordered = zeros_reordered[0]
    return qweight_reordered.view(n_32align, k), scales_reordered, zeros_reordered


def allspark_repack(qweight: torch.Tensor, scales: torch.Tensor, n: int, k: int,
                    zeros: torch.Tensor | None = None, group_size: int = -1):
    """Rearrange a (K, N) uint8 weight into the kernel's N32K16 order.

    ``scales`` / ``zeros`` may be per-output-channel (shape ``(N,)``) or grouped
    (shape ``(K/group_size, N)``). ``group_size=-1`` is the per-channel alias
    for ``K``. ``zeros`` is the zero-point **code** (AWQ) and is adjusted by the
    kernel's bias-128 conversion (``zero_awq - 128``) by the caller.

    The returned scale/zero arrays keep the existing one-dimensional shape for
    a single group and use ``(groups, N32)`` for grouped layouts; the kernel
    reads group-major metadata.
    """
    (
        group_size,
        groups,
        n_32align,
        qweight_reordered,
        scales_2d,
        scales_reordered,
        zeros_2d,
        zeros_reordered,
    ) = _allspark_repack_buffers(qweight, scales, n, k, zeros, group_size)
    torch.ops.gptqmodel_allspark.rearrange_kn_weight_as_n32k16_order(
        qweight,
        scales_2d,
        zeros_2d,
        zeros_2d is not None,
        qweight_reordered,
        scales_reordered,
        zeros_reordered,
        k,
        n,
        n_32align,
        group_size,
    )
    return _allspark_repack_result(
        groups, n_32align, k, qweight_reordered, scales_reordered, zeros_reordered
    )


def allspark_repack_gptq_packed(qweight: torch.Tensor, scales: torch.Tensor, n: int, k: int,
                                zeros: torch.Tensor | None = None, group_size: int = -1):
    """Rearrange a packed GPTQ ``(K/4, N)`` int32 weight into N32K16 order.

    The kernel reads each checkpoint int32 word directly (little-endian bytes
    are the four consecutive K codes) instead of materializing a full ``(K, N)``
    uint8 code plane.  The output layout and values match
    :func:`allspark_repack` called with the byte view of ``qweight``.
    """
    if k % 4:
        raise ValueError(f"AllSpark GPTQ packed weight requires K divisible by 4, got {k}")
    if qweight.dtype != torch.int32:
        raise ValueError("AllSpark GPTQ packed weight must be int32")
    if qweight.dim() != 2 or tuple(qweight.shape) != (k // 4, n):
        raise ValueError(
            f"AllSpark GPTQ packed weight must have shape ({k // 4}, {n}), "
            f"got {tuple(qweight.shape)}"
        )
    qweight = qweight.contiguous()
    # A contiguous slice can retain an offset incompatible with 128-bit loads.
    if qweight.data_ptr() % 16:
        qweight = qweight.clone()
    (
        group_size,
        groups,
        n_32align,
        qweight_reordered,
        scales_2d,
        scales_reordered,
        zeros_2d,
        zeros_reordered,
    ) = _allspark_repack_buffers(qweight, scales, n, k, zeros, group_size)
    torch.ops.gptqmodel_allspark.rearrange_gptq_packed_weight_as_n32k16_order(
        qweight,
        scales_2d,
        zeros_2d,
        zeros_2d is not None,
        qweight_reordered,
        scales_reordered,
        zeros_reordered,
        k,
        n,
        n_32align,
        group_size,
    )
    return _allspark_repack_result(
        groups, n_32align, k, qweight_reordered, scales_reordered, zeros_reordered
    )


def allspark_repack_awq(qweight: torch.Tensor, qzeros: torch.Tensor,
                        scales: torch.Tensor, n: int, k: int,
                        group_size: int):
    """AWQ 8-bit (qweight, qzeros, scales) -> N32K16 layout (CUDA/Ampere).

    AWQ packs along the output axis (``qweight`` is ``(K, ceil(N*8/32))`` and
    ``qzeros`` is ``(K/group, ceil(N*8/32))``), which is a different layout from
    GPTQ 8-bit. Both are unpacked here with the shared AWQ helpers, so the
    kernel only ever sees ``(K, N)`` codes plus one scale/zero row per N.

    The kernel computes ``(code - 128) - B_zero``, so the stored buffer is
    ``zero_awq - 128`` converted to the scale dtype. ``group_size`` is -1 (one
    group over all of K), ``k`` (the equivalent normalized spelling), or a
    multiple of 32 dividing K.
    """
    group_size = _validate_group_size(group_size, k)
    groups = k // group_size
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError("AWQ AllSpark qweight and qzeros must be int32")
    # Eight-bit AWQ packs four little-endian code bytes per int32, so viewing
    # the checkpoint words as bytes exposes the codes without widening them to
    # int64 scratch (which cost 8 bytes per weight and doubled again when
    # masked). The view is a no-op for the contiguous checkpoint buffers.
    codes = qweight.contiguous().view(torch.uint8)
    zeros = qzeros.contiguous().view(torch.uint8).reshape(-1, n)
    scales_2d = scales.reshape(-1, n)
    if zeros.shape[0] != groups or scales_2d.shape[0] != groups:
        raise ValueError(
            f"AWQ AllSpark needs {groups} scale/zero row(s) for group_size={group_size}, "
            f"got {scales_2d.shape[0]} scale rows and {zeros.shape[0]} zero rows"
        )
    if codes.shape != (k, n):
        raise ValueError(
            f"AWQ AllSpark qweight must have shape ({k}, {n // 4}), got {tuple(qweight.shape)}"
        )
    # The CUDA kernel subtracts the zero AFTER its bias-128 dequant, so it wants
    # zero_awq - 128 rather than the raw code.
    # Every uint8 code (0..255) and the subtraction result (-128..127) are
    # exactly representable in the supported FP16/BF16 scale dtypes, so no
    # wider FP32 scratch is needed.
    zero_adjusted = zeros.to(scales.dtype) - 128.0
    return allspark_repack(
        codes, scales_2d, n, k, zeros=zero_adjusted, group_size=group_size
    )


def _prepare_bias(a: torch.Tensor, bias: torch.Tensor | None, n: int) -> torch.Tensor | None:
    """Validate the bias and give the kernel a matching or FP32 buffer.

    The kernel reads either the activation dtype or FP32 (``bias32``). A
    mismatched 16-bit bias is widened to FP32, which is lossless and keeps the
    addition in the FP32 epilogue. A caller that wants the fused half-precision
    epilogue passes the bias in the activation dtype;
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


def allspark_gemm(a: torch.Tensor, b_qweight: torch.Tensor, b_scales: torch.Tensor, n: int,
                  b_qzeros: torch.Tensor | None = None, bias: torch.Tensor | None = None,
                  group_size: int = -1, max_scratch_bytes: int | None = None):
    """W8A16 GEMM against weights already in N32K16 order.

    ``b_qzeros`` is the repacked ``zero_awq - 128`` buffer (see
    :func:`allspark_repack_awq`); ``None`` keeps the GPTQ symmetric path.

    ``bias`` is added to the FP32 accumulators before the single cast to the
    activation dtype. Adding it afterwards would round (and could overflow) the
    partial sum first; the kernel accepts an activation-dtype or FP32 buffer.

    The large-M cuBLAS fallback dequantizes the RHS in output-column tiles.
    ``max_scratch_bytes`` caps that per-call workspace (default 32 MiB, clamped
    to at least one 32-column tile). It does not change the result math.
    """
    if max_scratch_bytes is None:
        max_scratch_bytes = ALLSPARK_CUBLAS_SCRATCH_BUDGET_BYTES
    elif not isinstance(max_scratch_bytes, int) or isinstance(max_scratch_bytes, bool):
        raise TypeError("max_scratch_bytes must be an integer or None")
    elif max_scratch_bytes <= 0:
        raise ValueError("max_scratch_bytes must be positive")
    bias = _prepare_bias(a, bias, n)
    device = a.device
    props = torch.cuda.get_device_properties(device)
    sm_version = props.major * 10 + props.minor
    return torch.ops.gptqmodel_allspark.allspark_w8a16_gemm(
        a,
        b_qweight,
        b_scales,
        b_qzeros,
        n,
        group_size,
        props.multi_processor_count,
        sm_version,
        ALLSPARK_M_CUBLAS_THRESHOLD,
        b_qzeros is not None,
        True,
        bias,
        max_scratch_bytes,
    )
