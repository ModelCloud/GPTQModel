# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Paro runtime implementation adapted from the Paro paper and public
# project:
# https://arxiv.org/html/2511.10645v2
# https://github.com/z-lab/paroquant

"""Paro CUDA-backed quantized linear layer."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.awq.utils.packing_utils import (
    dequantize_gemm,
    reverse_awq_order,
    unpack_awq,
)
from ...utils.backend import BACKEND
from ...utils.cpu_features import has_avx512_bf16
from ...utils.kernel import resolve_kernel_config
from ...utils.logger import setup_logger
from ...utils.paro import (
    apply_paro_rotation,
    apply_paro_rotation_autograd,
    apply_paro_rotation_vectorized,
    build_identity_rotation_buffers,
    is_identity_rotation,
    prewarm_paro_rotation_extension,
    validate_rotation_buffers,
)
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling, dynamo_rejects_graph_breaks
from . import detach_cpu_operand
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._fused_train_state import (
    bind_runtime_qzeros,
    capture_fused_train_state,
    checkpoint_layout_tensor,
    discard_fused_train_state,
    finalize_fused_train_state,
    restore_fused_train_state,
)
from ._numerics import fp32_bias_operand, fp32_epilogue_context, linear_wide_bias
from ._runtime_cache import tensor_cache_key
from .gemm_awq import (
    _awq_cuda_gemm_forward,
    _awq_cuda_gemm_forward_fp32_reduce,
)
from .torch_aten_kernel import _has_local_int4pack_cpu_ops
from .torch_aten_kernel_awq import TorchAtenAwqLinear
from .torch_awq import AwqTorchLinear
from .torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear


log = setup_logger()

# ``torch.compile`` must not trace the one-time CPU layout transform.
_disable_compile = getattr(getattr(torch, "compiler", None), "disable", lambda fn: fn)

# INT4 AWQ stores eight codes per int32, so `pack_awq` rejects a packed
# dimension that is not a multiple of eight. Paro reuses that packer for
# every path (CPU ATen, dense fallback, AWQ CUDA, Triton), so the alignment is
# a property of the format rather than of one kernel. Declaring it here keeps
# backend selection, the constructor, and the packer on one source of truth
# instead of accepting a width that can only fail later at packing.
PARO_OUT_FEATURES_ALIGN = 8

# Above this reconstructed-weight size the dense fallback tiles output
# channels instead of materializing the whole weight.  Below it the extra
# kernel launches cost more than the peak it would save.
PARO_DENSE_TILE_THRESHOLD_BYTES = 64 * 1024 * 1024
PARO_DENSE_TILE_SMALL_ROW_BYTES = 64 * 1024 * 1024
PARO_DENSE_TILE_LARGE_ROW_BYTES = 32 * 1024 * 1024
PARO_DENSE_TILE_MID_ROW_BYTES = 64 * 1024 * 1024
PARO_DENSE_TILE_BUDGET_MAX_COLUMNS = 8192
PARO_DENSE_TILE_MAX_TILES = 16
PARO_DENSE_TILE_CAPPED_COLUMNS = 4096
PARO_DENSE_TILE_SMALL_ROW_MAX = 64
PARO_DENSE_TILE_PREFILL_ROW_MIN = 512
PARO_DENSE_TILE_TIGHT_ROW_MIN = 1024
PARO_DENSE_TILE_WIDE_MIN_COLUMNS = 8192
PARO_TRITON_DENSE_TILE_MAX_COLUMNS = 8192
PARO_TRITON_DENSE_TILE_TARGET_BYTES = 64 * 1024 * 1024
PARO_TRITON_DENSE_TILE_PREFILL_BYTES = 32 * 1024 * 1024
PARO_TRITON_DENSE_TILE_MAX_TILES = 8
PARO_TRITON_DENSE_TILE_PREFILL_MAX_TILES = 16
PARO_TRITON_DENSE_TILE_SMALL_ROW_MAX = 64
PARO_TRITON_DENSE_TILE_PREFILL_ROW_MIN = 512
PARO_DENSE_TILE_STREAM_CAST_BYTES = 32 * 1024 * 1024
# Row-chunked wide epilogues keep the FP32 activation and output planes
# bounded on long prefill batches without changing the tile-column policy.
PARO_DENSE_ROW_CHUNK_BYTES = 24 * 1024 * 1024
PARO_DENSE_ROW_CHUNK_MIN_ROWS = 256
PARO_DENSE_CPU_ROW_CHUNK_BYTES = 128 * 1024 * 1024
PARO_DENSE_CPU_ROW_CHUNK_MIN_ROWS = 1024
PARO_BATCH_OUTPUT_CHUNK_BYTES = 8 * 1024 * 1024
PARO_DENSE_TILED_ROW_CHUNK_MIN_ROWS = 1024
PARO_DENSE_TILED_CPU_ROW_CHUNK_MIN_ROWS = 2048

_PARO_DENSE_ITEMSIZE = {
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
}


def paro_row_chunk_rows(
    rows: int,
    columns: int,
    dtype: torch.dtype,
    *,
    budget_bytes: int = PARO_DENSE_ROW_CHUNK_BYTES,
    min_rows: int = PARO_DENSE_ROW_CHUNK_MIN_ROWS,
) -> int:
    """Rows per row-chunked wide matmul for a given scratch-column width.

    ``columns`` is the combined per-row FP32 width of the activation and
    product planes the chunk owns.  A chunk never drops below ``min_rows``
    (except for smaller inputs) so cuBLAS keeps a wide enough M dimension.
    """

    itemsize = _PARO_DENSE_ITEMSIZE.get(dtype)
    if itemsize is None or rows <= 0 or columns <= 0:
        return max(0, rows)
    target = budget_bytes // max(columns * itemsize, 1)
    chunk = max(min_rows, target)
    return max(1, min(rows, chunk))


def _next_power_of_two(value: int) -> int:
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


def paro_reconstructed_weight_bytes(
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
) -> int:
    """Bytes a full reconstructed dense weight would occupy in ``dtype``."""
    itemsize = _PARO_DENSE_ITEMSIZE.get(dtype)
    if itemsize is None or in_features <= 0 or out_features <= 0:
        return 0
    return in_features * out_features * itemsize


def _budget_tile_columns(
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
    *,
    target_bytes: int,
    max_columns: int,
    max_tiles: int,
) -> int:
    """Largest power-of-two tile that fits ``target_bytes`` per tile.

    Large batches favor wide tiles over many launches, so the width follows a
    byte budget (capped by ``max_columns``) instead of splitting every wide
    layer in half.  At least two tiles are used whenever the output width can
    be split.
    """

    itemsize = _PARO_DENSE_ITEMSIZE.get(dtype)
    if itemsize is None or in_features <= 0 or out_features <= 0:
        return out_features
    bytes_per_column = in_features * itemsize
    columns = target_bytes // bytes_per_column if bytes_per_column > 0 else 0
    if columns < PARO_OUT_FEATURES_ALIGN:
        columns = PARO_OUT_FEATURES_ALIGN
    else:
        columns = 1 << (columns.bit_length() - 1)
    columns = min(columns, max_columns)
    columns = max(columns, PARO_OUT_FEATURES_ALIGN)
    if columns >= out_features:
        columns = min(
            _next_power_of_two((out_features + 1) // 2), max_columns
        )
        columns = max(columns, PARO_OUT_FEATURES_ALIGN)
    tiles = (out_features + columns - 1) // columns
    if tiles > max_tiles:
        columns = _next_power_of_two(
            (out_features + max_tiles - 1) // max_tiles
        )
        columns = min(columns, max_columns)
        columns = max(columns, PARO_OUT_FEATURES_ALIGN)
    return out_features if columns >= out_features else columns


def paro_dense_capped_tile_columns(
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
    *,
    threshold_bytes: int | None = None,
    max_columns: int = PARO_DENSE_TILE_CAPPED_COLUMNS,
) -> int:
    """Half-width power-of-two tile capped at ``max_columns``.

    Used by the activation-dtype dense batch fallback, where a fixed 4096
    column cap keeps the tile at 32 MiB or less for the widest real layers
    without over-splitting narrow ones.
    """

    threshold_bytes = (
        PARO_DENSE_TILE_THRESHOLD_BYTES
        if threshold_bytes is None
        else threshold_bytes
    )
    full_bytes = paro_reconstructed_weight_bytes(
        in_features, out_features, dtype
    )
    if full_bytes <= threshold_bytes:
        return out_features
    half = out_features // 2
    if half < PARO_OUT_FEATURES_ALIGN:
        return out_features
    columns = 1 << (half.bit_length() - 1)
    columns = min(columns, max_columns)
    columns = max(columns, PARO_OUT_FEATURES_ALIGN)
    return out_features if columns >= out_features else columns


def paro_dense_tile_columns(
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
    *,
    threshold_bytes: int | None = None,
    max_columns: int | None = None,
    max_tiles: int | None = None,
    target_bytes: int | None = None,
) -> int:
    """Output-channel tile width for a full-weight dense fallback.

    Returns ``out_features`` when the reconstructed weight fits below the
    threshold or is too narrow to split.  Above the threshold the width is
    the largest power-of-two column tile that fits ``target_bytes`` in
    ``dtype``, capped by ``max_columns`` and ``max_tiles``.
    """

    threshold_bytes = (
        PARO_DENSE_TILE_THRESHOLD_BYTES
        if threshold_bytes is None
        else threshold_bytes
    )
    max_tiles = PARO_DENSE_TILE_MAX_TILES if max_tiles is None else max_tiles
    full_bytes = paro_reconstructed_weight_bytes(
        in_features, out_features, dtype
    )
    if full_bytes <= threshold_bytes:
        return out_features
    return _budget_tile_columns(
        in_features,
        out_features,
        dtype,
        target_bytes=(
            PARO_DENSE_TILE_MID_ROW_BYTES
            if target_bytes is None
            else target_bytes
        ),
        max_columns=(
            PARO_DENSE_TILE_BUDGET_MAX_COLUMNS
            if max_columns is None
            else max_columns
        ),
        max_tiles=max_tiles,
    )


def paro_triton_dense_tile_columns(
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
    *,
    rows: int | None = None,
    threshold_bytes: int | None = None,
    max_columns: int | None = None,
    max_tiles: int | None = None,
    target_bytes: int | None = None,
) -> int:
    """Output-channel tile width for the Triton dense fallback.

    The caller chooses the tile budget from
    :func:`paro_triton_dense_tile_policy`: small decode batches keep the
    historical 64 MiB budget, while prefill batches use a 32 MiB budget so the
    tile stays cache-resident.  ``rows`` is retained for callers that want a
    row-dependent budget; the tile itself is independent of the row count so
    every prefill batch uses the same column split.
    """

    threshold_bytes = (
        PARO_DENSE_TILE_THRESHOLD_BYTES
        if threshold_bytes is None
        else threshold_bytes
    )
    full_bytes = paro_reconstructed_weight_bytes(
        in_features, out_features, dtype
    )
    if full_bytes <= threshold_bytes:
        return out_features
    del rows
    return _budget_tile_columns(
        in_features,
        out_features,
        dtype,
        target_bytes=(
            PARO_TRITON_DENSE_TILE_TARGET_BYTES
            if target_bytes is None
            else target_bytes
        ),
        max_columns=(
            PARO_TRITON_DENSE_TILE_MAX_COLUMNS
            if max_columns is None
            else max_columns
        ),
        max_tiles=(
            PARO_TRITON_DENSE_TILE_MAX_TILES
            if max_tiles is None
            else max_tiles
        ),
    )


def paro_triton_dense_tile_policy(rows: int) -> Optional[Tuple[int, int, int]]:
    """Return ``(target_bytes, max_columns, max_tiles)`` for a row count.

    Small batches keep the historical 64 MiB tile so decode launch overhead
    does not grow.  Mid-size batches return ``None`` and keep the full-weight
    path, which measured faster on both Ada and Blackwell than a 64 MiB tile
    and faster than a 32 MiB tile on Blackwell.  Prefill batches from 512 rows
    use the 32 MiB tile, which reduced peak memory and measured faster on both
    families.
    """

    if rows <= 0:
        return None
    if rows >= PARO_TRITON_DENSE_TILE_PREFILL_ROW_MIN:
        return (
            PARO_TRITON_DENSE_TILE_PREFILL_BYTES,
            PARO_TRITON_DENSE_TILE_MAX_COLUMNS,
            PARO_TRITON_DENSE_TILE_PREFILL_MAX_TILES,
        )
    if rows <= PARO_TRITON_DENSE_TILE_SMALL_ROW_MAX:
        return (
            PARO_TRITON_DENSE_TILE_TARGET_BYTES,
            PARO_TRITON_DENSE_TILE_MAX_COLUMNS,
            PARO_TRITON_DENSE_TILE_MAX_TILES,
        )
    return None


def paro_dense_fallback_tile_columns(
    in_features: int,
    out_features: int,
    *,
    activation_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    rows: int,
) -> int:
    """Tile width for a dense fallback at ``rows`` and its operand dtypes.

    Small batches bound the reconstructed tile at 64 MiB in the compute dtype.
    Mid-size batches keep the full weight so cuBLAS does not lose its wide-N
    kernel; larger prefill batches bound the tile by activation-dtype bytes
    (64 MiB mid, 32 MiB large) so an FP32 reconstruction still uses wide
    enough output columns to stay efficient.
    """

    if (
        paro_reconstructed_weight_bytes(
            in_features, out_features, compute_dtype
        )
        <= PARO_DENSE_TILE_THRESHOLD_BYTES
    ):
        return out_features
    if 0 < rows <= PARO_DENSE_TILE_SMALL_ROW_MAX:
        return paro_dense_tile_columns(
            in_features,
            out_features,
            compute_dtype,
            threshold_bytes=0,
            target_bytes=PARO_DENSE_TILE_SMALL_ROW_BYTES,
        )
    if rows < PARO_DENSE_TILE_PREFILL_ROW_MIN:
        return out_features
    if (
        rows < PARO_DENSE_TILE_TIGHT_ROW_MIN
        and out_features <= PARO_DENSE_TILE_WIDE_MIN_COLUMNS
    ):
        # Splitting an 8192-column output into two 4096-column tiles lost
        # ~3% to the full-width cuBLAS kernel on SM 12.0.
        return out_features
    target_bytes = (
        PARO_DENSE_TILE_LARGE_ROW_BYTES
        if rows >= PARO_DENSE_TILE_TIGHT_ROW_MIN
        else PARO_DENSE_TILE_MID_ROW_BYTES
    )
    return paro_dense_tile_columns(
        in_features,
        out_features,
        activation_dtype,
        threshold_bytes=0,
        target_bytes=target_bytes,
    )


def paro_dense_batch_tile_columns(
    in_features: int,
    out_features: int,
    *,
    activation_dtype: torch.dtype,
    rows: int,
) -> int:
    """Tile width for the activation-dtype dense batch fallback.

    This path only tiles tiny batches and prefill batches; the mid-size band
    keeps the full weight so cuBLAS keeps its wide-N kernel.  Tiling always
    uses the capped half-width column count (at most 4096 columns), which
    measured well on both tested GPU families.  Prefill batches only tile
    outputs wider than 8192 columns: splitting an 8192-column output into two
    4096-column tiles lost ~3% on SM 12.0.
    """

    if (
        paro_reconstructed_weight_bytes(
            in_features, out_features, activation_dtype
        )
        <= PARO_DENSE_TILE_THRESHOLD_BYTES
    ):
        return out_features
    if 0 < rows <= PARO_DENSE_TILE_SMALL_ROW_MAX or (
        rows >= PARO_DENSE_TILE_PREFILL_ROW_MIN
        and out_features > PARO_DENSE_TILE_WIDE_MIN_COLUMNS
    ):
        return paro_dense_capped_tile_columns(
            in_features,
            out_features,
            activation_dtype,
            threshold_bytes=0,
        )
    return out_features


# Rotated activations benchmark faster with a shallower K split than generic AWQ.
_PARO_AWQ_SPLIT_K = 4

# The split-K AWQ GEMM and dequantize + cuBLAS cross over at a row count that
# depends on the projection shape. The dense route pays a fixed dequantize
# cost proportional to ``in_features * out_features`` (the dequantized weight
# bytes), while the native route pays one FP32 split-K partial slab per row.
# A global 640-row threshold (the #5164 fix for #5096) sent the 641-2000 row
# band to cuBLAS where the native kernel is still faster (issue #5210); the
# first shape-aware fit then clamped every small wide projection to a
# 2048-row floor and regressed the 1024-2047 row band (issue #5260).
#
# Measured on SM 8.9 (RTX 4090, torch 2.15.0+cu132, FP16, group_size 128,
# synthetic g128 layers), both routes interleaved in one process, min of
# nine to forty-one blocks. The crossover is ~800 rows for 896x4864, ~870 for
# 1536x8960, ~960 for 2048x8192, ~1340 for 4096x14336, ~1490 for 4096x4096,
# ~1900 for 2048x2048, ~2300 for 14336x4096 and 4864x896, ~2000 for
# 8192x2048 and ~3100 for 8960x1536. Small layers pay a fixed cuBLAS small-M
# penalty while large layers pay more dequantize work, so the size response
# is a V-shape in log size around the 4096x4096 anchor. The fit reproduces
# the wide and square crossovers within ~10%; the narrow tall shapes are
# conservative heuristics because cuBLAS switches kernels between adjacent
# row counts. It keeps the 641-row native choice from #5210 for the 7-8B
# shapes, and the 4096-row ceiling preserves #5096's wide-prefill escape.
# See docs/paro.md#shape-aware-crossover.
_PARO_AWQ_DENSE_FLOOR_ROWS = 768
_PARO_AWQ_DENSE_MAX_ROWS = 4096
_PARO_AWQ_DENSE_ROWS_AT_4096 = 1342
_PARO_AWQ_DENSE_ASPECT_EXP = 0.304
_PARO_AWQ_DENSE_SIZE_EXP = 0.357
_PARO_AWQ_DENSE_SMALL_SIZE_EXP = 0.098
_PARO_AWQ_DENSE_NARROW_OUT = 2048
_PARO_AWQ_NARROW_OUT_EXP = 0.219
_PARO_AWQ_DENSE_SIZE_ANCHOR = 4096 * 4096


def paro_awq_dense_min_rows(in_features: int, out_features: int) -> int:
    """Rows from which dequantize + cuBLAS beats the native split-K AWQ GEMM.

    The measured crossover has three drivers: the aspect ratio, the layer size
    ``in_features * out_features`` (the dequantized weight bytes), and the
    output width. Small layers pay a fixed cuBLAS small-M penalty, so the size
    term is a V-shape in log size around the 4096x4096 anchor: below it the
    threshold grows as the layer shrinks, above it the threshold grows with
    the dequantize work. A narrow output width makes the cuBLAS GEMM less
    efficient and raises the threshold further.

    It is a host-side integer decision, not a device probe, so the same shape
    always selects the same path. The floor keeps the 641-row native choice
    from #5210; the 4096-row ceiling preserves #5096's wide-prefill escape.
    """

    if in_features <= 0 or out_features <= 0:
        return _PARO_AWQ_DENSE_FLOOR_ROWS
    size = (in_features * out_features) / _PARO_AWQ_DENSE_SIZE_ANCHOR
    size_exp = (
        _PARO_AWQ_DENSE_SIZE_EXP
        if size >= 1.0
        else -_PARO_AWQ_DENSE_SMALL_SIZE_EXP
    )
    narrow = max(1.0, _PARO_AWQ_DENSE_NARROW_OUT / out_features)
    rows = (
        _PARO_AWQ_DENSE_ROWS_AT_4096
        * (in_features / out_features) ** _PARO_AWQ_DENSE_ASPECT_EXP
        * size**size_exp
        * narrow**_PARO_AWQ_NARROW_OUT_EXP
    )
    return int(
        min(
            _PARO_AWQ_DENSE_MAX_ROWS,
            max(_PARO_AWQ_DENSE_FLOOR_ROWS, round(rows)),
        )
    )


def awq_gemm_shape_supported(*, bits: int, in_features: int, out_features: int, groups: int) -> bool:
    """Whether the native AWQ GEMM accepts a packed layer of this shape.

    Mirrors ``validate_awq_gemm_args`` in
    ``gptqmodel_ext/awq/quantization/gemm_cuda_gen.cu``: uint4b codes only, a
    group size divisible by 32, an output width divisible by the 64-column CTA
    tile, and an output width divisible by the group size. ``groups`` is the
    packed scale-row count, so ``group_size`` is derived exactly as the kernel
    derives it from ``scaling_factors.size(0)``.
    """

    if bits != 4 or groups <= 0 or in_features <= 0 or out_features <= 0:
        return False
    if in_features % groups:
        return False
    group_size = in_features // groups
    if group_size % 32 or out_features % 64:
        return False
    return out_features % group_size == 0


def awq_gemm_bf16_supported(device: torch.device) -> bool:
    """Whether the native AWQ BF16 kernel can run on ``device`` (SM 8.0+)."""

    try:
        return torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:  # noqa: BLE001 - device probe
        return False


class ParoLinear(AwqTorchLinear):
    """Run Paro inference by rotating inputs and reusing AWQ packed GEMM."""

    # The inherited AWQ payload plus the per-layer rotation state. A checkpoint
    # missing any of these loads a wrong rotation or a zero placeholder (the
    # issue measured 1.16-3.99 logit diffs).
    CHECKPOINT_REQUIRED_BUFFERS = (
        "qweight",
        "qzeros",
        "scales",
        "theta",
        "pairs",
        "channel_scales",
    )

    # Eager and an explicit ``torch.cuda.graph`` capture both run with matching
    # output (measured on sm_80, torch 2.15.0.dev20260928+cu130); the rotation
    # buffers are validated in ``post_init``.
    #
    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all pass for the AVX512-BF16 path (bias
    # included) and for the bias-free ATen int4pack path. The
    # ``_cpu_transform_lock`` transforms and ``_ensure_cpu_layout`` rewrites are
    # skipped while tracing: the eager warmup builds the layout and the traced
    # graph only reads it (#4885 keeps the lock in eager). The AVX512 extension
    # op has a registered FakeTensor impl. A biased FP16/BF16 layer on the ATen
    # path asks for the wide product and adds the bias afterwards; the #4068
    # operand cast is a registered custom op (#5110), so that case traces too
    # (#5332).
    #
    # CUDA keeps ``EAGER``: the native AWQ GEMM entry point was not re-measured
    # on this CPU-only host, so it does not raise the base declaration.

    # The rotation and fused AWQ GEMM branch on host-side row counts and call
    # custom ops, so a compiled decode loop cannot capture this forward. Do not
    # inherit the Torch-AWQ declaration.
    # The inherited INT4 AWQ packer writes eight codes per int32, so an output
    # width that is not a multiple of eight cannot be packed at all. Advertising
    # 1 here let backend selection accept such a layer and fail later inside
    # `pack_awq`; every Paro inference path consumes the same packed
    # layout, so the constraint is a declaration, not a per-kernel detail.


    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
        backends=(BACKEND.PARO_CUDA,),
        methods=(METHOD.PARO,),
        formats={FORMAT.PARO: 55},
        bits=(4,),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True,),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(PARO_OUT_FEATURES_ALIGN,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
    )
    QUANT_TYPE = "awq_paro"
    # Unlike Torch AWQ, the forward adds an activation-dtype runtime bias.
    MODEL_DTYPE_BUFFERS = ("bias",)
    # A CPU inference forward replaces the packed operands in place with the
    # kernel layout. ``scales``/``bias`` stay in their checkpoint dtype, so
    # only the two rewritten operands need a checkpoint snapshot.
    _FUSED_TRAIN_STATE_NAMES = ("qweight", "qzeros")

    def __init__(
        self,
        bits: int,
        group_size: int,
        sym: bool,
        desc_act: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = False,
        krot: int = 8,
        fp32_accum: bool = None,
        cache_runtime_dtype: bool = None,
        auto_cache_bf16_runtime_dtype: bool = None,
        cache_rotation_dtype: bool = None,
        auto_cache_bf16_rotation_dtype: bool = None,
        **kwargs,
    ):
        """Initialize AWQ buffers plus the extra Paro rotation state."""
        self.krot = int(krot)
        if self.krot <= 0:
            raise ValueError(f"ParoLinear: `krot` must be positive, got {krot}.")
        # Backend selection already rejects this through
        # `CONSTRAINTS.out_features_divisible_by`, but a directly constructed layer
        # must fail here with the real reason instead of inside `pack_awq`.
        if int(out_features) % PARO_OUT_FEATURES_ALIGN:
            raise ValueError(
                f"ParoLinear: `out_features` must be a multiple of "
                f"{PARO_OUT_FEATURES_ALIGN}, got {out_features}. INT4 AWQ packs "
                "eight codes per int32, and Paro reuses that layout for every "
                "inference path, so a narrower output cannot be packed."
            )
        kernel = resolve_kernel_config(kwargs.get("kernel") or kwargs.get("backend"))
        self._paro_cpu_avx512 = kernel.paro_cpu_avx512
        self.fp32_accum = bool(kernel.fp32_accum if fp32_accum is None else fp32_accum)
        self.cache_runtime_dtype = bool(
            kernel.paro_cache_runtime_dtype if cache_runtime_dtype is None else cache_runtime_dtype
        )
        self.auto_cache_bf16_runtime_dtype = bool(
            kernel.paro_auto_cache_bf16_runtime_dtype
            if auto_cache_bf16_runtime_dtype is None
            else auto_cache_bf16_runtime_dtype
        )
        self.cache_rotation_dtype = bool(
            kernel.paro_cache_rotation_dtype if cache_rotation_dtype is None else cache_rotation_dtype
        )
        self.auto_cache_bf16_rotation_dtype = bool(
            kernel.paro_auto_cache_bf16_rotation_dtype
            if auto_cache_bf16_rotation_dtype is None
            else auto_cache_bf16_rotation_dtype
        )
        self._rotation_runtime_dtype: Optional[torch.dtype] = None
        self._rotation_runtime_device: Optional[torch.device] = None
        self._runtime_theta: Optional[torch.Tensor] = None
        self._runtime_channel_scales: Optional[torch.Tensor] = None
        self._rotation_runtime_key = None

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            adapter=adapter,
            register_buffers=register_buffers,
            backend=kwargs.pop("backend", BACKEND.PARO_CUDA),
            **kwargs,
        )
        # One resident CPU layout at a time: ``"avx512"`` or ``"aten"``. The
        # checkpoint tensors are rebuilt for ``state_dict()``/save instead of
        # being kept next to the packed operands (issue #4814).
        self._cpu_runtime_layout: Optional[str] = None
        self._cpu_runtime_dtype: Optional[torch.dtype] = None
        self._cpu_layout_warning_logged = False
        self.scales_and_zeros = None
        self._register_rotation_buffers()
        self._rotation_identity = True
        # The dense/split-K crossover is a property of the projection shape,
        # so resolve it once instead of paying a float pow on every forward.
        self._awq_dense_min_rows = paro_awq_dense_min_rows(
            self.in_features, self.out_features
        )

    def _register_rotation_buffers(self) -> None:
        """Allocate the per-layer buffers that encode runtime rotations."""
        # Fresh runtime modules must start from a valid identity matching so the
        # fused kernel never sees duplicate pair indices before optimized
        # buffers are loaded from quantization or checkpoints.
        pairs, theta, channel_scales = build_identity_rotation_buffers(
            in_features=self.in_features,
            group_size=self.group_size,
            krot=self.krot,
            dtype=torch.float16,
        )

        if "theta" not in self._buffers:
            self.register_buffer("theta", theta)
        else:
            self.theta = theta

        if "pairs" not in self._buffers:
            self.register_buffer("pairs", pairs)
        else:
            self.pairs = pairs

        if "channel_scales" not in self._buffers:
            self.register_buffer("channel_scales", channel_scales)
        else:
            self.channel_scales = channel_scales

    def clear_weight_cache(self) -> None:
        """Drop packed-weight and rotation-derived state after a mutation."""
        super().clear_weight_cache()
        # The live packed layout stays authoritative for moves and explicit
        # clears; the export path and a checkpoint load restore the snapshot
        # explicitly. Once that snapshot is gone the live buffers are back in
        # checkpoint layout, so forget the layout flag with it.
        if getattr(self, "_fused_train_state", None) is None:
            self._clear_cpu_runtime_layout()
        self._clear_rotation_runtime_cache()
        # A meta/offloaded buffer has no values to inspect. Keep the shortcut
        # disabled until a materialized load or move clears the cache again.
        self._rotation_identity = (
            not self.theta.is_meta
            and not self.channel_scales.is_meta
            and is_identity_rotation(self.theta, self.channel_scales)
        )

    def _live_cpu_layout(self) -> Optional[str]:
        """The packed CPU layout the live buffers hold, or ``None``.

        ``restore_fused_train_state`` consumes the snapshot, so a missing
        snapshot means the buffers are back in checkpoint layout even if the
        flag has not been cleared yet.
        """

        if getattr(self, "_fused_train_state", None) is None:
            return None
        return self.__dict__.get("_cpu_runtime_layout")

    def _clear_cpu_runtime_layout(self) -> None:
        self._cpu_runtime_layout = None
        self._cpu_runtime_dtype = None
        self.scales_and_zeros = None

    def _restore_cpu_checkpoint_layout(self) -> bool:
        """Return the packed buffers to the checkpoint layout, if transformed."""

        if self._live_cpu_layout() is None:
            self._clear_cpu_runtime_layout()
            return False
        restored = restore_fused_train_state(self)
        self._clear_cpu_runtime_layout()
        return restored

    def _can_rebuild_checkpoint_qweight(self) -> bool:
        """Whether this layer's checkpoint ``qweight`` has a verified inverse."""

        layout = self.__dict__.get("_pending_cpu_layout") or self.__dict__.get(
            "_cpu_runtime_layout"
        )
        weight = getattr(self, "qweight", None)
        if layout not in ("avx512", "aten"):
            return False
        if not isinstance(weight, torch.Tensor):
            return False
        if weight.device.type != "cpu" or weight.dtype != torch.int32:
            return False
        if layout == "aten":
            from ._cpu_int4pack_layout import int4pack_block_size

            return int4pack_block_size() is not None
        return weight.dim() == 2

    def _rebuild_checkpoint_qweight(self) -> torch.Tensor:
        """Rebuild the checkpoint ``qweight`` from the live packed layout."""

        layout = self.__dict__.get("_cpu_runtime_layout")
        if layout == "avx512":
            from ...quantization.awq.utils.packing_utils import AWQ_ORDER, pack_awq_columns
            from .torch_cpu_avx512 import unpack_hf_int4

            # The AVX512 packer consumes natural AWQ codes; its packed bytes
            # are the ``pack_hf_int4`` group layout, so the inverse is the HF
            # unpack followed by the AWQ word order.
            codes = unpack_hf_int4(self.qweight, self.out_features, self.in_features)
            return pack_awq_columns(codes.t().to(torch.int32), self.bits, order=AWQ_ORDER)
        if layout == "aten":
            from ._cpu_int4pack_layout import rebuild_awq_qweight

            return rebuild_awq_qweight(self)
        raise RuntimeError(
            f"{type(self).__name__} cannot rebuild its checkpoint qweight"
        )

    def _ensure_cpu_layout(self, layout: str, dtype: Optional[torch.dtype] = None) -> bool:
        """Pack the checkpoint buffers in place for one CPU kernel layout.

        Only one copy stays resident: the checkpoint tensors are captured as a
        non-persistent snapshot, then ``qweight``/``qzeros`` are rebound to the
        packed operands. ``finalize_fused_train_state`` drops the ``qweight``
        clone once the inverse reproduces it byte for byte, so ``state_dict()``
        still emits the checkpoint layout (issue #4814).
        """

        if layout == self._live_cpu_layout():
            # The forward dtype lock (contracts/kernel/forward-dtype.md) keeps
            # ``dtype`` equal to the one this layout was packed for.
            return True
        if self._live_cpu_layout() is not None:
            if not self._restore_cpu_checkpoint_layout():
                return False

        self.__dict__["_pending_cpu_layout"] = layout
        try:
            capture_fused_train_state(self)
            if layout == "avx512":
                packed_qweight, packed_qzeros = self._pack_cpu_avx512()
                scales_and_zeros = None
            else:
                packed_qweight, packed_qzeros, scales_and_zeros = self._pack_cpu_aten(dtype)
        except Exception as exc:
            # The transform is computed before any buffer is rebound, so a
            # failure leaves the checkpoint tensors untouched.
            discard_fused_train_state(self)
            self._clear_cpu_runtime_layout()
            if not self._cpu_layout_warning_logged:
                log.warning(
                    "Paro CPU %s layout unavailable for `%s`; using the dense fallback: %s",
                    layout,
                    self.name,
                    exc,
                )
                self._cpu_layout_warning_logged = True
            return False
        finally:
            self.__dict__.pop("_pending_cpu_layout", None)

        self.qweight = packed_qweight
        self.qzeros = packed_qzeros
        self._cpu_runtime_layout = layout
        self._cpu_runtime_dtype = dtype
        if layout == "aten":
            self.scales_and_zeros = scales_and_zeros
            bind_runtime_qzeros(self)
        finalize_fused_train_state(self)
        # The per-column operands keep the checkpoint dtype and stay the
        # loader's tensors, so they are views of the shard's ``safetensors``
        # mapping and pin every page the loader touched even after
        # ``qweight``/``qzeros`` were replaced (#4785/#4873). Detach them once
        # the runtime layout is built; values, dtype and order are unchanged.
        for operand in ("scales", "bias", "theta", "pairs", "channel_scales"):
            value = getattr(self, operand, None)
            if isinstance(value, torch.Tensor):
                setattr(self, operand, detach_cpu_operand(value))
        return True

    def _pack_cpu_avx512(self) -> Tuple[torch.Tensor, torch.Tensor]:
        from .torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear

        ok, err = TorchCpuAvx512AwqLinear.cached_validate_once()
        packer = TorchCpuAvx512AwqLinear.pack_awq_int4_kernel
        if not ok or packer is None:
            raise RuntimeError(str(err) if err is not None else "AVX512-BF16 packer unavailable")
        return packer(
            self.qweight.contiguous(),
            self.qzeros.contiguous(),
            self.out_features,
            self.in_features,
        )

    def _pack_cpu_aten(
        self, dtype: Optional[torch.dtype]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from .torch_aten_kernel import _cpu_int4pack_scale_dtype, _cpu_int4pack_zero_offsets
        from .torch_fused import pack_scales_and_zeros

        iweight, izeros = unpack_awq(self.qweight, self.qzeros, self.bits)
        iweight, izeros = reverse_awq_order(iweight, izeros, self.bits)
        max_val = (1 << self.bits) - 1
        iweight = torch.bitwise_and(iweight, max_val).to(torch.uint8)
        izeros = torch.bitwise_and(izeros, max_val).reshape(self.scales.shape).to(torch.uint8)

        # The op requires the activation and scales/zero-points to share one
        # dtype. Match the first fused activation instead of assuming the
        # checkpoint's scale buffer also implies the activation dtype.
        target_dtype = dtype if dtype in (torch.float16, torch.bfloat16) else self.scales.dtype
        if target_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            target_dtype = torch.bfloat16
        compute_dtype = _cpu_int4pack_scale_dtype(self.scales, izeros, self.bits, target_dtype)
        # Packed runtime metadata only: ``self.scales`` keeps the checkpoint
        # dtype so a later forward or save cannot persist a narrowed scale
        # (issue #4178).
        compute_scales = self.scales.to(compute_dtype).contiguous()
        packed_qweight = torch.ops.aten._convert_weight_to_int4pack_for_cpu(
            iweight.t().int(), 1
        ).contiguous()
        packed_qzeros = _cpu_int4pack_zero_offsets(izeros, compute_scales, self.bits).to(
            compute_dtype
        ).contiguous()
        return packed_qweight, packed_qzeros, pack_scales_and_zeros(compute_scales, packed_qzeros)

    def _apply(self, fn, recurse: bool = True):
        """Restore checkpoint tensors before a device/dtype move.

        A CPU runtime layout is only valid for the device and dtype that built
        it. Restoring first also keeps ``.to()``/``.cuda()``/offload free of a
        packed operand whose layout another backend cannot read; the next
        forward re-transforms the module.
        """

        if self._live_cpu_layout() is not None:
            self._restore_cpu_checkpoint_layout()
        return super()._apply(fn, recurse=recurse)

    def train(self, mode: bool = True):
        if mode and not self.training and self._live_cpu_layout() is not None:
            # Training reads the checkpoint tensors through the dense path.
            self._restore_cpu_checkpoint_layout()
        return super().train(mode=mode)

    def post_init(self) -> None:
        super().post_init()
        weight = getattr(self, "qweight", None)
        if isinstance(weight, torch.Tensor) and weight.device.type == "cpu":
            # Resolve the CPU kernels before any torch.compile trace: their
            # validators load the JIT extensions through importlib, which dynamo
            # cannot trace. This only warms the process-wide caches.
            if self._paro_cpu_avx512 and has_avx512_bf16():
                TorchCpuAvx512AwqLinear.cached_validate_once()
            if _has_local_int4pack_cpu_ops():
                TorchAtenAwqLinear.cached_validate_once()
        # Rotation pairs are checkpoint data used as shared-memory indices by
        # the fused CUDA kernel. Validate them once after the weights load.
        validate_rotation_buffers(
            self.pairs,
            self.theta,
            self.channel_scales,
            group_size=self.group_size,
            in_features=self.in_features,
            krot=self.krot,
            layer_name=f"Paro `{self.name}`",
        )

    def optimize(self, backend: str = "inductor", mode: str = None, fullgraph: bool = False):
        """Load the fused rotation before ``torch.compile`` traces this layer.

        ``optimize()`` usually runs right after a checkpoint load, before any
        eager forward. Loading the JIT extension here keeps the compiled graph
        on the fused rotation op instead of the slower reference fallback.
        """
        weight = getattr(self, "qweight", None)
        prewarm_paro_rotation_extension(
            fused_rotation=True,
            group_size=self.group_size,
            krot=self.krot,
            device=weight.device if isinstance(weight, torch.Tensor) else None,
        )
        # ``BaseQModel.optimize`` warms every layer, but a direct per-layer
        # ``optimize()`` call must install the CPU layout too: the traced CPU
        # branches only read it (#5581).
        scales = getattr(self, "scales", None)
        if isinstance(scales, torch.Tensor):
            self._prepare_cpu_inference_layout(scales.dtype)
        super().optimize(backend=backend, mode=mode, fullgraph=fullgraph)

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        """Paro relies on AWQ validation and needs no extra one-time checks here."""
        return True, None

    @classmethod
    def auto_select_priority(cls, fmt, dtype=None):
        """AUTO rank; demote the per-forward dense fallback on ROCm.

        ``_cuda_awq_kernel_supported`` is false on every HIP build because the
        AWQ GEMM extension is CUDA-only, so on ROCm this kernel always takes
        ``_forward_dense`` and re-dequantizes the whole packed weight on each
        call. ``ParoTritonLinear`` is the native ROCm path and must win AUTO
        selection there; the declared rank is unchanged on CUDA (#4914).
        """

        priority = super().auto_select_priority(fmt, dtype)
        if IS_ROCM:
            return min(priority, 0)
        return priority

    def extra_repr(self) -> str:
        """Expose Paro-specific fields in `repr(module)` for debugging."""
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, bits={self.bits}, group_size={self.group_size}, "
            f"krot={self.krot}, awq_split_k={_PARO_AWQ_SPLIT_K}, "
            f"cache_runtime_dtype={self.cache_runtime_dtype}, "
            f"auto_cache_bf16={self.auto_cache_bf16_runtime_dtype}, "
            f"cache_rotation_dtype={self.cache_rotation_dtype}, "
            f"auto_cache_bf16_rotation={self.auto_cache_bf16_rotation_dtype}, "
            f"fp32_accum={self.fp32_accum}"
        )

    def _clear_rotation_runtime_cache(self) -> None:
        self._rotation_runtime_dtype = None
        self._rotation_runtime_device = None
        self._runtime_theta = None
        self._runtime_channel_scales = None
        self._rotation_runtime_key = None
        self._runtime_dtype_key = None
        self._runtime_scales = None
        self._runtime_bias = None

    def _runtime_dtype_tensors(
        self,
        device: torch.device,
        dtype: torch.dtype,
        *,
        cache: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        runtime_key = (
            tensor_cache_key(self.scales),
            tensor_cache_key(self.bias),
            device,
            dtype,
        )
        if cache and self._runtime_dtype_key == runtime_key:
            return self._runtime_scales, self._runtime_bias

        scales = self.scales
        if (
            scales.device != device
            or scales.dtype != dtype
            or not scales.is_contiguous()
        ):
            scales = scales.to(device=device, dtype=dtype).contiguous()

        bias = self.bias
        if (
            bias is not None
            and (
                bias.device != device
                or bias.dtype != dtype
                or not bias.is_contiguous()
            )
        ):
            bias = bias.to(device=device, dtype=dtype).contiguous()

        if cache:
            self._runtime_dtype_key = runtime_key
            self._runtime_scales = scales
            self._runtime_bias = bias
        return scales, bias

    def _rotation_runtime_tensors(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert the rotation operands for this device/dtype, without caching."""

        theta = self.theta.to(device=device, dtype=dtype).contiguous()
        channel_scales = self.channel_scales.to(device=device, dtype=dtype).contiguous()
        return theta, channel_scales

    def _ensure_rotation_runtime_dtype(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if dynamo_is_compiling():
            # `tensor_cache_key` reads `is_inference()`/`_version`/`data_ptr()`,
            # all hard dynamo graph breaks, and publishing the cache is a state
            # write a traced graph must not perform. The eager warmup built the
            # tensors for this device/dtype; a cold trace converts them without
            # publishing, which stays traceable. Without this, every layer of a
            # real (non-identity) Paro checkpoint broke the graph twice on CPU
            # while the class declared `INDUCTOR` (#5115).
            theta = self._runtime_theta
            channel_scales = self._runtime_channel_scales
            if (
                theta is None
                or channel_scales is None
                or theta.device != device
                or theta.dtype != dtype
                or channel_scales.device != device
                or channel_scales.dtype != dtype
                or not theta.is_contiguous()
                or not channel_scales.is_contiguous()
            ):
                return self._rotation_runtime_tensors(device, dtype)
            return theta, channel_scales

        runtime_key = (
            tensor_cache_key(self.theta),
            tensor_cache_key(self.channel_scales),
            device,
            dtype,
        )
        if (
            self._rotation_runtime_key != runtime_key
            or self._runtime_theta is None
            or self._runtime_channel_scales is None
            or not self._runtime_theta.is_contiguous()
            or not self._runtime_channel_scales.is_contiguous()
        ):
            # This cache outlives the call that fills it: the bf16 auto-cache
            # serves every later forward, including grad-mode ones where the
            # fused rotation's autograd wrapper saves these tensors for
            # backward. Tensors created under `torch.inference_mode()` cannot
            # be saved that way, so an eval/`generate()` warm-up must not
            # poison the cache (#5317). `inference_mode(False)` restores the
            # enclosing grad mode, so an ordinary build is unchanged.
            with torch.inference_mode(False):
                self._runtime_theta, self._runtime_channel_scales = (
                    self._rotation_runtime_tensors(device, dtype)
                )
            self._rotation_runtime_device = device
            self._rotation_runtime_dtype = dtype
            self._rotation_runtime_key = runtime_key
        return self._runtime_theta, self._runtime_channel_scales

    def _rotation_parameters_need_grad(self) -> bool:
        """Whether an enabled gradient path consumes the rotation operands.

        An identity rotation is a no-op in value but not in its derivatives:
        the identity angle still has a nonzero derivative and a unit scale has
        a unit derivative (#5419). Dropping the rotation is only safe when no
        enabled gradient needs ``theta`` or ``channel_scales``.
        """

        if not torch.is_grad_enabled():
            return False
        return bool(self.theta.requires_grad or self.channel_scales.requires_grad)

    def _rotation_needs_autograd(self, x_flat: torch.Tensor) -> bool:
        """Whether this rotation must stay inside the autograd graph.

        The fused rotation op has no registered autograd kernel, so calling it
        while a gradient is needed silently returns ``None`` for the input and
        for every rotation parameter (issue #4958). The autograd wrapper runs
        the same fused kernel in its forward and implements the backward.
        """

        if not torch.is_grad_enabled():
            return False
        return bool(x_flat.requires_grad or self._rotation_parameters_need_grad())

    def _rotation_parameters_trainable(self) -> bool:
        """Whether an optimizer can update the rotation operands in place."""

        return bool(self.theta.requires_grad or self.channel_scales.requires_grad)

    def _rotate_inputs(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Apply the learned input transform before quantized matmul."""
        if self._rotation_identity and not self._rotation_parameters_trainable():
            # The identity is exact, so the shortcut is bit-identical for the
            # activations. Trainable operands must skip it even when grad is
            # disabled: an optimizer step changes them without clearing the
            # cached identity flag, and the no-grad forward has to observe the
            # new values (#5636).
            return x_flat
        needs_autograd = self._rotation_needs_autograd(x_flat)
        if (
            not needs_autograd
            and x_flat.device.type == "cpu"
            and not self.training
        ):
            theta, channel_scales = self._ensure_rotation_runtime_dtype(
                x_flat.device,
                x_flat.dtype,
            )
            return apply_paro_rotation_vectorized(
                x_flat,
                self.pairs,
                theta,
                scales=channel_scales,
                group_size=self.group_size,
            )
        use_cached_rotation_dtype = self.cache_rotation_dtype or (
            self.auto_cache_bf16_rotation_dtype and x_flat.dtype == torch.bfloat16
        )
        theta = self.theta
        channel_scales = self.channel_scales
        if use_cached_rotation_dtype:
            theta, channel_scales = self._ensure_rotation_runtime_dtype(x_flat.device, x_flat.dtype)
        if needs_autograd:
            return apply_paro_rotation_autograd(
                x_flat,
                self.pairs,
                theta,
                scales=channel_scales,
                group_size=self.group_size,
            )
        return apply_paro_rotation(
            x_flat,
            self.pairs,
            theta,
            scales=channel_scales,
            group_size=self.group_size,
        )

    @_disable_compile
    def _checkpoint_operands_for_trace(self):
        """Checkpoint ``qweight``/``qzeros`` for a traced dense call (#5581).

        A traced graph must not restore the runtime layout (that rewrites the
        registered buffers), so read the snapshot the transform captured.
        """

        with self._cpu_transform_lock:
            return (
                checkpoint_layout_tensor(self, "qweight"),
                checkpoint_layout_tensor(self, "qzeros"),
            )

    def _forward_dense(self, x_flat: torch.Tensor) -> torch.Tensor:
        """Fallback reference path: dequantize AWQ weights and run dense matmul."""
        # The dense path dequantizes the checkpoint tensors, so a CPU kernel
        # layout must be returned first.
        if self._live_cpu_layout() is not None:
            if dynamo_is_compiling():
                # Restoring rewrites the registered buffers, which a traced
                # graph must not do. Decode the checkpoint tensors the transform
                # captured instead, so a traced grad call (which no fused path
                # accepts) still returns the reference product (#5581).
                qweight, qzeros = self._checkpoint_operands_for_trace()
                if qweight is None or qzeros is None:
                    raise RuntimeError(
                        f"{type(self).__name__}: a CPU runtime layout is live and no "
                        "traceable fused path was selected. Compile the layer before "
                        "its first eager forward, or run this layer eagerly."
                    )
                compute_dtype = (
                    torch.float32
                    if x_flat.dtype in (torch.float16, torch.bfloat16)
                    else x_flat.dtype
                )
                return self._dense_matmul_for_dtype(
                    x_flat, compute_dtype, qweight=qweight, qzeros=qzeros
                )
            self._restore_cpu_checkpoint_layout()
        # Keep the reconstructed grid, the reduction and the stored bias in
        # FP32, then round once.  Decoding to the activation dtype first makes
        # a finite FP16/BF16 result overflow before the bias can cancel it.
        compute_dtype = (
            torch.float32
            if x_flat.dtype in (torch.float16, torch.bfloat16)
            else x_flat.dtype
        )
        return self._dense_matmul_for_dtype(x_flat, compute_dtype)

    def _dense_matmul_for_dtype(
        self,
        x_flat: torch.Tensor,
        compute_dtype: torch.dtype,
        *,
        qweight: Optional[torch.Tensor] = None,
        qzeros: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Dequantize at ``compute_dtype`` and run the wide dense product."""
        bias = self._bias_for_compute(device=x_flat.device)
        if torch.is_grad_enabled() and (
            x_flat.requires_grad
            or self.scales.requires_grad
            or (bias is not None and bias.requires_grad)
        ):
            weight = self._dequantize_weight_for_inference(
                x_flat, dtype=compute_dtype, qweight=qweight, qzeros=qzeros
            )
            return linear_wide_bias(
                x_flat,
                # AWQ reconstructs [in_features, out_features]; the wide
                # epilogue takes the F.linear operand order.
                weight.t(),
                bias,
            )

        rows = x_flat.numel() // self.in_features
        tile_columns = paro_dense_fallback_tile_columns(
            self.in_features,
            self.out_features,
            activation_dtype=x_flat.dtype,
            compute_dtype=compute_dtype,
            rows=rows,
        )
        if (
            self.bits == 4
            and tile_columns < self.out_features
            and (bias is None or bias.dim() == 1)
        ):
            return self._dense_matmul_tiled(
                x_flat,
                compute_dtype,
                bias,
                tile_columns,
                qweight=qweight,
                qzeros=qzeros,
            )

        weight = self._dequantize_weight_for_inference(
            x_flat, dtype=compute_dtype, qweight=qweight, qzeros=qzeros
        )
        # Inference does not need the extra FP32 result buffer that a separate
        # bias add would allocate.  Keep the same wide operands, release the
        # reconstructed weight before the bias/cast epilogue, and add the bias
        # in place into the fresh ``torch.mm`` result.
        flat_x = x_flat.reshape(-1, x_flat.shape[-1])
        bias_addend = None if bias is None else fp32_bias_operand(bias)
        wide_dtype = torch.promote_types(
            torch.promote_types(flat_x.dtype, weight.dtype), torch.float32
        )
        if bias_addend is not None:
            wide_dtype = torch.promote_types(wide_dtype, bias_addend.dtype)
            if bias_addend.dtype != wide_dtype:
                bias_addend = bias_addend.to(wide_dtype)
        shape = x_flat.shape[:-1] + (weight.shape[1],)
        rows = flat_x.shape[0]
        cpu = x_flat.device.type == "cpu"
        chunk_rows = paro_row_chunk_rows(
            rows,
            self.in_features + self.out_features,
            wide_dtype,
            budget_bytes=(
                PARO_DENSE_CPU_ROW_CHUNK_BYTES
                if cpu
                else PARO_DENSE_ROW_CHUNK_BYTES
            ),
            min_rows=(
                PARO_DENSE_CPU_ROW_CHUNK_MIN_ROWS
                if cpu
                else PARO_DENSE_ROW_CHUNK_MIN_ROWS
            ),
        )
        out_itemsize = _PARO_DENSE_ITEMSIZE.get(x_flat.dtype, 0)
        wide_itemsize = _PARO_DENSE_ITEMSIZE.get(wide_dtype, 0)
        if out_itemsize and wide_itemsize:
            cast_x_bytes = (
                0
                if x_flat.dtype == wide_dtype
                else rows * self.in_features * wide_itemsize
            )
            old_scratch = (
                cast_x_bytes + rows * self.out_features * wide_itemsize
            )
            chunk_cast_bytes = (
                0
                if x_flat.dtype == wide_dtype
                else chunk_rows * self.in_features * wide_itemsize
            )
            new_scratch = (
                rows * self.out_features * out_itemsize
                + chunk_cast_bytes
                + chunk_rows * self.out_features * wide_itemsize
            )
        else:
            old_scratch = new_scratch = 1
        chunked = (
            chunk_rows < rows
            and new_scratch < old_scratch
            and (bias_addend is None or bias_addend.dim() == 1)
        )
        with fp32_epilogue_context(x_flat.device.type):
            if chunked:
                if weight.dtype != wide_dtype:
                    weight = weight.to(wide_dtype)
                out = torch.empty(
                    (rows, self.out_features),
                    dtype=x_flat.dtype,
                    device=x_flat.device,
                )
                for start in range(0, rows, chunk_rows):
                    stop = min(start + chunk_rows, rows)
                    chunk = flat_x[start:stop].to(wide_dtype)
                    tile = torch.mm(chunk, weight)
                    del chunk
                    if bias_addend is not None:
                        tile.add_(bias_addend)
                    out[start:stop].copy_(tile)
                    del tile
                del weight
            else:
                out = torch.mm(flat_x.to(wide_dtype), weight.to(wide_dtype))
                del weight
                if bias_addend is not None:
                    out.add_(bias_addend)
                out = out.to(dtype=x_flat.dtype)
        return out.reshape(shape)

    def _dequantize_weight_tile(
        self,
        dtype: torch.dtype,
        *,
        col_start: int,
        col_stop: int,
        scales: torch.Tensor,
        qweight: Optional[torch.Tensor] = None,
        qzeros: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Reconstruct one output-column tile of the packed AWQ weight."""
        pack = 32 // self.bits
        word_start = col_start // pack
        word_stop = col_stop // pack
        packed_weight = self.qweight if qweight is None else qweight
        packed_zeros = self.qzeros if qzeros is None else qzeros
        weight = dequantize_gemm(
            qweight=packed_weight[:, word_start:word_stop],
            qzeros=packed_zeros[:, word_start:word_stop],
            scales=scales[:, col_start:col_stop],
            bits=self.bits,
            group_size=self.group_size,
        )
        if weight.dtype != dtype or not weight.is_contiguous():
            weight = weight.to(dtype=dtype).contiguous()
        return weight

    def _dense_matmul_tiled(
        self,
        x_flat: torch.Tensor,
        compute_dtype: torch.dtype,
        bias: Optional[torch.Tensor],
        tile_columns: int,
        *,
        qweight: Optional[torch.Tensor] = None,
        qzeros: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the wide dense product one output-column tile at a time."""
        scales = self._scales_for_compute(
            device=x_flat.device, dtype=compute_dtype
        )
        flat_x = x_flat.reshape(-1, x_flat.shape[-1])
        bias_addend = None if bias is None else fp32_bias_operand(bias)
        wide_dtype = torch.promote_types(
            torch.promote_types(flat_x.dtype, compute_dtype), torch.float32
        )
        if bias_addend is not None:
            wide_dtype = torch.promote_types(wide_dtype, bias_addend.dtype)
            if bias_addend.dtype != wide_dtype:
                bias_addend = bias_addend.to(wide_dtype)
        shape = x_flat.shape[:-1] + (self.out_features,)
        rows = flat_x.shape[0]
        # The tiled path already holds one FP32 weight tile, so halving the
        # row batch is the cheapest way to halve the activation and product
        # planes without adding a third launch.  Small batches keep one pass.
        chunk_floor = (
            PARO_DENSE_TILED_CPU_ROW_CHUNK_MIN_ROWS
            if x_flat.device.type == "cpu"
            else PARO_DENSE_TILED_ROW_CHUNK_MIN_ROWS
        )
        chunk_rows = max(1, rows // 2) if rows >= chunk_floor else rows
        out = torch.empty(
            (rows, self.out_features),
            dtype=x_flat.dtype,
            device=x_flat.device,
        )
        with fp32_epilogue_context(x_flat.device.type):
            if chunk_rows >= rows:
                flat_x_wide = flat_x.to(wide_dtype)
                for start in range(0, self.out_features, tile_columns):
                    stop = min(start + tile_columns, self.out_features)
                    weight = self._dequantize_weight_tile(
                        compute_dtype,
                        col_start=start,
                        col_stop=stop,
                        scales=scales,
                        qweight=qweight,
                        qzeros=qzeros,
                    )
                    tile = torch.mm(flat_x_wide, weight.to(wide_dtype))
                    del weight
                    if bias_addend is not None:
                        tile.add_(bias_addend[start:stop])
                    out[:, start:stop].copy_(tile)
                    del tile
            else:
                for start in range(0, self.out_features, tile_columns):
                    stop = min(start + tile_columns, self.out_features)
                    weight = self._dequantize_weight_tile(
                        compute_dtype,
                        col_start=start,
                        col_stop=stop,
                        scales=scales,
                        qweight=qweight,
                        qzeros=qzeros,
                    )
                    if weight.dtype != wide_dtype:
                        weight = weight.to(wide_dtype)
                    for row_start in range(0, rows, chunk_rows):
                        row_stop = min(row_start + chunk_rows, rows)
                        chunk = flat_x[row_start:row_stop].to(wide_dtype)
                        tile = torch.mm(chunk, weight)
                        del chunk
                        if bias_addend is not None:
                            tile.add_(bias_addend[start:stop])
                        out[row_start:row_stop, start:stop].copy_(tile)
                        del tile
                    del weight
        return out.reshape(shape)

    def _forward_dense_batch(self, x_2d: torch.Tensor) -> torch.Tensor:
        """Large-row dispatch: dequantize the packed grid, then cuBLAS.

        The activation dtype is the kernel's compute dtype, so the
        reconstructed weight stays narrow and only the reduction and the bias
        are wide, exactly like ``AwqGEMMLinear`` above its own row threshold.
        The weight exists only for this call and is not retained.
        """
        bias = self._bias_for_compute(device=x_2d.device)
        if torch.is_grad_enabled() and (
            x_2d.requires_grad
            or self.scales.requires_grad
            or (bias is not None and bias.requires_grad)
        ):
            weight = self._dequantize_weight_for_inference(x_2d, dtype=x_2d.dtype)
            out = torch.mm(x_2d, weight, out_dtype=torch.float32)
            del weight
            if bias is not None:
                bias = bias.float()
                out = out + bias
            return out.to(dtype=x_2d.dtype)

        rows = x_2d.shape[0]
        tile_columns = paro_dense_batch_tile_columns(
            self.in_features,
            self.out_features,
            activation_dtype=x_2d.dtype,
            rows=rows,
        )
        if (
            self.bits == 4
            and tile_columns < self.out_features
            and (bias is None or bias.dim() == 1)
        ):
            return self._forward_dense_batch_tiled(x_2d, bias, tile_columns)

        weight = self._dequantize_weight_for_inference(x_2d, dtype=x_2d.dtype)
        chunk_rows = paro_row_chunk_rows(
            rows,
            self.out_features,
            torch.float32,
            budget_bytes=PARO_BATCH_OUTPUT_CHUNK_BYTES,
        )
        out_itemsize = x_2d.element_size()
        weight_bytes = (
            self.in_features * self.out_features * out_itemsize
        )
        full_wide_bytes = rows * self.out_features * 4
        out_bytes = rows * self.out_features * out_itemsize
        chunk_bytes = chunk_rows * self.out_features * 4
        old_scratch = max(
            weight_bytes + full_wide_bytes,
            full_wide_bytes + out_bytes,
        )
        new_scratch = weight_bytes + out_bytes + chunk_bytes
        chunked = (
            chunk_rows < rows
            and new_scratch < old_scratch
            and (bias is None or bias.dim() == 1)
        )
        if chunked:
            bias_fp32 = None if bias is None else bias.float()
            out = torch.empty(
                (rows, self.out_features),
                dtype=x_2d.dtype,
                device=x_2d.device,
            )
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                tile = torch.mm(
                    x_2d[start:stop], weight, out_dtype=torch.float32
                )
                if bias_fp32 is not None:
                    tile.add_(bias_fp32)
                out[start:stop].copy_(tile)
                del tile
            del weight
            return out
        out = torch.mm(x_2d, weight, out_dtype=torch.float32)
        # ``torch.mm`` already owns the FP32 result; release the temporary
        # weight before adding the bias and casting so the two full-width
        # buffers are not both live during the epilogue.
        del weight
        if bias is not None:
            bias = bias.float()
            if out.requires_grad or bias.requires_grad:
                out = out + bias
            else:
                out.add_(bias)
        return out.to(dtype=x_2d.dtype)

    def _forward_dense_batch_tiled(
        self,
        x_2d: torch.Tensor,
        bias: Optional[torch.Tensor],
        tile_columns: int,
    ) -> torch.Tensor:
        """Large-row dense product with one bounded weight tile at a time."""
        scales = self._scales_for_compute(device=x_2d.device, dtype=x_2d.dtype)
        bias_fp32 = None if bias is None else bias.float()
        out = torch.empty(
            (x_2d.shape[0], self.out_features),
            dtype=x_2d.dtype,
            device=x_2d.device,
        )
        rows = x_2d.shape[0]
        chunk_rows = paro_row_chunk_rows(
            rows,
            tile_columns,
            torch.float32,
            budget_bytes=PARO_BATCH_OUTPUT_CHUNK_BYTES,
        )
        for start in range(0, self.out_features, tile_columns):
            stop = min(start + tile_columns, self.out_features)
            weight = self._dequantize_weight_tile(
                x_2d.dtype,
                col_start=start,
                col_stop=stop,
                scales=scales,
            )
            if chunk_rows >= rows:
                tile = torch.mm(x_2d, weight, out_dtype=torch.float32)
                del weight
                if bias_fp32 is not None:
                    tile.add_(bias_fp32[start:stop])
                out[:, start:stop].copy_(tile)
                del tile
            else:
                for row_start in range(0, rows, chunk_rows):
                    row_stop = min(row_start + chunk_rows, rows)
                    tile = torch.mm(
                        x_2d[row_start:row_stop], weight, out_dtype=torch.float32
                    )
                    if bias_fp32 is not None:
                        tile.add_(bias_fp32[start:stop])
                    out[row_start:row_stop, start:stop].copy_(tile)
                    del tile
                del weight
        return out

    def _cuda_awq_kernel_supported(self, compute_dtype: torch.dtype) -> bool:
        """Whether the native AWQ GEMM can accept this layer's packed shape.

        The kernel's own validator (``validate_awq_gemm_args``) requires an
        output width that is a multiple of its 64-column CTA tile, a group size
        that is a multiple of 32, and an output width divisible by that group
        size. Paro advertises ``group_size=16`` and output widths that the
        shared INT4 packer accepts (multiples of eight) even though they miss
        this tile, because the CPU, ATen and dense paths support them; the
        native path is skipped for those configurations instead of raising from
        inside the kernel.

        The group size is derived from the packed tensors the kernel actually
        reads, not from the config value: ``group_size=-1`` packs one scale row
        per input channel, which the kernel turns into
        ``in_features / scales.size(0)``. The extension is also CUDA-only, so a
        HIP build always takes the portable path.
        """

        if IS_ROCM or self.qweight.device.type != "cuda":
            return False
        qweight, scales = self.qweight, self.scales
        if qweight.numel() == 0 or scales.numel() == 0:
            return False
        if self.bits != 4:
            # The native kernel decodes uint4b codes only.
            return False
        if not awq_gemm_shape_supported(
            bits=self.bits,
            in_features=self.in_features,
            out_features=qweight.size(1) * (32 // self.bits),
            groups=scales.size(0),
        ):
            return False
        if compute_dtype == torch.bfloat16 and not awq_gemm_bf16_supported(qweight.device):
            # ``validate_bf16_device`` rejects the BF16 kernel below SM 8.0.
            return False
        return True

    def _forward_cuda_awq_kernel(self, x_flat: torch.Tensor) -> Optional[torch.Tensor]:
        """Fast path that feeds rotated activations into the AWQ CUDA GEMM kernel."""
        if torch.is_grad_enabled() and x_flat.requires_grad:
            # The native AWQ GEMM op has no autograd kernel, so a gradient
            # taken through it is silently dropped (issue #4958). The dense
            # reference below is the differentiable path; inference keeps the
            # native kernel.
            return None
        compute_dtype = x_flat.dtype if x_flat.dtype in (torch.float16, torch.bfloat16) else torch.float16
        if not self._cuda_awq_kernel_supported(compute_dtype):
            return None
        kernel_input = (
            x_flat
            if x_flat.dtype == compute_dtype and x_flat.is_contiguous()
            else x_flat.to(device=x_flat.device, dtype=compute_dtype).contiguous()
        )
        use_cached_runtime_dtype = self.cache_runtime_dtype or (
            self.auto_cache_bf16_runtime_dtype and compute_dtype == torch.bfloat16
        )
        kernel_scales, _ = self._runtime_dtype_tensors(
            kernel_input.device,
            compute_dtype,
            cache=use_cached_runtime_dtype,
        )
        kernel_input_2d = kernel_input.reshape(-1, kernel_input.shape[-1])
        rows = kernel_input_2d.shape[0]
        if rows >= self._awq_dense_min_rows:
            # The split-K GEMM allocates one FP32 partial slab per split, so a
            # long prefill pays split_k x rows x out_features of transient
            # memory before the reduction. Dequantize + cuBLAS keeps only the
            # reconstructed weight beside the output and is faster from the
            # shape-aware crossover. The 32-bit store class of #5096 in the
            # native kernel is fixed independently in gptqmodel_ext/awq; the
            # 4096-row ceiling keeps that escape for every shape.
            return self._forward_dense_batch(kernel_input_2d)
        if self.bias is not None:
            # The split-K partials are already FP32.  Ask for an FP32 result
            # and add the stored bias there, so a finite sum that overflows the
            # activation dtype is not rounded before the bias cancels it.
            out = _awq_cuda_gemm_forward_fp32_reduce(
                kernel_input_2d,
                self.qweight,
                kernel_scales,
                self.qzeros,
                _PARO_AWQ_SPLIT_K,
                kernel=self.kernel,
            )
            bias = self._bias_for_compute(device=x_flat.device).float()
            if out.requires_grad or bias.requires_grad:
                out = out + bias
            else:
                out.add_(bias)
            return out.to(dtype=x_flat.dtype)

        out = _awq_cuda_gemm_forward(
            kernel_input_2d,
            self.qweight,
            kernel_scales,
            self.qzeros,
            _PARO_AWQ_SPLIT_K,
            fp32_accum=self.fp32_accum,
            kernel=self.kernel,
        )
        if out.dtype != x_flat.dtype:
            out = out.to(dtype=x_flat.dtype)
        return out

    def _cpu_aten_shape_supported(self) -> bool:
        """Whether the layer fits ATen's native CPU int4pack GEMM."""
        return (
            self.bits == 4
            and getattr(self, "requested_group_size", self.group_size) != -1
            and self.group_size in (32, 64, 128, 256)
        )

    @_disable_compile
    def _prepare_cpu_inference_layout(self, dtype: Optional[torch.dtype]) -> bool:
        """Build the packed CPU operands before ``torch.compile`` traces.

        The AVX512 and ATen branches only *read* the runtime layout while dynamo
        traces; the one-time transform rewrites registered buffers and takes a
        lock, so it only ever ran in an eager forward. A compile made before the
        first eager forward therefore traced the dense dequantize path and kept
        re-expanding every weight on every token (#5581).
        """

        if self.training:
            return False
        weight = getattr(self, "qweight", None)
        if not isinstance(weight, torch.Tensor) or weight.device.type != "cpu":
            return False
        if self._live_cpu_layout() is not None:
            return True
        if dtype not in (torch.float16, torch.bfloat16):
            return False

        if (
            dtype == torch.bfloat16
            and self._paro_cpu_avx512
            and has_avx512_bf16()
            and self._cpu_avx512_shape_supported()
        ):
            with self._cpu_transform_lock:
                if self._ensure_cpu_layout("avx512"):
                    return True

        if (
            self._cpu_aten_shape_supported()
            and _has_local_int4pack_cpu_ops()
            and TorchAtenAwqLinear.cached_validate_once()[0]
        ):
            with self._cpu_transform_lock:
                if not self._ensure_cpu_layout("aten", dtype):
                    return False
                from .torch_fused import _cpu_int4pack_mm

                self._paro_int4pack_mm = _cpu_int4pack_mm
                return True

        return False

    def _forward_cpu_avx512(
        self,
        x_flat: torch.Tensor,
        *,
        enabled: bool = True,
    ) -> Optional[torch.Tensor]:
        """Run the AVX512-BF16 int4 GEMM on the owned packed operands."""
        if not enabled or not self._cpu_avx512_eligible(x_flat):
            return None

        gemm = TorchCpuAvx512AwqLinear.gemm_int4_qzero_group_scaled_cpu_kernel
        if gemm is None:
            if dynamo_is_compiling():
                # Resolving the handle loads the JIT extension through
                # importlib, which dynamo cannot trace (a `setattr` on the
                # extension module is a hard graph break). The eager warmup
                # already answered for this host: a missing handle means the
                # AVX512 path is unavailable, so fall through to the ATen/dense
                # paths instead of resolving it inside the graph (#5115).
                return None
            ok, _ = TorchCpuAvx512AwqLinear.cached_validate_once()
            gemm = TorchCpuAvx512AwqLinear.gemm_int4_qzero_group_scaled_cpu_kernel
            if not ok or gemm is None:
                return None

        original_dtype = x_flat.dtype
        kernel_input = x_flat if x_flat.is_contiguous() else x_flat.contiguous()
        if dynamo_is_compiling():
            # The transform rewrites registered buffers and takes the RLock
            # dynamo cannot enter; a traced graph must not do either. The eager
            # warmup built this layout, so only read it. Without a warmup, fall
            # through to the ATen/dense paths.
            if self._live_cpu_layout() != "avx512":
                return None
            qweight = self.qweight
            qzeros = self.qzeros
            scales = self.scales.to(dtype=torch.float32).contiguous()
            bias = (
                self.bias.to(dtype=torch.float32).contiguous()
                if self.bias is not None
                else None
            )
        else:
            # The transform rewrites registered buffers, so it must not
            # interleave with `state_dict()`/`load_state_dict()`, which hold the
            # same lock. Only the transform and the operand capture need that
            # lock: the GEMM runs on these locals, so a concurrent save may
            # rebind the module attributes without tearing this product
            # (issue #4885).
            with self._cpu_transform_lock:
                if not self._ensure_cpu_layout("avx512"):
                    return None
                qweight = self.qweight
                qzeros = self.qzeros
                # The kernel requires FP32 affine operands. Widen per call so
                # the checkpoint dtype stays resident instead of a second FP32
                # copy (issue #4814).
                scales = self.scales.to(dtype=torch.float32).contiguous()
                bias = (
                    self.bias.to(dtype=torch.float32).contiguous()
                    if self.bias is not None
                    else None
                )
        output = gemm(
            kernel_input,
            qweight,
            qzeros,
            scales,
            self.group_size,
            bias,
        )
        if output.dtype != original_dtype:
            output = output.to(dtype=original_dtype)
        return output

    def _forward_cpu_aten(self, x_flat: torch.Tensor) -> Optional[torch.Tensor]:
        """Use ATen's native CPU int4pack GEMM for FP16/BF16 activations."""
        if (
            x_flat.device.type != "cpu"
            or self.training
            or x_flat.requires_grad
            or x_flat.dtype not in (torch.float16, torch.bfloat16)
            or self.bits != 4
            or getattr(self, "requested_group_size", self.group_size) == -1
            or self.group_size not in (32, 64, 128, 256)
        ):
            return None

        if dynamo_is_compiling():
            # The transform rewrites registered buffers and takes the RLock
            # dynamo cannot enter; a traced graph only reads the eager-built
            # layout. A biased layer asks for the FP32 product and adds the
            # bias afterwards, and the #4068 operand cast is a registered
            # custom op since #5110, so it traces as well.
            if self._live_cpu_layout() != "aten":
                return None
            int4pack_mm = getattr(self, "_paro_int4pack_mm", None)
            if int4pack_mm is None:
                return None
            qweight = self.qweight
            scales_and_zeros = self.scales_and_zeros
            bias = self.bias
        else:
            # Resolve the entry point at call time: the eager path keeps the
            # lazy lookup so a test or caller can substitute it, and the
            # compile path reads the reference captured here.
            from .torch_fused import _cpu_int4pack_mm as int4pack_mm

            self._paro_int4pack_mm = int4pack_mm
            if not _has_local_int4pack_cpu_ops():
                return None

            ok, _ = TorchAtenAwqLinear.cached_validate_once()
            if not ok:
                return None

            # The transform rewrites registered buffers, so it must not
            # interleave with `state_dict()`/`load_state_dict()`, which hold the
            # same lock. Capture the operands under it, then run the product on
            # those locals: a concurrent save may rebind the module attributes
            # without tearing this GEMM (issue #4885).
            with self._cpu_transform_lock:
                if not self._ensure_cpu_layout("aten", x_flat.dtype):
                    return None
                qweight = self.qweight
                scales_and_zeros = self.scales_and_zeros
                bias = self.bias
        try:
            # The layer has no bias: the parent adds it after return. Ask
            # for the wide product so a finite sum is not rounded to
            # infinity before the outer bias epilogue (issue #4471).
            out = int4pack_mm(
                x_flat,
                qweight,
                self.group_size,
                scales_and_zeros,
                out_dtype=torch.float32 if bias is not None else None,
            )
        except Exception as exc:
            # Fail closed to the dense reference instead of returning a
            # half-transformed module. Restoring rebinds registered buffers,
            # so it takes the same lock the save path holds.
            with self._cpu_transform_lock:
                self._restore_cpu_checkpoint_layout()
            if not self._cpu_layout_warning_logged:
                log.warning(
                    "Paro ATen CPU int4pack failed for `%s`; using dense fallback: %s",
                    self.name,
                    exc,
                )
                self._cpu_layout_warning_logged = True
            return None

        if bias is not None:
            # Accumulate the bias in FP32 before the visible dtype cast. ATen
            # returns a BF16/FP16 result, and a same-dtype add would round both
            # the bias and the sum again.
            out = (out.float() + bias.float()).to(dtype=x_flat.dtype)
        if out.dtype != x_flat.dtype:
            out = out.to(dtype=x_flat.dtype)
        return out

    def forward(self, x: torch.Tensor):
        """Rotate inputs, run quantized matmul, then apply adapters in input space."""
        original_shape = x.shape[:-1] + (self.out_features,)
        if self.input_rows(x) == 0:
            # Rotation and AWQ GEMM both require a positive row count; keep the
            # empty batch on the shared shape-preserving path instead.
            return self.empty_linear_output(
                x,
                operands=(self.scales, self.bias, self.theta, self.channel_scales),
            )
        # The fused rotation op requires a densely packed operand and rejects
        # a strided `reshape` view (for example `hidden_states[:, -1:, :]`).
        x_flat = x.reshape(-1, x.shape[-1]).contiguous()
        rotated = self._rotate_inputs(x_flat)

        out = self._forward_cuda_awq_kernel(rotated)
        if out is None:
            if (
                dynamo_is_compiling()
                and self._live_cpu_layout() is None
                and not dynamo_rejects_graph_breaks()
            ):
                # A cold partial-graph trace must not bake in the dense
                # fallback: install the layout here (the ``torch.compiler
                # .disable`` wrapper is a graph break) and retrace into the
                # fused branch (#5581). A ``fullgraph=True`` trace rejects
                # that break, so it stays on the traceable AVX512/ATen/dense
                # paths below; ``optimize()`` installs the layout eagerly
                # before compiling a model.
                self._prepare_cpu_inference_layout(rotated.dtype)
            out = self._forward_cpu_avx512(
                rotated,
                enabled=self._paro_cpu_avx512 and rotated.dtype == torch.bfloat16,
            )
        if out is None:
            out = self._forward_cpu_aten(rotated)
        if out is None:
            out = self._forward_dense(rotated)

        return finish_adapter(x_flat, out, self.adapter).reshape(original_shape)


__all__ = ["ParoLinear"]
