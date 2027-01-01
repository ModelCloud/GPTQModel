# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from contextlib import nullcontext
from typing import Optional, Tuple

import torch
from torch import nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.awq import _AWQ_AFFINE_TILE_ELEMENTS, awq_affine_codes

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear, empty_linear_output, input_rows
from ...quantization import FORMAT, METHOD
from ...quantization.awq.utils.packing_utils import (
    AWQ_ORDER,
    dequantize_gemm,
    pack_awq_columns,
    source_weight_out_in,
)
from ...utils.arch import tuning_family
from ...utils.awq import (
    awq_dequantize_weights,
    awq_gemm_forward,
    awq_gemm_forward_fp32_reduce,
    awq_runtime_available,
    awq_runtime_error,
)
from ...utils.backend import BACKEND
from ...utils.host import to_cpu
from ...utils.kernel import resolve_kernel_config
from ...utils.packing_math import scale_to_storage_dtype
from ...utils.rocm import IS_ROCM
from ._adapter_output import finish_awq_output
from ._checkpoint_layout import awq_gemm_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec
from ._numerics import (
    fp32_bias_operand,
    linear_wide_bias,
    linear_wide_bias_tiled,
    needs_wide_bias_epilogue,
    scales_narrowed_by,
)
from ._pack_validation import validate_pack_tensor


# Scratch contract:
# docs/kernel-scratch-lifecycle.md#legacy-awq-gemm-dequantize-then-gemm-scratch
#
# Transient scratch budgets for the dequantize-then-GEMM fallback. The
# wide-scale epilogue targets this FP32 product budget in at most four balanced
# row chunks; the output-column tile and final output still exist, but no
# second full-width FP32 plane is materialized.
_AWQ_GEMM_FP32_CHUNK_BYTES = 32 * 1024 * 1024
# The legacy row-chunked wide path keeps its historical 24 MiB budget for
# shapes where output-column tiling measured slower.
_AWQ_GEMM_LEGACY_CHUNK_BYTES = 24 * 1024 * 1024
# Keep the chunk count small enough that splitting a large prefill GEMM does
# not lose more to launch and tile-shape overhead than it saves.
_AWQ_MAX_ROW_CHUNKS = 4
# Native half-precision weight tiles have no FP32 activation copy, so their
# product plane can use a 32 MiB row-chunk budget without increasing peak
# memory over the old full-weight path.
_AWQ_GEMM_NATIVE_PRODUCT_CHUNK_BYTES = 32 * 1024 * 1024
# The full-weight fallback keeps the full reconstructed weight but bounds the
# FP32 product plane. With a stored bias, the fused add-and-round saves a
# separate bias pass, so Blackwell long prefills use up to six chunks. Without
# a bias the per-chunk cast only pays when rows exceed in_features, and three
# chunks stay within measurement noise. Ada keeps two chunks because its wide
# layers already take the output-column tiled path and two chunks measured
# faster than one full-row GEMM.
_AWQ_FULL_WEIGHT_MAX_ROW_CHUNKS = 6
_AWQ_FULL_WEIGHT_NO_BIAS_MAX_ROW_CHUNKS = 3
_AWQ_ADA_FULL_WEIGHT_MAX_ROW_CHUNKS = 2
# Bound each reconstructed weight tile to one 8 MiB output-column panel.
# A 4096x4096 FP16 weight is 32 MiB, so four 1024-column panels keep the
# resident weight plane small while each GEMM stays wide enough to fill SMs.
_AWQ_GEMM_WEIGHT_TILE_BYTES = 8 * 1024 * 1024
# The FP32 wide-scale decode is more expensive per tile, so use two 32 MiB
# panels for a 4096x4096 layer rather than four 16 MiB panels.
_AWQ_GEMM_WIDE_WEIGHT_TILE_BYTES = 32 * 1024 * 1024
# Only tile the backward reconstruction when the full weight would otherwise
# exceed this budget and splitting the input dimension leaves each tile at
# least as wide as the output dimension; narrower tiles measured slower than
# one full GEMM. Two tiles keep the matmul shape efficient.
_AWQ_BACKWARD_WEIGHT_TILE_THRESHOLD_BYTES = 64 * 1024 * 1024
_AWQ_BACKWARD_WEIGHT_TILES = 2


def _awq_prefer_tiled_forward(
    rows: int, out_features: int, bias: Optional[torch.Tensor]
) -> bool:
    """Whether output-column tiling beats the full reconstructed weight.

    Tiling pays one dequantize-and-GEMM launch per column panel.  It wins when
    the weight itself is wider than 4096 columns, for small and medium row
    counts, and for biased prefill up to 4096 rows.  Above 4096 rows, and
    above 2048 rows without a bias, the panel splits measured slower than one
    full-weight GEMM.
    """

    if out_features > 4096:
        return True
    if rows > 4096:
        return False
    if rows > 2048 and bias is None:
        return False
    return True


def _awq_native_tiling_supported(device: torch.device) -> bool:
    """Output-column forward tiling is measured on Ada (RTX 4090) only.

    On Blackwell (RTX 5090) splitting the GEMM columns measured 0.78-0.83x
    against one full-width GEMM, so the legacy full-weight path stays there.
    """

    return tuning_family(device) == "ada"


def _awq_wide_tiling_supported(device: torch.device) -> bool:
    """The FP32 wide-scale fallback tiling measured faster on Ada and Blackwell."""

    return tuning_family(device) in ("ada", "blackwell")


def _awq_prefer_tiled_wide_scale(rows: int, out_features: int) -> bool:
    """Whether the wide-scale fallback tiles output columns."""

    if out_features > 4096:
        return True
    return 2048 < rows <= 4096


def _awq_chunk_rows(rows: int, out_features: int, budget_bytes: int) -> int:
    """Split ``rows`` into balanced chunks targeting ``budget_bytes``.

    The FP32 output plane is ``out_features * 4`` bytes per row. When the
    whole product fits the budget it stays a single chunk; otherwise at most
    ``_AWQ_MAX_ROW_CHUNKS`` balanced chunks are used so the tail stays even.
    """

    if rows <= 0:
        return 1
    budget_rows = max(1, budget_bytes // max(1, out_features * 4))
    if rows <= budget_rows:
        return rows
    chunks = min(
        _AWQ_MAX_ROW_CHUNKS, max(1, (rows + budget_rows - 1) // budget_rows)
    )
    return (rows + chunks - 1) // chunks


def _awq_full_weight_chunk_rows(
    rows: int,
    in_features: int,
    out_features: int,
    device,
    has_bias: bool,
) -> int:
    """Row chunk for the full-weight fallback, or ``0`` to keep one GEMM.

    Row splitting measured neutral or faster only on Ada and Blackwell, and
    only for long prefills where the output plane already dominates the
    reconstructed weight. A stored bias allows Blackwell to use up to six
    chunks because the fused add-and-round pays for the extra GEMM launches.
    Without a bias the per-chunk cast only pays when rows exceed in_features,
    capped at three chunks on Blackwell and two on Ada. Shapes outside that
    domain keep the single-GEMM path and its original allocation order.
    """

    family = tuning_family(device)
    if family not in ("ada", "blackwell"):
        return 0
    if rows <= 0 or rows < in_features:
        return 0
    if not has_bias and rows <= in_features:
        return 0
    budget_rows = max(
        1,
        _AWQ_GEMM_NATIVE_PRODUCT_CHUNK_BYTES // max(1, out_features * 4),
    )
    if rows <= 2 * budget_rows:
        return 0
    if family == "ada":
        max_chunks = _AWQ_ADA_FULL_WEIGHT_MAX_ROW_CHUNKS
    elif has_bias:
        max_chunks = _AWQ_FULL_WEIGHT_MAX_ROW_CHUNKS
    else:
        max_chunks = _AWQ_FULL_WEIGHT_NO_BIAS_MAX_ROW_CHUNKS
    chunks = min(
        max_chunks, max(1, (rows + budget_rows - 1) // budget_rows)
    )
    return (rows + chunks - 1) // chunks


def _awq_column_tile_width(
    in_features: int,
    out_features: int,
    element_bytes: int,
    *,
    budget_bytes: int = _AWQ_GEMM_WEIGHT_TILE_BYTES,
) -> int:
    """Return an output-column tile width for a bounded reconstructed weight."""

    if out_features % 8:
        return out_features
    budget_columns = budget_bytes // max(
        1, in_features * element_bytes
    )
    tile_width = max(8, (budget_columns // 8) * 8)
    return min(out_features, tile_width)


def _awq_tileable_bias(bias: Optional[torch.Tensor], out_features: int) -> bool:
    """Whether the stored bias can be sliced along output columns."""

    if bias is None:
        return True
    if bias.numel() == 1:
        return True
    if bias.ndim == 1 and bias.shape[0] == out_features:
        return True
    return (
        bias.ndim == 2
        and bias.shape[0] == 1
        and bias.shape[1] == out_features
    )


def _awq_bias_tile(
    bias: Optional[torch.Tensor], start: int, stop: int
) -> Optional[torch.Tensor]:
    if bias is None or bias.numel() == 1:
        return bias
    if bias.ndim == 1:
        return bias[start:stop]
    return bias[:, start:stop]


def _awq_dequantize_weight_columns(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    start: int,
    stop: int,
) -> torch.Tensor:
    """Reconstruct one output-column panel of the packed AWQ weight."""

    word_start, word_stop = start // 8, stop // 8
    return awq_dequantize_weights(
        qweight[:, word_start:word_stop].contiguous(),
        scales[:, start:stop].contiguous(),
        qzeros[:, word_start:word_stop].contiguous(),
        0,
        0,
        0,
        False,
    )


def _awq_tiled_forward(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Large-M native dequantize-then-GEMM over bounded output-column tiles."""

    rows, in_features = x_2d.shape
    out_features = scales.shape[1]
    bias_addend = None if bias is None else fp32_bias_operand(bias, x_2d.device)
    tile_width = _awq_column_tile_width(
        in_features, out_features, scales.element_size()
    )
    output = torch.empty(
        (rows, out_features), dtype=x_2d.dtype, device=x_2d.device
    )
    for out_start in range(0, out_features, tile_width):
        out_stop = min(out_start + tile_width, out_features)
        weight = _awq_dequantize_weight_columns(
            qweight, qzeros, scales, out_start, out_stop
        )
        if weight.dtype != x_2d.dtype:
            weight = weight.to(dtype=x_2d.dtype)
        chunk_rows = _awq_chunk_rows(
            rows,
            out_stop - out_start,
            _AWQ_GEMM_NATIVE_PRODUCT_CHUNK_BYTES,
        )
        for row_start in range(0, rows, chunk_rows):
            row_stop = min(row_start + chunk_rows, rows)
            product = _awq_fp32_output_mm(x_2d[row_start:row_stop], weight)
            if bias_addend is not None:
                bias_tile = _awq_bias_tile(
                    bias_addend, out_start, out_stop
                )
                promoted = torch.promote_types(product.dtype, bias_tile.dtype)
                if product.dtype != promoted:
                    product = product.to(promoted)
                product.add_(bias_tile)
            output[row_start:row_stop, out_start:out_stop].copy_(
                product
            )
            del product
        del weight
    return output


def _awq_full_weight_row_chunked(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    chunk_rows: int,
) -> torch.Tensor:
    """Full reconstructed weight over bounded FP32 product row chunks.

    The GEMM keeps the full output-column width, so each row chunk uses the
    same matrix shape as the single-GEMM path except for fewer rows. The
    activation-dtype output is filled chunk by chunk and each FP32 product is
    released before the next chunk. A stored bias is added and rounded into
    the output in one kernel, so a wider bias needs no promoted plane.
    """

    rows = x_2d.shape[0]
    out_features = weight.shape[1]
    bias_addend = None if bias is None else fp32_bias_operand(bias, x_2d.device)
    output = torch.empty(
        (rows, out_features), dtype=x_2d.dtype, device=x_2d.device
    )
    for row_start in range(0, rows, chunk_rows):
        row_stop = min(row_start + chunk_rows, rows)
        product = _awq_fp32_output_mm(x_2d[row_start:row_stop], weight)
        if bias_addend is None:
            output[row_start:row_stop].copy_(product)
        else:
            # The wide add and the activation-dtype rounding run in one
            # kernel, so a wider bias needs no promoted product plane.
            torch.add(product, bias_addend, out=output[row_start:row_stop])
        del product
    return output


def _awq_wide_linear_chunked(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Row-chunked inference twin of :func:`linear_wide_bias`.

    Kept for wide-scale shapes whose full reconstructed weight is small enough
    that splitting it into output-column panels measured slower.
    """

    shape = x.shape[:-1] + (weight.shape[0],)
    flat_x = x.reshape(-1, x.shape[-1])
    rows, out_features = flat_x.shape[0], weight.shape[0]
    if rows == 0:
        return torch.empty(shape, dtype=x.dtype, device=x.device)
    compute_dtype = torch.promote_types(
        torch.promote_types(flat_x.dtype, weight.dtype), torch.float32
    )
    bias_addend = None if bias is None else fp32_bias_operand(bias, x.device)
    if bias_addend is not None:
        compute_dtype = torch.promote_types(compute_dtype, bias_addend.dtype)
    compute_dtype = torch.promote_types(compute_dtype, x.dtype)
    weight_t = weight.t()
    out = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    chunk_rows = _awq_chunk_rows(
        rows, out_features, _AWQ_GEMM_LEGACY_CHUNK_BYTES
    )
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        x_chunk = flat_x[start:stop]
        if (
            x.device.type == "cuda"
            and compute_dtype == torch.float32
            and x_chunk.dtype == weight_t.dtype
            and x_chunk.dtype in (torch.float16, torch.bfloat16)
        ):
            chunk = torch.mm(x_chunk, weight_t, out_dtype=torch.float32)
        else:
            chunk = torch.mm(
                x_chunk.to(compute_dtype), weight_t.to(compute_dtype)
            )
        if bias_addend is not None:
            if chunk.dtype != bias_addend.dtype:
                chunk = chunk.to(
                    torch.promote_types(chunk.dtype, bias_addend.dtype)
                )
            chunk.add_(bias_addend)
        out[start:stop].copy_(chunk)
        del chunk
    return out.reshape(shape)


def _awq_wide_linear_tiled(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    bits: int,
    group_size: int,
) -> torch.Tensor:
    """Wide-scale fallback over bounded output-column and row tiles."""

    in_features = qweight.shape[0]
    out_features = scales.shape[1]
    tile_width = _awq_column_tile_width(
        in_features, out_features, scales.element_size(),
        budget_bytes=_AWQ_GEMM_WIDE_WEIGHT_TILE_BYTES,
    )

    def weight_tile(start: int, stop: int) -> torch.Tensor:
        word_start, word_stop = start // 8, stop // 8
        return dequantize_gemm(
            qweight[:, word_start:word_stop],
            qzeros[:, word_start:word_stop],
            scales[:, start:stop],
            bits,
            group_size,
        )

    return linear_wide_bias_tiled(
        x,
        weight_tile,
        out_features,
        bias,
        tile_width=tile_width,
        weight_dtype=scales.dtype,
        chunk_bytes=_AWQ_GEMM_FP32_CHUNK_BYTES,
    )

def _awq_backward_weight_tiles(in_features: int, out_features: int, scales):
    """Return ``(start, stop, group_start, group_stop)`` weight tile ranges.

    The native dequantizer derives its group size from the packed row count and
    the number of scale rows, so every tile spans whole scale groups. The full
    weight is reconstructed in one call unless its size exceeds the tile
    threshold and splitting its input dimension keeps each tile at least as
    wide as the output dimension.
    """

    groups = scales.shape[0]
    if groups <= 0 or in_features % groups:
        return None
    weight_bytes = in_features * out_features * scales.element_size()
    if weight_bytes <= _AWQ_BACKWARD_WEIGHT_TILE_THRESHOLD_BYTES:
        return None
    # Splitting the reduction dimension only pays off when each half remains
    # at least as wide as the output dimension; narrower tiles measured 3-5%
    # slower than one full GEMM.
    if in_features < 2 * out_features:
        return None
    group = in_features // groups
    chunks = min(_AWQ_BACKWARD_WEIGHT_TILES, groups)
    if chunks <= 1:
        return None
    tiles = []
    for index in range(chunks):
        group_start = (index * groups) // chunks
        group_stop = ((index + 1) * groups) // chunks
        if group_stop <= group_start:
            continue
        tiles.append(
            (
                group_start * group,
                group_stop * group,
                group_start,
                group_stop,
            )
        )
    return tiles


def _awq_chunked_backward(grad_output: torch.Tensor, qweight, qzeros, scales, input_shape):
    """Multiply ``grad_output`` by each reconstructed input-column tile."""

    grad_2d = grad_output.reshape(-1, grad_output.shape[-1])
    rows, out_features = grad_2d.shape
    in_features = qweight.shape[0]
    tiles = _awq_backward_weight_tiles(in_features, out_features, scales)
    if tiles is None:
        weights = awq_dequantize_weights(qweight, scales, qzeros, 1, 0, 0, False)
        if weights.dtype != grad_2d.dtype:
            weights = weights.to(grad_2d.dtype)
        return torch.matmul(grad_2d, weights.transpose(-1, -2)).reshape(input_shape)
    grad_input = torch.empty(
        (rows, in_features), dtype=grad_2d.dtype, device=grad_2d.device
    )
    for start, stop, group_start, group_stop in tiles:
        weights = awq_dequantize_weights(
            qweight[start:stop],
            scales[group_start:group_stop],
            qzeros[group_start:group_stop],
            1,
            0,
            0,
            False,
        )
        if weights.dtype != grad_2d.dtype:
            weights = weights.to(grad_2d.dtype)
        # Write the tile product directly into its output-column slice so the
        # chunk never materializes a second full-width grad_input temporary.
        torch.mm(
            grad_2d,
            weights.transpose(-1, -2),
            out=grad_input[:, start:stop],
        )
        del weights
    return grad_input.reshape(input_shape)


def _awq_cuda_gemm_forward(input, qweight, scales, qzeros, split_k_iters, fp32_accum: bool = None, kernel=None):
    kernel = resolve_kernel_config(kernel)
    if fp32_accum is None:
        fp32_accum = kernel.fp32_accum
    return awq_gemm_forward(
        input,
        qweight,
        scales,
        qzeros,
        split_k_iters,
        fp32_accum,
        kernel.awq_fused_splitk_reduce,
    )


def _awq_cuda_gemm_forward_fp32_reduce(input, qweight, scales, qzeros, split_k_iters, kernel=None):
    return awq_gemm_forward_fp32_reduce(
        input,
        qweight,
        scales,
        qzeros,
        split_k_iters,
        True,
        resolve_kernel_config(kernel).awq_fused_splitk_reduce,
    )


def _awq_fp32_output_mm(x_2d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply into fp32 so the bias add and final cast round only once.

    ``out_dtype`` is a CUDA-only ``torch.mm`` overload; the portable fp32-input
    form produces the same fp32 output on CPU and keeps the unit tests runnable
    without a GPU. Production ``AwqGEMMLinear`` is CUDA-only.
    """

    if x_2d.device.type == "cuda":
        return torch.mm(x_2d, weight, out_dtype=torch.float32)
    return torch.mm(x_2d.to(torch.float32), weight.to(torch.float32))


def _pack_awq_columns(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack AWQ code columns with the classic shift/OR order.

    Thin wrapper over the shared :func:`pack_awq_columns` helper that applies
    the AWQ ``[0, 2, 4, 6, 1, 3, 5, 7]`` interleave. Each code is masked
    before shifting to keep sign or excess bits out of adjacent fields.
    """

    return pack_awq_columns(codes, bits, order=AWQ_ORDER)


class AwqGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        qweight,
        qzeros,
        scales,
        w_bit=4,
        group_size=128,
        bias=None,
        out_features=0,
        prefer_backend=None,
        fp32_accum=None,
        kernel=None,
    ):
        if fp32_accum is None:
            fp32_accum = resolve_kernel_config(kernel).fp32_accum
        # Input and bias values are not needed for the input-gradient backward;
        # retain only input metadata and the quantized weight tensors.
        qweight, qzeros, scales = qweight.contiguous(), qzeros.contiguous(), scales.contiguous()
        ctx.save_for_backward(qweight, qzeros, scales)
        ctx.input_shape = tuple(x.shape)
        ctx.out_features = out_features
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.bias_dtype = None if bias is None else bias.dtype

        out_shape = x.shape[:-1] + (out_features,)
        rows = input_rows(x)
        ctx.input_rows = rows
        if rows == 0:
            # CUDA AWQ kernels do not accept M=0; preserve Linear's shape and
            # autograd behavior without launching a native kernel.
            return empty_linear_output(x, out_features)

        # Dense matmul is faster once the flattened row count is large enough.
        # Below 640 rows the native split-K kernel still wins. From 640 rows
        # the dequantise-then-fp32-GEMM path is faster and at least as accurate,
        # but only when fp32 accumulation was requested; the existing large-M
        # path keeps its historical dispatch and now also produces fp32.
        FULL_DEQUANT_MATMUL_THRESHOLD = 640
        # Native GEMM consumes [rows, features]; restore leading dimensions later.
        x_2d = x.reshape(rows, x.shape[-1])
        if rows > 1024 or (rows >= FULL_DEQUANT_MATMUL_THRESHOLD and fp32_accum):
            if (
                _awq_native_tiling_supported(x_2d.device)
                and out_features % 8 == 0
                and _awq_tileable_bias(bias, out_features)
                and _awq_prefer_tiled_forward(rows, out_features, bias)
            ):
                out = _awq_tiled_forward(
                    x_2d, qweight, qzeros, scales, bias
                )
            else:
                weight = awq_dequantize_weights(
                    qweight, scales, qzeros, 0, 0, 0, False
                )
                # Accumulate and add bias in fp32, then cast once. An fp16-output
                # matmul rounds before the bias add and is measurably less accurate.
                if weight.dtype != x.dtype:
                    weight = weight.to(dtype=x.dtype)
                chunk_rows = _awq_full_weight_chunk_rows(
                    rows,
                    x_2d.shape[-1],
                    out_features,
                    x_2d.device,
                    bias is not None,
                )
                if chunk_rows:
                    out = _awq_full_weight_row_chunked(
                        x_2d, weight, bias, chunk_rows
                    )
                    del weight
                else:
                    out = _awq_fp32_output_mm(x_2d, weight)
                    # The reconstructed weight is only needed by the matmul;
                    # release it before the bias add and final cast.
                    del weight
                    if bias is None:
                        out = out.to(dtype=x.dtype)
                    else:
                        bias_addend = fp32_bias_operand(bias, out.device)
                        rounded = torch.empty_like(out, dtype=x.dtype)
                        torch.add(out, bias_addend, out=rounded)
                        del out
                        out = rounded
        elif bias is not None:
            # The split-K partials are already FP32. Ask for an FP32 result and
            # add the stored bias there, so a finite sum that overflows the
            # activation dtype is not rounded before the bias cancels it.
            out = _awq_cuda_gemm_forward_fp32_reduce(
                x_2d,
                qweight,
                scales,
                qzeros,
                8,
                **({"kernel": kernel} if kernel is not None else {}),
            )
            bias_addend = fp32_bias_operand(bias, out.device)
            if bias_addend.dtype == torch.float64 and out.dtype != torch.float64:
                # Promote the FP32 result so the stored FP64 low bits survive
                # cancellation; the old out-of-place add kept a third plane.
                out = out.to(torch.float64)
            # The bias joins the complete FP32 reduction in place so no second
            # FP32 product plane is allocated before the single output cast.
            out.add_(bias_addend)
            out = out.to(dtype=x.dtype)
        else:
            out = _awq_cuda_gemm_forward(
                x_2d,
                qweight,
                scales,
                qzeros,
                8,
                fp32_accum=fp32_accum,
                **({"kernel": kernel} if kernel is not None else {}),
            )

        if out.shape == out_shape:
            # The GEMM allocated this tensor, so return it as-is: a no-op
            # `reshape` would still hand autograd a view created inside this
            # Function, and an in-place update on it is forbidden (#4974).
            return out
        # A batched result needs the leading dimensions back. The reshape is a
        # view created inside this Function, so materialize it only when the
        # output is autograd-tracked: an untracked result (inference mode or a
        # forward with no grad-requiring input) accepts an in-place update on
        # the view, and copying it would add a full-output kernel to every
        # batched forward (#5086).
        out = out.reshape(out_shape)
        if any(ctx.needs_input_grad):
            out = out.clone()
        return out

    @staticmethod
    def backward(ctx, grad_output):
        qweight, qzeros, scales = ctx.saved_tensors

        grad_input = None
        grad_bias = None
        if len(ctx.needs_input_grad) > 6 and ctx.needs_input_grad[6]:
            grad_bias = grad_output.float().sum_to_size(ctx.bias_shape).to(ctx.bias_dtype)
        if ctx.needs_input_grad[0]:
            if ctx.input_rows == 0:
                grad_input = grad_output.new_empty(ctx.input_shape)
                gradients = (grad_input, None, None, None, None, None, grad_bias, None, None, None, None)
                return gradients[:len(ctx.needs_input_grad)]
            # Mirror forward's flatten/restore so backward supports every rank.
            grad_input = _awq_chunked_backward(
                grad_output, qweight, qzeros, scales, ctx.input_shape
            )

        gradients = (grad_input, None, None, None, None, None, grad_bias, None, None, None, None)
        return gradients[:len(ctx.needs_input_grad)]


class AwqGEMMLinear(AWQuantLinear):




    # The bias is added after a wide FP32 reduction, so it keeps its checkpoint
    # width instead of following the model dtype at load time.
    FUSION_LAYOUT = FusionKernelSpec("packed", packed_axis=1, fields=('fp32_accum',))
    MODEL_DTYPE_BUFFERS = ()

    # for transformers/optimum tests compat
    QUANT_TYPE = "awq_gemm"

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output. The native AWQ
    # GEMM op has no fake/meta kernel, so ``torch.compile`` stops at EAGER.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_GEMM,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 60},
        bits=(4,),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(64,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return awq_gemm_tensor_rules(module_config)

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if IS_ROCM:
            # The native AWQ GEMM extension is CUDA-only (cusparse.h + CUDA
            # inline asm), so it never builds on ROCm. Fail fast with an
            # actionable message instead of attempting a doomed JIT build.
            return False, NotImplementedError(
                "AwqGEMMLinear requires the native CUDA AWQ extension, which is not "
                "available on ROCm. Use the portable AWQ GEMM kernel instead "
                "(`backend=AUTO` or `BACKEND.AWQ_TORCH`)."
            )
        if not awq_runtime_available():
            return False, ValueError(awq_runtime_error() or "CUDA AWQ extension not available; cannot select AwqGEMMLinear")
        else:
            return True, None

    @classmethod
    def _validate_group_size_shape(
        cls,
        *,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        group_size: Optional[int] = None,
    ) -> Tuple[bool, Optional[Exception]]:
        """Return whether this kernel packs ``out_features`` for ``group_size``.

        Split out of ``_validate`` so kernel selection can apply the same rule
        without probing runtime availability: a per-channel (``-1``) module
        packs only when ``out_features`` is a multiple of ``in_features``, so a
        GQA ``k_proj``/``v_proj``/``down_proj`` cannot use the CUDA GEMM kernel
        (#5391).
        """

        effective_group_size = (
            in_features if group_size == -1 and in_features is not None else group_size
        )
        if (
            effective_group_size is not None
            and out_features is not None
            and (
                effective_group_size % 32
                or out_features % effective_group_size
            )
        ):
            return False, NotImplementedError(
                "AWQ GEMM requires a group size divisible by 32 and "
                "out_features divisible by that group size: "
                f"got out_features={out_features}, group_size={effective_group_size}"
            )
        return True, None

    @classmethod
    def _validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(**args)
        if not ok:
            return ok, err

        return cls._validate_group_size_shape(
            in_features=args.get("in_features"),
            out_features=args.get("out_features"),
            group_size=args.get("group_size"),
        )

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
        fp32_accum: bool = None,
        **kwargs,
    ):

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.AWQ_GEMM),
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs)
        kernel = resolve_kernel_config(self)
        self.fp32_accum = bool(kernel.fp32_accum if fp32_accum is None else fp32_accum)

    def _scales_for_compute(self, dtype: torch.dtype) -> torch.Tensor:
        """Return the stored scales converted for this computation only.

        ``self.scales`` keeps the checkpoint dtype so a re-saved checkpoint is
        bit-exact. The native kernel needs a half-precision operand matching
        the activation dtype, which is locked for the run
        (contracts/kernel/forward-dtype.md).
        """

        scales = self.scales
        if scales is not None and (scales.dtype != dtype or not scales.is_contiguous()):
            scales = scales.to(dtype=dtype).contiguous()
        return scales

    def _bias_for_compute(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Return the stored bias for this call without narrowing its width.

        Both GEMM paths add the bias inside an FP32 epilogue (the split-K
        partials and the dequantize-then-matmul product are already FP32), so
        the kernel never needs a half-precision bias. Narrowing here would
        destroy a finite value the dtype cannot hold: an FP32 ``-65520``
        becomes ``-inf`` in FP16 before it can cancel the product. ``dtype``
        only documents the activation width the result is rounded to.
        """

        bias = self.bias
        if bias is None:
            return None
        if not bias.is_contiguous():
            bias = bias.contiguous()
        return bias

    def post_init(self):
        # Scales and bias keep the dtype they were loaded with; forward casts
        # temporary operands to the activation dtype. The native kernel only
        # sees those temporaries, so post_init must not rewrite the checkpoint.
        super().post_init()

    def forward(self, x: torch.Tensor):
        out_shape = x.shape[:-1] + (self.out_features,)

        # The extension dereferences these pointers directly; fail early with
        # a useful message instead of reporting an opaque CUDA device error.
        for name in ("qweight", "qzeros", "scales"):
            tensor = getattr(self, name, None)
            if tensor is not None and tensor.device != x.device:
                raise RuntimeError(
                    f"AWQ GEMM input and {name} must be on the same device: "
                    f"input={x.device}, {name}={tensor.device}"
                )

        input_dtype = x.dtype
        compute_dtype = input_dtype if input_dtype in (torch.float16, torch.bfloat16) else torch.float16
        if input_dtype != compute_dtype:
            x = x.to(compute_dtype)

        # The native split-K kernels only accept FP16/BF16 scales, so a stored
        # FP32 scale would be rounded before the FP32 bias epilogue and the
        # epilogue could not recover those bits (#5764). Decode at the
        # checkpoint precision for this call and use the wide epilogue.
        wide_scale = needs_wide_bias_epilogue(
            self.bias, compute_dtype
        ) and scales_narrowed_by(self.scales.dtype, compute_dtype)

        # Keep eval-mode autograd and in-place adapter application viable;
        # only ordinary no-grad inference needs an inference tensor here.
        needs_grad = torch.is_grad_enabled() and (
            x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        )
        ctx = nullcontext() if self.training or needs_grad or self.adapter else torch.inference_mode()
        with ctx:
            # Only the Torch decode differentiates the stored scales.
            out = self.empty_linear_output(
                x, operands=(self.bias, self.scales if wide_scale else None)
            )
            if out is not None:
                return out.to(dtype=input_dtype)

            if not x.is_contiguous():
                x = x.contiguous()
            if wide_scale:
                wide_grad = torch.is_grad_enabled() and (
                    x.requires_grad
                    or self.scales.requires_grad
                    or (self.bias is not None and self.bias.requires_grad)
                )
                bias_broadcasts = (
                    self.bias is not None
                    and self.bias.shape != (self.out_features,)
                )
                if wide_grad or bias_broadcasts:
                    # Transient decode: nothing outlives this call, and the
                    # reconstructed FP32 weight is only the matmul operand.
                    weight = dequantize_gemm(
                        qweight=self.qweight,
                        qzeros=self.qzeros,
                        scales=self.scales,
                        bits=self.bits,
                        group_size=self.group_size,
                    )
                    out = linear_wide_bias(x, weight.t(), self.bias)
                elif (
                    self.out_features % 8
                    or not _awq_wide_tiling_supported(x.device)
                    or not _awq_prefer_tiled_wide_scale(
                        input_rows(x), self.out_features
                    )
                ):
                    weight = dequantize_gemm(
                        qweight=self.qweight,
                        qzeros=self.qzeros,
                        scales=self.scales,
                        bits=self.bits,
                        group_size=self.group_size,
                    )
                    out = _awq_wide_linear_chunked(
                        x, weight.t(), self.bias
                    )
                    del weight
                else:
                    out = _awq_wide_linear_tiled(
                        x,
                        self.qweight,
                        self.qzeros,
                        self.scales,
                        self.bias,
                        self.bits,
                        self.group_size,
                    )
            else:
                out = AwqGemmFn.apply(
                    x,
                    self.qweight,
                    self.qzeros,
                    self._scales_for_compute(compute_dtype),
                    self.bits,
                    self.group_size,
                    self._bias_for_compute(compute_dtype),
                    self.out_features,
                    "cuda",
                    self.fp32_accum,
                    self.kernel,
                )

        out = finish_awq_output(x, out, self.adapter, input_dtype)
        return out.reshape(out_shape)

    def pack(self, linear: nn.Module, scales: torch.Tensor, zeros: torch.Tensor, g_idx: torch.Tensor=None):
        if self.bits != 4:
            raise NotImplementedError("Only 4-bit are supported for now.")

        weight = source_weight_out_in(linear)
        n, k = weight.shape
        # Affine arithmetic can broadcast a singleton row, but the packed
        # checkpoint requires one value per output and input group.
        shape = (n, (k + self.group_size - 1) // self.group_size)
        for field, value in (("scales", scales), ("zeros", zeros)):
            validate_pack_tensor(value, context="AWQ GEMM", field=field, shape=shape, dtype=None)

        scale_dtype = scales.dtype if scales.dtype in (torch.float16, torch.bfloat16) else torch.float16
        # Validate the storage cast before replacing any module state: a scale
        # that overflows or underflows here would silently corrupt every code.
        stored_scales = scale_to_storage_dtype(scales, scale_dtype)
        if linear.bias is not None:
            # The bias is not a quantization operand. Keep the source precision:
            # the forward epilogue adds it in FP32, so narrowing it to the scale
            # dtype would only risk turning a finite value into ``inf``/zero.
            stored_bias = linear.bias.detach().clone()
        else:
            stored_bias = None
        # The checkpoint decodes with the stored scale, so derive the affine
        # codes from that same grid (#5605).
        best_device = str(linear.weight.device)

        def pack_rows(rows: slice) -> torch.Tensor:
            codes = awq_affine_codes(
                weight[rows], stored_scales[rows], zeros[rows], self.group_size, (1 << self.bits) - 1,
            ).t()
            # The packer copies each strided lane into a private INT32 buffer.
            # Cast there instead of materializing a full transposed INT32 tile.
            if codes.device.type not in ("cpu", "cuda"):
                codes = codes.to(torch.int32).contiguous()
            # MPS lacks the scalar left shift used by the packer.
            return _pack_awq_columns(to_cpu(codes) if "mps" in best_device else codes, self.bits)

        # Tile along N on whole word boundaries. Only the packed destination
        # survives between tiles, even for a short final group of words.
        lanes = 32 // self.bits
        tile_rows = lanes * max(1, _AWQ_AFFINE_TILE_ELEMENTS // (lanes * max(1, k)))
        if n <= tile_rows:
            qweight = pack_rows(slice(None))
        else:
            target = "cpu" if "mps" in best_device else weight.device
            qweight = torch.empty((k, n // lanes), dtype=torch.int32, device=target)
            for start in range(0, n, tile_rows):
                stop = min(n, start + tile_rows)
                qweight[:, start // lanes:stop // lanes].copy_(pack_rows(slice(start, stop)))

        zeros = zeros.t().contiguous().to(dtype=torch.int32, device=best_device)

        if "mps" in best_device:
            zeros = to_cpu(zeros)

        qzeros = _pack_awq_columns(zeros, self.bits)
        self.register_buffer("scales", stored_scales.t().clone(memory_format=torch.contiguous_format))
        if stored_bias is not None:
            self.register_buffer("bias", stored_bias)
        else:
            self.bias = None
        self.register_buffer("qweight", qweight)
        self.register_buffer("qzeros", qzeros)



__all__ = [
    "AwqGemmFn",
    "AwqGEMMLinear",
]
