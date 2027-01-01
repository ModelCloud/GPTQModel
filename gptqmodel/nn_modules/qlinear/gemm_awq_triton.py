# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from contextlib import nullcontext
from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear, empty_linear_output, input_rows
from ...nn_modules.qlinear._numerics import (
    autocast_active,
    fp32_bias_operand,
    fp32_epilogue_context,
    matmul_fp32_reduce,
)
from ...quantization import FORMAT, METHOD
from ...quantization.awq.modules.triton.scheduler import (
    AwqTritonPlan,
    candidate_plans,
    clear_awq_triton_plan_cache,
    legacy_plan,
    mark_awq_triton_plan_warmed,
    select_awq_triton_plan,
    validate_fused_config,
)
from ...utils import has_gil_disabled
from ...utils.backend import BACKEND
from ...utils.kernel import get_kernel_config, resolve_kernel_config
from ...utils.torch import HAS_XPU
from ._adapter_output import finish_awq_output
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec


def _cuda_graph_capturing(device: torch.device) -> bool:
    """Query capture state without synchronization (and tolerate mock devices)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


# Bound the decoded weight scratch used by the non-fused plan. A materialized
# 4096x4096 FP32 weight would otherwise allocate 64 MiB on every forward.
_AWQ_DENSE_TILE_BYTES = 32 * 1024 * 1024

# Wide dense layers decode output-column panels and input-row chunks so the
# FP32 activation and product planes stay bounded. The FP16-scale path uses
# smaller panels on large output widths, where its old full-width FP32 output
# and product planes dominated the peak; narrower widths keep a wider panel so
# the GEMM count stays close to the legacy K-chunk path.
_AWQ_DENSE_WIDE_OUT_FEATURES = 8192
_AWQ_DENSE_FAST_MIN_ROWS = 1024
_AWQ_DENSE_FAST_NARROW_PANEL_BYTES = 32 << 20
_AWQ_DENSE_FAST_NARROW_ROW_BYTES = 16 << 20
_AWQ_DENSE_FAST_WIDE_PANEL_BYTES = 16 << 20
_AWQ_DENSE_FAST_WIDE_ROW_BYTES = 8 << 20
_AWQ_DENSE_WIDE_MIN_ROWS = 2048
_AWQ_DENSE_WIDE_PANEL_BYTES = 32 << 20
_AWQ_DENSE_WIDE_ROW_BYTES = 16 << 20


def _dense_chunk_rows(in_features, out_features, group, element_bytes):
    budget_rows = max(1, _AWQ_DENSE_TILE_BYTES // (out_features * element_bytes))
    if budget_rows >= in_features:
        return in_features
    if budget_rows >= group:
        return (budget_rows // group) * group
    # A single group can exceed the budget. Each such slice uses only that
    # group's scale and zero point. Multi-group AWQ group sizes are powers of 2.
    return budget_rows if group == in_features else 1 << (budget_rows.bit_length() - 1)


def _decode_awq_tile(qweight, qzeros, scales, start, stop, group, dtype):
    from ...quantization.awq.modules.dequant import awq_dequantize

    groups = slice(start // group, (stop + group - 1) // group)
    return awq_dequantize(qweight[start:stop], scales[groups], qzeros[groups], output_dtype=dtype)


def _decode_awq_columns(qweight, qzeros, scales, start, stop, dtype):
    """Decode one output-column panel and keep its packed slices for repair."""

    from ...quantization.awq.modules.dequant import awq_dequantize

    word_start, word_stop = start // 8, stop // 8
    qweight_tile = qweight[:, word_start:word_stop].contiguous()
    qzeros_tile = qzeros[:, word_start:word_stop].contiguous()
    scales_tile = scales[:, start:stop].contiguous()
    weight = awq_dequantize(qweight_tile, scales_tile, qzeros_tile, output_dtype=dtype)
    return weight, qweight_tile, qzeros_tile, scales_tile


def _dense_panel_columns(in_features, out_features, element_bytes, budget_bytes):
    budget_columns = max(8, budget_bytes // max(1, in_features * element_bytes))
    columns = max(8, (budget_columns // 8) * 8)
    return min(out_features, columns)


def _dense_row_chunk(
    rows,
    in_features,
    panel_columns,
    product_bytes,
    activation_bytes,
    budget_bytes,
):
    limit = budget_bytes // max(1, panel_columns * product_bytes)
    if activation_bytes:
        limit = min(
            limit,
            budget_bytes // max(1, in_features * activation_bytes),
        )
    return max(1, min(rows, limit))


def _dense_bias_tileable(bias, out_features):
    if bias is None or bias.numel() == 1:
        return True
    if bias.ndim == 1 and bias.shape[0] == out_features:
        return True
    return bias.ndim == 2 and bias.shape[0] == 1 and bias.shape[1] == out_features


def _dense_bias_tile(bias, start, stop):
    if bias is None or bias.numel() == 1:
        return bias
    if bias.ndim == 1:
        return bias[start:stop]
    return bias[:, start:stop]


def _dense_awq_tiled_forward(
    x,
    qweight,
    qzeros,
    scales,
    bias_addend,
    group,
    *,
    fast_half,
    can_repair,
    decode_dtype,
    compute_dtype,
    panel_bytes,
    row_bytes,
):
    """Decode bounded output-column panels and row chunks into one output."""

    rows, in_features = x.shape
    out_features = scales.shape[1]
    panel_columns = _dense_panel_columns(in_features, out_features, decode_dtype.itemsize, panel_bytes)
    if fast_half:
        if bias_addend is None:
            product_bytes = decode_dtype.itemsize
        elif bias_addend.dtype == torch.float64:
            product_bytes = 8
        else:
            product_bytes = torch.float32.itemsize
        activation_bytes = 0
    else:
        product_bytes = compute_dtype.itemsize
        activation_bytes = compute_dtype.itemsize
    row_chunk = _dense_row_chunk(
        rows,
        in_features,
        panel_columns,
        product_bytes,
        activation_bytes,
        row_bytes,
    )
    output = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    if can_repair:
        from ...quantization.awq.modules.triton.gemm import (
            awq_dense_range_flag,
            repair_awq_dense_output,
        )

        range_flag = awq_dense_range_flag(x, scales)
    with fp32_epilogue_context(x.device.type):
        for column_start in range(0, out_features, panel_columns):
            column_stop = min(column_start + panel_columns, out_features)
            weight, qweight_tile, qzeros_tile, scales_tile = _decode_awq_columns(
                qweight,
                qzeros,
                scales,
                column_start,
                column_stop,
                decode_dtype,
            )
            bias_tile = None if bias_addend is None else _dense_bias_tile(bias_addend, column_start, column_stop)
            for row_start in range(0, rows, row_chunk):
                row_stop = min(row_start + row_chunk, rows)
                x_rows = x[row_start:row_stop]
                if fast_half:
                    if bias_tile is None:
                        product = torch.mm(x_rows, weight)
                    else:
                        product = matmul_fp32_reduce(x_rows, weight, bias_tile)
                else:
                    product = torch.mm(x_rows.to(compute_dtype), weight)
                    if can_repair:
                        product = repair_awq_dense_output(
                            x_rows,
                            qweight_tile,
                            scales_tile,
                            qzeros_tile,
                            group,
                            product,
                            range_flag,
                            bias_tile,
                        )
                    else:
                        if bias_tile is not None:
                            if product.dtype != bias_tile.dtype:
                                product = product.to(torch.promote_types(product.dtype, bias_tile.dtype))
                            product.add_(bias_tile)
                        product = product.to(x.dtype)
                output[row_start:row_stop, column_start:column_stop].copy_(product)
                del product
            del weight, qweight_tile, qzeros_tile, scales_tile
    return output


def _dense_tiled_budgets(rows, out_features, fast_half):
    """Return ``(panel_bytes, row_bytes)`` for the measured tiling domain."""

    if fast_half:
        if rows >= _AWQ_DENSE_FAST_MIN_ROWS:
            if out_features > _AWQ_DENSE_WIDE_OUT_FEATURES:
                return (
                    _AWQ_DENSE_FAST_WIDE_PANEL_BYTES,
                    _AWQ_DENSE_FAST_WIDE_ROW_BYTES,
                )
            return (
                _AWQ_DENSE_FAST_NARROW_PANEL_BYTES,
                _AWQ_DENSE_FAST_NARROW_ROW_BYTES,
            )
        return None
    if rows >= _AWQ_DENSE_WIDE_MIN_ROWS and out_features > _AWQ_DENSE_WIDE_OUT_FEATURES:
        return (
            _AWQ_DENSE_WIDE_PANEL_BYTES,
            _AWQ_DENSE_WIDE_ROW_BYTES,
        )
    return None


def _dense_awq_forward(x, qweight, qzeros, scales, bias, group):
    """Decode bounded weight panels and add bias before rounding."""

    rows, in_features = x.shape
    out_features = scales.shape[1]
    fast_half = x.dtype == scales.dtype == torch.float16
    # The repair's 32-row K tile may not straddle a quantization group.
    bias_addend = None if bias is None else fp32_bias_operand(bias, x.device)
    can_repair = (
        not fast_half
        and group % 32 == 0
        and (bias_addend is None or (bias_addend.shape == (out_features,) and bias_addend.dtype != torch.float64))
        and max(x.numel(), rows * out_features, qweight.numel(), scales.numel()) < 2**31
    )
    if fast_half:
        decode_dtype = torch.float16
    else:
        decode_dtype = torch.float32 if can_repair else torch.float64
    compute_dtype = torch.promote_types(decode_dtype, torch.float32)
    if fast_half and bias_addend is not None:
        compute_dtype = torch.promote_types(compute_dtype, bias_addend.dtype)
    chunk_rows = _dense_chunk_rows(in_features, out_features, group, decode_dtype.itemsize)

    if fast_half and chunk_rows == in_features:
        weight = _decode_awq_tile(qweight, qzeros, scales, 0, in_features, group, decode_dtype)
        if bias is not None:
            if (
                bias_addend.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and bias_addend.ndim == 1
                and bias_addend.shape[0] == out_features
                and not autocast_active(x.device.type)
            ):
                flat_x = x.reshape(-1, in_features)
                bias_operand = (
                    bias_addend if bias_addend.dtype in (torch.float32, x.dtype) else bias_addend.to(torch.float32)
                )
                product = torch.addmm(bias_operand, flat_x, weight, out_dtype=torch.float32)
                del weight
                return product.reshape(rows, out_features).to(x.dtype)
            return matmul_fp32_reduce(x, weight, bias)
        with fp32_epilogue_context(x.device.type):
            return torch.mm(x, weight)

    tileable_bias = _dense_bias_tileable(bias_addend, out_features)
    budgets = _dense_tiled_budgets(rows, out_features, fast_half)
    if fast_half and chunk_rows < in_features and tileable_bias and budgets:
        return _dense_awq_tiled_forward(
            x,
            qweight,
            qzeros,
            scales,
            bias_addend,
            group,
            fast_half=True,
            can_repair=False,
            decode_dtype=decode_dtype,
            compute_dtype=compute_dtype,
            panel_bytes=budgets[0],
            row_bytes=budgets[1],
        )
    if not fast_half and tileable_bias and budgets:
        return _dense_awq_tiled_forward(
            x,
            qweight,
            qzeros,
            scales,
            bias_addend,
            group,
            fast_half=False,
            can_repair=can_repair,
            decode_dtype=decode_dtype,
            compute_dtype=compute_dtype,
            panel_bytes=budgets[0],
            row_bytes=budgets[1],
        )

    out = torch.zeros((rows, out_features), dtype=compute_dtype, device=x.device)
    with fp32_epilogue_context(x.device.type):
        for start in range(0, in_features, chunk_rows):
            stop = min(start + chunk_rows, in_features)
            weight = _decode_awq_tile(qweight, qzeros, scales, start, stop, group, decode_dtype)
            x_chunk = x[:, start:stop]
            if fast_half and compute_dtype == torch.float32:
                out.add_(torch.mm(x_chunk, weight, out_dtype=torch.float32))
            else:
                out.addmm_(x_chunk.to(compute_dtype), weight.to(compute_dtype))
            del weight
    if can_repair:
        from ...quantization.awq.modules.triton.gemm import (
            awq_dense_range_flag,
            repair_awq_dense_output,
        )

        range_flag = awq_dense_range_flag(x, scales)
        return repair_awq_dense_output(x, qweight, scales, qzeros, group, out, range_flag, bias_addend)
    if bias_addend is not None:
        out.add_(bias_addend)
    return out.to(x.dtype)


def _dense_awq_grad_input(grad_output, qweight, qzeros, scales):
    """Multiply [M, N] by the transpose of each decoded [tile_K, N] tile."""

    rows, out_features = grad_output.shape
    in_features = qweight.shape[0]
    group = in_features // scales.shape[0]
    fast_half = grad_output.dtype == scales.dtype == torch.float16
    decode_dtype = torch.float16 if fast_half else torch.float64
    chunk_rows = _dense_chunk_rows(in_features, out_features, group, decode_dtype.itemsize)
    grad_input = grad_output.new_empty((rows, in_features))
    with fp32_epilogue_context(grad_output.device.type):
        grad = grad_output.to(decode_dtype)
        for start in range(0, in_features, chunk_rows):
            stop = min(start + chunk_rows, in_features)
            weight = _decode_awq_tile(qweight, qzeros, scales, start, stop, group, decode_dtype)
            grad_input[:, start:stop] = torch.mm(grad, weight.T)
            del weight
    return grad_input


class AwqGemmTritonFn(torch.autograd.Function):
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
    ):
        # Only quantized weights and input metadata are needed for the
        # input-gradient backward; input and bias values are not retained.
        # Triton reads physical storage even for contiguous lazy negative views.
        qweight = qweight.contiguous().resolve_neg()
        qzeros = qzeros.contiguous().resolve_neg()
        scales = scales.contiguous().resolve_neg()
        ctx.save_for_backward(qweight, qzeros, scales)
        ctx.input_shape = tuple(x.shape)
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.bias_dtype = None if bias is None else bias.dtype

        rows = input_rows(x)
        K = x.shape[-1]
        if qweight.ndim != 2 or qweight.shape[0] != K or qweight.shape[1] <= 0:
            raise ValueError("AWQ Triton qweight must be rank-2 with qweight.shape[0] == K")
        N = qweight.shape[1] * 8
        out_shape = x.shape[:-1] + (out_features,)
        function_input_dtype = x.dtype
        compute_dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float16
        if x.dtype != compute_dtype:
            x = x.to(compute_dtype)
        ctx.input_rows = rows
        if rows == 0:
            # Triton also requires a positive M dimension, so use the shared
            # empty path and avoid compiling/launching a zero-row kernel.
            return empty_linear_output(x, out_features)

        # Triton consumes [rows, features]; restore leading dimensions later.
        x_2d = x.reshape(rows, x.shape[-1]).contiguous().resolve_neg()
        request = prefer_backend if isinstance(prefer_backend, dict) else {}
        # Keep the biased sum wide even when low-precision accumulation was
        # requested: rounding the GEMM first can turn a finite sum into inf.
        requested_fp32_accum = request.get("fp32_accum")
        if requested_fp32_accum is None:
            requested_fp32_accum = get_kernel_config().fp32_accum
        # A BF16 dot cannot accumulate in FP16, so every BF16 call uses the
        # wide-scale tile path that keeps the group scales in FP32 and sums
        # the scaled partials in FP64.
        wide_scales = scales.dtype != torch.float16 or x.dtype == torch.bfloat16
        fp32_accum = bias is not None or wide_scales or bool(requested_fp32_accum)
        if qzeros.ndim != 2 or scales.ndim != 2 or qzeros.shape[0] <= 0:
            raise ValueError("AWQ Triton qzeros/scales must be non-empty rank-2 tensors")
        if K % qzeros.shape[0] or scales.shape[0] != qzeros.shape[0]:
            raise ValueError("AWQ Triton qzeros/scales group rows must divide K and match")
        if qzeros.shape[1] != qweight.shape[1] or scales.shape[1] != N:
            raise ValueError("AWQ Triton qweight/qzeros/scales output shapes must match")
        actual_group_size = K // qzeros.shape[0]
        # Check the public group-size declaration against the packed buffers
        # before asking the scheduler or kernel to interpret them.
        declared_group_size = K if group_size == -1 else group_size
        if declared_group_size != actual_group_size:
            raise ValueError(
                "AWQ Triton declared group_size does not match quantized buffers: "
                f"declared={declared_group_size}, actual={actual_group_size}"
            )
        original_input_dtype = request.get("input_dtype", function_input_dtype)
        final_output_dtype = request.get("output_dtype", original_input_dtype)
        capturing = _cuda_graph_capturing(x.device)
        plan = select_awq_triton_plan(
            M=rows,
            N=N,
            K=K,
            group_size=actual_group_size,
            device=x.device,
            input_dtype=original_input_dtype,
            compute_dtype=x.dtype,
            output_dtype=final_output_dtype,
            fp32_accum=fp32_accum,
            mode=request.get("schedule_mode"),
            explicit=request.get("schedule"),
            training=bool(request.get("training", False)),
            cuda_graph=capturing,
        )
        if not plan.fused:
            out = _dense_awq_forward(x_2d, qweight, qzeros, scales, bias, actual_group_size)
        else:
            from ...quantization.awq.modules.triton.gemm import awq_gemm_triton

            output_dtype = torch.float32 if bias is not None else x.dtype
            product_dtype = torch.float64 if wide_scales else output_dtype
            out = awq_gemm_triton(
                x_2d,
                qweight,
                scales,
                qzeros,
                fp32_accum=fp32_accum,
                output_dtype=product_dtype,
                **plan.as_kwargs(),
            )
            if bias is not None:
                if product_dtype == torch.float32:
                    bias_operand = fp32_bias_operand(bias, out.device)
                    if bias_operand.dtype == torch.float64:
                        # Preserve the FP64 result of the stored bias rather
                        # than rounding it into the FP32 product buffer.
                        out = out + bias_operand
                    else:
                        out.add_(bias_operand)
                elif bias.dtype in (
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                    torch.float64,
                ):
                    # An FP64 product widens every floating bias dtype exactly
                    # in-register, so no explicit cast copy is needed.
                    out.add_(bias.to(device=out.device))
                else:
                    out.add_(bias.to(device=out.device, dtype=product_dtype))
            out = out.to(x.dtype)

        # Never hand autograd a reshape view of this Function's own output: an
        # in-place update on such a view is forbidden (#4974). The 2-D result
        # is already an owned allocation, so only a batched, autograd-tracked
        # result needs the leading dimensions back and a materialized view. An
        # untracked result (inference mode or a forward with no grad-requiring
        # input) accepts an in-place update on the view, and copying it would
        # add a full-output kernel to every batched forward (#5086).
        if out.shape != out_shape:
            out = out.reshape(out_shape)
            if any(ctx.needs_input_grad):
                out = out.clone()
        if not capturing:
            mark_awq_triton_plan_warmed(
                plan,
                M=rows,
                N=N,
                K=K,
                group_size=actual_group_size,
                device=x.device,
                input_dtype=original_input_dtype,
                compute_dtype=x.dtype,
                output_dtype=final_output_dtype,
                fp32_accum=fp32_accum,
                mode=request.get("schedule_mode"),
                explicit=request.get("schedule"),
                training=bool(request.get("training", False)),
            )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        qweight, qzeros, scales = ctx.saved_tensors

        grad_input = None
        grad_bias = None
        if ctx.needs_input_grad[6]:
            reduce_dtype = (
                torch.float64
                if torch.bfloat16 == grad_output.dtype or ctx.bias_dtype == torch.float64
                else torch.float32
            )
            grad_bias = grad_output.to(reduce_dtype).sum_to_size(ctx.bias_shape).to(ctx.bias_dtype)
        if ctx.needs_input_grad[0]:
            if ctx.input_rows == 0:
                grad_input = grad_output.new_empty(ctx.input_shape)
                return grad_input, None, None, None, None, None, grad_bias, None, None
            grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
            grad_input = _dense_awq_grad_input(grad_output_2d, qweight, qzeros, scales)
            grad_input = grad_input.reshape(ctx.input_shape)

        return grad_input, None, None, None, None, None, grad_bias, None, None


class AwqGEMMTritonLinear(AWQuantLinear):
    # The Triton kernel broadcasts one scale/zero per BK tile and has only
    # been validated for these packing group sizes.  G=16 is module metadata
    # from a different AWQ backend and must not reach this kernel.
    # BK is at least 32 and every tile boundary must stay group-aligned.

    # The Triton kernel runs after the offload hook materializes the layer on the execution
    # device, so a CPU-mapped layer loads correctly.



    # Preserve both affine scales and bias at their checkpoint precision.
    FUSION_LAYOUT = FusionKernelSpec("packed", packed_axis=1, fields=('fp32_accum', 'awq_triton_schedule_mode', 'awq_triton_schedule'))
    MODEL_DTYPE_BUFFERS = ()

    QUANT_TYPE = "awq_gemm_triton"

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: dynamo breaks in
    # AwqGemmTritonFn.forward on the host-side plan selection / capture query,
    # but an explicit eager CUDA-graph capture succeeds with matching output.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_GEMM_TRITON,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 50},
        bits=(4,),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(32,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    @classmethod
    def auto_select_priority(cls, fmt, dtype=None):
        # BF16 decode is faster on some shapes, while large prefill can still
        # favor the portable Torch reader. Keep BF16 available explicitly.
        if dtype == torch.bfloat16:
            return 0
        return super().auto_select_priority(fmt, dtype)

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        from packaging import version
        from triton import __version__ as triton_version

        triton_v = version.parse(triton_version)

        if triton_v < version.parse("2.0.0"):
            raise ImportError(f"triton version must be >= 2.0.0: actual = {triton_version}")

        # GIL=0 is tested with Triton 3.4.0 and it works
        if has_gil_disabled() and triton_v < version.parse("3.4.0"):
            raise Exception(
                "GIL is disabled and not compatible with current Triton. Please upgrade to Triton >= 3.4.0"
            )

        return True, None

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
        **kwargs,
    ):
        kernel = resolve_kernel_config(kwargs.get("kernel") or kwargs.get("backend"))
        requested_fp32_accum = kwargs.pop("fp32_accum", None)
        fp32_accum = bool(kernel.fp32_accum if requested_fp32_accum is None else requested_fp32_accum)
        schedule_mode = kwargs.pop("schedule_mode", kwargs.pop("awq_triton_schedule_mode", None))
        schedule = kwargs.pop("schedule", kwargs.pop("awq_triton_schedule", None))
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.AWQ_GEMM_TRITON),
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs,
        )
        self._init_runtime_state(self, fp32_accum, schedule_mode, schedule)

    @classmethod
    def _init_runtime_state(
        cls,
        module,
        fp32_accum: Optional[bool] = None,
        schedule_mode: Optional[str] = None,
        schedule=None,
    ) -> None:
        """Install the per-instance state ``__init__`` normally builds.

        ``_switch_quant_linear_class`` assigns ``__class__`` without running
        ``__init__``, so an AWQ Marlin module reinterpreted as this Triton
        kernel must install its reduction and schedule policy here.
        """

        kernel = resolve_kernel_config(module)
        module.fp32_accum = bool(kernel.fp32_accum if fp32_accum is None else fp32_accum)
        # ``KernelConfig.awq_triton_schedule`` is a dispatch *mode* ("auto" or
        # "legacy"). Resolve it from this module's own policy snapshot so a
        # per-load ``AwqTritonConfig(schedule=...)`` is honored; only an
        # explicit ``schedule=`` plan or mapping may occupy the plan slot.
        module.awq_triton_schedule_mode = kernel.awq_triton_schedule if schedule_mode is None else schedule_mode
        module.awq_triton_schedule = schedule

    def forward(self, x: torch.Tensor):
        out_shape = x.shape[:-1] + (self.out_features,)

        # Quantized tensors are passed as raw device pointers to Triton; do
        # this check before entering its device context.
        for name in ("qweight", "qzeros", "scales"):
            tensor = getattr(self, name, None)
            if tensor is not None and tensor.device != x.device:
                raise RuntimeError(
                    f"AWQ Triton input and {name} must be on the same device: input={x.device}, {name}={tensor.device}"
                )

        input_dtype = x.dtype
        if not x.is_contiguous():
            x = x.contiguous()

        # Select from x.device instead of whichever accelerator is globally available.
        device_context = (
            torch.xpu.device(x.device)
            if x.device.type == "xpu" and HAS_XPU
            else torch.cuda.device(x.device)
            if x.device.type == "cuda"
            else nullcontext()
        )
        # Evaluation mode does not disable autograd in PyTorch. Preserve the
        # graph for differentiable inputs/biases, and avoid handing an inference
        # tensor to an adapter that updates the output in place.
        needs_grad = torch.is_grad_enabled() and (
            x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        )
        with device_context:
            with nullcontext() if self.training or needs_grad or self.adapter else torch.inference_mode():
                out = AwqGemmTritonFn.apply(
                    x,
                    self.qweight,
                    self.qzeros,
                    self.scales,
                    self.bits,
                    self.group_size,
                    self.bias,
                    self.out_features,
                    {
                        "fp32_accum": self.fp32_accum,
                        "schedule_mode": getattr(self, "awq_triton_schedule_mode", None),
                        "schedule": getattr(self, "awq_triton_schedule", None),
                        "training": self.training,
                        "input_dtype": input_dtype,
                        "output_dtype": input_dtype,
                    },
                )

        out = finish_awq_output(x, out, self.adapter, input_dtype)
        return out.reshape(out_shape)


__all__ = [
    "AwqGemmTritonFn",
    "AwqGEMMTritonLinear",
    "AwqTritonPlan",
    "candidate_plans",
    "clear_awq_triton_plan_cache",
    "legacy_plan",
    "mark_awq_triton_plan_warmed",
    "select_awq_triton_plan",
    "validate_fused_config",
]
