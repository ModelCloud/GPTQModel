# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from contextlib import nullcontext
from typing import Optional, Tuple

import torch

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear, empty_linear_output, input_rows
from ...nn_modules.qlinear._numerics import (
    fp32_bias_operand,
    linear_wide_bias,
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
from ._compile_support import COMPILE_LEVEL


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


def _dense_chunk_rows(
    in_features: int, out_features: int, group_size: int | None, element_bytes: int
) -> tuple[int, int]:
    """Return a group-aligned input-row chunk and the effective group size.

    The decoded weight tile is ``chunk_rows * out_features * element_bytes``.
    Chunks are aligned to whole quantization groups so per-group scales and
    zeros stay contiguous and the Triton decoder sees a valid group size.
    """

    group = (
        in_features
        if group_size is None or int(group_size) <= 0
        else min(int(group_size), in_features)
    )
    budget_rows = _AWQ_DENSE_TILE_BYTES // max(out_features * element_bytes, 1)
    if budget_rows >= in_features:
        return in_features, group
    rows = max(group, (budget_rows // group) * group)
    return min(rows, in_features), group


def _dense_awq_forward(x_2d, qweight, qzeros, scales, bias, w_bit, group_size):
    """Dequantize-to-GEMM fallback with a bounded input-row tile.

    The legacy dense plan is kept for its scheduling contract, but it no
    longer materializes the whole layer weight. Each chunk decodes only
    ``[chunk_rows, N]`` and accumulates into one wide output, so the
    transient weight footprint stays within ``_AWQ_DENSE_TILE_BYTES``
    regardless of M or the layer shape.
    """

    from ...quantization.awq.modules.triton.gemm import awq_dequantize_triton

    rows, in_features = x_2d.shape
    out_features = scales.shape[-1]
    fast_half = scales.dtype == torch.float16 and x_2d.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    chunk_rows, group = _dense_chunk_rows(
        in_features,
        out_features,
        group_size,
        2 if fast_half else 4,
    )
    if chunk_rows >= in_features:
        if fast_half:
            if x_2d.dtype == torch.bfloat16:
                weight = awq_dequantize_triton(
                    qweight, scales, qzeros, output_dtype=torch.bfloat16
                )
            else:
                weight = awq_dequantize_triton(qweight, scales, qzeros)
            if bias is None:
                return torch.matmul(x_2d, weight)
            return matmul_fp32_reduce(x_2d, weight, bias)
        # Non-FP16 scales or a wide decode keep the stored scale precision:
        # decode in FP32 and round once after the wide bias epilogue.
        weight = awq_dequantize_triton(
            qweight, scales, qzeros, output_dtype=torch.float32
        )
        return linear_wide_bias(x_2d, weight.t(), bias)

    compute_dtype = torch.promote_types(x_2d.dtype, torch.float32)
    if not fast_half:
        compute_dtype = torch.promote_types(compute_dtype, scales.dtype)
    if bias is not None:
        compute_dtype = torch.promote_types(compute_dtype, bias.dtype)
    out = torch.zeros(
        (rows, out_features), dtype=compute_dtype, device=x_2d.device
    )
    for start in range(0, in_features, chunk_rows):
        stop = min(start + chunk_rows, in_features)
        group_start, group_stop = start // group, stop // group
        qweight_chunk = qweight[start:stop].contiguous()
        qzeros_chunk = qzeros[group_start:group_stop].contiguous()
        scales_chunk = scales[group_start:group_stop].contiguous()
        x_chunk = x_2d[:, start:stop]
        if fast_half:
            if x_2d.dtype == torch.bfloat16:
                weight_chunk = awq_dequantize_triton(
                    qweight_chunk,
                    scales_chunk,
                    qzeros_chunk,
                    output_dtype=torch.bfloat16,
                )
            else:
                weight_chunk = awq_dequantize_triton(
                    qweight_chunk, scales_chunk, qzeros_chunk
                )
            partial = torch.mm(x_chunk, weight_chunk, out_dtype=torch.float32)
            out.add_(partial)
        else:
            weight_chunk = awq_dequantize_triton(
                qweight_chunk,
                scales_chunk,
                qzeros_chunk,
                output_dtype=torch.float32,
            )
            out.addmm_(x_chunk.to(compute_dtype), weight_chunk.to(compute_dtype))
    if bias is not None:
        out.add_(fp32_bias_operand(bias, device=x_2d.device))
    return out.to(x_2d.dtype)


def _dense_awq_grad_input(grad_output_2d, qweight, qzeros, scales, w_bit, group_size):
    """Input gradient for the non-fused plan without materializing the layer."""

    from ...quantization.awq.modules.triton.gemm import awq_dequantize_triton

    rows, out_features = grad_output_2d.shape
    in_features = qweight.shape[0]
    chunk_rows, group = _dense_chunk_rows(
        in_features, out_features, group_size, 4
    )
    grad_input = torch.zeros(
        (rows, in_features), dtype=torch.float32, device=grad_output_2d.device
    )
    for start in range(0, in_features, chunk_rows):
        stop = min(start + chunk_rows, in_features)
        group_start, group_stop = start // group, stop // group
        weight_chunk = awq_dequantize_triton(
            qweight[start:stop].contiguous(),
            scales[group_start:group_stop].contiguous(),
            qzeros[group_start:group_stop].contiguous(),
            output_dtype=torch.float32,
        )
        grad_input[:, start:stop] = torch.mm(
            grad_output_2d.to(torch.float32), weight_chunk
        )
    return grad_input.to(dtype=grad_output_2d.dtype)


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
        qweight, qzeros, scales = qweight.contiguous(), qzeros.contiguous(), scales.contiguous()
        ctx.save_for_backward(qweight, qzeros, scales)
        ctx.input_shape = tuple(x.shape)
        ctx.out_features = out_features
        ctx.w_bit = w_bit
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.bias_dtype = None if bias is None else bias.dtype

        out_shape = x.shape[:-1] + (out_features,)
        function_input_dtype = x.dtype
        compute_dtype = (
            x.dtype
            if x.dtype in (torch.float16, torch.bfloat16)
            else torch.float16
        )
        if x.dtype != compute_dtype:
            x = x.to(compute_dtype)
        rows = input_rows(x)
        ctx.input_rows = rows
        if rows == 0:
            # Triton also requires a positive M dimension, so use the shared
            # empty path and avoid compiling/launching a zero-row kernel.
            return empty_linear_output(x, out_features)

        from ...quantization.awq.modules.triton.gemm import awq_gemm_triton
        # Triton consumes [rows, features]; restore leading dimensions later.
        x_2d = x.reshape(rows, x.shape[-1])
        K = x_2d.shape[1]
        if qweight.ndim != 2 or qweight.shape[0] != K or qweight.shape[1] <= 0:
            raise ValueError("AWQ Triton qweight must be rank-2 with qweight.shape[0] == K")
        N = qweight.shape[1] * 8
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
            M=rows, N=N, K=K, group_size=actual_group_size,
            device=x.device, input_dtype=original_input_dtype,
            compute_dtype=x.dtype, output_dtype=final_output_dtype,
            fp32_accum=fp32_accum, mode=request.get("schedule_mode"),
            explicit=request.get("schedule"), training=bool(request.get("training", False)),
            cuda_graph=capturing,
        )
        if not plan.fused:
            out = _dense_awq_forward(
                x_2d, qweight, qzeros, scales, bias, w_bit, group_size
            )
        else:
            output_dtype = torch.float32 if bias is not None else x.dtype
            product_dtype = torch.float64 if wide_scales else output_dtype
            out = awq_gemm_triton(
                x_2d,
                qweight,
                scales.float() if wide_scales else scales,
                qzeros,
                fp32_accum=fp32_accum,
                output_dtype=product_dtype,
                **plan.as_kwargs(),
            )
            if bias is not None:
                if product_dtype == torch.float32:
                    out = out + fp32_bias_operand(bias, out.device)
                elif bias.dtype in (
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                    torch.float64,
                ):
                    # An FP64 product widens every floating bias dtype exactly
                    # in-register, so no explicit cast copy is needed.
                    out = out + bias.to(device=out.device)
                else:
                    out = out + bias.to(device=out.device, dtype=product_dtype)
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
                plan, M=rows, N=N, K=K, group_size=actual_group_size,
                device=x.device, input_dtype=original_input_dtype,
                compute_dtype=x.dtype, output_dtype=final_output_dtype,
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
            grad_bias = grad_output.float().sum_to_size(ctx.bias_shape).to(ctx.bias_dtype)
        if ctx.needs_input_grad[0]:
            if ctx.input_rows == 0:
                grad_input = grad_output.new_empty(ctx.input_shape)
                return grad_input, None, None, None, None, None, grad_bias, None, None
            from ...quantization.awq.modules.triton.gemm import awq_dequantize_triton

            if scales.dtype != torch.float16 or grad_output.dtype == torch.bfloat16:
                # Replay the same affine grid in FP32 tiles for the input
                # gradient; never materialize the full weight.
                group_size = qweight.shape[0] // scales.shape[0]
                grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
                grad_input = _dense_awq_grad_input(
                    grad_output_2d,
                    qweight,
                    qzeros,
                    scales,
                    ctx.w_bit,
                    group_size,
                )
                grad_input = grad_input.reshape(ctx.input_shape)
                return grad_input, None, None, None, None, None, grad_bias, None, None
            else:
                weights = awq_dequantize_triton(qweight, scales, qzeros).to(grad_output.dtype)
            # Mirror forward's flatten/restore so backward supports every rank.
            grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
            if weights.dtype != grad_output.dtype:
                grad_input = linear_wide_bias(grad_output_2d, weights)
            else:
                grad_input = torch.matmul(grad_output_2d, weights.transpose(-1, -2))
            grad_input = grad_input.reshape(ctx.input_shape)

        return grad_input, None, None, None, None, None, grad_bias, None, None


class AwqGEMMTritonLinear(AWQuantLinear):
    SUPPORTS_BACKENDS = [BACKEND.AWQ_GEMM_TRITON]
    SUPPORTS_METHODS = [METHOD.AWQ]
    SUPPORTS_FORMATS = {FORMAT.GEMM: 50}
    SUPPORTS_BITS = [4]
    # The Triton kernel broadcasts one scale/zero per BK tile and has only
    # been validated for these packing group sizes.  G=16 is module metadata
    # from a different AWQ backend and must not reach this kernel.
    SUPPORTS_GROUP_SIZE = [-1, 32, 64, 128]
    SUPPORTS_DESC_ACT = [True, False]
    SUPPORTS_SYM = [True, False]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = True
    SUPPORTS_AUTO_PADDING = False
    # BK is at least 32 and every tile boundary must stay group-aligned.
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [32]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [8]

    SUPPORTS_DEVICES = [DEVICE.CUDA, DEVICE.ROCM]
    # The Triton kernel runs after the offload hook materializes the layer on the execution
    # device, so a CPU-mapped layer loads correctly.
    SUPPORTS_CPU_OFFLOAD = True
    SUPPORTS_PLATFORM = [PLATFORM.LINUX, PLATFORM.WIN32]
    SUPPORTS_PACK_DTYPES = [torch.int32]
    SUPPORTS_ADAPTERS = [Lora]

    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16]

    REQUIRES_FORMAT_V2 = False

    # Preserve both affine scales and bias at their checkpoint precision.
    MODEL_DTYPE_BUFFERS = ()

    QUANT_TYPE = "awq_gemm_triton"

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: dynamo breaks in
    # AwqGemmTritonFn.forward on the host-side plan selection / capture query,
    # but an explicit eager CUDA-graph capture succeeds with matching output.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = True

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        from packaging import version
        from triton import __version__ as triton_version
        triton_v = version.parse(triton_version)

        if triton_v < version.parse("2.0.0"):
            raise ImportError(f"triton version must be >= 2.0.0: actual = {triton_version}")

        # GIL=0 is tested with Triton 3.4.0 and it works
        if has_gil_disabled() and triton_v < version.parse("3.4.0"):
            raise Exception("GIL is disabled and not compatible with current Triton. Please upgrade to Triton >= 3.4.0")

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
        fp32_accum = bool(
            kernel.fp32_accum if requested_fp32_accum is None else requested_fp32_accum
        )
        schedule_mode = kwargs.pop(
            "schedule_mode", kwargs.pop("awq_triton_schedule_mode", None)
        )
        schedule = kwargs.pop(
            "schedule", kwargs.pop("awq_triton_schedule", None)
        )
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
            **kwargs)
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
        module.awq_triton_schedule_mode = (
            kernel.awq_triton_schedule if schedule_mode is None else schedule_mode
        )
        module.awq_triton_schedule = schedule

    def forward(self, x: torch.Tensor):
        out_shape = x.shape[:-1] + (self.out_features,)

        # Quantized tensors are passed as raw device pointers to Triton; do
        # this check before entering its device context.
        for name in ("qweight", "qzeros", "scales"):
            tensor = getattr(self, name, None)
            if tensor is not None and tensor.device != x.device:
                raise RuntimeError(
                    f"AWQ Triton input and {name} must be on the same device: "
                    f"input={x.device}, {name}={tensor.device}"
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

        if input_dtype != torch.float16:
            out = out.to(dtype=input_dtype)

        if self.adapter:
            out = self.adapter.apply(x=x, out=out)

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
