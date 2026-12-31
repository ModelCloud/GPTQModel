# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import contextlib

import torch

from ...utils.arch import rocm_arch
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling


# cuBLAS accumulates float16/bfloat16 GEMMs in the operand dtype once the
# problem is large enough to split the reduction, so the Torch epilogue has to
# ask for an FP32 output to keep partial sums wide. HIP already accumulates
# these operands in FP32 and a `float32` output request only adds a cast:
# measured on gfx1201 (R9700) every activation/weight pair was bitwise
# identical to the low-precision matmul across 96 shape/dtype/bit cases and 150
# random matmuls, while the wide path cost +4% to +40% latency and up to
# +144 MiB of transient allocation. Keep the wide request on CUDA only, but
# preserve the fused bias epilogues for HIP linear/matmul calls below.
_WIDE_REDUCE_DEVICES = ("cuda",)

# An FP16/BF16/FP32/FP64 bias added to a wider floating tensor is promoted
# exactly in the elementwise kernel, so an explicit copy only allocates and
# launches a full-width conversion on every forward. FP64 must keep its dtype:
# its low bits can survive a cancellation that FP32 would round away.
_ADD_BIAS_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def fp32_bias_operand(
    bias: torch.Tensor, device: torch.device | None = None
) -> torch.Tensor:
    """Return ``bias`` ready to add to a wide tensor without a needless copy.

    FP16/BF16/FP32/FP64 biases keep their dtype so a wider stored bias is
    never narrowed before the epilogue. When ``device`` is supplied an
    off-device bias is moved there in the same dtype. Without ``device`` the
    bias keeps its current placement.
    """

    if bias.dtype in _ADD_BIAS_DTYPES:
        if device is None or bias.device == device:
            return bias
        return bias.to(device=device)
    if device is None:
        return bias.float()
    return bias.to(device=device, dtype=torch.float32)


def _addmm_fp32_bias(bias: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return a bias dtype accepted by ``addmm(..., out_dtype=float32)``.

    ATen accepts the bias in either the FP32 output dtype or the operand
    dtype. Keeping an FP16/BF16 bias that matches ``x`` avoids a per-forward
    FP32 copy; every other dtype keeps the historical FP32 cast.
    """

    if bias.dtype == torch.float32 or bias.dtype == x.dtype:
        return bias
    return bias.to(dtype=torch.float32)


def preserve_checkpoint_buffers(module, fn):
    """Wrap ``Module._apply``'s ``fn`` so declared checkpoint tensors keep their dtype.

    ``Module.to(dtype)`` casts every floating parameter and buffer. Quantization
    metadata must keep the precision the checkpoint stored even when the model
    dtype changes before the first forward; otherwise a later save silently
    narrows scales, shifts or rotation factors. The move runs on a ``uint8``
    view, which ``Module.to`` does not cast, and the original dtype and shape
    are restored afterwards.
    """

    preserved = {}
    for name in getattr(module, "CHECKPOINT_EXACT_DTYPE_BUFFERS", ()):
        tensor = module._buffers.get(name)
        if isinstance(tensor, torch.Tensor):
            preserved[id(tensor)] = (tensor.dtype, tensor.shape)
    if not preserved:
        return fn

    def apply(tensor):
        native = preserved.get(id(tensor))
        if native is None:
            return fn(tensor)
        dtype, shape = native
        raw = tensor.contiguous().reshape(-1).view(torch.uint8)
        moved = fn(raw)
        if not isinstance(moved, torch.Tensor) or moved.dtype != torch.uint8:
            raise RuntimeError(
                "checkpoint buffer move changed its storage representation"
            )
        if moved.numel() != raw.numel():
            raise RuntimeError("checkpoint buffer move changed its byte count")
        return moved.reshape(-1).view(dtype).reshape(shape)

    return apply


def _wants_fp32_reduce(x: torch.Tensor) -> bool:
    return (
        x.device.type in _WIDE_REDUCE_DEVICES
        and not IS_ROCM
        and x.dtype in (torch.float16, torch.bfloat16)
    )


def _needs_wide_autograd(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> bool:
    return torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    )


def autocast_active(device_type: str) -> bool:
    """Return whether an autocast context is active for ``device_type``."""
    try:
        return torch.is_autocast_enabled(device_type)
    except TypeError:  # torch < 2.4 takes no device argument (CUDA only)
        return torch.is_autocast_enabled()


def fp32_epilogue_context(device_type: str):
    """Keep an explicit FP32 epilogue out of an ambient autocast context.

    A module that promises one wide reduction and a single output rounding
    performs its matmul on explicit FP32 operands. Autocast still narrows an
    eligible ``matmul``, so the product is rounded *before* a stored bias
    cancels it (an exact 1 can become 0). Entering this context disables
    autocast only for the epilogue; leaving it restores the caller's state.
    """
    if not autocast_active(device_type):
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, enabled=False)


def cast_fp64_to_dtype(value: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Round FP64 directly to the destination dtype."""

    if dtype not in (torch.float16, torch.bfloat16):
        return value.to(dtype)
    # Torch may cast to half through FP32. Round the intermediate to odd
    # so an inexact FP32 value cannot create a midpoint for the final cast.
    intermediate = value.float()
    bits = intermediate.view(torch.int32)
    inexact_even = value.isfinite() & (value != intermediate) & ((bits & 1) == 0)
    step = torch.where(intermediate.abs() > value.abs(), -1, 1).to(torch.int32)
    odd_bits = torch.where(inexact_even, bits + step, bits)
    return odd_bits.view(torch.float32).to(dtype)


def recover_nonfinite_cpu_linear(
    out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
) -> torch.Tensor:
    """Retry an overflowing CPU FP32 reduction on operation-local FP64 operands."""

    finite = torch.isfinite(out).all()

    def retry(out, x, weight, bias):
        bias = None if bias is None else bias.double()
        return torch.nn.functional.linear(x.double(), weight.double(), bias).to(out.dtype)

    if dynamo_is_compiling():
        return torch.cond(
            finite,
            lambda out, x, weight, bias: out.clone(),
            retry,
            (out, x, weight, bias),
        )
    if not bool(finite):
        return retry(out, x, weight, bias)
    return out


def cpu_matmul_preserve_dtype(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Honor the kernel's explicit CPU activation dtype under autocast."""

    if x.device.type == "cpu":
        with fp32_epilogue_context("cpu"):
            return torch.matmul(x, weight)
    return torch.matmul(x, weight)


def tensor_device_context(tensor: torch.Tensor):
    """Enter ``tensor``'s CUDA device for an op that launches on the current one.

    ``torch.ldexp`` (and a few other elementwise kernels with a scalar
    exponent) dispatch on the *current* CUDA device instead of the operand's.
    A tensor on ``cuda:1`` while ``cuda:0`` is current therefore faults with an
    illegal memory access (#5263). Entering the operand's device makes the
    launch target the right one; a CPU tensor needs no context at all, and the
    caller's current device is restored on exit.
    """

    if tensor.is_cuda:
        return torch.cuda.device(tensor.device)
    return contextlib.nullcontext()


def _can_fuse_cpu_hip_bias(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    """Whether ``addmm`` must replace the separate bias add on this platform.

    HIP keeps the low-precision output because the wide FP32 request is
    CUDA-only, and CPU's low-precision matmul also rounds its accumulator, so a
    separate add rounds (and can overflow) the partial sum before the bias
    cancels it; ``addmm`` keeps ``(x @ w + bias)`` in FP32 on both platforms.
    The branch is scoped to ROCm and CPU low-precision activations: NVIDIA FP32
    inputs never round before the add, so their expression stays unchanged.

    A bias broadcasting beyond the flattened output shape cannot be expressed
    by the 2-D ``addmm`` input.
    """
    if bias is None:
        return False
    if x.device.type == "cpu":
        pass
    elif not (IS_ROCM and x.device.type == "cuda"):
        return False
    if x.dtype not in (torch.float16, torch.bfloat16) or bias.dtype != x.dtype:
        return False
    if weight.dtype != x.dtype:
        return False
    if bias.device != x.device:
        return False
    return bias.dim() == 1 or bias.shape == x.shape[:-1] + (weight.shape[-1],)


class _CudaWideMatmul(torch.autograd.Function):
    """Differentiate a CUDA wide-reduction GEMM, whose aten backward is unavailable."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        ctx.input_shape = x.shape
        ctx.output_features = weight.shape[-1]
        ctx.x_dtype = x.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_shape = None if bias is None else bias.shape
        ctx.bias_dtype = None if bias is None else bias.dtype
        compute_dtype = torch.promote_types(
            torch.promote_types(x.dtype, weight.dtype), torch.float32
        )
        if bias is not None:
            compute_dtype = torch.promote_types(compute_dtype, bias.dtype)
        ctx.compute_dtype = compute_dtype
        # Keep only the low-precision operands needed by backward. In particular,
        # a bias-only gradient must not hold a dequantized weight until backward.
        ctx.save_for_backward(x if weight.requires_grad else None, weight if x.requires_grad else None)
        flat_x = x.reshape(-1, x.shape[-1])
        flat_shape = (flat_x.shape[0], ctx.output_features)
        reshape_bias = (
            bias is not None and bias.dim() != 1 and bias.shape != flat_shape
        )
        if compute_dtype == torch.float32:
            if bias is None:
                output = torch.mm(flat_x, weight, out_dtype=torch.float32)
            elif reshape_bias:
                # The bias broadcasts against the original batched output. A
                # flattened activation cannot express that layout in ``addmm``.
                output = torch.mm(flat_x, weight, out_dtype=torch.float32)
                output = output.reshape(ctx.input_shape[:-1] + (ctx.output_features,))
                output = output + fp32_bias_operand(bias)
            elif dynamo_is_compiling():
                # Inductor cannot lower `addmm(..., out_dtype=...)` (torch 2.15
                # raises `tuned_addmm() takes 3 positional arguments but 4 were
                # given`), which breaks a compiled static-cache decode. Keep the
                # wide GEMM and add the FP32 bias as a separate elementwise op.
                output = (
                    torch.mm(flat_x, weight, out_dtype=torch.float32)
                    + fp32_bias_operand(bias)
                )
            else:
                output = torch.addmm(
                    _addmm_fp32_bias(bias, flat_x),
                    flat_x,
                    weight,
                    out_dtype=torch.float32,
                )
        else:
            output = torch.mm(
                flat_x.to(compute_dtype), weight.to(compute_dtype)
            )
            if bias is not None:
                if reshape_bias:
                    output = output.reshape(
                        ctx.input_shape[:-1] + (ctx.output_features,)
                    )
                output = output + bias
        # Return the 2-D product, never a view: a `Function` output that is a
        # view cannot be modified in-place by the caller, which is what PEFT's
        # AdaLoRA wrapper does (`result += output`). The caller reshapes
        # outside the Function (#4974).
        return output.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved_x, saved_weight = ctx.saved_tensors
        grad = grad_output.reshape(-1, ctx.output_features)
        grad_x = grad_weight = grad_bias = None
        if ctx.compute_dtype == torch.float32:
            if ctx.needs_input_grad[0]:
                grad_x = torch.mm(grad, saved_weight.t(), out_dtype=torch.float32)
                grad_x = grad_x.to(ctx.x_dtype).reshape(ctx.input_shape)
            if ctx.needs_input_grad[1]:
                flat_x = saved_x.reshape(-1, saved_x.shape[-1])
                grad_weight = torch.mm(flat_x.t(), grad, out_dtype=torch.float32).to(ctx.weight_dtype)
            if ctx.needs_input_grad[2]:
                output_shape = ctx.input_shape[:-1] + (ctx.output_features,)
                grad_bias = (
                    grad_output.reshape(output_shape)
                    .float()
                    .sum_to_size(ctx.bias_shape)
                    .to(ctx.bias_dtype)
                )
        else:
            grad_wide = grad.to(ctx.compute_dtype)
            if ctx.needs_input_grad[0]:
                grad_x = torch.mm(
                    grad_wide, saved_weight.to(ctx.compute_dtype).t()
                ).to(ctx.x_dtype).reshape(ctx.input_shape)
            if ctx.needs_input_grad[1]:
                flat_x = saved_x.reshape(-1, saved_x.shape[-1]).to(ctx.compute_dtype)
                grad_weight = torch.mm(flat_x.t(), grad_wide).to(ctx.weight_dtype)
            if ctx.needs_input_grad[2]:
                output_shape = ctx.input_shape[:-1] + (ctx.output_features,)
                grad_bias = (
                    grad_output.reshape(output_shape)
                    .to(ctx.compute_dtype)
                    .sum_to_size(ctx.bias_shape)
                    .to(ctx.bias_dtype)
                )
        return grad_x, grad_weight, grad_bias


def _reshape_reduced(output: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """Reshape a reduced product without creating a view when it is unnecessary.

    ``Tensor.reshape`` returns a view even when the requested shape equals the
    current one. Inside an ``autograd.Function`` that makes the output a view,
    and autograd then rejects any in-place op on it (#4974). Skipping the
    no-op reshape keeps the plain eager path allocation-free.
    """

    return output if output.shape == shape else output.reshape(shape)


def _reshape_reduced_owned(
    output: torch.Tensor,
    x: torch.Tensor,
    bias: torch.Tensor | None,
    shape: torch.Size,
) -> torch.Tensor:
    """``_reshape_reduced`` for epilogues that can run inside a custom Function.

    A real reshape is still a view, so a batched result returned from
    ``autograd.Function.forward`` would reject an in-place update by the caller
    (#4974). Grad mode is disabled inside that forward while the Function's
    output is tracked, so materialize the view there; eager inference and
    ordinary training loops keep the allocation-free reshape.
    """

    if output.shape == shape:
        return output
    out = output.reshape(shape)
    tracked = x.requires_grad or (bias is not None and bias.requires_grad)
    if tracked and not torch.is_grad_enabled():
        return out.clone()
    return out


def rocm_wide_prefill_input(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Use the measured activation layout for a half-input, FP32-output GEMM."""
    # For these prefill shapes the row-major pair selects a slower ROCm
    # wide-output GEMM. The adapter still receives the original activation.
    if (
        IS_ROCM
        and x.is_cuda
        and x.shape[0] in (512, 2048)
        and weight.shape == (4096, 4096)
        and x.is_contiguous()
        and weight.is_contiguous()
        and not torch.is_grad_enabled()
        and rocm_arch(x.device) == "gfx1201"
    ):
        return x.t().contiguous().t()
    return x


def matmul_fp32_reduce(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Keep the CUDA reduction and optional bias wide until output rounding.

    ``weight`` is the ``[in_features, out_features]`` operand of the 2-D
    product. A bias stored wider than the activation dtype is never narrowed
    here: on HIP and CPU the low-precision reduction alone can overflow (or
    round away) the partial sum before such a bias cancels it, so those calls
    use the same FP32 epilogue as :func:`linear_fp32_reduce`.

    ``out_dtype`` leaves the result wider for a caller that has another
    cancelling term to add before rounding (the LoRA adapter epilogue).
    """
    if out_dtype is not None and out_dtype != x.dtype:
        return linear_wide_bias(x, weight.t(), bias, out_dtype=out_dtype)
    wide_bias = linear_needs_wide_bias(x, bias) or (
        bias is not None
        and _FLOAT_WIDTH.get(bias.dtype, 3) > _FLOAT_WIDTH.get(x.dtype, 3)
    )
    if wide_bias and (not _wants_fp32_reduce(x) or autocast_active(x.device.type)):
        # Autocast narrows the GEMM operands, so its unfused expression would
        # round the product before a wide bias cancels it.
        return linear_wide_bias(x, weight.t(), bias)
    if _wants_fp32_reduce(x):
        shape = x.shape[:-1] + (weight.shape[-1],)
        if _needs_wide_autograd(x, weight, bias):
            # The Function returns the 2-D product; reshaping here keeps its
            # output free of views (#4974).
            return _reshape_reduced(_CudaWideMatmul.apply(x, weight, bias), shape)
        # FP32 output also keeps split reductions wide, while retaining low-precision
        # tensor-core operands. No expanded FP32 weight copy is needed.
        # Autocast does not narrow an explicit ``out_dtype=torch.float32``
        # product, so the same FP32 epilogue runs under autocast and adds the
        # stored bias once before the single output rounding.
        flat_x = x.reshape(-1, x.shape[-1])
        compute_dtype = torch.promote_types(
            torch.promote_types(x.dtype, weight.dtype), torch.float32
        )
        if bias is not None:
            compute_dtype = torch.promote_types(compute_dtype, bias.dtype)
        if compute_dtype == torch.float64:
            wide_x = flat_x.to(compute_dtype)
            wide_weight = weight.to(compute_dtype)
            if bias is not None and (bias.dim() == 1 or bias.shape == shape):
                flat_bias = (
                    bias if bias.dim() == 1 else bias.reshape(-1, weight.shape[-1])
                )
                output = torch.mm(wide_x, wide_weight) + flat_bias
            elif bias is not None:
                output = torch.mm(wide_x, wide_weight).reshape(shape) + bias
                return output.to(x.dtype)
            else:
                output = torch.mm(wide_x, wide_weight)
            return _reshape_reduced(output.to(x.dtype), shape)
        if bias is not None and (bias.dim() == 1 or bias.shape == shape):
            flat_bias = bias if bias.dim() == 1 else bias.reshape(-1, weight.shape[-1])
            if dynamo_is_compiling():
                # Inductor (torch 2.15) cannot lower `addmm` with `out_dtype`.
                # The eager `addmm` branch is left unchanged so its rounding
                # stays bitwise identical to the pre-fix path; the compiled
                # path uses a wide GEMM plus a separate FP32 add.
                output = (
                    torch.mm(flat_x, weight, out_dtype=torch.float32)
                    + fp32_bias_operand(flat_bias)
                )
            else:
                output = torch.addmm(
                    _addmm_fp32_bias(flat_bias, flat_x),
                    flat_x,
                    weight,
                    out_dtype=torch.float32,
                )
        elif bias is not None:
            # A bias that broadcasts beyond the flattened output shape cannot
            # be expressed by the 2D `addmm` input; add it after reshaping.
            output = torch.mm(flat_x, weight, out_dtype=torch.float32).reshape(shape)
            return (output + bias).to(x.dtype)
        else:
            output = torch.mm(flat_x, weight, out_dtype=torch.float32)
        return _reshape_reduced(output.to(x.dtype), shape)
    if _can_fuse_cpu_hip_bias(x, weight, bias):
        # Keep the GEMM and bias in one epilogue. Disable autocast so it cannot
        # narrow an operand to a different dtype before the reduction.
        flat_x = x.reshape(-1, x.shape[-1])
        flat_bias = bias if bias.dim() == 1 else bias.reshape(-1, weight.shape[-1])
        with fp32_epilogue_context(x.device.type):
            output = torch.addmm(flat_bias, flat_x, weight)
        return _reshape_reduced(output, x.shape[:-1] + (weight.shape[-1],))
    # No bias to fuse. For a low-precision activation, ambient autocast would
    # still narrow this matmul and return *its* dtype (BF16 for an FP16
    # activation), violating the kernel forward-dtype contract and rounding in
    # a precision the caller did not request. Disable autocast for that case
    # so the product uses the activation dtype; FP32 calls keep the previous
    # expression.
    if x.dtype in (torch.float16, torch.bfloat16):
        with fp32_epilogue_context(x.device.type):
            output = torch.matmul(x, weight)
    else:
        output = torch.matmul(x, weight)
    return output + bias if bias is not None else output


def linear_wide_bias(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Multiply, add the stored bias in the widest operand dtype, and round once.

    Callers select this path when the bias must not be narrowed to the
    activation dtype first. Two cases need it:

    * the stored bias is wider than the activation dtype, so casting it can
      overflow (an FP32 ``-65536`` bias is ``-inf`` as FP16) or lose the exact
      value that cancels the reduction;
    * the partial sum is outside the activation dtype's finite range and only
      the bias brings it back, which a reduced-precision product cannot
      represent.

    The weight is already at its reconstructed precision when this runs, and
    the wider operands exist only for this call; nothing is cached.

    ``out_dtype`` lets a caller keep the reduced result wide for another
    cancelling term (the LoRA adapter epilogue) instead of rounding here.
    """
    round_dtype = x.dtype if out_dtype is None else out_dtype

    shape = x.shape[:-1] + (weight.shape[0],)
    flat_x = x.reshape(-1, x.shape[-1])
    if bias is not None and bias.device != x.device:
        bias = bias.to(device=x.device)
    bias_addend = None if bias is None else fp32_bias_operand(bias)
    weight_t = weight.t()
    wide_autograd = _needs_wide_autograd(x, weight, bias)
    compute_dtype = torch.promote_types(
        torch.promote_types(flat_x.dtype, weight_t.dtype), torch.float32
    )
    if bias_addend is not None:
        compute_dtype = torch.promote_types(compute_dtype, bias_addend.dtype)
    compute_dtype = torch.promote_types(compute_dtype, round_dtype)
    # A bias that does not broadcast against the flattened 2-D product (for
    # example a per-token bias over a 3-D input) must be added after reshaping,
    # where the original broadcast shape applies.
    flat_shape = (flat_x.shape[0], weight.shape[0])
    reshape_bias = bias is not None and bias.dim() != 1 and bias.shape != flat_shape

    def reduce() -> torch.Tensor:
        # ``out_dtype`` keeps the low-precision operands (no expanded FP32
        # weight copy) and keeps a split reduction wide, but ATen requires both
        # operands to share a dtype. A reconstructed FP32 weight beside FP16 or
        # BF16 activations is the normal shape of a wide dequantizing fallback
        # (Paro's dense path, for example), so promote the pair rather than
        # asking for an output dtype the operands cannot satisfy.
        if (
            x.device.type == "cuda"
            and not wide_autograd
            and compute_dtype == torch.float32
            and flat_x.dtype == weight_t.dtype
            and flat_x.dtype in (torch.float16, torch.bfloat16)
        ):
            output = torch.mm(flat_x, weight_t, out_dtype=torch.float32)
        else:
            # Never narrow below FP32 or the stored bias dtype: an FP64 bias
            # must accumulate in FP64 so cancellation keeps its low bits.
            output = torch.mm(flat_x.to(compute_dtype), weight_t.to(compute_dtype))
        if bias_addend is not None:
            if reshape_bias:
                output = output.reshape(shape) + bias_addend
            elif (
                torch.promote_types(output.dtype, bias_addend.dtype)
                == output.dtype
            ):
                # The product already carries the wider dtype; add in place so
                # a same-width or narrower bias does not allocate a second
                # product-sized plane.
                output.add_(bias_addend)
            else:
                output = output + bias_addend
        # A wide bias can reach this epilogue from inside a custom
        # ``autograd.Function`` (the Triton decoder and the GGUF fallback both
        # call ``matmul_fp32_reduce``), where a returned reshape view cannot be
        # modified in place afterwards (#4974).
        return _reshape_reduced_owned(output.to(round_dtype), x, bias, shape)

    if not autocast_active(x.device.type):
        return reduce()
    # Autocast narrows the GEMM operands, which would round the product before
    # the bias cancels it.
    with torch.autocast(device_type=x.device.type, enabled=False):
        return reduce()


def wide_bias_is_tileable(
    bias: torch.Tensor | None, out_features: int
) -> bool:
    """Whether ``bias`` can be sliced along the output-column axis."""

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


def _wide_bias_tile(
    bias: torch.Tensor | None, start: int, stop: int
) -> torch.Tensor | None:
    if bias is None or bias.numel() == 1:
        return bias
    if bias.ndim == 1:
        return bias[start:stop]
    return bias[:, start:stop]


def linear_wide_bias_tiled(
    x: torch.Tensor,
    weight_tile_fn,
    out_features: int,
    bias: torch.Tensor | None = None,
    *,
    tile_width: int,
    weight_dtype: torch.dtype,
    chunk_bytes: int = 24 * 1024 * 1024,
) -> torch.Tensor:
    """Wide-reduction linear over bounded output-column and row tiles.

    ``weight_tile_fn(start, stop)`` reconstructs one ``[in_features, width]``
    weight panel for the current call. The helper preserves
    :func:`linear_wide_bias`'s compute dtype, single bias add, and single output
    rounding while bounding the weight, activation, and product planes.
    """

    shape = x.shape[:-1] + (out_features,)
    flat_x = x.reshape(-1, x.shape[-1])
    rows, in_features = flat_x.shape
    if rows == 0:
        return torch.empty(shape, dtype=x.dtype, device=x.device)
    if bias is not None and bias.device != x.device:
        bias = bias.to(device=x.device)
    bias_addend = None if bias is None else fp32_bias_operand(bias)
    compute_dtype = torch.promote_types(
        torch.promote_types(flat_x.dtype, weight_dtype), torch.float32
    )
    if bias_addend is not None:
        compute_dtype = torch.promote_types(compute_dtype, bias_addend.dtype)
    compute_dtype = torch.promote_types(compute_dtype, x.dtype)
    compute_bytes = torch.empty(0, dtype=compute_dtype).element_size()
    budget_rows = max(
        1,
        chunk_bytes
        // max(1, max(in_features, tile_width) * compute_bytes),
    )
    if rows <= budget_rows:
        chunk_rows = rows
    else:
        chunks = min(
            4, max(1, (rows + budget_rows - 1) // budget_rows)
        )
        chunk_rows = (rows + chunks - 1) // chunks
    output = torch.empty(
        (rows, out_features), dtype=x.dtype, device=x.device
    )
    # When the whole activation fits in one row chunk, widen it once instead
    # of repeating the copy for every output-column tile. The wider operand
    # stays local to this call and is released with the output.
    wide_x = None
    if (
        rows <= chunk_rows
        and compute_dtype != flat_x.dtype
        and not (
            x.device.type == "cuda"
            and compute_dtype == torch.float32
            and flat_x.dtype == weight_dtype
            and flat_x.dtype in (torch.float16, torch.bfloat16)
        )
    ):
        wide_x = flat_x.to(compute_dtype)
    with fp32_epilogue_context(x.device.type):
        for out_start in range(0, out_features, tile_width):
            out_stop = min(out_start + tile_width, out_features)
            weight = weight_tile_fn(out_start, out_stop)
            if weight.dtype != weight_dtype:
                weight = weight.to(dtype=weight_dtype)
            for row_start in range(0, rows, chunk_rows):
                row_stop = min(row_start + chunk_rows, rows)
                x_chunk = flat_x[row_start:row_stop]
                if (
                    x.device.type == "cuda"
                    and compute_dtype == torch.float32
                    and x_chunk.dtype == weight.dtype
                    and x_chunk.dtype in (torch.float16, torch.bfloat16)
                ):
                    product = torch.mm(
                        x_chunk, weight, out_dtype=torch.float32
                    )
                else:
                    x_wide = (
                        wide_x[row_start:row_stop]
                        if wide_x is not None
                        else x_chunk.to(compute_dtype)
                    )
                    product = torch.mm(
                        x_wide,
                        weight.to(compute_dtype),
                    )
                if bias_addend is not None:
                    bias_tile = _wide_bias_tile(
                        bias_addend, out_start, out_stop
                    )
                    if product.dtype != bias_tile.dtype:
                        product = product.to(
                            torch.promote_types(
                                product.dtype, bias_tile.dtype
                            )
                        )
                    product.add_(bias_tile)
                output[row_start:row_stop, out_start:out_stop].copy_(
                    product
                )
                del product
            del weight
    return output.reshape(shape)


# Relative width of the floating dtypes a checkpoint may store a bias in. A
# promotion is only allowed when it is lossless for every value of the source
# dtype; FP16 and BF16 are deliberately equal because neither contains the
# other (BF16 has the range, FP16 the mantissa).
_FLOAT_WIDTH = {torch.float16: 0, torch.bfloat16: 0, torch.float32: 1, torch.float64: 2}


def bias_narrows_losslessly(bias: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether ``bias`` has the same values after a cast to ``dtype``.

    Used for kernels that add the bias after their own wide accumulation (VPTQ
    CUDA sums in FP32, or FP64 for BF16) and therefore only restrict the bias
    storage dtype, not its arithmetic. A value FP16 cannot hold, such as
    ``-65536``, is rejected so the caller keeps the FP32 epilogue.

    The comparison is computed in FP64, so it also rejects NaN (``torch.equal``
    never reports NaN as equal) and preserves the sign of zero.
    """

    if bias.dtype == dtype:
        return True
    # A device equality check synchronizes and cannot run in a CUDA graph;
    # Dynamo also cannot trace its data-dependent Python boolean. Choose the
    # safe wide epilogue in either mode. The graph still reads the live bias
    # tensor on every replay, including writes made through `.data`.
    if dynamo_is_compiling():
        return False
    if bias.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return False
    return torch.equal(bias.to(dtype=dtype).to(torch.float64), bias.to(torch.float64))


def needs_wide_bias_epilogue(bias: torch.Tensor | None, activation_dtype: torch.dtype) -> bool:
    """Whether a stored bias must be added after a wide reduction.

    A narrower bias can be widened losslessly inside the GEMM; only a wider
    (or incomparable) one must stay out of the low-precision operands.
    """

    return (
        bias is not None
        and activation_dtype in (torch.float16, torch.bfloat16, torch.float32)
        and bias.dtype != activation_dtype
        and _FLOAT_WIDTH.get(bias.dtype, 3) >= _FLOAT_WIDTH.get(activation_dtype, 3)
    )


def linear_needs_wide_bias(x: torch.Tensor, bias: torch.Tensor | None) -> bool:
    """Whether the stored bias must stay wide through the reduction epilogue."""

    return needs_wide_bias_epilogue(bias, x.dtype)


def scales_narrowed_by(
    stored_dtype: torch.dtype | None, activation_dtype: torch.dtype
) -> bool:
    """Whether decoding at ``activation_dtype`` narrows the stored scales.

    Decoders that build a temporary weight in the activation dtype round each
    stored scale first. Only a strictly wider stored dtype is a narrowing risk
    here: FP16 and BF16 are incomparable widths, and a range difference between
    them is already covered by the callers' range gate.

    The answer is dtype-only, so a compiled graph or a CUDA-graph capture can
    read it as a Python constant.
    """

    if stored_dtype is None:
        return False
    return _FLOAT_WIDTH.get(stored_dtype, 3) > _FLOAT_WIDTH.get(activation_dtype, 3)


def promote_bias(x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor | None:
    """Promote a narrower stored bias to the activation dtype, never narrow one.

    ``F.linear`` requires the bias and the operands to share a dtype. A bias
    stored in a dtype narrower than the activation (for example an FP16 buffer
    with an FP32 activation) is widened losslessly, which is safe. A bias in a
    wider or incomparable dtype is returned unchanged so the caller can add it
    after the reduction instead of rounding its value first.
    """

    if bias is None or bias.dtype == x.dtype:
        return bias
    if _FLOAT_WIDTH.get(bias.dtype, 3) < _FLOAT_WIDTH.get(x.dtype, 3):
        return bias.to(dtype=x.dtype)
    return bias


def _fuse_bias_epilogue(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    """Whether a low-precision separate bias add must move into the GEMM.

    On CPU and HIP, ``F.linear`` may use matmul plus add for non-contiguous
    batched inputs, so a product outside the activation dtype's finite range
    becomes ``inf`` before a cancelling bias is added. A fused ``addmm`` keeps
    the reduction and the bias in one epilogue without an FP32 output
    allocation or an expanded weight copy. Only a 1-D bias, or one already
    matching the output shape, can be expressed by the flattened 2-D input; an
    active autocast context narrows the operands and keeps the original
    expression, where type promotion applies.
    """

    if bias is None or bias.dtype != x.dtype or weight.dtype != x.dtype:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16):
        return False
    if x.device.type != "cpu" and not (IS_ROCM and x.device.type == "cuda"):
        return False
    if bias.device != x.device or autocast_active(x.device.type):
        return False
    return bias.dim() == 1 or bias.shape == x.shape[:-1] + (weight.shape[0],)


def _fused_addmm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    shape = x.shape[:-1] + (weight.shape[0],)
    flat_bias = bias if bias.dim() == 1 else bias.reshape(-1, weight.shape[0])
    return _reshape_reduced_owned(
        torch.addmm(flat_bias, x.reshape(-1, x.shape[-1]), weight.t()), x, bias, shape
    )


def linear_fp32_reduce(x, weight, bias=None):
    if linear_needs_wide_bias(x, bias) or (
        bias is not None
        and _FLOAT_WIDTH.get(bias.dtype, 3) > _FLOAT_WIDTH.get(x.dtype, 3)
    ):
        # A bias that cannot be represented in the activation dtype must be
        # added after the product in a wide accumulator, never narrowed first.
        return linear_wide_bias(x, weight, bias)
    bias = promote_bias(x, bias)
    if _wants_fp32_reduce(x):
        shape = x.shape[:-1] + (weight.shape[0],)
        if _needs_wide_autograd(x, weight, bias):
            # The Function returns the 2-D product; reshape outside it so the
            # output is never a view of a custom Function (#4974).
            return _reshape_reduced(_CudaWideMatmul.apply(x, weight.t(), bias), shape)
        output = torch.mm(x.reshape(-1, x.shape[-1]), weight.t(), out_dtype=torch.float32)
        if bias is not None:
            # A bias with more than one dimension broadcasts against the
            # original output shape, not the flattened 2-D product.
            output = output.reshape(shape) + fp32_bias_operand(bias)
        return _reshape_reduced(output.to(x.dtype), shape)
    if _fuse_bias_epilogue(x, weight, bias):
        # CPU/HIP may round or overflow the product before a separate bias
        # addition; keep both in a single epilogue.
        return _fused_addmm(x, weight, bias)
    return torch.nn.functional.linear(x, weight, bias)


def codebook_rounding_dtype(
    activation_dtype: torch.dtype, codebook_dtype: torch.dtype
) -> torch.dtype:
    """Dtype a wide codebook reconstruction should be rounded to for a matmul.

    A decoder sums its codebooks in FP32 and rounds once. The historical target
    was the codebook storage dtype, and that stays bitwise identical whenever
    the activation dtype can hold every value the codebook dtype can (a
    matching dtype, or an FP32/FP64 activation over an FP16 checkpoint).

    When the activation dtype has a wider range but a coarser mantissa -- BF16
    activations over an FP16 checkpoint -- rounding to the codebook dtype can
    turn a finite sum into ``inf`` even though the activation dtype represents
    it exactly. Round once to the activation dtype there instead (#5609).
    """

    if (
        not activation_dtype.is_floating_point
        or not codebook_dtype.is_floating_point
        or activation_dtype == codebook_dtype
    ):
        return codebook_dtype
    activation = torch.finfo(activation_dtype)
    codebook = torch.finfo(codebook_dtype)
    if activation.max >= codebook.max and activation.eps <= codebook.eps:
        return codebook_dtype
    if activation.max > codebook.max:
        return activation_dtype
    return codebook_dtype


def scaled_accumulation(
    accum: torch.Tensor, s1: torch.Tensor, s_channel: torch.Tensor
) -> torch.Tensor:
    """Apply two broadcast scales without letting an intermediate overflow.

    ``accum`` is an INT8 reduction widened to FP32, so every nonzero element
    is an integer of magnitude at least one.  The historical expression
    ``(accum * s1) * s_channel`` is kept bitwise unchanged for every element
    whose intermediate stays finite; only elements that overflowed are
    recomputed with the other association.

    The fallback is sufficient rather than merely different: when
    ``(accum * s1) * s_channel`` is non-finite because a factor overflowed,
    the reversed product ``(accum * s_channel) * s1`` has a first intermediate
    of ``|accum * s1 * s_channel| / |s1|``, which is below the FP32 maximum
    whenever the true product is.  If the reversed association overflows too,
    then both ``|accum * s1|`` and ``|accum * s_channel|`` exceed the FP32
    maximum, so the exact product exceeds ``max**2 / |accum|`` with
    ``|accum| >= 1`` and is genuinely unrepresentable in FP32.  Returning the
    ``inf`` of the fallback is then the correctly rounded result.

    Reversing unconditionally would change rounding in the ordinary range
    (and can overflow where the historical order cannot), so the choice is
    made per element on the device: no host reduction and no graph break.
    """
    scaled = accum * s1
    scaled = scaled * s_channel
    # A non-finite result here can only come from a factor overflow: the INT8
    # reduction is exact in FP32 and both scales are positive.
    alternate = accum * s_channel
    alternate = alternate * s1
    return torch.where(torch.isfinite(scaled), scaled, alternate)


def repair_nonfinite_linear_output(
    output: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Recompute non-finite entries of a linear output from FP64 operands.

    A finite dot product can exceed the FP32 range and only return to range
    after the stored bias cancels it (for example BF16 activations near
    ``2**120`` with a matching negative bias). Only rows containing a
    non-finite entry are recomputed, and only when the operands themselves are
    finite, so a genuinely non-finite input keeps the original result.

    ``x`` is ``[..., K]``, ``weight`` is ``[K, N]`` and ``bias`` is optional.
    The repaired entries are rounded once from FP64 to ``output.dtype``.
    """

    finite = torch.isfinite(output)
    if bool(finite.all()):
        return output
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(weight).all()):
        return output
    if bias is not None and not bool(torch.isfinite(bias).all()):
        return output
    flat_output = output.reshape(-1, output.shape[-1])
    flat_x = x.reshape(-1, x.shape[-1])
    bad = ~torch.isfinite(flat_output)
    rows = bad.any(dim=1)
    if not bool(rows.any()):
        return output
    reference = flat_x[rows].double() @ weight.double()
    if bias is not None:
        reference = reference + bias.to(device=reference.device, dtype=torch.float64)
    repaired = flat_output.clone()
    repaired[rows] = torch.where(
        bad[rows], reference.to(flat_output.dtype), flat_output[rows]
    )
    return repaired.reshape(output.shape)
