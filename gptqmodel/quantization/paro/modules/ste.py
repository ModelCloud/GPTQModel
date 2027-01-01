# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Paro STE with Torch reductions to preserve gradient summation order."""

import ctypes
import functools
from pathlib import Path

import torch

from gptqmodel.utils.kernel import get_kernel_config


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[4] / "gptqmodel_ext/paro/ste.cu"
_TYPES = (ctypes.c_void_p,) * 8 + (ctypes.c_longlong,) * 2 + (ctypes.c_float,) * 2
_CHUNK_ELEMS = 2 * 1024 * 1024
_CUDA_CHUNK_ELEMS = 4 * 1024 * 1024


@functools.cache
def _kernel(device, affine, phase, group, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_paro_ste", [
        f"-arch=sm_{major}{minor}", f"-DAFFINE={int(affine)}", f"-DPHASE={phase}", f"-DGROUP={group}", f"-DVEC={vec}",
    ])


def _launch(phase, weight, scale, zero, out, size, qmin, qmax, saved_scale=None, saved_zero=None, grad=None, partial=None):
    count = weight.numel()
    if not count:
        return
    tensors = (weight, scale, zero, out, saved_scale, saved_zero, grad, partial)
    args = tuple(t.data_ptr() if t is not None else 0 for t in tensors) + (count, size, float(qmin), float(qmax))
    with torch.cuda.device(weight.device):
        # A fresh autograd worker can have the correct ordinal but no CUDA
        # context yet. Bind the runtime primary context before raw driver calls.
        if not int(_check(driver.cuCtxGetCurrent())):
            from cuda.bindings import runtime

            _check(runtime.cudaSetDevice(weight.device.index))
        group = size if size in (16, 32, 64, 128, 256) else "size"
        vec = 4 if phase < 2 and size % 4 == 0 and not args[0] % 16 else 1
        _, kernel = _kernel(weight.device, zero is not None, phase, group, vec)
        stream = torch.cuda.current_stream(weight.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, (count // vec + 255) // 256, 1, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))


def _forward(ctx, weight, scale, zero, qmin, qmax, group_size):
    if scale.device != weight.device or (zero is not None and zero.device != weight.device):
        raise ValueError("Paro STE inputs must share a device")
    view = weight.reshape(-1, group_size).contiguous().resolve_neg()
    scale = scale.contiguous().resolve_neg()
    if zero is not None:
        zero = zero.contiguous().resolve_neg()
    out = torch.empty_like(view)
    if ctx is None:
        _launch(0, view, scale, zero, out, group_size, qmin, qmax)
    else:
        bounded = torch.empty_like(scale)
        rounded = torch.empty_like(zero) if zero is not None else None
        _launch(1, view, scale, zero, out, group_size, qmin, qmax, bounded, rounded)
        ctx.save_for_backward(view, bounded, rounded)
        ctx.group_size = group_size
        ctx.qmin = qmin
        ctx.qmax = qmax
    return out.reshape_as(weight)


def _chunked_backward(ctx, grad_output):
    """Recompute in bounded chunks, retaining Torch's two reduction orders."""
    weight, scale, zero = ctx.saved_tensors
    grad = grad_output.reshape_as(weight)
    grad_weight = torch.empty_like(weight)
    grad_scale = torch.empty_like(scale)
    step = max(1, _CHUNK_ELEMS // ctx.group_size)
    for start in range(0, weight.shape[0], step):
        rows = slice(start, start + step)
        bounded = scale[rows]
        upstream = grad[rows]
        scaled = weight[rows] / bounded
        neg_scaled_over_scale = torch.empty_like(scaled)
        torch.neg(scaled, out=neg_scaled_over_scale)
        torch.div(neg_scaled_over_scale, bounded, out=neg_scaled_over_scale)
        scaled.round_()
        if zero is not None:
            scaled.add_(zero[rows])
        scaled.clamp_(ctx.qmin, ctx.qmax)
        if zero is not None:
            scaled.sub_(zero[rows])
        torch.mul(upstream, scaled, out=scaled)
        mul = scaled.sum(dim=1, keepdim=True)
        del scaled
        grad_scaled = upstream * bounded
        torch.div(grad_scaled, bounded, out=grad_weight[rows])
        torch.mul(grad_scaled, neg_scaled_over_scale, out=grad_scaled)
        div = grad_scaled.sum(dim=1, keepdim=True)
        grad_scale[rows] = mul + div
    return grad_weight.reshape_as(grad_output), grad_scale


class _SymQuantDequantCudaSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, scale, qmin, qmax, group_size):
        return _forward(ctx, weight, scale, None, qmin, qmax, group_size)

    @staticmethod
    def backward(ctx, grad_output):
        return *_chunked_backward(ctx, grad_output), None, None, None


class _AffineQuantDequantHybridSTE(torch.autograd.Function):
    forward = staticmethod(_forward)

    @staticmethod
    def backward(ctx, grad_output):
        gw, gs = _chunked_backward(ctx, grad_output)
        return gw, gs, torch.zeros_like(gs), None, None, None


class _AffineQuantDequantCudaSTE(torch.autograd.Function):
    forward = staticmethod(_forward)

    @staticmethod
    def backward(ctx, grad_output):
        weight, scale, zero = ctx.saved_tensors
        grad = grad_output.reshape_as(weight).resolve_neg()
        gw = torch.empty_like(weight)
        rows = weight.shape[0]
        gs = torch.empty_like(scale)
        if rows:
            step = max(1, _CUDA_CHUNK_ELEMS // ctx.group_size)
            partial = torch.empty(
                (min(step, rows), ctx.group_size),
                dtype=weight.dtype,
                device=weight.device,
            )
            for start in range(0, rows, step):
                stop = min(start + step, rows)
                chunk_rows = slice(start, stop)
                count = stop - start
                partial_chunk = partial[:count]
                grad_chunk = grad[chunk_rows].contiguous()
                zero_chunk = None if zero is None else zero[chunk_rows]
                args = (
                    weight[chunk_rows],
                    scale[chunk_rows],
                    zero_chunk,
                    gw[chunk_rows],
                    ctx.group_size,
                    ctx.qmin,
                    ctx.qmax,
                )
                _launch(2, *args, grad=grad_chunk, partial=partial_chunk)
                mul = partial_chunk.sum(dim=1, keepdim=True)
                _launch(3, *args, grad=grad_chunk, partial=partial_chunk)
                gs[chunk_rows] = mul + partial_chunk.sum(dim=1, keepdim=True)
        else:
            gs.zero_()
        return gw.reshape_as(grad_output), gs, torch.zeros_like(gs), None, None, None


def _available():
    return driver is not None and torch.version.hip is None and torch.cuda.is_available()


def sym_quant_dequant_ste_available():
    return _available() and get_kernel_config().paro_sym_ste_cuda


def affine_quant_dequant_ste_available():
    return _available() and get_kernel_config().paro_affine_ste_cuda


def sym_quant_dequant_ste_forward(weight, scale, *, qmin, qmax, group_size):
    if sym_quant_dequant_ste_available():
        return _forward(None, weight, scale, None, qmin, qmax, group_size)


def affine_quant_dequant_ste_forward(weight, scale, zero_point_float, *, qmin, qmax, group_size):
    if affine_quant_dequant_ste_available():
        return _forward(None, weight, scale, zero_point_float, qmin, qmax, group_size)


def sym_quant_dequant_ste(weight, scale, *, qmin, qmax, group_size):
    if sym_quant_dequant_ste_available():
        return _SymQuantDequantCudaSTE.apply(weight, scale, qmin, qmax, group_size)


def affine_quant_dequant_ste(weight, scale, zero_point_float, *, qmin, qmax, group_size):
    if affine_quant_dequant_ste_available():
        node = _AffineQuantDequantCudaSTE if get_kernel_config().paro_affine_ste_cuda_backward else _AffineQuantDequantHybridSTE
        return node.apply(weight, scale, zero_point_float, qmin, qmax, group_size)
