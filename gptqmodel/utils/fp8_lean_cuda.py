# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CUDA range guards for the BF16 FP8 lean W8A16 path.

The lean row/tensor epilogue computes ``x @ codes.T`` in FP32 and applies the
weight scale to the result. A BF16 activation row can make that unscaled
reduction overflow FP32 before the scale brings it back into range. Splitting
every row into large and small operands prevents the overflow but doubles the
GEMM row count for ordinary inputs.

The prescale kernel shifts high-magnitude rows before one GEMM. The epilogue
restores their magnitude in FP64 before applying scale and bias. It sums small
terms separately when a shift could discard them, recomputes nonfinite dots
from the original operands, and widens scale arithmetic near bias cancellation.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path
from typing import Optional

import torch

from .fp8_prescale import supported as prescale_supported


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/fp8/epilogue.cu"
_TYPES = (ctypes.c_void_p,) * 7 + (ctypes.c_longlong, ctypes.c_int) + (ctypes.c_longlong,) * 8 + (ctypes.c_float,)


@functools.cache
def _kernel(device, bias, inverse, decode):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_fp8_lean_epilogue", [
        f"-arch=sm_{major}{minor}", f"-DBIAS={int(bias)}", f"-DINVERSE={int(inverse)}", f"-DDECODE={int(decode)}",
    ])


def fp8_lean_epilogue_supported(device: torch.device, in_features: int) -> bool:
    """Whether the BF16 lean epilogue/repair kernel may launch on *device*."""

    return prescale_supported(device) and 0 < in_features <= 32768


def fp8_lean_epilogue(
    product: torch.Tensor,
    x: torch.Tensor,
    codes: torch.Tensor,
    scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    restore: torch.Tensor,
    *,
    inverse: bool,
    min_activation: float,
) -> torch.Tensor:
    """Apply the lean scale/bias epilogue, repairing exceptional values in FP64.

    ``product`` is the FP32 GEMM result using the prescaled activation rows.
    Restore the row magnitude in FP64 before scaling any shifted row or
    adding its bias. Sum the withheld terms of mixed-range rows separately
    and recompute nonfinite elements from the original operands. ``scale``
    and ``bias`` must be FP32 on ``x.device``.
    """

    rows, in_features = x.shape
    if not fp8_lean_epilogue_supported(x.device, in_features):
        raise RuntimeError("Unsupported device or input width for the FP8 lean CUDA epilogue.")
    out_features = codes.shape[0]
    if product.shape != (rows, out_features):
        raise ValueError("The FP8 lean product must match (rows, out_features).")
    if x.dtype != torch.bfloat16 or codes.dtype != torch.bfloat16:
        raise ValueError("The FP8 lean epilogue expects BF16 activation and code operands.")
    if product.dtype != torch.float32 or product.device != x.device:
        raise ValueError("The FP8 lean product must be FP32 on the activation device.")
    if codes.device != x.device or scale.device != x.device:
        raise ValueError("The FP8 lean epilogue operands must share the activation device.")
    if scale.dtype != torch.float32:
        raise ValueError("The FP8 lean scale must be FP32.")
    if bias is not None and (bias.device != x.device or bias.dtype != torch.float32):
        raise ValueError("The FP8 lean bias must be FP32 on the activation device.")
    if (
        restore.shape != (rows,)
        or restore.dtype != torch.float32
        or restore.device != x.device
        or not restore.is_contiguous()
    ):
        raise ValueError("The FP8 lean row restore factors must be contiguous FP32 on the activation device.")
    if codes.shape != (out_features, in_features):
        raise ValueError("The FP8 lean codes must match (out_features, in_features).")
    if scale.dim() > 1 or (
        scale.dim() == 1 and scale.shape[0] not in (1, out_features)
    ):
        raise ValueError("The FP8 lean scale must be scalar or per output feature.")
    if bias is not None and (
        bias.dim() > 1 or (bias.dim() == 1 and bias.shape[0] not in (1, out_features))
    ):
        raise ValueError("The FP8 lean bias must be scalar or per output feature.")

    has_bias = bias is not None
    bias_arg = bias if has_bias else scale
    # A one-element view broadcasts like a scalar even if its stride is nonzero.
    scale_stride = scale.stride(0) if scale.dim() == 1 and scale.shape[0] != 1 else 0
    bias_stride = bias.stride(0) if has_bias and bias.dim() == 1 and bias.shape[0] != 1 else 0

    out = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    if rows == 0 or out_features == 0:
        return out

    args = (
        out.data_ptr(), product.data_ptr(), x.data_ptr(), codes.data_ptr(),
        scale.data_ptr(), bias_arg.data_ptr(), restore.data_ptr(), out_features, in_features,
        *product.stride(), *x.stride(), *codes.stride(), scale_stride, bias_stride, min_activation,
    )
    with torch.cuda.device(x.device):
        _, kernel = _kernel(x.device, has_bias, inverse, rows <= 16)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        threads = 64 if rows <= 16 else 256
        blocks = (out_features + threads - 1) // threads
        _check(driver.cuLaunchKernel(kernel, rows, blocks, 1, threads, 1, 1, 0, stream, (args, _TYPES), 0))
    return out
