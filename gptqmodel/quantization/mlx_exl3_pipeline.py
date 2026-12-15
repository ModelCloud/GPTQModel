# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Reference MLX EXL3 encoder used by direct tests and benchmarks.

Not imported by the quantization pipeline: EXL3 quantization through
``GPTQModel.quantize()`` requires CUDA or HIP. See ``docs/mlx-runtime.md`` for
the checkpoint-reproducibility reason it is not wired for Apple silicon.
"""

import math
import platform
import sys
from functools import lru_cache

import torch

from ..utils.mlx_runtime import to_mx as _to_mx
from ..utils.quant_metrics import relative_error_from_energies
from .mlx_exl3 import exl3_pack_trellis_mlx
from .mlx_exl3_fallback import exl3_fallback_quantize_mlx
from .mlx_exl3_gss import exl3_global_scale_search_mlx
from .mlx_exl3_hadamard import exl3_hadamard_128_mlx
from .mlx_exl3_hessian import exl3_finalize_hessian_mlx
from .mlx_exl3_ldlq import exl3_ldlq_quantize_mlx
from .mlx_exl3_regularize import exl3_regularize_transforms_mlx


_EXL3_MCG_MARKER = 0xCBAC1FED
_EXL3_MUL1_MARKER = 0x83DCD12D


@lru_cache(maxsize=1)
def exl3_mlx_quantization_available() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _mlx_array_to_torch(value, device: torch.device) -> torch.Tensor:
    from gptqmodel_torch.linalg._bridge import move_to_torch

    return move_to_torch(value, device=device).contiguous()


def exl3_quantize_weight_mlx_to_torch(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    sample_count: int,
    bits: int,
    codebook: str,
    force_output_scales,
    sigma_reg: float,
    seed: int,
):
    """Bridge Torch processor tensors through the native MLX EXL3 pipeline."""

    from gptqmodel_nfx._mlx_bridge import to_mx

    if weight.device.type == "mps":
        torch.mps.synchronize()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    input_signs = (
        (torch.randn(weight.shape[0], generator=generator).sign() + 1e-5)
        .sign()
        .float()
    )
    generator.manual_seed(seed + 1)
    output_signs = (
        (torch.randn(weight.shape[1], generator=generator).sign() + 1e-5)
        .sign()
        .float()
    )
    # Keep the converted operands alive until the outputs have been copied
    # back: an MLX view over an MPS tensor must outlive its in-flight GPU work.
    weight_mx = _to_mx(weight)
    hessian_mx = _to_mx(hessian)
    input_signs_mx = to_mx(input_signs[:, None])
    output_signs_mx = to_mx(output_signs[None, :])
    result = exl3_quantize_weight_mlx(
        weight_mx,
        hessian_mx,
        input_signs_mx,
        output_signs_mx,
        sample_count=sample_count,
        bits=bits,
        codebook=codebook,
        force_output_scales=force_output_scales,
        sigma_reg=sigma_reg,
    )
    reconstructed, proxy_error, trellis, suh, svh = (
        _mlx_array_to_torch(value, weight.device) for value in result[:5]
    )
    out_tensors = {"suh": suh, "svh": svh, "trellis": trellis}
    if codebook == "mcg":
        out_tensors["mcg"] = torch.tensor(
            _EXL3_MCG_MARKER, dtype=torch.uint32
        ).view(torch.int32)
    elif codebook == "mul1":
        out_tensors["mul1"] = torch.tensor(
            _EXL3_MUL1_MARKER, dtype=torch.uint32
        ).view(torch.int32)
    return reconstructed, float(proxy_error.item()), out_tensors


def _reconstruction_error(
    weight,
    quantized,
    hessian,
    *,
    fallback=False,
    chunk_columns=1024,
):
    """Return normalized reconstruction error for the active EXL3 path."""
    # MLX Metal accumulates in FP32. Use the CPU's FP64 arithmetic for
    # this diagnostic, reducing by output chunks to bound dense workspace.
    import numpy as np

    metric = None if fallback else np.asarray(hessian, dtype=np.float64)
    numerator = denominator = 0.0
    has_signal = False
    for start in range(0, weight.shape[1], chunk_columns):
        end = start + chunk_columns
        source = np.asarray(weight[:, start:end], dtype=np.float64)
        has_signal = has_signal or bool(np.any(source))
        error = source - np.asarray(quantized[:, start:end], dtype=np.float64)
        for matrix, is_reference in ((source, True), (error, False)):
            applied = matrix if fallback else metric @ matrix
            energy = float(np.einsum("ij,ij->", matrix, applied))
            if is_reference:
                denominator += energy
            else:
                numerator += energy
    if not all(math.isfinite(v) and v >= 0 for v in (numerator, denominator)):
        raise ValueError("EXL3 proxy energy is unreliable")
    if has_signal and denominator == 0:
        raise ValueError("EXL3 proxy has no measurable reference energy")
    return relative_error_from_energies(numerator, denominator)


def exl3_quantize_weight_mlx(
    weight,
    hessian,
    input_signs,
    output_signs,
    *,
    sample_count: int,
    bits: int,
    codebook: str = "3inst",
    force_output_scales=None,
    sigma_reg: float = 0.025,
    workspace_bytes: int = 256 << 20,
):
    """Run EXL3's calibrated quantization pipeline with native MLX kernels.

    The weight uses EXL3's ``(input_features, output_features)`` layout and all
    matrix inputs use float32. Returned values are the reconstructed weight,
    proxy error, packed trellis, FP16 input/output scales, fallback decision,
    selected global scale, and output-scale decision.
    """
    import mlx.core as mx

    weight = mx.array(weight)
    hessian = mx.array(hessian)
    input_signs = mx.array(input_signs)
    output_signs = mx.array(output_signs)
    if weight.ndim != 2 or any(dimension == 0 for dimension in weight.shape):
        raise ValueError("weight must be a nonempty rank-two array")
    if weight.dtype != mx.float32:
        raise ValueError("weight must have float32 dtype")
    rows, columns = weight.shape
    if rows % 128 or columns % 128:
        raise ValueError("EXL3 dimensions must be divisible by 128")
    if hessian.shape != (rows, rows) or hessian.dtype != mx.float32:
        raise ValueError("hessian must be a matching float32 square matrix")
    if input_signs.shape != (rows, 1) or input_signs.dtype != mx.float32:
        raise ValueError("input_signs must be float32 with shape (input_features, 1)")
    if output_signs.shape != (1, columns) or output_signs.dtype != mx.float32:
        raise ValueError("output_signs must be float32 with shape (1, output_features)")
    if codebook not in {"3inst", "mcg", "mul1"}:
        raise ValueError("codebook must be '3inst', 'mcg', or 'mul1'")
    if not isinstance(bits, int) or isinstance(bits, bool) or not 1 <= bits <= 8:
        raise ValueError("bits must be an integer between 1 and 8")
    if not isinstance(workspace_bytes, int) or workspace_bytes <= 0:
        raise ValueError("workspace_bytes must be a positive integer")

    if not isinstance(sample_count, int) or isinstance(sample_count, bool) or sample_count < 0:
        raise ValueError("sample_count must be a nonnegative integer")
    diagonal = mx.diag(hessian) / max(1, sample_count)
    raw_fallback = sample_count == 0 or float(mx.mean(diagonal).item()) < 1e-20
    apply_output_scales, regularized, input_scales, output_scales = (
        exl3_regularize_transforms_mlx(
            weight,
            input_signs,
            output_signs,
            force_output_scales=force_output_scales,
            hessian_diagonal=diagonal,
            fallback=raw_fallback,
        )
    )
    fallback, _, factor, _ = exl3_finalize_hessian_mlx(
        hessian, input_signs[:, 0], sample_count=sample_count,
        sigma_reg=sigma_reg, input_scales=input_scales,
    )
    global_scale, _ = exl3_global_scale_search_mlx(
        regularized,
        bits=bits,
        codebook=codebook,
        workspace_bytes=workspace_bytes,
    )
    regularized = regularized * global_scale
    input_scales = input_scales / global_scale
    mx.eval(regularized, input_scales)

    if fallback:
        quantized, encoded = exl3_fallback_quantize_mlx(
            regularized,
            bits=bits,
            codebook=codebook,
            workspace_bytes=workspace_bytes,
        )
    else:
        quantized, encoded = exl3_ldlq_quantize_mlx(
            regularized,
            factor,
            bits=bits,
            codebook=codebook,
            workspace_bytes=workspace_bytes,
        )
    reconstructed = exl3_hadamard_128_mlx(quantized, axis=0) * input_scales
    reconstructed = exl3_hadamard_128_mlx(reconstructed, axis=1) * output_scales
    proxy_error = mx.array(
        _reconstruction_error(weight, reconstructed, hessian, fallback=fallback),
        dtype=mx.float32,
    )
    trellis = exl3_pack_trellis_mlx(encoded, bits=bits)
    input_scales = mx.contiguous(input_scales.reshape(-1).astype(mx.float16))
    output_scales = mx.contiguous(output_scales.reshape(-1).astype(mx.float16))
    reconstructed = mx.contiguous(reconstructed)
    proxy_error = mx.contiguous(proxy_error)
    mx.eval(reconstructed, proxy_error, trellis, input_scales, output_scales)
    if not math.isfinite(float(proxy_error.item())):
        raise ValueError("EXL3 proxy error is nonfinite")
    return (
        reconstructed,
        proxy_error,
        trellis,
        input_scales,
        output_scales,
        fallback,
        global_scale,
        apply_output_scales,
    )


__all__ = [
    "exl3_mlx_quantization_available",
    "exl3_quantize_weight_mlx",
    "exl3_quantize_weight_mlx_to_torch",
]
