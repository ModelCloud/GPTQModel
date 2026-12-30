# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA CUDA backend for NF28 (lossless fp32) and NF57 (lossless fp64).

This module is a thin CUDA-specific facade over :mod:`gptqmodel_nfx.device`,
which owns the shared ``NfxDeviceLinear`` wrapper.  It adds the decode entry
points and an optional decode-to-dense + cuBLAS path for large batches, and it
fails clearly on a ROCm build instead of silently running the HIP kernels.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from . import _ext
from .device import NfxDeviceLinear


# Output columns per exact-digit product at measured (M, K, N).
_ADA_DIGIT_WIDTHS = {
    (64, 8192, 4096): 64,
    (64, 8192, 8192): 256,
    (128, 4096, 8192): 128,
    (128, 8192, 4096): 64,
    (128, 8192, 8192): 128,
    (256, 8192, 4096): 64,
}


def is_cuda() -> bool:
    """Whether this build runs the NVIDIA CUDA kernels (not ROCm)."""

    return torch.cuda.is_available() and torch.version.hip is None


def available() -> bool:
    """Whether the CUDA NFX kernels can be built and loaded on this host."""

    return is_cuda() and _ext.available()


def _require_cuda() -> None:
    if torch.version.hip is not None:
        raise RuntimeError(
            "gptqmodel_nfx.cuda is the NVIDIA CUDA backend, but this build is "
            "ROCm/HIP; use gptqmodel_nfx.hip instead"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("gptqmodel_nfx.cuda requires a visible CUDA device")


def _module():
    _require_cuda()
    return _ext.load()


def decode_fp32(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    n: int,
    k: int,
    *,
    threads: int = 256,
) -> torch.Tensor:
    """Decode an NF28 matrix to its exact ``float32`` values on the device."""

    return _module().decode28(packed, escapes, exp_base, n, k, threads)


def decode_bits(
    packed: torch.Tensor,
    escapes: torch.Tensor,
    exp_base: int,
    n: int,
    k: int,
    *,
    threads: int = 256,
) -> torch.Tensor:
    """Decode an NF57 matrix to its exact 64-bit patterns (``int64``)."""

    return _module().decode57_bits(packed, escapes, exp_base, n, k, threads)


@lru_cache(maxsize=32)
def _panel_stream(caller: torch.cuda.Stream) -> torch.cuda.Stream:
    # Concurrent callers (including graph capture) need independent work streams.
    return torch.cuda.Stream(device=caller.device)


class NfxCudaLinear(NfxDeviceLinear):
    """NF28/NF57 linear layer on an NVIDIA GPU.

    ``fast=True`` decodes the weight to a dense tensor and runs cuBLAS when the
    batch is at least ``fast_min_rows`` rows; otherwise it uses the fused tiled
    GEMV.  The dense copy is per-call and never cached.
    With ``fp64_mode="auto"``, Ada NF57 prefill uses bounded decoded panels.
    Selected shapes with eligible inputs use exact INT8 residue or digit
    products. CUDA 13.4+ can also use dynamic fixed-point cuBLAS for widths
    in {4096, 8192} at M>=256 or M=64 with bias. Select ``"native"`` for
    native FP64 or ``"fixedpoint"`` to allow dynamic emulation on other shapes.
    Floating-point reduction order can differ.
    """

    load_kernel = staticmethod(_module)

    def __init__(self, *args, fp64_mode: str = "auto", **kwargs):
        super().__init__(*args, **kwargs)
        if fp64_mode not in ("auto", "native", "fixedpoint"):
            raise ValueError("fp64_mode must be 'auto', 'native' or 'fixedpoint'")
        self.fp64_mode = fp64_mode

    def _prefill(self, x: torch.Tensor) -> torch.Tensor:
        if self.dtype == torch.float64:
            from ._cuda_fixedpoint import linear
            from ._fp64_panels import packed_linear

            m, k = x.shape
            n = self.out_features
            fixedpoint = self.fp64_mode == "fixedpoint" or (
                self.fp64_mode == "auto"
                and k in (4096, 8192) and n in (4096, 8192)
                and (m >= 256 or (m == 64 and self.bias is not None))
                and torch.cuda.get_device_capability(x.device) == (8, 9)
            )
            with torch.cuda.device(x.device):
                width = _ADA_DIGIT_WIDTHS.get((m, k, n), 0)
                residue = k == 4096 and (
                    (n == 4096 and m in (64, 128, 256, 512, 1024)) or (n == 8192 and m == 64)
                )
                integer_products = (
                    (residue or width > 0)
                    and self.fp64_mode == "auto"
                    and not torch.compiler.is_compiling()
                    and torch.cuda.get_device_capability(x.device) == (8, 9)
                    and not torch.cuda.is_current_stream_capturing()
                    and not torch._C._are_functorch_transforms_active()
                    and torch.autograd.forward_ad.unpack_dual(x).tangent is None
                    and (self.bias is None or torch.autograd.forward_ad.unpack_dual(self.bias).tangent is None)
                    and not (torch.is_grad_enabled() and (
                        x.requires_grad or (self.bias is not None and self.bias.requires_grad)
                    ))
                )
                if integer_products:
                    try:
                        from . import _nf57_cuda  # noqa: F401
                    except ImportError:
                        integer_products = False
                if residue and integer_products:
                    from ._nf57_residues import residue_linear

                    result = residue_linear(self, x)
                    if result is not None:
                        return result
                if k * n >= 2**21:
                    # Keep the decoded panel within the actual saving from
                    # packing, including any escaped rows. Leave allocator
                    # headroom by rounding down to a whole 2 MiB segment.
                    saved = k * n * 8 - self.packed.nbytes - self.escapes.nbytes
                    budget = max(0, saved - 2**20) // (2**21) * (2**21)
                    rows = max(4, min(896, budget // (8 * k) // 4 * 4))
                    if k == n == 4096 and m == 256 and fixedpoint:
                        # A 10 MiB panel uses a dedicated CUDA allocator segment
                        # and avoids cuBLAS's slower kernel for 384 output rows.
                        rows = min(rows, 320)
                    if n == 8192 and m == 64:
                        rows = min(rows, 768)
                    if width and integer_products:
                        batch = min(m, 128)
                        digits = 12 * (batch + width) * k
                        product = 4 * 12 * 12 * batch * width
                        scratch = digits + max(8 * width * k, product) + 4 * 2**20
                        if saved >= scratch:
                            from ._cuda_fixedpoint import digit_linear

                            result = digit_linear(self, x, width=width, batch=batch)
                            if result is not None:
                                return result
                            # Reuse the decoded panel's segment after rejection.
                            rows = min(rows, width)
                    return packed_linear(
                        x, self.packed, self.escapes, self.exp_base, self.bias,
                        self.load_kernel().decode57_bits, linear if fixedpoint else None,
                        panel_rows=rows,
                    )
                return linear(x, self.decode(), self.bias, fixedpoint=fixedpoint)
        if self.dtype == torch.float32 and self.fp32_mode == "auto":
            return super()._prefill(x)
        # Panel sizes measured on Ada at the 4096-wide prefill shapes.
        if (
            self.dtype != torch.float32
            or self.in_features != 4096
            or self.out_features != 4096
            or x.shape[0] not in (64, 256)
            or torch.cuda.get_device_capability(x.device) != (8, 9)
            or (torch.is_grad_enabled() and (x.requires_grad or (self.bias is not None and self.bias.requires_grad)))
        ):
            return super()._prefill(x)

        if self.bias is None:
            rows = 2048 if x.shape[0] == 64 else 1024
            decode = self.load_kernel().decode28
            outputs = []
            for panel in self.packed.split(rows):
                weight = decode(panel, self.escapes, self.exp_base, rows, self.in_features)
                outputs.append(torch.nn.functional.linear(x, weight))
                del weight
            return torch.cat(outputs, dim=1)

        rows = 1024 if x.shape[0] == 64 else 512
        current = torch.cuda.current_stream(x.device)
        side = _panel_stream(current)
        decode = self.load_kernel().decode28
        outputs = []
        side.wait_stream(current)
        try:
            for i, (packed, bias) in enumerate(zip(self.packed.split(rows), self.bias.split(rows))):
                with torch.cuda.stream(side if i % 2 == 0 else current):
                    weight = decode(packed, self.escapes, self.exp_base, rows, self.in_features)
                    outputs.append(torch.nn.functional.linear(x, weight, bias))
                    del weight
        finally:
            current.wait_stream(side)
        try:
            return torch.cat(outputs, dim=1)
        finally:
            # The side stream owns half the allocations read by cat.
            side.wait_stream(current)


__all__ = [
    "NfxCudaLinear",
    "available",
    "decode_bits",
    "decode_fp32",
    "is_cuda",
]
