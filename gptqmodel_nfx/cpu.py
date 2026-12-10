# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 (FP32) and NF57 (FP64) inference on x86-64 CPUs.

The kernels live in ``gptqmodel_ext/nfx/nfx_cpu.cpp`` and are JIT-compiled with
``torch.utils.cpp_extension.load``.  AVX-512 is selected at runtime with
``__builtin_cpu_supports``; hosts without it (or with ``force_scalar=True``) run the portable scalar path.  The build itself always succeeds without
AVX-512 because the intrinsic bodies carry explicit target attributes.

NF28 decodes to exact float32 and runs an fp32 FMA linear; NF57 decodes to its
exact 64-bit patterns and runs a native double-precision linear.
"""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path

import torch

from .device import NativeLinear, pack_native_weight


_DEFAULT_MTILE = 16
_lock = threading.Lock()
_module = None
_error: str | None = None


def source_root() -> Path:
    """Directory holding ``nfx_cpu.cpp`` and ``nfx_format.h``."""

    package = Path(__file__).resolve().parent
    for root in (package / "csrc", package.parent / "gptqmodel_ext" / "nfx"):
        if (root / "nfx_cpu.cpp").is_file() and (root / "nfx_format.h").is_file():
            return root
    raise ImportError(
        "gptqmodel_nfx: CPU kernel sources are missing; reinstall GPTQModel "
        "or use a source checkout"
    )


def _toolchain_reason() -> str | None:
    """Return why a CPU build cannot run here, or ``None`` when it can."""

    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        return "no C++ compiler is on PATH"
    return None


def available() -> bool:
    """Whether the CPU extension can be built and loaded on this host."""

    return _toolchain_reason() is None


def last_error() -> str | None:
    return _error


def _build(name: str, openmp: bool):
    from torch.utils.cpp_extension import load as _load

    root = source_root()
    cflags = ["-O3"]
    ldflags: list[str] = []
    if openmp:
        cflags.append("-fopenmp")
        ldflags.append("-fopenmp")
    return _load(
        name=name,
        sources=[str(root / "nfx_cpu.cpp")],
        extra_include_paths=[str(root)],
        extra_cflags=cflags,
        extra_ldflags=ldflags,
        verbose=False,
    )


def load():
    """Build (once per process) and return the compiled extension module."""

    global _module, _error
    if _module is not None:
        return _module
    with _lock:
        if _module is not None:
            return _module
        reason = _toolchain_reason()
        if reason is not None:
            _error = reason
            raise RuntimeError(f"gptqmodel_nfx: CPU kernels unavailable: {reason}")
        try:
            _module = _build("gptqmodel_nfx_cpu", openmp=True)
        except Exception:
            # A toolchain without libgomp still gets the serial path.
            try:
                _module = _build("gptqmodel_nfx_cpu_noomp", openmp=False)
            except Exception as exc:  # noqa: BLE001 - surface the compiler message
                _error = str(exc)
                raise
        return _module


class NfxCpuLinear(NativeLinear):
    """Linear layer backed by an NF28 or NF57 packed weight on the CPU."""

    def __init__(
        self,
        packed: torch.Tensor,
        escapes: torch.Tensor,
        exp_base: int,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        bias: torch.Tensor | None = None,
        mtile: int = _DEFAULT_MTILE,
        *,
        force_scalar: bool = False,
    ) -> None:
        super().__init__(packed, escapes, exp_base, in_features, out_features, dtype, bias, mtile)
        if packed.device.type != "cpu":
            raise ValueError("CPU layers require CPU packed buffers")
        self.force_scalar = force_scalar

    @classmethod
    def from_weight(
        cls, weight: torch.Tensor, bias: torch.Tensor | None = None, *,
        mtile: int = _DEFAULT_MTILE, force_scalar: bool = False,
    ) -> "NfxCpuLinear":
        """Encode a dense 2-D weight on the CPU."""

        if weight.dim() != 2:
            raise ValueError(f"NfxCpuLinear expects a 2-D weight, got {tuple(weight.shape)}")
        if weight.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"NFX covers float32 and float64, got {weight.dtype}")
        packed, escapes, exp_base = pack_native_weight(weight, "cpu")
        return cls(
            packed,
            escapes,
            exp_base,
            weight.shape[1],
            weight.shape[0],
            weight.dtype,
            None if bias is None else bias.detach().cpu().contiguous(),
            mtile,
            force_scalar=force_scalar,
        )

    def decode(self) -> torch.Tensor:
        """Reconstruct the exact dense weight on the CPU."""

        mod = load()
        args = (self.packed, self.escapes, self.exp_base, self.out_features, self.in_features, self.force_scalar)
        if self.dtype == torch.float32:
            return mod.decode28(*args)
        return mod.decode57_bits(*args).view(torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mod = load()
        if x.dtype != self.dtype:
            raise TypeError(f"expected {self.dtype} activations, got {x.dtype}")
        if x.device.type != "cpu" or x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("expected CPU activations with final dimension equal to in_features")
        shape = (*x.shape[:-1], self.out_features)
        x = x.reshape(-1, self.in_features).contiguous()
        full_precision = self.dtype == torch.float64 or torch.get_float32_matmul_precision() == "highest"
        prefill = x.shape[0] >= 64 and full_precision and not self.force_scalar
        bias = self.bias
        if prefill:
            needs_grad = torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad))
            if needs_grad or not mod.has_vbmi():
                with torch.autocast("cpu", enabled=False):
                    return torch.nn.functional.linear(x, self.decode(), bias).reshape(shape)
            if bias is not None:
                bias = bias.contiguous()
        if bias is None:
            bias = x.new_zeros(self.out_features)
        kernel = mod.linear28 if self.dtype == torch.float32 else mod.linear57
        result = kernel(x, self.packed, self.escapes, self.exp_base, bias, self.mtile, self.force_scalar, prefill)
        return result.reshape(shape)


__all__ = ["NfxCpuLinear", "available", "last_error", "load", "source_root"]
