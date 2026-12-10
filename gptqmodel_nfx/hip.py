# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 (FP32) and NF57 (FP64) inference on AMD ROCm / RDNA4.

This is the wave64-tuned HIP sibling of :mod:`gptqmodel_nfx.device`.  It
compiles ``gptqmodel_ext/nfx/nfx_hip.cu`` with hipcc through
``torch.utils.cpp_extension.load`` and exposes the same call shape as the
portable CUDA/HIP module:

* :func:`decode_fp32` / :func:`decode_bits` reconstruct the exact weight;
* :class:`NfxHipLinear` is the layer wrapper.

NF57 supports native double (``fp64_mode="native"``) and the
two-limb / three-product double-double emulation from ``gptqmodel_nfx.mlx``
(``fp64_mode="dd"``). On gfx1201, auto uses guarded exact INT8 digit products
for measured batch sizes with projection widths of 4096 or 8192.
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import torch

from ._ext import _ExtensionLoader, hip_source_root
from .device import NfxDeviceLinear


_loader = _ExtensionLoader()

# RDNA4 has native fp64 at 1:16 rate; measured on the R9700 it is ~3x faster
# than the fp32-limb double-double path for every shape we benchmarked, so
# "auto" uses native double.  See scripts/bench_nfx_hip.py.
_DEFAULT_FP64_MODE = "native"
_MODES = {"auto": 0, "native": 1, "dd": 2}

# Measured gfx1201 prefill sizes keyed by (input width, output width).
_DIGIT_ROWS = {
    (4096, 4096): (64, 128, 256, 512, 1024),
    (8192, 4096): (64, 128, 256, 512, 1024),
    (4096, 8192): (64, 128, 256),
    (8192, 8192): (64, 128, 256, 512),
}

# RDNA defaults to wave32; wave64 needs the explicit compiler switch.  The
# kernel's NFX_WAVE macro must match the wavefront the compiler emits.
_WAVE = 64


def is_hip() -> bool:
    """Whether this interpreter was built against ROCm."""

    return torch.version.hip is not None


def source_root() -> Path:
    """Directory holding ``nfx_hip.cu`` and ``nfx_format.h``."""

    package = Path(__file__).resolve().parent
    for root in (package / "csrc", package.parent / "gptqmodel_ext" / "nfx"):
        if (root / "nfx_hip.cu").is_file() and (root / "nfx_format.h").is_file():
            return root
    raise ImportError(
        "gptqmodel_nfx.hip: HIP kernel sources are missing; reinstall GPTQModel "
        "or use a source checkout"
    )


def _toolchain_reason() -> str | None:
    """Return why the HIP build cannot run here, or ``None`` when it can."""

    if not is_hip():
        return "torch.version.hip is None; this is not a ROCm build"
    if not torch.cuda.is_available():
        return "no ROCm device is visible"
    if shutil.which("hipcc") is None:
        return "hipcc is not on PATH"
    return None


def available() -> bool:
    """Whether the HIP extension can be built and loaded on this host."""

    return _toolchain_reason() is None


def last_error() -> str | None:
    return _loader.error


def _build_module():
    return build_variant("gptqmodel_nfx_hip", _WAVE)


def load():
    """Build once and return the compiled extension module."""
    return _loader.load(_toolchain_reason, _build_module, "gptqmodel_nfx.hip: HIP kernels unavailable")


def build_variant(name: str, wave: int):
    """Compile the HIP kernel at a given wavefront width (benchmark helper)."""

    from torch.utils.cpp_extension import load as _load

    root = hip_source_root(name, source_root() / "nfx_hip.cu")
    # -ffp-contract=off keeps the double-double error terms exact: clang will
    # otherwise fuse ``x0 * w0`` into the following FMA and drop the residual.
    flags = ["-O3", "-ffp-contract=off", f"-DNFX_WAVE={int(wave)}"]
    if int(wave) == 64:
        flags.append("-mwavefrontsize64")
    return _load(
        name=name,
        sources=[str(root / "nfx_hip.cu")],
        extra_include_paths=[str(root)],
        extra_cuda_cflags=flags,
        verbose=False,
    )


def decode_fp32(
    packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, n: int, k: int
) -> torch.Tensor:
    """Reconstruct an exact ``[n, k]`` float32 NF28 weight on the device."""

    return load().decode28(packed, escapes, int(exp_base), int(n), int(k))


def decode_bits(
    packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, n: int, k: int
) -> torch.Tensor:
    """Reconstruct exact ``[n, k]`` uint64 NF57 bit patterns on the device."""

    return load().decode57_bits(packed, escapes, int(exp_base), int(n), int(k))


def decode_fp64(
    packed: torch.Tensor, escapes: torch.Tensor, exp_base: int, n: int, k: int
) -> torch.Tensor:
    """Reconstruct an exact ``[n, k]`` float64 NF57 weight on the device."""

    return decode_bits(packed, escapes, exp_base, n, k).view(torch.float64)


def _mode_id(mode: str) -> int:
    if mode not in _MODES:
        raise ValueError(f"fp64_mode must be one of {sorted(_MODES)}, got {mode!r}")
    if mode == "auto":
        mode = _DEFAULT_FP64_MODE
    return _MODES[mode]


class NfxHipLinear(NfxDeviceLinear):
    """Linear layer backed by an NF28 or NF57 packed weight on a ROCm GPU.

    Same API as :class:`gptqmodel_nfx.device.NfxDeviceLinear`; the extra
    ``fp64_mode`` selects the NF57 arithmetic path.
    """

    load_kernel = staticmethod(load)

    def __init__(self, *args, fp64_mode: str = "auto", fast: bool = True, **kwargs):
        mode = _mode_id(fp64_mode)
        super().__init__(*args, fast=fast, **kwargs)
        self.fp64_mode = fp64_mode
        self._linear57_options = (mode,)
        if mode == _MODES["dd"] and self.dtype == torch.float64:
            self.fast = False

    def _prefill(self, x):
        needs_grad = x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        if (
            self.dtype == torch.float64
            and x.shape[0] in _DIGIT_ROWS.get((x.shape[1], self.out_features), ())
            and not (torch.is_grad_enabled() and needs_grad)
            and not torch.compiler.is_compiling()
            and not torch._C._are_functorch_transforms_active()
            and torch.autograd.forward_ad.unpack_dual(x).tangent is None
            and (self.bias is None or torch.autograd.forward_ad.unpack_dual(self.bias).tangent is None)
            and not torch.are_deterministic_algorithms_enabled()
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx1201"
        ):
            with torch.cuda.device(x.device):
                x = x.resolve_neg().contiguous()
                if (self.fp64_mode == "auto" and not torch.cuda.is_current_stream_capturing()
                        and importlib.util.find_spec("triton") is not None):
                    from ._hip_fixedpoint import linear

                    result = linear(self, x)
                    if result is not None:
                        return result
                if x.shape[0] in (64, 128):
                    # The packed native kernel keeps all K reductions on the
                    # device without decoding an underoccupied FP64 GEMM panel.
                    if x.data_ptr() % 16:
                        x = x.clone()
                    bias = (x.new_zeros(self.out_features) if self.bias is None
                            else self.bias.resolve_neg().contiguous())
                    return self.load_kernel().linear57(
                        x, self.packed, self.escapes, self.exp_base, bias, 16, _MODES["native"],
                    )
        if self.dtype == torch.float64:
            from ._fp64_panels import packed_linear

            # Power-of-two panels keep 8192-wide ROCm FP64 GEMMs occupied.
            # At N=4096, 384 rows limit a K=4096 decoded panel to 12 MiB.
            panel_rows = 384 if self.out_features <= 4096 else 512
            return packed_linear(
                x, self.packed, self.escapes, self.exp_base, self.bias,
                self.load_kernel().decode57_bits, panel_rows=panel_rows,
            )
        return super()._prefill(x)


__all__ = [
    "NfxHipLinear",
    "available",
    "decode_bits",
    "decode_fp32",
    "decode_fp64",
    "is_hip",
    "last_error",
    "load",
    "source_root",
]
