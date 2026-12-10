# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 (FP32) and NF57 (FP64) inference on CUDA and ROCm GPUs.

Both backends compile the same kernels from ``gptqmodel_ext/nfx``.  NF28
decodes to exact float32 and runs an fp32 FMA linear; NF57 decodes to exact
float64 and runs a native double-precision linear, so no precision is lost
beyond the format's own bit-exact round trip.
"""

from __future__ import annotations

import torch

from . import _ext
from . import nf28 as _nf28
from . import nf57 as _nf57


_DEFAULT_MTILE = 8


def available() -> bool:
    """Whether the CUDA/HIP kernels can run on this host."""

    return _ext.available()


class NfxDeviceLinear(torch.nn.Module):
    """Linear layer backed by an NF28 or NF57 packed weight on a GPU."""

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
    ) -> None:
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise TypeError(f"NFX covers float32 and float64, got {dtype}")
        self.dtype = dtype
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.exp_base = int(exp_base)
        self.mtile = int(mtile)
        self.register_buffer("packed", packed)
        self.register_buffer("escapes", escapes)
        self.register_buffer("bias", bias)

    @classmethod
    def from_weight(
        cls, weight: torch.Tensor, bias: torch.Tensor | None = None, *, mtile: int = _DEFAULT_MTILE
    ) -> "NfxDeviceLinear":
        """Encode a dense 2-D weight on the CPU and move the packed form to its device."""

        if weight.dim() != 2:
            raise ValueError(f"NfxDeviceLinear expects a 2-D weight, got {tuple(weight.shape)}")
        codec = _nf28 if weight.dtype == torch.float32 else _nf57
        packed, escapes, exp_base = codec.encode(weight.detach().cpu())
        device = weight.device
        escape_dtype = torch.int32 if weight.dtype == torch.float32 else torch.int64
        return cls(
            packed.to(device),
            escapes.to(device=device, dtype=escape_dtype),
            exp_base,
            weight.shape[1],
            weight.shape[0],
            weight.dtype,
            None if bias is None else bias.detach().to(device),
            mtile,
        )

    def decode(self) -> torch.Tensor:
        """Reconstruct the exact dense weight on the device."""

        mod = _ext.load()
        if self.dtype == torch.float32:
            return mod.decode28(self.packed, self.escapes, self.exp_base, self.out_features, self.in_features)
        bits = mod.decode57_bits(
            self.packed, self.escapes, self.exp_base, self.out_features, self.in_features
        )
        return bits.view(torch.float64)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        mod = _ext.load()
        if x.dtype != self.dtype:
            raise TypeError(f"expected {self.dtype} activations, got {x.dtype}")
        x = x.contiguous()
        bias = self.bias
        if bias is None:
            bias = torch.zeros(self.out_features, dtype=self.dtype, device=x.device)
        if self.dtype == torch.float32:
            return mod.linear28(x, self.packed, self.escapes, self.exp_base, bias, self.mtile)
        return mod.linear57(x, self.packed, self.escapes, self.exp_base, bias, self.mtile)


__all__ = ["NfxDeviceLinear", "available"]
