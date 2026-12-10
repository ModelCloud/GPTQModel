# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 (FP32) and NF57 (FP64) inference on CUDA and ROCm GPUs.

Both backends compile the same kernels from ``gptqmodel_ext/nfx``.  NF28
decodes to exact float32 and runs an fp32 FMA linear; NF57 decodes to exact
float64 and runs a native double-precision linear. Reduction order can differ
from a dense BLAS projection.
"""

from __future__ import annotations

import torch

from . import _ext, format_for
from .core import encode_matrix


_DEFAULT_MTILE = 8


def available() -> bool:
    """Whether the CUDA/HIP kernels can run on this host."""

    return _ext.available()


def pack_native_weight(weight: torch.Tensor, device: torch.device | str):
    """Pack on CPU with bounded bit-plane temporaries, then place the encoded buffers."""

    spec = format_for(weight.dtype).SPEC
    packed, escapes, base = encode_matrix(weight.detach().cpu(), spec, chunk_groups=8192)
    return packed.to(device), escapes.to(device), base


class NativeLinear(torch.nn.Module):
    """Packed state shared by the native CPU, CUDA and HIP layers."""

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
        spec = format_for(dtype).SPEC
        if in_features <= 0 or in_features % 8 or out_features <= 0:
            raise ValueError("expected positive N and K, with K divisible by 8")
        if packed.dtype != torch.uint8 or packed.shape != (out_features, in_features // 8 * spec.group_bytes):
            raise ValueError("packed dtype or shape does not match the NFX layer")
        if escapes.dtype != spec.int_dtype or escapes.ndim != 2 or escapes.shape[1] != 8:
            raise ValueError("escapes must be an [E, 8] tensor of raw weight bits")
        if escapes.device != packed.device:
            raise ValueError("packed and escapes must share a device")
        if not 0 <= exp_base <= spec.max_exp_base:
            raise ValueError("exponent base outside the format's range")
        if bias is not None and (bias.device != packed.device or bias.dtype != dtype or bias.shape != (out_features,)):
            raise ValueError("bias must match the packed weight device, projection dtype and output width")
        self.dtype = dtype
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.exp_base = int(exp_base)
        self.mtile = int(mtile)
        self.register_buffer("packed", packed)
        self.register_buffer("escapes", escapes)
        self.register_buffer("bias", bias)

    def get_extra_state(self) -> torch.Tensor:
        # Keep forward's scalar kernel argument on the host even after module.to(device).
        return torch.tensor(self.exp_base, dtype=torch.int64)

    def set_extra_state(self, state: torch.Tensor) -> None:
        base = int(state)
        if not 0 <= base <= format_for(self.dtype).SPEC.max_exp_base:
            raise ValueError("invalid saved exponent base")
        self.exp_base = base


class NfxDeviceLinear(NativeLinear):
    """Linear layer backed by an NF28 or NF57 packed weight on a GPU."""

    @classmethod
    def from_weight(
        cls, weight: torch.Tensor, bias: torch.Tensor | None = None, *, device: torch.device | str | None = None,
        mtile: int = _DEFAULT_MTILE, **kernel_options,
    ) -> "NfxDeviceLinear":
        """Encode a dense 2-D weight on the CPU and move the packed form to its device."""

        if weight.dim() != 2:
            raise ValueError(f"NfxDeviceLinear expects a 2-D weight, got {tuple(weight.shape)}")
        if device is None:
            device = weight.device if weight.is_cuda else torch.device("cuda")
        if torch.device(device).type != "cuda":
            raise ValueError("device must be a CUDA or ROCm device")
        packed, escapes, exp_base = pack_native_weight(weight, device)
        return cls(
            packed,
            escapes,
            exp_base,
            weight.shape[1],
            weight.shape[0],
            weight.dtype,
            None if bias is None else bias.detach().to(device),
            mtile,
            **kernel_options,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
