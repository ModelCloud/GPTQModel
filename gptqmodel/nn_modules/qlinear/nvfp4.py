# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable NVFP4 weight-only kernel.

``weight`` holds two E2M1 codes per byte (low nibble first), ``weight_scale``
holds one E4M3 code byte per 16-value block, and ``weight_scale_2`` is the
per-tensor multiplier. A block's effective scale is
``e4m3_value(weight_scale) * weight_scale_2``.

The forward decodes output-channel tiles to FP32, multiplies them, and adds the
bias before the single cast to the activation dtype. Decoded weights are
local to one tile and are never cached, which keeps the persistent module in
its packed representation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ...models._const import DEVICE, PLATFORM
from ...quantization.config import FORMAT, METHOD
from ...quantization.nvfp4 import (
    NVFP4_BLOCK,
    decode_e4m3_codes,
    unpack_e2m1_codes,
)
from ...utils.backend import BACKEND
from ...utils.nvfp4_triton import nvfp4_w4a16_available, nvfp4_w4a16_linear
from ..forward_dtype_lock import require_no_forward
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import nvfp4_tensor_rules
from ._compile_support import COMPILE_LEVEL


# Bound for the transient decoded-weight tile. A full FP32 copy of a large
# projection would be hundreds of MiB, so the forward decodes output-channel
# tiles and releases each one after its own product.
_DECODE_TILE_BYTES = 64 * 1024 * 1024


class NVFP4Linear(WeightOnlyQuantLinear):
    """Weight-only NVFP4 linear with a portable Torch forward."""

    CHECKPOINT_REQUIRED_BUFFERS = ("weight", "weight_scale", "weight_scale_2")

    SUPPORTS_BACKENDS = [BACKEND.NVFP4_TORCH]
    SUPPORTS_METHODS = [METHOD.NVFP4]
    SUPPORTS_FORMATS = {FORMAT.NVFP4: 100}
    SUPPORTS_BITS = [4]
    SUPPORTS_SHARDS = True
    SUPPORTS_TRAINING = False
    SUPPORTS_AUTO_PADDING = False
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = [NVFP4_BLOCK]
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = [1]
    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM]
    SUPPORTS_PLATFORM = [PLATFORM.ALL]
    SUPPORTS_PACK_DTYPES = [torch.uint8, torch.int32]
    SUPPORTS_ADAPTERS = []
    SUPPORTS_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
    # Declared as documented in docs/kernel-compile-matrix.md. An eager
    # ``torch.cuda.graph`` capture fails: ``_decode_tile`` builds its E2M1
    # lookup table from host memory on every call.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.EAGER
    SUPPORTS_GRAPH_CAPTURE = False

    REQUIRES_FORMAT_V2 = False
    QUANT_TYPE = "nvfp4"
    # The FP32 reduction uses the stored values even for half-precision activations.
    MODEL_DTYPE_BUFFERS = ()
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("weight_scale_2", "bias")

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return nvfp4_tensor_rules(module_config)

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        block_size: int = NVFP4_BLOCK,
        pack_dtype: torch.dtype = torch.uint8,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        super().__init__(
            bits=int(bits),
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=kwargs.pop("backend", BACKEND.NVFP4_TORCH),
            adapter=adapter,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            **kwargs,
        )
        if self.in_features % NVFP4_BLOCK:
            raise ValueError(
                f"NVFP4Linear: in_features {self.in_features} must be divisible by "
                f"{NVFP4_BLOCK}."
            )
        if int(block_size) != NVFP4_BLOCK:
            raise ValueError(
                f"NVFP4Linear: the format fixes `block_size={NVFP4_BLOCK}`, "
                f"got {block_size!r}."
            )
        # The base class only registers a bias buffer when it is asked to; the
        # packed layout owns its bias, so register the placeholder here and
        # keep the attribute defined for the bias-free forward.
        if bias:
            with torch.inference_mode(False):
                self.register_buffer(
                    "bias", torch.zeros(self.out_features, dtype=self.bias_dtype)
                )
        else:
            self.bias = None
        if register_buffers:
            self._allocate_buffers(bias=bias)

    # ------------------------------------------------------------------
    # buffers
    # ------------------------------------------------------------------
    def _allocate_buffers(self, *, bias: bool, device: Optional[torch.device] = None) -> None:
        """Allocate packed storage outside inference mode."""

        if device is None:
            device = next(
                (tensor.device for tensor in self._buffers.values() if tensor is not None),
                None,
            )
        with torch.inference_mode(False):
            if "weight" not in self._buffers:
                self.register_buffer(
                    "weight",
                    torch.zeros(
                        (self.out_features, self.in_features // 2),
                        dtype=torch.uint8,
                        device=device,
                    ),
                )
            if "weight_scale" not in self._buffers:
                # E4M3 codes are stored as bytes so every safetensors writer
                # can serialize them; the decode table maps them back.
                self.register_buffer(
                    "weight_scale",
                    torch.zeros(
                        (self.out_features, self.in_features // NVFP4_BLOCK),
                        dtype=torch.uint8,
                        device=device,
                    ),
                )
            if "weight_scale_2" not in self._buffers:
                self.register_buffer(
                    "weight_scale_2",
                    torch.ones((), dtype=torch.float32, device=device),
                )
            if bias and getattr(self, "bias", None) is None:
                self.register_buffer(
                    "bias",
                    torch.zeros(self.out_features, dtype=self.bias_dtype, device=device),
                )

    def _apply(self, fn, recurse=True):
        # Activation casts may move the checkpoint scale and bias, but their
        # stored precision determines both the projection and the next save.
        def preserve_storage(tensor):
            if tensor is self._buffers.get("weight_scale_2") or tensor is self.bias:
                raw = tensor.contiguous().reshape(-1).view(torch.uint8)
                return fn(raw).view(tensor.dtype).reshape(tensor.shape)
            return fn(tensor)

        return super()._apply(preserve_storage, recurse=recurse)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        bias = state_dict.get(prefix + "bias")
        if (
            self.bias is not None
            and isinstance(bias, torch.Tensor)
            and bias.shape == self.bias.shape
            and bias.dtype != self.bias.dtype
        ):
            require_no_forward(self, "change checkpoint bias dtype")
            if not local_metadata.get("assign_to_params_buffers", False):
                # Copy loading uses the destination dtype. Allocate the correct
                # width on the destination device before PyTorch copies values.
                with torch.inference_mode(False):
                    self.bias = torch.empty_like(self.bias, dtype=bias.dtype)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)
        if self.bias is not None:
            self.bias_dtype = self.bias.dtype

    def _validate_loaded_state(self) -> None:
        expected_weight = (self.out_features, self.in_features // 2)
        if tuple(self.weight.shape) != expected_weight:
            raise ValueError(
                f"NVFP4Linear `{self.name}`: unexpected weight shape "
                f"{tuple(self.weight.shape)}; expected {expected_weight}."
            )
        expected_scale = (self.out_features, self.in_features // NVFP4_BLOCK)
        if tuple(self.weight_scale.shape) != expected_scale:
            raise ValueError(
                f"NVFP4Linear `{self.name}`: unexpected weight_scale shape "
                f"{tuple(self.weight_scale.shape)}; expected {expected_scale}."
            )
        if self.weight_scale_2.numel() != 1:
            raise ValueError(
                f"NVFP4Linear `{self.name}`: weight_scale_2 must be a scalar."
            )
        scale_2 = self.weight_scale_2.to(torch.float32)
        if not bool((torch.isfinite(scale_2) & (scale_2 > 0)).all()):
            raise ValueError(
                f"NVFP4Linear `{self.name}`: weight_scale_2 must be finite and "
                f"positive, got {float(scale_2)}."
            )
        invalid_scale = (self.weight_scale < 0) | (self.weight_scale > 126)
        if bool(invalid_scale.any()):
            invalid_codes = self.weight_scale[invalid_scale]
            raise ValueError(
                f"NVFP4Linear `{self.name}`: weight_scale contains "
                f"{int(invalid_codes.numel())} invalid E4M3 code(s) outside the "
                f"finite positive range 0..126 (first={int(invalid_codes[0])}); "
                f"code 127 is NaN and codes 128..255 are sign-bit encodings, so "
                f"neither is a valid positive block scale."
            )

    # ------------------------------------------------------------------
    # packing
    # ------------------------------------------------------------------
    def pack(self, linear: nn.Module = None, *, nvfp4_result=None, **kwargs):
        """Fill the packed buffers from a :class:`NVFP4QuantResult`."""

        del kwargs
        if nvfp4_result is None:
            raise ValueError(
                "NVFP4Linear.pack requires a `nvfp4_result` produced by the NVFP4 quantizer."
            )
        bias = None if linear is None else getattr(linear, "bias", None)
        if "weight" not in self._buffers:
            device = nvfp4_result.packed.device
            self._allocate_buffers(bias=bias is not None, device=device)
        self.load_quant_result(nvfp4_result, bias=bias)

    @torch.no_grad()
    def load_quant_result(self, result, bias: Optional[torch.Tensor] = None) -> None:
        """Copy one solve result into the packed buffers."""

        require_no_forward(self, "load quantization results")
        device = self.weight.device
        self.weight.data.copy_(result.packed.to(device=device, dtype=torch.uint8))
        self.weight_scale.data.copy_(result.scale_codes.to(device=device, dtype=torch.uint8))
        self.weight_scale_2.data.copy_(
            result.global_scale.to(device=device, dtype=torch.float32).reshape(())
        )
        if bias is not None and self.bias is not None:
            # Keep the source dtype: the epilogue adds it after the FP32
            # reduction, so narrowing here would lose a value that cancels
            # the product.
            stored = bias.detach().to(device=device)
            if stored.dtype == self.bias.dtype:
                self.bias.data.copy_(stored)
            else:
                with torch.inference_mode(False):
                    self.bias = stored.clone()
                self.bias_dtype = self.bias.dtype

    # ------------------------------------------------------------------
    # decode / forward
    # ------------------------------------------------------------------
    def _effective_scale(self, rows: slice) -> torch.Tensor:
        return decode_e4m3_codes(self.weight_scale[rows]) * self.weight_scale_2.to(
            torch.float32
        )

    def _decode_tile(self, start: int, stop: int) -> torch.Tensor:
        """Decode output channels ``[start, stop)`` to FP32."""

        packed = self.weight[start:stop]
        codes = unpack_e2m1_codes(packed)
        values = torch.tensor(
            (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
            dtype=torch.float32,
            device=packed.device,
        )[(codes & 0x07).to(torch.int64)]
        values = torch.where((codes & 0x08) != 0, -values, values)
        scale = self._effective_scale(slice(start, stop))
        blocks = values.view(values.shape[0], -1, NVFP4_BLOCK)
        return (blocks * scale.unsqueeze(-1)).reshape(values.shape[0], -1)

    def _wide_forward(self, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        """Multiply, add the stored bias, and round once to ``x.dtype``."""

        compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        out_features = self.out_features
        out_shape = x.shape[:-1] + (out_features,)
        if x.numel() == 0 or out_features == 0:
            output = torch.empty(out_shape, dtype=compute_dtype, device=x.device)
        else:
            flat_in = x.shape[-1]
            tile_rows = max(1, _DECODE_TILE_BYTES // max(1, flat_in * 4))
            with torch.autocast(device_type=x.device.type, enabled=False):
                flat_x = x.reshape(-1, flat_in).to(compute_dtype)
                pieces = [
                    torch.mm(flat_x, self._decode_tile(start, stop).to(compute_dtype).t())
                    for start, stop in (
                        (start, min(out_features, start + tile_rows))
                        for start in range(0, out_features, tile_rows)
                    )
                ]
                output = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)
                output = output.reshape(out_shape)
                if isinstance(bias, torch.Tensor):
                    output = output + bias.to(device=output.device, dtype=compute_dtype)
        return output.to(x.dtype)

    def _fused_forward_available(self, x: torch.Tensor) -> bool:
        """Whether the fused W4A16 GEMM can serve this forward.

        The kernel decodes each weight tile into the activation dtype inside
        the K loop, so it is restricted to the two accelerator dtypes that have
        a native dot. FP32 keeps the exact Torch reduction, and CPU or a
        runtime without Triton keeps the portable tile decoder.
        """

        if x.dtype not in (torch.float16, torch.bfloat16) or x.numel() == 0:
            return False
        if x.requires_grad and torch.is_grad_enabled():
            return False
        if not nvfp4_w4a16_available(x.device):
            return False
        if self.weight.device != x.device or self.weight_scale.device != x.device:
            return False
        if self.weight_scale_2.device != x.device:
            return False
        return self.bias is None or self.bias.device == x.device

    def _fused_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the fused decode GEMM; the packed weight is never materialized."""

        return nvfp4_w4a16_linear(
            x,
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            bias=self.bias,
        )

    def post_init(self, **kwargs):
        """Validate the packed geometry after a checkpoint load."""

        self._validate_loaded_state()
        super().post_init(**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run one NVFP4 projection.

        Accelerator FP16/BF16 calls decode the weight tile inside the fused
        Triton GEMM. The portable path has no narrowed fast path: an FP32
        product of exact E2M1 codes and an FP32 effective scale is the value
        the checkpoint stores, and rounding it to the activation dtype before
        the reduction is what the wide epilogue exists to avoid.
        """

        if self._fused_forward_available(x):
            return self._fused_forward(x)
        return self._wide_forward(x, self.bias)


__all__ = ["NVFP4Linear"]
