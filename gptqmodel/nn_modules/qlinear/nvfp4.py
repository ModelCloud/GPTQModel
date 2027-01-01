# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Portable NVFP4 weight-only kernel.

``weight`` holds two E2M1 codes per byte (low nibble first), ``weight_scale``
holds one E4M3 code byte per 16-value block, and ``weight_scale_2`` is the
per-tensor multiplier. A block's effective scale is
``e4m3_value(weight_scale) * weight_scale_2``.

The portable forward decodes output-channel tiles to FP32 or FP64 and adds
the bias after the product and before rounding to the activation dtype.
Decoded weights are local to one tile and are never cached.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization.config import FORMAT, METHOD
from ...quantization.nvfp4 import (
    E2M1_MAX,
    NVFP4_BLOCK,
    decode_e4m3_codes,
    dequantize_nvfp4,
)
from ...utils.backend import BACKEND
from ...utils.nvfp4_cuda import supported as nvfp4_wide_available
from ...utils.nvfp4_triton import nvfp4_repair_portable_range, nvfp4_w4a16_available, nvfp4_w4a16_linear
from ..forward_dtype_lock import require_no_forward
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import nvfp4_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import cast_fp64_to_dtype


# Bound for the transient decoded-weight tile. A full FP32 copy of a large
# projection would be hundreds of MiB, so the forward decodes output-channel
# tiles and releases each one after its own product. The tile is kept small
# because the portable decoder holds several equally sized intermediates
# while it unpacks codes and applies scales.
_DECODE_TILE_BYTES = 16 * 1024 * 1024


class _RoundFP64ToHalf(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, dtype):
        return cast_fp64_to_dtype(value, dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.to(torch.float64), None


class NVFP4Linear(WeightOnlyQuantLinear):
    """Weight-only NVFP4 linear with a portable Torch forward."""

    CHECKPOINT_REQUIRED_BUFFERS = ("weight", "weight_scale", "weight_scale_2")

    # Declared as documented in docs/kernel-compile-matrix.md. The E2M1
    # codebook is cached per device and dtype; graph capture remains
    # unverified for this kernel.

    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.NVFP4_TORCH,),
        methods=(METHOD.NVFP4,),
        formats={FORMAT.NVFP4: 100},
        bits=(4,),
        in_features_divisible_by=(NVFP4_BLOCK,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.uint8, torch.int32),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_level=COMPILE_LEVEL.EAGER,
    )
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
        # Byte codes are unsigned. Reuse the range check's maximum and
        # materialize a full mask only for diagnostics or non-byte inputs.
        max_code = None
        if self.weight_scale.dtype == torch.uint8 and self.weight_scale.numel():
            max_code = self.weight_scale.max()
        if max_code is None or bool(max_code > 126):
            invalid_scale = (self.weight_scale < 0) | (self.weight_scale > 126)
        else:
            invalid_scale = None
        if invalid_scale is not None and bool(invalid_scale.any()):
            invalid_codes = self.weight_scale[invalid_scale]
            raise ValueError(
                f"NVFP4Linear `{self.name}`: weight_scale contains "
                f"{int(invalid_codes.numel())} invalid E4M3 code(s) outside the "
                f"finite positive range 0..126 (first={int(invalid_codes[0])}); "
                f"code 127 is NaN and codes 128..255 are sign-bit encodings, so "
                f"neither is a valid positive block scale."
            )
        if self.bias is not None and self.bias.device.type != "meta":
            if not bool(torch.isfinite(self.bias).all()):
                raise ValueError(f"NVFP4Linear `{self.name}`: bias must be finite.")
        self._validate_decoded_range(max_code)

    def _validate_decoded_range(self, max_code: Optional[torch.Tensor] = None) -> None:
        """Reject block/global scales whose FP32 decode overflows."""

        if (
            self.weight.device.type == "meta"
            or self.weight_scale.device.type == "meta"
            or self.weight_scale_2.device.type == "meta"
            or self.weight.numel() == 0
            or self.weight_scale.numel() == 0
        ):
            return
        max_scale_code = (self.weight_scale.max() if max_code is None else max_code).reshape(1)
        max_scale = decode_e4m3_codes(max_scale_code)[0].to(torch.float32)
        effective = max_scale * self.weight_scale_2.to(torch.float32)
        if bool(torch.isfinite(E2M1_MAX * effective)):
            return
        # A finite effective scale can still be multiplied by zero codes.
        # Check the actual decoded tiles before rejecting.
        columns = self.in_features
        tile_rows = max(1, (16 << 20) // max(1, columns * 4))
        for start in range(0, self.out_features, tile_rows):
            stop = min(self.out_features, start + tile_rows)
            decoded = dequantize_nvfp4(
                self.weight[start:stop],
                self.weight_scale[start:stop],
                self.weight_scale_2,
                target_dtype=torch.float32,
            )
            if not bool(torch.isfinite(decoded).all()):
                raise ValueError(
                    f"NVFP4Linear `{self.name}`: packed weights decode to "
                    "non-finite values."
                )
            del decoded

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
    def _decode_tile(self, start: int, stop: int, dtype: torch.dtype) -> torch.Tensor:
        """Decode output channels using the reduction's arithmetic dtype."""
        return dequantize_nvfp4(
            self.weight[start:stop],
            self.weight_scale[start:stop],
            self.weight_scale_2,
            target_dtype=dtype,
        )

    def _tiled_product(
        self, x: torch.Tensor, bias: Optional[torch.Tensor], dtype: torch.dtype
    ) -> torch.Tensor:
        columns = x.shape[-1]
        rows = x.numel() // columns
        element_size = 8 if dtype == torch.float64 else 4
        # Bound both the decoded weight tile and the wide product tile. Writing
        # each product straight into the output avoids retaining every piece
        # and a concatenated copy at the same time.
        tile_rows = max(
            1,
            _DECODE_TILE_BYTES // max(1, columns * element_size, rows * element_size),
        )
        flat_x = x.reshape(-1, columns).to(dtype)
        output = torch.empty((rows, self.out_features), dtype=dtype, device=x.device)
        for start in range(0, self.out_features, tile_rows):
            stop = min(self.out_features, start + tile_rows)
            tile = self._decode_tile(start, stop, dtype)
            piece = torch.mm(flat_x, tile.t())
            output[:, start:stop].copy_(piece)
            del tile, piece
        if bias is not None:
            output.add_(bias.to(device=output.device, dtype=dtype))
        return output.reshape(*x.shape[:-1], self.out_features)

    def _wide_forward(self, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        """Multiply, add the stored bias, and round once to ``x.dtype``."""
        if self.out_features == 0:
            return x.new_empty((*x.shape[:-1], self.out_features))
        if x.numel() == 0:
            return self.empty_linear_output(x, (self.weight_scale_2, bias))
        compute_dtype = (
            torch.float64
            if x.dtype == torch.float64
            or (bias is not None and bias.dtype == torch.float64)
            else torch.float32
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            output = self._tiled_product(x, bias, compute_dtype)
            # A product above FP32 range may return to range after the bias.
            # Re-decode in FP64 too: a block scale can itself overflow FP32.
            if compute_dtype == torch.float32:
                if (
                    x.device.type == "cuda"
                    and (nvfp4_w4a16_available(x.device)
                         or (not torch.compiler.is_compiling() and nvfp4_wide_available(x.device)))
                    and x.device == self.weight.device == self.weight_scale.device == self.weight_scale_2.device
                    and self.weight.is_contiguous() and self.weight_scale.is_contiguous()
                    and (bias is None or bias.device == x.device)
                    and not self._needs_differentiable_forward(x)
                ):
                    nvfp4_repair_portable_range(
                        x, self.weight, self.weight_scale, self.weight_scale_2, bias, output,
                    )
                elif not bool(torch.isfinite(output).all()):
                    output = self._tiled_product(x, bias, torch.float64)
        if output.dtype == torch.float64 and x.dtype in (torch.float16, torch.bfloat16):
            return _RoundFP64ToHalf.apply(output, x.dtype)
        return output.to(x.dtype)

    def _needs_differentiable_forward(self, x: torch.Tensor) -> bool:
        """Whether any differentiable operand must keep its Torch graph."""

        if not torch.is_grad_enabled():
            return False
        return (
            x.requires_grad
            or (self.bias is not None and self.bias.requires_grad)
            or self.weight_scale_2.requires_grad
        )

    def _fused_forward_available(self, x: torch.Tensor) -> bool:
        """Whether the fused W4A16 GEMM can serve this forward.

        The kernel decodes each weight tile into the activation dtype inside
        the K loop, so it is restricted to the two accelerator dtypes that have
        a native dot. FP32 keeps the exact Torch reduction, and CPU or a
        runtime without a supported kernel keeps the portable tile decoder.
        """

        if x.dtype not in (torch.float16, torch.bfloat16) or x.numel() == 0:
            return False
        if self._needs_differentiable_forward(x):
            return False
        if not nvfp4_w4a16_available(x.device) and not (
            self.bias is not None and self.bias.dtype == torch.float64
            and not torch.compiler.is_compiling() and nvfp4_wide_available(x.device)
        ):
            return False
        if self.weight.device != x.device or self.weight_scale.device != x.device:
            return False
        if self.weight_scale_2.device != x.device:
            return False
        if self.bias is None:
            return True
        return (
            self.bias.device == x.device
            and self.bias.dtype
            in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        )

    def _fused_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the fused decode GEMM; the packed weight is never materialized."""

        return nvfp4_w4a16_linear(
            x,
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            bias=self.bias,
            clamp_zero_block_scales=True,
        )

    @torch.no_grad()
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the packed NVFP4 weight into a dense model-frame matrix."""

        target_dtype = torch.float32 if dtype is None else dtype
        if self.out_features == 0:
            return self.weight.new_empty((0, self.in_features), dtype=target_dtype)
        tile_rows = max(1, _DECODE_TILE_BYTES // max(1, self.in_features * 8))
        weight = torch.empty(
            (self.out_features, self.in_features),
            dtype=target_dtype,
            device=self.weight.device,
        )
        for start in range(0, self.out_features, tile_rows):
            stop = min(self.out_features, start + tile_rows)
            # A block scale can exceed FP32 even when its code-scaled values fit.
            decoded = self._decode_tile(start, stop, torch.float64)
            weight[start:stop].copy_(cast_fp64_to_dtype(decoded, target_dtype))
            del decoded
        return weight

    def post_init(self, **kwargs):
        """Validate the packed geometry after a checkpoint load."""

        self._validate_loaded_state()
        super().post_init(**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run one NVFP4 projection.

        Accelerator FP16/BF16 calls decode the packed weights in the fused
        kernel. The portable path has no narrowed fast path: an FP32
        product of exact E2M1 codes and an FP32 effective scale is the value
        the checkpoint stores, and rounding it to the activation dtype before
        the reduction is what the wide epilogue exists to avoid.
        """

        if self._fused_forward_available(x):
            return self._fused_forward(x)
        return self._wide_forward(x, self.bias)


__all__ = ["NVFP4Linear"]
