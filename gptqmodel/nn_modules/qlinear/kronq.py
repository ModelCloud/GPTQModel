# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""KronQ linear layer for the ``kronq-v1`` packed layout.

The module stores only packed low-bit codes, FP16 affine grids, folded
input/output multipliers and an optional int32 group map.  Forward decodes
bounded output-row tiles in FP32 and applies the per-layer Hadamard transform
online; no dense decoded weight is retained.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.kronq import kronq_effective_weight
from ...quantization.kronq_codec import (
    KRONQ_BITS,
    codes_per_byte,
    decode_kronq_weight,
    group_count,
    packed_bytes,
    validate_kronq_tensors,
)
from ...quantization.rotation.hadamard_utils import (
    get_hadK,
    hadamard_supported,
    matmul_hadU,
    matmul_hadUt,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import kronq_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


def _hadamard_owned(x: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Apply the ``matmul_hadU`` Walsh transform in place on an owned buffer.

    ``matmul_hadU`` clones the whole activation twice and allocates a third
    full tensor for the final ``1/sqrt(n)`` scaling.  The KronQ forward already
    owns its FP32 activation and output buffers, so the butterfly stages run
    directly on that storage with only one half-size temporary per stage and an
    in-place final scale.  The arithmetic order matches ``matmul_hadU``
    bit-for-bit; this helper is only used when no autograd graph is needed.
    """

    n = x.shape[-1]
    hadK, K = get_hadK(n, transpose)
    rows = x.numel() // n
    buf = x.contiguous().view(rows, n)
    stride = 1
    span = n
    while span > K:
        blocks = n // (2 * stride)
        view = buf.view(rows, blocks, 2, stride)
        left = view[:, :, 0, :]
        right = view[:, :, 1, :]
        saved_left = left.clone()
        left.add_(right)
        torch.sub(saved_left, right, out=right)
        stride *= 2
        span //= 2
    if K > 1:
        grouped = buf.view(rows, K, n // K)
        out = hadK.view(1, K, K).to(grouped) @ grouped
        out = out.view(x.shape)
    else:
        out = buf.view(x.shape)
    out.div_(torch.tensor(n).sqrt())
    return out


class KronQLinear(WeightOnlyQuantLinear):
    """KronQ BiIP affine linear (portable Torch decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "kronq_codes",
        "kronq_scale",
        "kronq_zero",
        "kronq_gid",
        "kronq_input_mul",
        "kronq_output_mul",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "kronq_codes",
        "kronq_scale",
        "kronq_zero",
        "kronq_input_mul",
        "kronq_output_mul",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.KRONQ_TORCH,),
        methods=(METHOD.KRONQ,),
        formats={FORMAT.KRONQ: 100},
        bits=tuple(KRONQ_BITS),
        desc_act=(False, True),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="KronQ decodes codes per tile and applies Hadamard online in forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "kronq"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    # At most 2^20 FP32 values of decoded weight per tile.
    DECODE_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return kronq_tensor_rules(module_config)

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = False,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        pack_dtype: Optional[torch.dtype] = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[dict] = None,
        device=None,
        trainable: Optional[bool] = None,
        adapter=None,
    ):
        ok_once, exp_once = cls.cached_validate_once()
        if not ok_once:
            return False, exp_once
        return cls._validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            in_features=in_features,
            out_features=out_features,
            device=device,
            trainable=trainable,
            adapter=adapter,
        )

    @classmethod
    def _validate(
        cls,
        bits: int = 4,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = False,
        pack_dtype: Optional[torch.dtype] = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[dict] = None,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        device=None,
        trainable: Optional[bool] = None,
        adapter=None,
        check_platform: bool = True,
    ):
        ok, err = super()._validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            in_features=in_features,
            out_features=out_features,
            device=device,
            trainable=trainable,
            adapter=adapter,
            check_platform=check_platform,
        )
        if not ok:
            return ok, err
        if sym is not False:
            return False, NotImplementedError(
                f"{cls} only supports asymmetric `[False]` grids: actual sym = `{sym}`"
            )
        if (
            isinstance(group_size, bool)
            or not isinstance(group_size, int)
            or (group_size <= 0 and group_size != -1)
        ):
            return False, NotImplementedError(
                f"{cls} only supports `-1` or a positive group_size: actual group_size = `{group_size}`"
            )
        if in_features is not None:
            try:
                per_byte = codes_per_byte(int(bits))
            except (TypeError, ValueError) as exc:
                return False, NotImplementedError(str(exc))
            if int(in_features) % per_byte:
                return False, NotImplementedError(
                    f"{cls} {int(bits)}-bit packing requires in_features divisible by "
                    f"{per_byte}: actual in_features = `{in_features}`"
                )
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = False,
        format: FORMAT = FORMAT.KRONQ,
        rotation: str = "hadamard",
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.KRONQ_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        **kwargs,
    ):
        del lm_head_name
        if rotation not in ("hadamard", "none"):
            raise ValueError(
                f"KronQLinear supports rotation 'hadamard' or 'none', got {rotation!r}."
            )
        if rotation == "hadamard" and not (
            hadamard_supported(int(in_features))
            and hadamard_supported(int(out_features))
        ):
            raise ValueError(
                f"KronQLinear: hadamard rotation requires supported dimensions, got "
                f"in_features={in_features}, out_features={out_features}."
            )
        requested_group_size = int(group_size)
        super().__init__(
            bits=bits,
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            bias_dtype=bias_dtype,
            **kwargs,
        )
        _, err = self.validate(
            bits=bits,
            group_size=requested_group_size,
            desc_act=bool(desc_act),
            sym=bool(sym),
            in_features=int(in_features),
            out_features=int(out_features),
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.rotation = rotation
        self.requested_group_size = requested_group_size
        self.group_size = (
            self.in_features
            if self.requested_group_size <= 0
            else self.requested_group_size
        )
        self.desc_act = bool(desc_act)
        self.sym = bool(sym)
        if self.bits not in KRONQ_BITS:
            raise ValueError(
                f"KronQLinear supports bits {KRONQ_BITS}, got {self.bits!r}."
            )
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    def checkpoint_required_buffers(self):
        required = tuple(self.CHECKPOINT_REQUIRED_BUFFERS)
        if self.requested_group_size > 0:
            required = required + ("kronq_gid",)
        return required

    # ------------------------------------------------------------------ buffers
    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        groups = group_count(k, self.requested_group_size)
        with torch.inference_mode(False):
            self.register_buffer(
                "kronq_codes",
                torch.zeros(
                    (n, packed_bytes(k, self.bits)),
                    dtype=torch.uint8,
                    device=device,
                ),
            )
            self.register_buffer(
                "kronq_scale",
                torch.ones((n, groups), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "kronq_zero",
                torch.zeros((n, groups), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "kronq_input_mul",
                torch.ones((k,), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "kronq_output_mul",
                torch.ones((n,), dtype=torch.float16, device=device),
            )
            if self.requested_group_size > 0:
                gid = (
                    torch.arange(k, dtype=torch.int64, device=device)
                    // int(self.requested_group_size)
                ).to(torch.int32)
                self.register_buffer("kronq_gid", gid)
            if bias:
                self.register_buffer(
                    "bias", torch.zeros(n, dtype=torch.float32, device=device)
                )
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """KronQ keeps no decoded weight cache; nothing to clear."""

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, kronq_result=None, **kwargs):
        """Copy a :class:`KronQQuantResult` payload into the buffers."""

        del kwargs
        if kronq_result is None:
            raise ValueError(
                "KronQLinear.pack requires a `kronq_result` from the KronQ quantizer."
            )
        if int(kronq_result.bits) != int(self.bits):
            raise ValueError(
                f"KronQLinear `{self.name}`: built for {self.bits}-bit codes but the "
                f"result is {kronq_result.bits}-bit."
            )
        if int(kronq_result.in_features) != self.in_features:
            raise ValueError(
                f"KronQLinear `{self.name}`: in_features {self.in_features} != "
                f"result {kronq_result.in_features}."
            )
        if int(kronq_result.out_features) != self.out_features:
            raise ValueError(
                f"KronQLinear `{self.name}`: out_features {self.out_features} != "
                f"result {kronq_result.out_features}."
            )
        if int(kronq_result.group_size) != self.requested_group_size:
            raise ValueError(
                f"KronQLinear `{self.name}`: group_size {self.requested_group_size} != "
                f"result {kronq_result.group_size}."
            )
        if str(kronq_result.rotation) != self.rotation:
            raise ValueError(
                "KronQLinear `"
                f"{self.name}`: rotation {self.rotation!r} != result "
                f"{kronq_result.rotation!r}."
            )
        grouped = self.requested_group_size > 0
        validate_kronq_tensors(
            kronq_result.codes,
            kronq_result.scale,
            kronq_result.zero,
            input_mul=kronq_result.input_mul,
            output_mul=kronq_result.output_mul,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
            group_size=self.requested_group_size,
            rotation=self.rotation,
            gid=kronq_result.gid if grouped else None,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"KronQLinear `{self.name}`: bias must have {self.out_features} entries."
                )
            if hasattr(self, "kronq_codes") and self.bias is None:
                raise ValueError(
                    f"KronQLinear `{self.name}`: received a bias but was built without one."
                )
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"KronQLinear `{self.name}`: bias must be finite.")
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError(
                    f"KronQLinear `{self.name}`: bias values cannot be stored "
                    "exactly as float32."
                )
        if not hasattr(self, "kronq_codes"):
            self._allocate_buffers(bias=bias is not None)
        device = self.kronq_codes.device
        self.kronq_codes.data.copy_(kronq_result.codes.to(device=device))
        self.kronq_scale.data.copy_(kronq_result.scale.to(device=device))
        self.kronq_zero.data.copy_(kronq_result.zero.to(device=device))
        self.kronq_input_mul.data.copy_(kronq_result.input_mul.to(device=device))
        self.kronq_output_mul.data.copy_(kronq_result.output_mul.to(device=device))
        if grouped:
            if kronq_result.gid is None:
                raise ValueError(
                    f"KronQLinear `{self.name}`: grouped layout requires a gid tensor."
                )
            self.kronq_gid.data.copy_(kronq_result.gid.to(device=device))
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias.to(device=device))
        self.clear_weight_cache()

    # ------------------------------------------------------------------ validation
    def _validate_loaded_state(self) -> None:
        if self.checkpoint_payload_is_meta():
            return
        grouped = self.requested_group_size > 0
        validate_kronq_tensors(
            self.kronq_codes,
            self.kronq_scale,
            self.kronq_zero,
            input_mul=self.kronq_input_mul,
            output_mul=self.kronq_output_mul,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
            group_size=self.requested_group_size,
            rotation=self.rotation,
            gid=self.kronq_gid if grouped else None,
        )
        bias = getattr(self, "bias", None)
        if bias is not None and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"KronQLinear `{self.name}`: bias must be finite.")

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    # ------------------------------------------------------------------ decode
    def _decode_working(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        grouped = self.requested_group_size > 0
        return decode_kronq_weight(
            self.kronq_codes,
            self.kronq_scale,
            self.kronq_zero,
            in_features=self.in_features,
            out_features=self.out_features,
            bits=self.bits,
            group_size=self.requested_group_size,
            gid=self.kronq_gid if grouped else None,
            dtype=dtype,
        )

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the effective ``[out_features, in_features]`` weight."""

        dtype = torch.float32 if dtype is None else dtype
        working = self._decode_working(torch.float32)
        effective = kronq_effective_weight(
            working,
            self.kronq_input_mul.to(torch.float32),
            self.kronq_output_mul.to(torch.float32),
            rotation=self.rotation,
        )
        return effective.to(dtype)

    def effective_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return self.dequantize_weight(dtype=dtype)

    def _decoded_rows(self, start: int, stop: int) -> torch.Tensor:
        grouped = self.requested_group_size > 0
        return decode_kronq_weight(
            self.kronq_codes[start:stop],
            self.kronq_scale[start:stop],
            self.kronq_zero[start:stop],
            in_features=self.in_features,
            out_features=stop - start,
            bits=self.bits,
            group_size=self.requested_group_size,
            gid=self.kronq_gid if grouped else None,
            dtype=torch.float32,
        )

    def _linear_tile(
        self, x: torch.Tensor, start: int, stop: int, *, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = self._decoded_rows(start, stop)
        if out is None:
            return torch.nn.functional.linear(x, weight)
        return torch.nn.functional.linear(x, weight, out=out)

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        empty = self.empty_linear_output(x)
        if empty is not None:
            return empty
        rows = self.input_rows(x)
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}({self.name}) expected input width "
                f"{self.in_features}, got {x.shape[-1]}."
            )
        dtype = x.dtype
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        with fp32_epilogue_context(x.device.type):
            input_mul = self.kronq_input_mul
            output_mul = self.kronq_output_mul
            bias = self.bias
            tracks_grad = torch.is_grad_enabled() and (
                x.requires_grad
                or input_mul.requires_grad
                or output_mul.requires_grad
                or (bias is not None and bias.requires_grad)
            )
            if not tracks_grad:
                flat = x.reshape(rows, self.in_features)
                if flat.dtype == torch.float32:
                    # ``.to(float32)`` would alias the caller's activation; the
                    # in-place scaling below needs an owned FP32 buffer.
                    work_in = flat.clone()
                else:
                    work_in = flat.to(torch.float32)
                work_in.mul_(input_mul)
                if self.rotation == "hadamard":
                    work_in = _hadamard_owned(work_in, transpose=True)
                out = torch.empty(
                    (rows, self.out_features),
                    dtype=torch.float32,
                    device=x.device,
                )
                for start in range(0, self.out_features, rows_per_tile):
                    stop = min(start + rows_per_tile, self.out_features)
                    self._linear_tile(work_in, start, stop, out=out[:, start:stop])
                del work_in
                if self.rotation == "hadamard":
                    out = _hadamard_owned(out, transpose=False)
                out.mul_(output_mul)
                if bias is not None:
                    out.add_(bias)
                return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

            flat = x.reshape(rows, self.in_features).to(torch.float32)
            work_in = flat * input_mul.to(torch.float32)
            del flat
            if self.rotation == "hadamard":
                work_in = matmul_hadUt(work_in)
            needs_input_grad = torch.is_grad_enabled() and work_in.requires_grad
            chunks = []
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                if needs_input_grad:
                    # Decode again in backward instead of saving every dense tile.
                    tile = checkpoint(
                        self._linear_tile, work_in, start, stop,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    tile = self._linear_tile(work_in, start, stop)
                chunks.append(tile)
            if len(chunks) == 1:
                out = chunks[0]
            else:
                out = torch.cat(chunks, dim=-1)
            del chunks
            if self.rotation == "hadamard":
                out = matmul_hadU(out)
            out = out * output_mul.to(torch.float32)
            if bias is not None:
                out = out + bias
        return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.requested_group_size}, "
            f"rotation={self.rotation!r}, bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["KronQLinear"]
