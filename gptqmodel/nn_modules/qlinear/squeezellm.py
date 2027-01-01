# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SqueezeLLM non-uniform codebook linear for the ``squeezellm-v1`` layout.

Each output row stores a small FP32 codebook indexed by packed 3/4-bit codes,
plus a sparse FP32 residual for outliers.  The module never retains a dense
decoded weight: ``forward`` decodes bounded output-row tiles in FP32, runs the
reduction in FP32, adds the canonical FP32 bias once, and casts the result
back to the activation dtype.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.squeezellm_codec import (
    SQUEEZELLM_BITS,
    _decode_rows_validated,
    decode_weight,
    packed_words,
    validate_bits,
    validate_squeezellm_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import squeezellm_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context
from ._runtime_cache import tensor_cache_key


class SqueezeLLMLinear(WeightOnlyQuantLinear):
    """SqueezeLLM codebook + sparse residual linear (portable Torch decode)."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "squeezellm_qweight",
        "squeezellm_codebook",
        "squeezellm_rows",
        "squeezellm_cols",
        "squeezellm_vals",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "squeezellm_qweight",
        "squeezellm_codebook",
        "squeezellm_rows",
        "squeezellm_cols",
        "squeezellm_vals",
    )
    CHECKPOINT_OPTIONAL_EMPTY_BUFFERS = (
        "squeezellm_cols",
        "squeezellm_vals",
    )
    VARIABLE_SHAPE_BUFFERS = (
        "squeezellm_cols",
        "squeezellm_vals",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.SQUEEZELLM_TORCH,),
        methods=(METHOD.SQUEEZELLM,),
        formats={FORMAT.SQUEEZELLM: 100},
        bits=tuple(SQUEEZELLM_BITS),
        desc_act=(False,),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="SqueezeLLM decodes codebook rows and sparse residuals per output tile inside forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "squeezellm"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    # Keep the canonical bias and all SqueezeLLM metadata in their exact
    # checkpoint dtypes across model dtype moves.
    MODEL_DTYPE_BUFFERS = ()

    # At most 2^20 FP32 values of decoded weight per tile.
    DECODE_TILE_VALUES = 1 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return squeezellm_tensor_rules(module_config)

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
        try:
            validate_bits(bits)
        except (TypeError, ValueError) as exc:
            return False, NotImplementedError(str(exc))
        if desc_act not in (False, None):
            return False, NotImplementedError(
                f"{cls} only supports desc_act `[False]`: actual desc_act = `{desc_act}`"
            )
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size != -1:
            return False, NotImplementedError(
                f"{cls} only supports `group_size=-1`: actual group_size = `{group_size}`"
            )
        if sym is not False:
            return False, NotImplementedError(
                f"{cls} only supports asymmetric `[False]` grids: actual sym = `{sym}`"
            )
        for name, value in (("in_features", in_features), ("out_features", out_features)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                return False, ValueError(
                    f"{cls}: `{name}` must be a positive integer, got {value!r}."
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
        format: FORMAT = FORMAT.SQUEEZELLM,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.SQUEEZELLM_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        **kwargs,
    ):
        del lm_head_name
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
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=int(in_features),
            out_features=int(out_features),
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
        )
        if err is not None:
            raise err
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = -1
        self.group_size = self.in_features
        self.desc_act = False
        self.sym = False
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias)
        elif not bias:
            self.bias = None

    # ------------------------------------------------------------------ buffers
    def _allocate_buffers(self, *, bias: bool) -> None:
        n, k = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        with torch.inference_mode(False):
            self.register_buffer(
                "squeezellm_qweight",
                torch.zeros(
                    (packed_words(k, self.bits), n),
                    dtype=torch.int32,
                    device=device,
                ),
            )
            self.register_buffer(
                "squeezellm_codebook",
                torch.zeros(
                    (n, 1 << self.bits),
                    dtype=torch.float32,
                    device=device,
                ),
            )
            self.register_buffer(
                "squeezellm_rows",
                torch.zeros((n + 1,), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "squeezellm_cols",
                torch.empty((0,), dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "squeezellm_vals",
                torch.empty((0,), dtype=torch.float32, device=device),
            )
            if bias:
                self.register_buffer(
                    "bias", torch.zeros(n, dtype=torch.float32, device=device)
                )
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """SqueezeLLM keeps no decoded weight cache; drop row-bound metadata."""

        self._row_bounds_cache = None

    # ------------------------------------------------------------------ packing
    def pack(self, linear: nn.Module = None, *, squeezellm_result=None, **kwargs):
        """Copy a SqueezeLLM result payload into the buffers."""

        del kwargs
        if squeezellm_result is None:
            raise ValueError(
                "SqueezeLLMLinear.pack requires a `squeezellm_result` from the SqueezeLLM quantizer."
            )
        result = squeezellm_result
        if int(result.bits) != int(self.bits):
            raise ValueError(
                f"SqueezeLLMLinear `{self.name}`: built for {self.bits}-bit codes but the "
                f"result is {result.bits}-bit."
            )
        if int(result.in_features) != self.in_features:
            raise ValueError(
                f"SqueezeLLMLinear `{self.name}`: in_features {self.in_features} != "
                f"result {result.in_features}."
            )
        if int(result.out_features) != self.out_features:
            raise ValueError(
                f"SqueezeLLMLinear `{self.name}`: out_features {self.out_features} != "
                f"result {result.out_features}."
            )
        validate_squeezellm_tensors(
            result.qweight,
            result.codebook,
            result.rows,
            result.cols,
            result.vals,
            self.in_features,
            self.out_features,
            self.bits,
        )
        bias = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"SqueezeLLMLinear `{self.name}`: bias must have {self.out_features} entries."
                )
            if hasattr(self, "squeezellm_qweight") and self.bias is None:
                raise ValueError(
                    f"SqueezeLLMLinear `{self.name}`: received a bias but was built without one."
                )
            source = bias.detach().to(dtype=torch.float64)
            stored_bias = source.to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError(f"SqueezeLLMLinear `{self.name}`: bias must be finite.")
            if not torch.equal(stored_bias.to(torch.float64), source):
                raise ValueError(
                    f"SqueezeLLMLinear `{self.name}`: bias values cannot be stored "
                    "exactly as float32."
                )
        if not hasattr(self, "squeezellm_qweight"):
            self._allocate_buffers(bias=bias is not None)
        device = self.squeezellm_qweight.device
        self.squeezellm_qweight.data.copy_(result.qweight.to(device=device))
        self.squeezellm_codebook.data.copy_(result.codebook.to(device=device))
        self.squeezellm_rows.data.copy_(result.rows.to(device=device))
        cols = result.cols.to(device=device)
        vals = result.vals.to(device=device)
        if tuple(cols.shape) != tuple(self.squeezellm_cols.shape):
            self.squeezellm_cols = cols.clone()
        else:
            self.squeezellm_cols.data.copy_(cols)
        if tuple(vals.shape) != tuple(self.squeezellm_vals.shape):
            self.squeezellm_vals = vals.clone()
        else:
            self.squeezellm_vals.data.copy_(vals)
        if stored_bias is not None:
            self.bias.data.copy_(stored_bias.to(device=device))
        self._packed_validated = True
        self.clear_weight_cache()

    # ------------------------------------------------------------------ validation
    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        self._packed_validated = False
        self.clear_weight_cache()
        rules = squeezellm_tensor_rules(
            {
                "in_features": self.in_features,
                "out_features": self.out_features,
                "bits": self.bits,
                "bias": getattr(self, "bias", None) is not None,
            }
        )
        for name in self.VARIABLE_SHAPE_BUFFERS:
            key = prefix + name
            incoming = state_dict.get(key)
            current = self._buffers.get(name)
            if (
                isinstance(incoming, torch.Tensor)
                and current is not None
                and tuple(incoming.shape) != tuple(current.shape)
            ):
                if not rules[name].accepts(tuple(incoming.shape), incoming.dtype):
                    error_msgs.append(f"{key} has invalid SqueezeLLM shape or dtype")
                    return
                self._buffers[name] = current.new_empty(incoming.shape)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        self.clear_weight_cache()
        if self.checkpoint_payload_is_meta():
            return
        validate_squeezellm_tensors(
            self.squeezellm_qweight,
            self.squeezellm_codebook,
            self.squeezellm_rows,
            self.squeezellm_cols,
            self.squeezellm_vals,
            self.in_features,
            self.out_features,
            self.bits,
        )
        bias = getattr(self, "bias", None)
        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"SqueezeLLMLinear `{getattr(self, 'name', '')}`: bias must have "
                    f"{self.out_features} entries."
                )
            if bias.dtype != torch.float32:
                raise ValueError(
                    f"SqueezeLLMLinear `{getattr(self, 'name', '')}`: bias must be "
                    f"float32, got {bias.dtype}."
                )
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(
                    f"SqueezeLLMLinear `{getattr(self, 'name', '')}`: bias must be finite."
                )
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    # ------------------------------------------------------------------ decode
    def _row_bounds_list(self) -> list[int]:
        rows = self.squeezellm_rows
        key = tensor_cache_key(rows)
        cached = getattr(self, "_row_bounds_cache", None)
        if cached is None or cached[0] != key:
            cached = (key, rows.tolist())
            self._row_bounds_cache = cached
        return cached[1]

    def _decoded_rows(
        self,
        start: int,
        stop: int,
        row_bounds: Optional[list[int]] = None,
    ) -> torch.Tensor:
        if row_bounds is None and self.squeezellm_vals.numel() > 0:
            row_bounds = self._row_bounds_list()
        return _decode_rows_validated(
            self.squeezellm_qweight,
            self.squeezellm_codebook,
            self.squeezellm_rows,
            self.squeezellm_cols,
            self.squeezellm_vals,
            start,
            stop,
            self.in_features,
            self.bits,
            row_bounds=row_bounds,
        )

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Decode the ``[out_features, in_features]`` dense weight."""

        dtype = torch.float32 if dtype is None else dtype
        return decode_weight(
            self.squeezellm_qweight,
            self.squeezellm_codebook,
            self.squeezellm_rows,
            self.squeezellm_cols,
            self.squeezellm_vals,
            self.out_features,
            self.in_features,
            self.bits,
            dtype=dtype,
        )

    def effective_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return self.dequantize_weight(dtype=dtype)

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
        if not self._packed_validated:
            self._validate_loaded_state()
        dtype = x.dtype
        rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
        row_bounds = self._row_bounds_list() if self.squeezellm_vals.numel() > 0 else None
        with fp32_epilogue_context(x.device.type):
            flat = x.reshape(rows, self.in_features).to(torch.float32)
            bias = self.bias
            tracks_grad = torch.is_grad_enabled() and (
                flat.requires_grad
                or self.squeezellm_qweight.requires_grad
                or self.squeezellm_codebook.requires_grad
                or self.squeezellm_rows.requires_grad
                or self.squeezellm_cols.requires_grad
                or self.squeezellm_vals.requires_grad
                or (bias is not None and bias.requires_grad)
            )
            if not tracks_grad:
                out = torch.empty(
                    (rows, self.out_features),
                    dtype=torch.float32,
                    device=x.device,
                )
                for start in range(0, self.out_features, rows_per_tile):
                    stop = min(start + rows_per_tile, self.out_features)
                    weight = self._decoded_rows(start, stop, row_bounds)
                    tile = torch.nn.functional.linear(flat, weight)
                    out[:, start:stop].copy_(tile)
                    del weight, tile
                if bias is not None:
                    out.add_(bias)
                return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

            chunks = []
            for start in range(0, self.out_features, rows_per_tile):
                stop = min(start + rows_per_tile, self.out_features)
                tile = checkpoint(
                    self._linear_tile,
                    flat,
                    start,
                    stop,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                chunks.append(tile)
            if len(chunks) == 1:
                out = chunks[0]
            else:
                out = torch.cat(chunks, dim=-1)
            del chunks
            if bias is not None:
                out = out + bias
            return out.reshape(*x.shape[:-1], self.out_features).to(dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.requested_group_size}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["SqueezeLLMLinear"]
