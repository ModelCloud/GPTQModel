# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Portable Torch runtime for AQLM additive vector-quantization checkpoints."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.aqlm_codec import (
    AQLM_CODE_LAYOUT_PAIRED12,
    AQLM_CODE_LAYOUT_SIGNED,
    decode_aqlm_weight,
    validate_code_layout,
)
from ...utils.backend import BACKEND
from ..forward_dtype_lock import require_no_forward
from . import WeightOnlyQuantLinear
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import autocast_active, codebook_rounding_dtype, linear_fp32_reduce, linear_wide_bias


class AQLMLinear(WeightOnlyQuantLinear):
    """AQLM linear layer with packed codebooks and no dense weight cache.

    Persistent state is limited to the codebooks, packed indices,
    output-row scales and optional bias.  Every forward decodes a bounded
    output-row tile, multiplies it, and releases the temporary weight before
    the next tile.
    """

    CHECKPOINT_REQUIRED_BUFFERS = ("codebooks", "codes", "scales", "bias")
    MODEL_DTYPE_BUFFERS = ()
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("codebooks", "scales", "bias")


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AQLM_TORCH,),
        methods=(METHOD.AQLM,),
        formats={FORMAT.AQLM: 100},
        bits=(1, 2, 3),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_level=COMPILE_LEVEL.EAGER,
    )
    QUANT_TYPE = "aqlm"

    # Bound the transient decoded weight to about 4 MiB of FP32 values.
    DECODE_TILE_VALUES = 1 << 20
    # Small activations keep the one-kernel concatenation path; larger ones
    # stage each tile directly into one preallocated output.
    DIRECT_CAT_BYTES = 1 << 20
    # Concatenate this many tile results at a time into the preallocated output.
    STAGE_BATCH_TILES = 2

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        backend: Optional[BACKEND] = None,
        adapter: Adapter = None,
        num_codebooks: int = 1,
        nbits_per_codebook: int = 16,
        in_group_size: int = 8,
        out_group_size: int = 1,
        pack_dtype: torch.dtype = torch.int32,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        name: Optional[str] = None,
        register_buffers: bool = False,
        *,
        layout_version: str = AQLM_CODE_LAYOUT_SIGNED,
        **kwargs,
    ):
        self.num_codebooks = int(num_codebooks)
        self.nbits_per_codebook = int(nbits_per_codebook)
        self.in_group_size = int(in_group_size)
        self.out_group_size = int(out_group_size)
        if int(in_features) <= 0 or int(out_features) <= 0:
            raise ValueError(
                f"AQLMLinear requires positive `in_features` and `out_features`, got {in_features} and {out_features}."
            )
        if self.out_group_size != 1:
            raise NotImplementedError("AQLMLinear only supports `out_group_size=1`.")
        if self.in_group_size <= 0:
            raise ValueError("AQLMLinear requires a positive `in_group_size`.")
        if self.in_features_group_error(in_features, self.in_group_size) is not None:
            raise NotImplementedError(self.in_features_group_error(in_features, self.in_group_size))
        if self.num_codebooks < 1:
            raise ValueError("AQLMLinear requires `num_codebooks >= 1`.")
        if self.nbits_per_codebook not in (8, 12, 16):
            raise ValueError(
                f"AQLMLinear requires `nbits_per_codebook` in (8, 12, 16); got {self.nbits_per_codebook}."
            )
        self.layout_version = validate_code_layout(
            layout_version,
            bits=self.nbits_per_codebook,
            num_codebooks=self.num_codebooks,
        )
        self.codebook_size = 1 << self.nbits_per_codebook
        self.num_groups = int(in_features) // self.in_group_size
        if self.layout_version == AQLM_CODE_LAYOUT_PAIRED12:
            self.code_dtype = torch.uint8
            self.code_shape = (int(out_features), self.num_groups, 3)
        else:
            self.code_dtype = torch.int8 if self.nbits_per_codebook <= 8 else torch.int16
            self.code_shape = (
                int(out_features),
                self.num_groups,
                self.num_codebooks,
            )
        self._storage_dtype = dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
        bias_dtype = bias_dtype or self._storage_dtype

        super().__init__(
            bits=int(bits),
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=backend or self.CONSTRAINTS.backends[0],
            adapter=adapter,
            name=name,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            bias_dtype=bias_dtype,
            **kwargs,
        )

        if register_buffers:
            self._allocate_buffers(bias=bias, storage_dtype=self._storage_dtype)
        elif not bias:
            self.bias = None

    @staticmethod
    def in_features_group_error(in_features: int, in_group_size: int) -> Optional[str]:
        if in_features % in_group_size != 0:
            return f"in_features={in_features} must be divisible by in_group_size={in_group_size}."
        return None

    @classmethod
    def validate(
        cls,
        bits: int,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        in_features: int = None,
        out_features: int = None,
        pack_dtype: torch.dtype = None,
        dtype: Optional[torch.dtype] = None,
        dynamic: Optional[dict] = None,
        device: Optional[DEVICE | torch.device] = None,
        trainable: Optional[bool] = None,
        adapter: Optional[Adapter] = None,
    ) -> Tuple[bool, Optional[Exception]]:
        ok, error = super().validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            device=device,
            trainable=trainable,
            adapter=adapter,
        )
        if not ok:
            return ok, error
        if in_features is not None and group_size not in (-1, 0):
            error = cls.in_features_group_error(in_features, group_size)
            if error is not None:
                return False, NotImplementedError(error)
        return True, None

    @staticmethod
    def _default_device() -> torch.device:
        try:
            return torch.get_default_device()
        except (AttributeError, RuntimeError):
            return torch.device("cpu")

    def _set_buffer(self, name: str, tensor: torch.Tensor) -> None:
        if name in self._buffers:
            self._buffers[name] = tensor
        else:
            self.register_buffer(name, tensor, persistent=True)

    def _allocate_buffers(
        self,
        *,
        bias: bool,
        storage_dtype: Optional[torch.dtype] = None,
        scale_dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        dtype = storage_dtype or self._storage_dtype
        scales_dtype = scale_dtype or dtype
        resolved_bias_dtype = bias_dtype or self.bias_dtype
        target_device = torch.device(device) if device is not None else self._default_device()
        with torch.inference_mode(False):
            self._set_buffer(
                "codebooks",
                torch.zeros(
                    (
                        self.num_codebooks,
                        self.codebook_size,
                        1,
                        self.in_group_size,
                    ),
                    dtype=dtype,
                    device=target_device,
                ),
            )
            self._set_buffer(
                "codes",
                torch.zeros(
                    self.code_shape,
                    dtype=self.code_dtype,
                    device=target_device,
                ),
            )
            self._set_buffer(
                "scales",
                torch.zeros(
                    (self.out_features, 1, 1, 1),
                    dtype=scales_dtype,
                    device=target_device,
                ),
            )
            if bias:
                self.__dict__.pop("bias", None)
                self._set_buffer(
                    "bias",
                    torch.zeros(self.out_features, dtype=resolved_bias_dtype, device=target_device),
                )
            else:
                self._buffers.pop("bias", None)
                self.bias = None

    def _expected_buffers(self) -> Dict[str, Tuple[int, ...]]:
        return {
            "codebooks": (
                self.num_codebooks,
                self.codebook_size,
                1,
                self.in_group_size,
            ),
            "codes": self.code_shape,
            "scales": (self.out_features, 1, 1, 1),
        }

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        require_no_forward(self, "load AQLM state")
        key = f"{prefix}codes"
        codes = state_dict.get(key)
        if isinstance(codes, torch.Tensor) and (
            codes.dtype != self.code_dtype or tuple(codes.shape) != self.code_shape
        ):
            raise RuntimeError(
                f"AQLM state tensor {key!r} must have dtype {self.code_dtype} "
                f"and shape {self.code_shape}, got {codes.dtype} and {tuple(codes.shape)}."
            )
        # Only signed 12-bit codes have spare container bits that decode would mask.
        if isinstance(codes, torch.Tensor) and self.code_dtype == torch.int16 and self.nbits_per_codebook == 12:
            try:
                self._validate_code_range(codes)
            except ValueError as exc:
                raise RuntimeError(f"Invalid AQLM state tensor {key!r}: {exc}") from exc
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _validate_code_range(self, codes: torch.Tensor) -> None:
        if self.layout_version == AQLM_CODE_LAYOUT_PAIRED12:
            return
        bits = self.nbits_per_codebook
        if codes.numel() == 0 or codes.device.type == "meta":
            return
        lower = -(1 << (bits - 1))
        upper = (1 << (bits - 1)) - 1
        low_value, high_value = torch.aminmax(codes if codes.dtype == torch.int16 else codes.to(torch.int64))
        if int(low_value) < lower or int(high_value) > upper:
            raise ValueError(
                f"codes must fit the signed {bits}-bit container range "
                f"[{lower}, {upper}], got [{int(low_value)}, {int(high_value)}]."
            )

    def _validate_loaded_state(self) -> None:
        for name, shape in self._expected_buffers().items():
            tensor = getattr(self, name, None)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{type(self).__name__} `{self.name}`: missing buffer `{name}`.")
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `{name}` has shape "
                    f"{tuple(tensor.shape)}, expected {shape}."
                )
        if self.codes.dtype != self.code_dtype:
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: `codes` must have dtype "
                f"{self.code_dtype}, got {self.codes.dtype}."
            )
        self._validate_code_range(self.codes)
        for name in ("codebooks", "scales"):
            tensor = getattr(self, name)
            if tensor.device.type != "meta" and not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{type(self).__name__} `{self.name}`: buffer `{name}` contains non-finite values.")
        bias = getattr(self, "bias", None)
        if isinstance(bias, torch.Tensor):
            self._validate_bias(bias)

    def _validate_bias(self, bias: torch.Tensor) -> None:
        if tuple(bias.shape) != (self.out_features,):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: `bias` has shape "
                f"{tuple(bias.shape)}, expected ({self.out_features},)."
            )
        if not bias.is_floating_point():
            raise TypeError(f"{type(self).__name__} `{self.name}`: `bias` must be floating point.")
        if bias.device.type != "meta" and not bool(torch.isfinite(bias).all()):
            raise ValueError(f"{type(self).__name__} `{self.name}`: `bias` contains non-finite values.")

    def post_init(self, **kwargs):
        self._validate_loaded_state()
        super().post_init(**kwargs)

    def clear_weight_cache(self) -> None:
        """AQLM keeps no decoded weight cache; this method only clears metadata."""
        self._decoded_bound = None

    def _validate_result(self, result: Any) -> None:
        for name in ("codebooks", "codes", "scales"):
            if not hasattr(result, name):
                raise ValueError(f"{type(self).__name__} `{self.name}`: `aqlm_result` must provide `{name}`.")
        codebooks = result.codebooks
        codes = result.codes
        scales = result.scales
        if not all(isinstance(t, torch.Tensor) for t in (codebooks, codes, scales)):
            raise ValueError(f"{type(self).__name__}`{self.name}`: result tensors must be torch.Tensor values.")
        expected = self._expected_buffers()
        for name, tensor in (
            ("codebooks", codebooks),
            ("codes", codes),
            ("scales", scales),
        ):
            if tuple(tensor.shape) != expected[name]:
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: result `{name}` has shape "
                    f"{tuple(tensor.shape)}, expected {expected[name]}."
                )
        for name, tensor in (("codebooks", codebooks), ("scales", scales)):
            if not tensor.is_floating_point():
                raise TypeError(f"{type(self).__name__} `{self.name}`: result `{name}` must be floating point.")
            if tensor.device.type != "meta" and not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{type(self).__name__} `{self.name}`: result `{name}` contains non-finite values.")
        if codes.dtype == torch.bool or codes.is_floating_point() or codes.is_complex():
            raise TypeError(f"{type(self).__name__} `{self.name}`: result `codes` must be an integer tensor.")
        if self.layout_version == AQLM_CODE_LAYOUT_PAIRED12:
            if codes.dtype != torch.uint8:
                raise TypeError(
                    f"{type(self).__name__} `{self.name}`: paired12-v1 `codes` must use torch.uint8, "
                    f"got {codes.dtype}."
                )
        self._validate_code_range(codes)

    def load_quant_result(self, result: Any, bias: Optional[torch.Tensor] = None) -> None:
        """Install an AQLM quantization result without changing its storage dtype."""

        require_no_forward(self, "load an AQLM quantization result")
        self._validate_result(result)
        codebooks = result.codebooks
        codes = result.codes
        scales = result.scales
        if codes.dtype != self.code_dtype:
            codes = codes.to(self.code_dtype)

        device = getattr(self, "device", None)
        if isinstance(device, torch.device) and device.type == "meta":
            device = codebooks.device
        if not isinstance(device, torch.device):
            device = codebooks.device

        if bias is not None:
            self._validate_bias(bias)

        # Preserve the checkpoint's floating storage precision.  A pre-created
        # module may have placeholder buffers, so replace them before copying.
        self._allocate_buffers(
            bias=bias is not None,
            storage_dtype=codebooks.dtype,
            scale_dtype=scales.dtype,
            bias_dtype=None if bias is None else bias.dtype,
            device=device,
        )
        with torch.inference_mode(False):
            self.codebooks.copy_(codebooks.to(device=device, dtype=self.codebooks.dtype))
            self.scales.copy_(scales.to(device=device, dtype=self.scales.dtype))
            self.codes.copy_(codes.to(device=device, dtype=self.codes.dtype))
            if bias is not None:
                self.bias.copy_(bias.detach().to(device=device))
        self._validate_loaded_state()
        self.clear_weight_cache()

    def pack(self, linear: nn.Module = None, *, aqlm_result=None, **kwargs):
        del kwargs
        if aqlm_result is None:
            raise ValueError("AQLMLinear.pack requires an `aqlm_result` produced by the AQLM quantizer.")
        bias = None if linear is None else getattr(linear, "bias", None)
        self.load_quant_result(aqlm_result, bias=bias)

    def _decode_tile_rows(self) -> int:
        if self.in_features <= 0:
            return self.out_features
        rows = self.DECODE_TILE_VALUES // self.in_features
        return max(1, min(self.out_features, rows))

    @torch.no_grad()
    def dequantize(
        self,
        dtype: Optional[torch.dtype] = None,
        *,
        device: Optional[torch.device] = None,
        tile_rows: Optional[int] = None,
    ) -> torch.Tensor:
        """Decode the dense weight for an explicit export or caller-owned operation."""

        target_dtype = self.codebooks.dtype if dtype is None else dtype
        target_device = self.codebooks.device if device is None else device
        return decode_aqlm_weight(
            self.codebooks,
            self.codes,
            self.scales,
            out_dtype=target_dtype,
            device=target_device,
            tile_rows=tile_rows,
            layout_version=self.layout_version,
        )

    def dequantize_weight(self, num_itr: int = 1, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        del num_itr
        return self.dequantize(dtype=dtype)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = self.input_rows(x)
        if rows == 0:
            return self.empty_linear_output(
                x,
                operands=(
                    getattr(self, "scales", None),
                    getattr(self, "bias", None),
                ),
            )

        rounding_dtype = codebook_rounding_dtype(x.dtype, self.codebooks.dtype)
        tile_rows = self._decode_tile_rows()
        bias = getattr(self, "bias", None)

        wide_output = None
        if self.adapter is not None:
            wide_output = torch.float32 if bias is None else torch.promote_types(torch.float32, bias.dtype)
        use_wide = wide_output is not None or rounding_dtype != x.dtype or autocast_active(x.device.type)
        stage_dtype = x.dtype if self.adapter is None else wide_output

        def compute_tile(start: int, end: int) -> torch.Tensor:
            weight = decode_aqlm_weight(
                self.codebooks,
                self.codes[start:end],
                self.scales[start:end],
                out_dtype=rounding_dtype,
                device=x.device,
                layout_version=self.layout_version,
            )
            tile_bias = None if bias is None else bias[start:end]
            try:
                if use_wide:
                    return linear_wide_bias(x, weight, tile_bias, out_dtype=wide_output)
                return linear_fp32_reduce(x, weight, tile_bias)
            finally:
                del weight

        tile_count = (self.out_features + tile_rows - 1) // tile_rows
        if tile_count == 1:
            out = compute_tile(0, self.out_features).reshape(rows, self.out_features)
        elif (
            rows
            * self.out_features
            * torch.empty(0, dtype=stage_dtype).element_size()
            <= self.DIRECT_CAT_BYTES
        ):
            tiles = []
            for start in range(0, self.out_features, tile_rows):
                end = min(self.out_features, start + tile_rows)
                tiles.append(compute_tile(start, end))
            out = torch.cat(tiles, dim=-1)
            del tiles
        else:
            # Fill one preallocated output instead of retaining every tile and
            # then materializing a second full-size concatenation copy.
            out = torch.empty(
                (rows, self.out_features), dtype=stage_dtype, device=x.device
            )
            pending = []
            batch_start = 0
            for start in range(0, self.out_features, tile_rows):
                end = min(self.out_features, start + tile_rows)
                tile = compute_tile(start, end)
                pending.append(tile.reshape(rows, end - start))
                del tile
                if len(pending) == self.STAGE_BATCH_TILES or end == self.out_features:
                    torch.cat(
                        pending,
                        dim=-1,
                        out=out[:, batch_start:end],
                    )
                    pending.clear()
                    batch_start = end
            del pending
        out = out.reshape(*x.shape[:-1], self.out_features)

        return finish_adapter(x, out, self.adapter, output_dtype=x.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={getattr(self, 'bias', None) is not None}, "
            f"num_codebooks={self.num_codebooks}, "
            f"nbits_per_codebook={self.nbits_per_codebook}, "
            f"in_group_size={self.in_group_size}, out_group_size={self.out_group_size}"
            f", layout_version={self.layout_version}"
        )
