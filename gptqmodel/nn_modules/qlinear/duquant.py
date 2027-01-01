# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DuQuant linear layer for the ``duquant-v1`` packed layout.

The module stores only nibble-packed transformed weight codes, per-row FP16
step sizes and INT16 zero points, the FP16 smoothing scale, the INT32
permutation and the FP16 block rotations.  Forward transforms activations in
FP32, quantizes them per token, decodes weight rows in bounded tiles, and
returns the input dtype.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.duquant import _iter_effective_weight_chunks, _transform_activation_rows
from ...quantization.duquant_codec import (
    DEFAULT_CLIP_RATIO_ACTIVATION,
    LAYOUT_VERSION,
    SUPPORTED_BITS,
    _decode_weight_trusted,
    decode_weight,
    packed_bytes,
    rotation_shape,
    validate_activation_bits,
    validate_bits,
    validate_block_size,
    validate_clip_ratio,
    validate_tensors,
)
from ...utils.backend import BACKEND
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import duquant_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context


def _validate_permutation(perm: torch.Tensor, groups: int) -> None:
    identity = torch.arange(perm.numel(), dtype=perm.dtype, device=perm.device)
    if groups < 2:
        if not torch.equal(perm, identity):
            raise ValueError("DuQuantLinear: dq_perm must be the identity when permutation is disabled.")
    elif not torch.equal(torch.sort(perm, stable=True).values, identity):
        raise ValueError("DuQuantLinear: dq_perm must be a bijection.")


class DuQuantLinear(WeightOnlyQuantLinear):
    """Portable Torch DuQuant W4A4 projection."""

    CHECKPOINT_EXACT_DTYPE_BUFFERS = (
        "bias",
        "dq_codes",
        "dq_delta",
        "dq_zero",
        "dq_smooth_scale",
        "dq_perm",
        "dq_rotations",
    )
    CHECKPOINT_REQUIRED_BUFFERS = (
        "dq_codes",
        "dq_delta",
        "dq_zero",
        "dq_smooth_scale",
        "dq_perm",
        "dq_rotations",
    )


    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.DUQUANT_TORCH,),
        methods=(METHOD.DUQUANT,),
        formats={FORMAT.DUQUANT: 100},
        bits=tuple(SUPPORTED_BITS),
        desc_act=(False,),
        sym=(False,),
        compile_level=COMPILE_LEVEL.EAGER,
        compile_eager_reason="DuQuant applies block rotations and per-token activation quantization in forward.",
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    QUANT_TYPE = "duquant"

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32
    MODEL_DTYPE_BUFFERS = ()

    DECODE_TILE_VALUES = 1 << 20
    ACTIVATION_CHUNK_VALUES = 4 << 20
    ROW_TILE_VALUES = 16 << 20

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return duquant_tensor_rules(module_config)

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
        activation_bits: int = 4,
        block_size: Optional[int] = None,
        shared_rotation: bool = False,
        clip_ratio_activation: float = DEFAULT_CLIP_RATIO_ACTIVATION,
        layout_version: str = LAYOUT_VERSION,
        rotation_groups: Optional[int] = None,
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
            activation_bits=activation_bits,
            block_size=block_size,
            shared_rotation=shared_rotation,
            clip_ratio_activation=clip_ratio_activation,
            layout_version=layout_version,
            rotation_groups=rotation_groups,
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
        activation_bits: int = 4,
        block_size: Optional[int] = None,
        shared_rotation: bool = False,
        clip_ratio_activation: float = DEFAULT_CLIP_RATIO_ACTIVATION,
        layout_version: str = LAYOUT_VERSION,
        rotation_groups: Optional[int] = None,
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
            bits = validate_bits(bits)
            activation_bits = validate_activation_bits(activation_bits)
            if block_size is not None:
                if rotation_groups is None or rotation_groups != 0:
                    block_size = validate_block_size(block_size, in_features)
                else:
                    block_size = validate_block_size(block_size)
            clip_ratio_activation = validate_clip_ratio(clip_ratio_activation, "clip_ratio_activation")
        except (ValueError, TypeError) as exc:
            return False, NotImplementedError(str(exc))
        if rotation_groups is not None and (
            isinstance(rotation_groups, bool)
            or not isinstance(rotation_groups, int)
            or rotation_groups not in (0, 1, 2)
        ):
            return False, NotImplementedError(
                f"{cls} rotation_groups must be None, 0, 1 or 2: actual = `{rotation_groups}`"
            )
        if desc_act not in (False, None):
            return False, NotImplementedError(
                f"{cls} only supports desc_act `[False]`: actual desc_act = `{desc_act}`"
            )
        if sym is not False:
            return False, NotImplementedError(
                f"{cls} only supports asymmetric grids (`sym=False`): actual sym = `{sym}`"
            )
        if isinstance(group_size, bool) or group_size not in (-1, None):
            return False, NotImplementedError(f"{cls} only supports group_size -1: actual group_size = `{group_size}`")
        if not isinstance(shared_rotation, bool):
            return False, NotImplementedError(f"{cls} shared_rotation must be a bool: actual = `{shared_rotation}`")
        if layout_version != LAYOUT_VERSION:
            return False, NotImplementedError(
                f"{cls} only supports layout_version `{LAYOUT_VERSION}`: actual = `{layout_version}`"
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
        format: FORMAT = FORMAT.DUQUANT,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        backend: BACKEND = BACKEND.DUQUANT_TORCH,
        name: Optional[str] = None,
        lm_head_name: Optional[str] = None,
        activation_bits: int = 4,
        block_size: int = 128,
        shared_rotation: bool = False,
        clip_ratio_activation: float = DEFAULT_CLIP_RATIO_ACTIVATION,
        layout_version: str = LAYOUT_VERSION,
        rotation_groups: Optional[int] = None,
        **kwargs,
    ):
        del lm_head_name, kwargs
        in_features = int(in_features)
        out_features = int(out_features)
        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            bias_dtype=bias_dtype,
        )
        _, err = self.validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
            activation_bits=activation_bits,
            block_size=block_size,
            shared_rotation=shared_rotation,
            clip_ratio_activation=clip_ratio_activation,
            layout_version=layout_version,
            rotation_groups=rotation_groups,
        )
        if err is not None:
            raise err
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                "DuQuantLinear: in_features and out_features must be positive, "
                f"got in_features={in_features}, out_features={out_features}."
            )
        self.format = FORMAT(format) if not isinstance(format, FORMAT) else format
        self.requested_group_size = -1
        self.group_size = -1
        self.desc_act = False
        self.sym = False
        self.activation_bits = int(activation_bits)
        self.block_size = int(block_size)
        self.shared_rotation = bool(shared_rotation)
        self.clip_ratio_activation = float(clip_ratio_activation)
        self.layout_version = str(layout_version)
        if rotation_groups is not None and (
            isinstance(rotation_groups, bool)
            or not isinstance(rotation_groups, int)
            or rotation_groups not in (0, 1, 2)
        ):
            raise ValueError(f"DuQuantLinear: rotation_groups must be None, 0, 1 or 2, got {rotation_groups!r}.")
        self.rotation_groups = rotation_groups
        self._bias_enabled = bool(bias)
        self._packed_validated = False
        if register_buffers:
            self._allocate_buffers(bias=bias)
            self.rotation_groups = int(self.dq_rotations.shape[0])
        elif not bias:
            self.bias = None

    def _allocate_buffers(self, *, bias: bool) -> None:
        rows, columns = self.out_features, self.in_features
        device = getattr(self, "device", None)
        if not isinstance(device, (torch.device, str)):
            device = torch.get_default_device()
        if self.rotation_groups is None:
            shape = rotation_shape(
                columns,
                self.block_size,
                rotation=False,
                permutation=False,
                shared_rotation=self.shared_rotation,
            )
        else:
            shape = rotation_shape(
                columns,
                self.block_size,
                rotation=self.rotation_groups > 0,
                permutation=self.rotation_groups >= 2,
                shared_rotation=self.shared_rotation,
            )
        with torch.inference_mode(False):
            self.register_buffer(
                "dq_codes",
                torch.zeros((rows, packed_bytes(columns)), dtype=torch.uint8, device=device),
            )
            self.register_buffer("dq_delta", torch.ones((rows,), dtype=torch.float16, device=device))
            self.register_buffer("dq_zero", torch.zeros((rows,), dtype=torch.int16, device=device))
            self.register_buffer(
                "dq_smooth_scale",
                torch.ones((columns,), dtype=torch.float16, device=device),
            )
            self.register_buffer(
                "dq_perm",
                torch.arange(columns, dtype=torch.int32, device=device),
            )
            self.register_buffer(
                "dq_rotations",
                torch.empty(shape, dtype=torch.float16, device=device),
            )
            if bias:
                self.register_buffer("bias", torch.zeros((rows,), dtype=torch.float32, device=device))
            else:
                self.bias = None

    def clear_weight_cache(self) -> None:
        """DuQuant retains only packed buffers and per-call decoded tiles."""

    def pack(self, linear: nn.Module = None, *, duquant_result=None, **kwargs):
        del kwargs
        if duquant_result is None:
            raise ValueError("DuQuantLinear.pack requires a `duquant_result` from the DuQuant quantizer.")
        result = duquant_result
        if int(result.bits) != int(self.bits):
            raise ValueError(
                f"DuQuantLinear `{self.name}`: built for {self.bits}-bit codes but result is {result.bits}."
            )
        if int(result.activation_bits) != int(self.activation_bits):
            raise ValueError(
                f"DuQuantLinear `{self.name}`: activation_bits {self.activation_bits} != result {result.activation_bits}."
            )
        if int(result.in_features) != self.in_features:
            raise ValueError(
                f"DuQuantLinear `{self.name}`: in_features {self.in_features} != result {result.in_features}."
            )
        if int(result.out_features) != self.out_features:
            raise ValueError(
                f"DuQuantLinear `{self.name}`: out_features {self.out_features} != result {result.out_features}."
            )
        if int(result.block_size) != self.block_size:
            raise ValueError(
                f"DuQuantLinear `{self.name}`: block_size {self.block_size} != result {result.block_size}."
            )
        if bool(result.shared_rotation) != self.shared_rotation:
            raise ValueError(
                f"DuQuantLinear `{self.name}`: shared_rotation {self.shared_rotation} != result {result.shared_rotation}."
            )
        if result.layout_version != self.layout_version:
            raise ValueError(
                f"DuQuantLinear `{self.name}`: layout_version {self.layout_version!r} != result {result.layout_version!r}."
            )
        if not math.isclose(
            float(result.clip_ratio_activation), self.clip_ratio_activation, rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(
                "DuQuantLinear "
                f"`{self.name}`: clip_ratio_activation {self.clip_ratio_activation} != "
                f"result {result.clip_ratio_activation}."
            )
        validate_tensors(
            result.codes,
            result.delta,
            result.zero,
            in_features=self.in_features,
            out_features=self.out_features,
        )
        if (
            not isinstance(result.smooth_scale, torch.Tensor)
            or result.smooth_scale.dtype != torch.float16
            or tuple(result.smooth_scale.shape) != (self.in_features,)
        ):
            raise ValueError(
                "DuQuantLinear `" + self.name + "`: smooth_scale must be float16 with in_features entries."
            )
        if not bool(torch.isfinite(result.smooth_scale).all()) or not bool((result.smooth_scale > 0).all()):
            raise ValueError("DuQuantLinear `" + self.name + "`: smooth_scale must be finite and positive.")
        if (
            not isinstance(result.perm, torch.Tensor)
            or result.perm.dtype != torch.int32
            or tuple(result.perm.shape) != (self.in_features,)
        ):
            raise ValueError("DuQuantLinear `" + self.name + "`: perm must be int32 with in_features entries.")
        rotations = result.rotations
        if not isinstance(rotations, torch.Tensor) or rotations.dtype != torch.float16:
            raise ValueError("DuQuantLinear `" + self.name + "`: rotations must be a float16 tensor.")
        groups = int(rotations.shape[0]) if rotations.ndim >= 1 else -1
        if rotations.ndim != 4 or rotations.shape[2:] != (self.block_size, self.block_size):
            raise ValueError(
                f"DuQuantLinear `{getattr(self, 'name', '')}`: rotations must have "
                f"shape (groups, L, {self.block_size}, {self.block_size}), got "
                f"{tuple(rotations.shape)}."
            )
        if int(result.max_rotation_steps) < 0:
            raise ValueError("DuQuantLinear `" + self.name + "`: max_rotation_steps must be non-negative.")
        if result.permutation_rounds and int(result.max_rotation_steps) == 0:
            raise ValueError("DuQuantLinear `" + self.name + "`: permutation_rounds requires rotation to be enabled.")
        expected_groups = (2 if result.permutation_rounds else 1) if int(result.max_rotation_steps) > 0 else 0
        if groups != expected_groups:
            raise ValueError(
                "DuQuantLinear `" + getattr(self, "name", "") + "`: rotations group count "
                f"{groups} does not match expected {expected_groups}."
            )
        _validate_permutation(result.perm, groups)
        if groups > 0 and self.in_features % self.block_size:
            raise ValueError("DuQuantLinear `" + getattr(self, "name", "") + "`: block_size must divide in_features.")
        expected_l = 1 if self.shared_rotation else self.in_features // self.block_size
        if groups > 0 and int(rotations.shape[1]) != expected_l:
            raise ValueError(
                "DuQuantLinear `" + getattr(self, "name", "") + "`: rotations block count "
                f"{rotations.shape[1]} does not match expected {expected_l}."
            )
        if groups == 0 and int(rotations.shape[1]) != 1:
            raise ValueError(
                "DuQuantLinear `" + getattr(self, "name", "") + "`: invalid empty rotation shape "
                f"{tuple(rotations.shape)}."
            )
        if not bool(torch.isfinite(rotations).all()):
            raise ValueError("DuQuantLinear `" + getattr(self, "name", "") + "`: rotations must be finite.")
        bias_source = None if linear is None else getattr(linear, "bias", None)
        stored_bias = None
        if bias_source is not None:
            if not self._bias_enabled:
                raise ValueError(
                    f"DuQuantLinear `{getattr(self, 'name', '')}`: received a bias but was built without one."
                )
            if tuple(bias_source.shape) != (self.out_features,):
                raise ValueError(
                    f"DuQuantLinear `{getattr(self, 'name', '')}`: bias must have {self.out_features} entries."
                )
            stored_bias = bias_source.detach().to(dtype=torch.float32)
            if not bool(torch.isfinite(stored_bias).all()):
                raise ValueError("DuQuantLinear: bias must be finite.")
        if not hasattr(self, "dq_codes"):
            self._allocate_buffers(bias=self._bias_enabled)
        device = self.dq_codes.device
        self.dq_codes.data.copy_(result.codes)
        self.dq_delta.data.copy_(result.delta)
        self.dq_zero.data.copy_(result.zero)
        self.dq_smooth_scale.data.copy_(result.smooth_scale)
        self.dq_perm.data.copy_(result.perm)
        rotations_target = rotations.to(device=device, dtype=torch.float16).contiguous()
        self.rotation_groups = int(rotations_target.shape[0])
        if tuple(self.dq_rotations.shape) != tuple(rotations_target.shape):
            self.dq_rotations = rotations_target.clone()
        else:
            self.dq_rotations.data.copy_(rotations_target)
        if getattr(self, "bias", None) is not None:
            if stored_bias is not None:
                self.bias.data.copy_(stored_bias.to(device=device))
            else:
                self.bias.data.zero_()
        self._packed_validated = False
        self.clear_weight_cache()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        self._packed_validated = False
        rules = duquant_tensor_rules(
            {
                "in_features": self.in_features,
                "out_features": self.out_features,
                "bits": self.bits,
                "activation_bits": self.activation_bits,
                "block_size": self.block_size,
                "shared_rotation": self.shared_rotation,
                "rotation_groups": self.rotation_groups,
                "bias": getattr(self, "bias", None) is not None,
            }
        )
        for name, rule in rules.items():
            key = prefix + name
            incoming = state_dict.get(key)
            if isinstance(incoming, torch.Tensor) and not rule.accepts(tuple(incoming.shape), incoming.dtype):
                error_msgs.append(f"{key} has invalid DuQuant shape or dtype")
                return
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _validate_loaded_state(self) -> None:
        self._packed_validated = False
        if self.checkpoint_payload_is_meta():
            return
        validate_tensors(
            self.dq_codes,
            self.dq_delta,
            self.dq_zero,
            in_features=self.in_features,
            out_features=self.out_features,
        )
        if self.dq_smooth_scale.shape != (self.in_features,) or self.dq_smooth_scale.dtype != torch.float16:
            raise ValueError("DuQuantLinear: dq_smooth_scale has invalid shape or dtype.")
        if not bool(torch.isfinite(self.dq_smooth_scale).all()) or not bool((self.dq_smooth_scale > 0).all()):
            raise ValueError("DuQuantLinear: dq_smooth_scale must be finite and positive.")
        if self.dq_perm.shape != (self.in_features,) or self.dq_perm.dtype != torch.int32:
            raise ValueError("DuQuantLinear: dq_perm has invalid shape or dtype.")
        if self.dq_rotations.ndim != 4 or self.dq_rotations.dtype != torch.float16:
            raise ValueError("DuQuantLinear: dq_rotations must be 4-D float16.")
        if self.dq_rotations.shape[2:] != (self.block_size, self.block_size):
            raise ValueError("DuQuantLinear: dq_rotations block size mismatch.")
        groups = int(self.dq_rotations.shape[0])
        if groups not in (0, 1, 2):
            raise ValueError("DuQuantLinear: dq_rotations group count must be 0, 1 or 2.")
        if self.rotation_groups is not None and groups != int(self.rotation_groups):
            raise ValueError("DuQuantLinear: dq_rotations group count does not match module config.")
        _validate_permutation(self.dq_perm, groups)
        if groups > 0:
            if self.in_features % self.block_size:
                raise ValueError("DuQuantLinear: rotations require block_size to divide in_features.")
            expected_l = 1 if self.shared_rotation else self.in_features // self.block_size
            if int(self.dq_rotations.shape[1]) != expected_l:
                raise ValueError("DuQuantLinear: rotation block count mismatch.")
        if not bool(torch.isfinite(self.dq_rotations).all()):
            raise ValueError("DuQuantLinear: dq_rotations must be finite.")
        bias = getattr(self, "bias", None)
        if bias is not None:
            if bias.shape != (self.out_features,) or bias.dtype != torch.float32:
                raise ValueError("DuQuantLinear: bias must be float32 with out_features entries.")
            if not bool(torch.isfinite(bias).all()):
                raise ValueError("DuQuantLinear: bias must be finite.")
        self._packed_validated = True

    def validate_decode_range(self) -> None:
        self._validate_loaded_state()

    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dtype = torch.float32 if dtype is None else dtype
        self._validate_loaded_state()
        decoded = decode_weight(
            self.dq_codes,
            self.dq_delta,
            self.dq_zero,
            in_features=self.in_features,
        )
        return decoded.to(dtype)

    def effective_weight(self, dtype: Optional[torch.dtype | str] = None) -> torch.Tensor:
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        dtype = torch.float32 if dtype is None else dtype
        self._validate_loaded_state()
        weight = torch.empty(
            (self.out_features, self.in_features),
            dtype=dtype,
            device=self.dq_codes.device,
        )
        for start, stop, chunk in _iter_effective_weight_chunks(
            self.dq_codes,
            self.dq_delta,
            self.dq_zero,
            self.dq_rotations,
            self.dq_perm,
            self.dq_smooth_scale,
            in_features=self.in_features,
            out_features=self.out_features,
            block_size=self.block_size,
            permutation_rounds=self.dq_rotations.shape[0] >= 2,
        ):
            weight[start:stop].copy_(chunk.to(dtype=dtype))
            del chunk
        return weight

    def iter_effective_weight_chunks(self):
        """Yield ``(start, stop, chunk)`` FP32 effective-weight row chunks."""

        self._validate_loaded_state()
        return _iter_effective_weight_chunks(
            self.dq_codes,
            self.dq_delta,
            self.dq_zero,
            self.dq_rotations,
            self.dq_perm,
            self.dq_smooth_scale,
            in_features=self.in_features,
            out_features=self.out_features,
            block_size=self.block_size,
            permutation_rounds=self.dq_rotations.shape[0] >= 2,
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        empty = self.empty_linear_output(x)
        if empty is not None:
            return empty
        rows = self.input_rows(x)
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__}({self.name}) expected input width {self.in_features}, got {x.shape[-1]}."
            )
        if not self._packed_validated:
            self._validate_loaded_state()
        validate_tensors(
            self.dq_codes,
            self.dq_delta,
            self.dq_zero,
            in_features=self.in_features,
            out_features=self.out_features,
        )
        dtype = x.dtype
        with fp32_epilogue_context(x.device.type):
            flat = x.reshape(rows, self.in_features)
            bias = getattr(self, "bias", None)
            rows_per_tile = max(1, self.DECODE_TILE_VALUES // max(1, self.in_features))
            rows_per_chunk = max(1, self.ROW_TILE_VALUES // max(1, self.in_features))
            out = None
            for row_start in range(0, rows, rows_per_chunk):
                row_stop = min(row_start + rows_per_chunk, rows)
                transformed = _transform_activation_rows(
                    flat[row_start:row_stop],
                    self.dq_smooth_scale,
                    self.dq_rotations,
                    self.dq_perm,
                    self.dq_rotations.shape[0] >= 2,
                    self.block_size,
                    self.clip_ratio_activation,
                    self.ACTIVATION_CHUNK_VALUES,
                )
                if out is None:
                    out = torch.empty(
                        (rows, self.out_features),
                        dtype=dtype,
                        device=x.device,
                    )
                for start in range(0, self.out_features, rows_per_tile):
                    stop = min(start + rows_per_tile, self.out_features)
                    weight = _decode_weight_trusted(
                        self.dq_codes[start:stop],
                        self.dq_delta[start:stop],
                        self.dq_zero[start:stop],
                        in_features=self.in_features,
                    )
                    tile = torch.nn.functional.linear(transformed, weight)
                    if bias is not None:
                        tile.add_(bias[start:stop].to(torch.float32))
                    out[row_start:row_stop, start:stop].copy_(tile)
                    del weight, tile
                del transformed
            if out is None:
                out = torch.empty((0, self.out_features), dtype=dtype, device=x.device)
        return out.reshape(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, activation_bits={self.activation_bits}, "
            f"block_size={self.block_size}, shared_rotation={self.shared_rotation}, "
            f"bias={getattr(self, 'bias', None) is not None}"
        )


__all__ = ["DuQuantLinear"]
