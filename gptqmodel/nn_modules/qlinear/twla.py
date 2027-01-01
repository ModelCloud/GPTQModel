# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TWLA ternary kernel.

The checkpoint stores sixteen two-bit ternary lanes per INT32 word, one FP16
shift and scale per input group, and the two small Kronecker rotation factors.
The forward rotates the activation with those factors and applies the optional
per-token activation quantizer.

On a measured GPU family the contraction runs through the fused ternary GEMM
in ``twla_gemm_triton``, which decodes the packed words inside the kernel. The
portable Torch loop decodes one input group at a time and is the fallback for
CPU, unmeasured GPU families, missing Triton and compiled traces. Neither path
keeps a dense weight copy.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...models._const import DEVICE, PLATFORM
from ...quantization.config import FORMAT, METHOD
from ...quantization.twla import (
    TRITS_PER_WORD,
    _apply_kronecker_owned,
    apply_kronecker,
    quantize_activation,
    unpack_trits,
    validate_kotms_rotation_width,
)
from ...utils.arch import tuning_family
from ...utils.backend import BACKEND
from ...utils.torch import dynamo_is_compiling
from ..forward_dtype_lock import require_no_forward
from ..qlinear._numerics import fp32_epilogue_context
from . import WeightOnlyQuantLinear
from ._checkpoint_layout import twla_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._pack_validation import validate_pack_tensor


# Only these tuning families use the fused launch.
TWLA_FUSED_FAMILIES = ("ada", "blackwell", "rdna4")
_STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

#: Column tile for the portable dequantization and forward weight builders.
#: A 4096-wide group previously materialized several full FP32 weight copies
#: at once; building one bounded tile at a time keeps the transient small
#: without changing any elementwise value or the single-GEMM reduction order.
_TWLA_WEIGHT_TILE = 512
_TWLA_FORWARD_TILE_THRESHOLD = 1024


@lru_cache(maxsize=1)
def _twla_gpu_gemm():
    """Return the fused ternary GEMM launcher, or ``None`` without Triton."""

    try:
        from .twla_gemm_triton import twla_gemm
    except ImportError:
        return None
    return twla_gemm


class TwlaTorchLinear(WeightOnlyQuantLinear):
    """Ternary-weight TWLA linear with a fused GPU forward and a Torch fallback."""

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32

    CHECKPOINT_REQUIRED_BUFFERS = (
        "qweight",
        "scales",
        "shifts",
        "g_idx",
        "twla_l",
        "twla_r",
        "twla_enabled",
        "act_bits",
        "act_clip",
    )


    # Portable torch forward, measured on CPU with tests/kernels/compile_probe.py
    # on the default runtime state (kotms=True, act_bits=16): eager=True,
    # graph_breaks=0, and dynamo/aot_eager/inductor all pass.  The ILA-AMP
    # activation path (act_bits<16) has Tensor.item() graph breaks, but that is
    # an opt-in state, not the default.  CUDA-graph capture is CUDA-only and
    # not measured here; the forward also allocates its output in Python, so the
    # class does not claim capture.  The fused GPU kernel is skipped while
    # Dynamo traces, so compiled calls keep this portable path.

    QUANT_TYPE = "twla"
    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.TWLA_TORCH,),
        methods=(METHOD.TWLA,),
        formats={FORMAT.TWLA: 100},
        bits=(2,),
        in_features_divisible_by=(TRITS_PER_WORD,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
        compile_level=COMPILE_LEVEL.INDUCTOR,
        compile_eager_reason="portable TWLA decode has no measured static-cache win (#4984)",
    )
    # The rotation factors are small and stay in FP32: narrowing them would
    # perturb every activation before the ternary matmul.  The forward casts
    # them to the activation dtype per call.  Scales, shifts and the clip keep
    # the width the checkpoint stored.
    MODEL_DTYPE_BUFFERS = ("bias",)
    CHECKPOINT_EXACT_DTYPE_BUFFERS = ("scales", "shifts", "twla_l", "twla_r", "act_clip")
    # Class-level default for modules reinterpreted with ``__class__`` swaps.
    _bias_expected = None

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return twla_tensor_rules(module_config)

    @classmethod
    def _validate_shape_constraints(
        cls,
        *,
        in_features: int | None = None,
        out_features: int | None = None,
    ):
        """Reject a width whose dense KOTMS rotation factor would be oversized."""

        ok, error = super()._validate_shape_constraints(
            in_features=in_features, out_features=out_features
        )
        if not ok or in_features is None:
            return ok, error
        try:
            validate_kotms_rotation_width(in_features, context=cls.__name__)
        except ValueError as exc:
            return False, NotImplementedError(str(exc))
        return True, None

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = 128,
        desc_act: bool = False,
        sym: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = False,
        dtype: Optional[torch.dtype] = None,
        bias_dtype: Optional[torch.dtype] = None,
        format: Optional[FORMAT] = None,
        backend: BACKEND = BACKEND.TWLA_TORCH,
        **kwargs,
    ):
        if int(bits) != 2:
            raise ValueError(f"TwlaTorchLinear only supports 2-bit ternary lanes, got bits={bits}.")
        if bool(desc_act):
            raise ValueError("TwlaTorchLinear does not support `desc_act=True`.")
        if bool(sym):
            raise ValueError("TwlaTorchLinear requires asymmetric ternary weights (`sym=False`).")
        if int(in_features) % TRITS_PER_WORD:
            raise ValueError(
                f"TwlaTorchLinear requires in_features divisible by {TRITS_PER_WORD}, "
                f"got {in_features}."
            )
        if int(group_size) == 0 or (int(group_size) > 0 and int(group_size) % TRITS_PER_WORD):
            raise ValueError("TwlaTorchLinear requires group_size=-1 or a positive multiple of 16.")

        self.group_size = int(group_size)
        self.desc_act = False
        self.sym = False
        self._bias_expected = bool(bias)
        self.format = FORMAT.TWLA if format is None else format
        self.num_groups = (
            1 if self.group_size == -1 else (int(in_features) + self.group_size - 1) // self.group_size
        )
        self._rotation_dtype = torch.float32
        self._act_bits_int = 16
        self._act_clip_float = 1.0
        self._kotms_enabled = False

        super().__init__(
            bits=int(bits),
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bool(bias),
            backend=backend,
            adapter=adapter,
            register_buffers=False,
            pack_dtype=pack_dtype,
            dtype=dtype,
            bias_dtype=bias_dtype,
            **kwargs,
        )
        self.dim_l, self.dim_r = validate_kotms_rotation_width(
            int(in_features), context=type(self).__name__
        )

        if bias:
            with torch.inference_mode(False):
                self.register_buffer(
                    "bias",
                    torch.zeros(self.out_features, dtype=self.bias_dtype),
                )
        else:
            self.bias = None
        if register_buffers:
            self._allocate_buffers(bias=bool(bias))

    def _allocate_buffers(self, *, bias: bool, device: Optional[torch.device] = None) -> None:
        if device is None:
            device = next(
                (tensor.device for tensor in self._buffers.values() if tensor is not None),
                None,
            )
        with torch.inference_mode(False):
            if "qweight" not in self._buffers:
                self.register_buffer(
                    "qweight",
                    torch.zeros(
                        (self.in_features // TRITS_PER_WORD, self.out_features),
                        dtype=torch.int32,
                        device=device,
                    ),
                )
            if "scales" not in self._buffers:
                self.register_buffer(
                    "scales",
                    torch.zeros(
                        (self.num_groups, self.out_features),
                        dtype=torch.float16,
                        device=device,
                    ),
                )
            if "shifts" not in self._buffers:
                self.register_buffer(
                    "shifts",
                    torch.zeros(
                        (self.num_groups, self.out_features),
                        dtype=torch.float16,
                        device=device,
                    ),
                )
            if "g_idx" not in self._buffers:
                self.register_buffer("g_idx", self._canonical_group_indices(device))
            if "twla_l" not in self._buffers:
                self.register_buffer(
                    "twla_l",
                    torch.eye(self.dim_l, dtype=self._rotation_dtype, device=device),
                )
            if "twla_r" not in self._buffers:
                self.register_buffer(
                    "twla_r",
                    torch.eye(self.dim_r, dtype=self._rotation_dtype, device=device),
                )
            if "twla_enabled" not in self._buffers:
                self.register_buffer(
                    "twla_enabled",
                    torch.zeros((), dtype=torch.int32, device=device),
                )
            if "act_bits" not in self._buffers or self.act_bits.numel() != 1:
                self.register_buffer(
                    "act_bits",
                    torch.full((), 16, dtype=torch.int32, device=device),
                )
            if "act_clip" not in self._buffers or self.act_clip.numel() != 1:
                self.register_buffer(
                    "act_clip",
                    torch.ones((), dtype=torch.float32, device=device),
                )
            if bias and getattr(self, "bias", None) is None:
                self.register_buffer(
                    "bias",
                    torch.zeros(self.out_features, dtype=self.bias_dtype, device=device),
                )

    def _canonical_group_indices(self, device) -> torch.Tensor:
        if self.group_size == -1:
            return torch.zeros(self.in_features, dtype=torch.int32, device=device)
        return torch.arange(self.in_features, dtype=torch.int32, device=device) // self.group_size

    def _validate_group_indices(self, g_idx: torch.Tensor) -> None:
        if not torch.equal(g_idx, self._canonical_group_indices(g_idx.device)):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: buffer `g_idx` must describe "
                "canonical contiguous groups."
            )

    def _validate_state_values(
        self,
        *,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        shifts: torch.Tensor,
        g_idx: torch.Tensor,
        twla_l: torch.Tensor,
        twla_r: torch.Tensor,
        bias: Optional[torch.Tensor],
        act_bits: int,
        act_clip: float,
    ) -> None:
        self._validate_group_indices(g_idx)
        # A 2-bit lane holds the unused code 3 only when both of its bits are
        # set. Inspect the packed words instead of decoding the full [out, in]
        # matrix, so corrupt external checkpoints fail here without adding a
        # device synchronization to the forward path.
        invalid_words = (qweight & (qweight >> 1) & 0x55555555) != 0
        if bool(invalid_words.any()):
            row, column = invalid_words.nonzero()[0].tolist()
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: buffer `qweight` stores the unused "
                f"ternary code 3 (first at word [{row}, {column}]); TWLA checkpoints must "
                "use codes 0..2 only."
            )
        for name, tensor in (
            ("scales", scales),
            ("shifts", shifts),
            ("twla_l", twla_l),
            ("twla_r", twla_r),
        ):
            if tensor.device.type != "meta" and not bool(torch.isfinite(tensor).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `{name}` contains "
                    "non-finite values."
                )
        if not math.isfinite(act_clip):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: `act_clip` contains non-finite values."
            )
        if bias is not None and bias.device.type != "meta":
            if not bool(torch.isfinite(bias).all()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `bias` contains "
                    "non-finite values."
                )
        for name, matrix in (("twla_l", twla_l), ("twla_r", twla_r)):
            if matrix.device.type == "meta":
                continue
            matrix = matrix.to(torch.float32)
            eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
            gram = matrix @ matrix.T
            tolerance = 1e-3 * math.sqrt(matrix.shape[0])
            if not bool(((gram - eye).abs().max() <= tolerance).item()):
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `{name}` must be "
                    f"orthogonal within tolerance {tolerance:.3g}."
                )
        if self.dim_l * self.dim_r != self.in_features:
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: rotation factors do not span in_features."
            )
        if act_bits not in (16, 2, 4, 6, 8):
            raise ValueError(f"{type(self).__name__}: unsupported act_bits={act_bits}.")
        if not 0.0 < act_clip <= 1.0:
            raise ValueError(f"{type(self).__name__}: act_clip must be in (0, 1].")

    def _validate_loaded_state(self) -> None:
        expected = {
            "qweight": (self.in_features // TRITS_PER_WORD, self.out_features),
            "scales": (self.num_groups, self.out_features),
            "shifts": (self.num_groups, self.out_features),
            "g_idx": (self.in_features,),
            "twla_l": (self.dim_l, self.dim_l),
            "twla_r": (self.dim_r, self.dim_r),
        }
        for name, shape in expected.items():
            tensor = getattr(self, name, None)
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{type(self).__name__} `{self.name}`: missing buffer `{name}`.")
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"{type(self).__name__} `{self.name}`: buffer `{name}` has shape "
                    f"{tuple(tensor.shape)}, expected {shape}."
                )
        for name in ("twla_enabled", "act_bits", "act_clip"):
            tensor = getattr(self, name, None)
            if not isinstance(tensor, torch.Tensor) or tensor.numel() != 1:
                raise ValueError(f"{type(self).__name__} `{self.name}`: `{name}` must be a scalar.")
        self._validate_state_values(
            qweight=self.qweight,
            scales=self.scales,
            shifts=self.shifts,
            g_idx=self.g_idx,
            twla_l=self.twla_l,
            twla_r=self.twla_r,
            bias=getattr(self, "bias", None),
            act_bits=int(self.act_bits.item()),
            act_clip=float(self.act_clip.item()),
        )

    def post_init(self, **kwargs):
        super().post_init(**kwargs)
        self._validate_loaded_state()
        self._act_bits_int = int(self.act_bits.item())
        self._act_clip_float = float(self.act_clip.item())
        self._kotms_enabled = bool(int(self.twla_enabled.item()))

    def _set_activation_bits(self, bits: int) -> None:
        """Update the per-module activation width after ILA-AMP."""
        bits = int(bits)
        if bits not in (16, 2, 4, 6, 8):
            raise ValueError(f"TwlaTorchLinear: unsupported activation bits {bits}.")
        with torch.no_grad():
            self.act_bits.fill_(bits)
        self._act_bits_int = bits

    @torch.no_grad()
    def pack(
        self,
        linear: nn.Module,
        qweight: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        shifts: Optional[torch.Tensor] = None,
        g_idx: Optional[torch.Tensor] = None,
        left: Optional[torch.Tensor] = None,
        right: Optional[torch.Tensor] = None,
        dim_l: Optional[int] = None,
        dim_r: Optional[int] = None,
        kotms_enabled: bool = True,
        act_bits: int = 16,
        act_clip: float = 1.0,
        **kwargs,
    ):
        del kwargs
        require_no_forward(self, "pack TWLA weights")
        context = f"{type(self).__name__} `{self.name}`"
        if qweight is None:
            raise ValueError("TwlaTorchLinear.pack requires a packed `qweight`.")
        if scales is None or shifts is None or g_idx is None:
            raise ValueError("TwlaTorchLinear.pack requires scales, shifts and g_idx.")

        expects_bias = self._bias_expected
        if expects_bias is None:
            expects_bias = getattr(self, "bias", None) is not None
        linear_bias = getattr(linear, "bias", None)
        if expects_bias and linear_bias is None:
            raise ValueError(
                "TwlaTorchLinear.pack: the kernel was built with a bias but the "
                "source linear has none."
            )

        if dim_l is not None:
            if isinstance(dim_l, bool) or not isinstance(dim_l, int) or dim_l != self.dim_l:
                raise ValueError(
                    f"TwlaTorchLinear.pack: dim_l={dim_l} does not match "
                    f"in_features={self.in_features}."
                )
        if dim_r is not None:
            if isinstance(dim_r, bool) or not isinstance(dim_r, int) or dim_r != self.dim_r:
                raise ValueError(
                    f"TwlaTorchLinear.pack: dim_r={dim_r} does not match "
                    f"in_features={self.in_features}."
                )
        if (left is None) != (right is None):
            raise ValueError(
                "TwlaTorchLinear.pack requires both `left` and `right` rotation "
                "factors, or neither to use identity defaults."
            )
        if self.dim_l * self.dim_r != self.in_features:
            raise ValueError("TwlaTorchLinear.pack: rotation dimensions do not span in_features.")
        if isinstance(act_bits, bool) or not isinstance(act_bits, int):
            raise ValueError(
                f"{context}: `act_bits` must be an integer, got {type(act_bits).__name__}."
            )
        if isinstance(act_clip, bool) or not isinstance(act_clip, (int, float)):
            raise ValueError(
                f"{context}: `act_clip` must be a real number, got {type(act_clip).__name__}."
            )
        def _target_float_dtype(name: str, default: torch.dtype) -> torch.dtype:
            existing = self._buffers.get(name)
            if isinstance(existing, torch.Tensor) and existing.dtype in _STANDARD_FLOAT_DTYPES:
                return existing.dtype
            return default

        target_act_clip_dtype = _target_float_dtype("act_clip", torch.float32)
        act_clip_float = float(
            torch.tensor(float(act_clip), dtype=target_act_clip_dtype, device="cpu").item()
        )

        validate_pack_tensor(
            qweight,
            context=context,
            field="qweight",
            shape=(self.in_features // TRITS_PER_WORD, self.out_features),
            dtype=torch.int32,
        )
        validate_pack_tensor(
            scales,
            context=context,
            field="scales",
            shape=(self.num_groups, self.out_features),
            dtype=None,
        )
        if scales.dtype not in _STANDARD_FLOAT_DTYPES:
            raise ValueError(
                f"{context}: buffer `scales` must be standard floating-point, got {scales.dtype}."
            )
        validate_pack_tensor(
            shifts,
            context=context,
            field="shifts",
            shape=(self.num_groups, self.out_features),
            dtype=None,
        )
        if shifts.dtype not in _STANDARD_FLOAT_DTYPES:
            raise ValueError(
                f"{context}: buffer `shifts` must be standard floating-point, got {shifts.dtype}."
            )
        validate_pack_tensor(
            g_idx,
            context=context,
            field="g_idx",
            shape=(self.in_features,),
            dtype=torch.int32,
        )
        target_scales_dtype = _target_float_dtype("scales", torch.float16)
        target_shifts_dtype = _target_float_dtype("shifts", torch.float16)
        target_twla_l_dtype = _target_float_dtype("twla_l", self._rotation_dtype)
        target_twla_r_dtype = _target_float_dtype("twla_r", self._rotation_dtype)
        if left is None:
            twla_l_prepared = torch.eye(
                self.dim_l, dtype=target_twla_l_dtype, device=qweight.device
            )
            twla_r_prepared = torch.eye(
                self.dim_r, dtype=target_twla_r_dtype, device=qweight.device
            )
        else:
            validate_pack_tensor(
                left,
                context=context,
                field="twla_l",
                shape=(self.dim_l, self.dim_l),
                dtype=None,
            )
            if left.dtype not in _STANDARD_FLOAT_DTYPES:
                raise ValueError(
                    f"{context}: buffer `twla_l` must be standard floating-point, got {left.dtype}."
                )
            validate_pack_tensor(
                right,
                context=context,
                field="twla_r",
                shape=(self.dim_r, self.dim_r),
                dtype=None,
            )
            if right.dtype not in _STANDARD_FLOAT_DTYPES:
                raise ValueError(
                    f"{context}: buffer `twla_r` must be standard floating-point, got {right.dtype}."
                )
            twla_l_prepared = left.detach().to(dtype=target_twla_l_dtype)
            twla_r_prepared = right.detach().to(dtype=target_twla_r_dtype)

        bias_prepared: Optional[torch.Tensor] = None
        if expects_bias:
            validate_pack_tensor(
                linear_bias,
                context=context,
                field="bias",
                shape=(self.out_features,),
                dtype=None,
            )
            if linear_bias.dtype not in _STANDARD_FLOAT_DTYPES:
                raise ValueError(
                    f"{context}: buffer `bias` must be standard floating-point, "
                    f"got {linear_bias.dtype}."
                )
            target_bias_dtype = _target_float_dtype("bias", linear_bias.dtype)
            bias_prepared = linear_bias.detach().to(dtype=target_bias_dtype)

        scales_prepared = scales.detach().to(dtype=target_scales_dtype)
        shifts_prepared = shifts.detach().to(dtype=target_shifts_dtype)
        self._validate_state_values(
            qweight=qweight,
            scales=scales_prepared,
            shifts=shifts_prepared,
            g_idx=g_idx,
            twla_l=twla_l_prepared,
            twla_r=twla_r_prepared,
            bias=bias_prepared,
            act_bits=act_bits,
            act_clip=act_clip_float,
        )

        if expects_bias and getattr(self, "bias", None) is None:
            with torch.inference_mode(False):
                self.register_buffer("bias", bias_prepared.clone())
        self._allocate_buffers(bias=expects_bias, device=qweight.device)

        device = self.qweight.device
        self.qweight.data.copy_(qweight.detach().to(device=device, dtype=torch.int32))
        self.scales.data.copy_(scales_prepared.to(device=device))
        self.shifts.data.copy_(shifts_prepared.to(device=device))
        self.g_idx.data.copy_(g_idx.detach().to(device=device, dtype=torch.int32))
        self.twla_l.data.copy_(twla_l_prepared.to(device=device))
        self.twla_r.data.copy_(twla_r_prepared.to(device=device))
        self.twla_enabled.fill_(1 if bool(kotms_enabled) else 0)
        self.act_bits.fill_(act_bits)
        self.act_clip.fill_(act_clip_float)
        if expects_bias:
            self.bias.data.copy_(bias_prepared.to(device=device, dtype=self.bias.dtype))
        self.post_init()

    @torch.no_grad()
    def dequantize_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Return the decoded ternary weight in its rotated coordinate frame."""
        out_dtype = torch.float32 if dtype is None else dtype
        weight = torch.empty(
            (self.out_features, self.in_features),
            dtype=out_dtype,
            device=self.qweight.device,
        )
        for start in range(0, self.in_features, _TWLA_WEIGHT_TILE):
            end = min(start + _TWLA_WEIGHT_TILE, self.in_features)
            width = end - start
            codes = unpack_trits(
                self.qweight[start // TRITS_PER_WORD : end // TRITS_PER_WORD],
                width,
            )
            groups = self.g_idx[start:end].long()
            tile = codes.to(torch.float32)
            tile.mul_(self.scales[groups].to(torch.float32).t())
            tile.add_(self.shifts[groups].to(torch.float32).t())
            weight[:, start:end] = tile
        return weight

    @torch.no_grad()
    def effective_weight(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Return the model-frame weight with the KOTMS input rotation folded in.

        Activation quantization and bias are separate forward operations.
        """
        decode_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        if self._kotms_enabled:
            device = self.qweight.device
            left = self.twla_l.to(device=device, dtype=decode_dtype)
            right = self.twla_r.to(device=device, dtype=decode_dtype)
            with fp32_epilogue_context(device.type):
                # The decoded tensor is a private copy consumed by this call;
                # releasing it after the first factor frees one weight-sized
                # buffer before the second product allocates its result.
                weight = _apply_kronecker_owned(
                    self.dequantize_weight(dtype=decode_dtype),
                    left.mT,
                    right.mT,
                )
        else:
            weight = self.dequantize_weight(dtype=decode_dtype)
        return weight if dtype is None else weight.to(dtype)

    def _can_use_fused(self, x: torch.Tensor) -> bool:
        """Whether the fused ternary GEMM serves this call.

        The kernel is enabled on the measured tuning families (Ada/Blackwell
        CUDA and RDNA4 ROCm).  Other families keep the portable Torch path
        until their launch is measured, and Dynamo keeps it because a Triton
        launch is not a traced op.
        """

        if x.device.type != "cuda":
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        if dynamo_is_compiling():
            return False
        if _twla_gpu_gemm() is None:
            return False
        if tuning_family(x.device) not in TWLA_FUSED_FAMILIES:
            return False
        if self.in_features % TRITS_PER_WORD:
            return False
        if self.group_size != -1 and self.group_size % TRITS_PER_WORD:
            return False
        if self.qweight.device != x.device:
            return False
        return self.bias is None or self.bias.device == x.device

    def _fused_forward(self, x_flat: torch.Tensor, *, fp16_rotation: bool = False) -> torch.Tensor:
        gemm = _twla_gpu_gemm()
        return gemm(
            x_flat,
            self.qweight,
            self.scales,
            self.shifts,
            self.group_size,
            self.bias,
            fp16_rotation=fp16_rotation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shape = x.shape[:-1] + (self.out_features,)
        rows = x.numel() // self.in_features
        if rows == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)
        x_flat = x.reshape(rows, self.in_features)

        with fp32_epilogue_context(x.device.type):
            if self._kotms_enabled:
                # A finite FP16 input can rotate to an out-of-range FP16
                # coefficient even when the final linear result fits.
                rotation_dtype = torch.float32 if x.dtype == torch.float16 else x.dtype
                left = self.twla_l.to(dtype=rotation_dtype)
                right = self.twla_r.to(dtype=rotation_dtype)
                if rotation_dtype != x.dtype:
                    # ``to`` produced a private FP32 copy for the FP16 input;
                    # consume it instead of keeping a third rotated buffer.
                    x_flat = _apply_kronecker_owned(
                        x_flat.to(dtype=rotation_dtype), left, right
                    )
                else:
                    x_flat = apply_kronecker(x_flat, left, right)
            if self._act_bits_int < 16:
                x_flat = quantize_activation(
                    x_flat,
                    self._act_bits_int,
                    self._act_clip_float,
                    group_size=self.group_size,
                )

            if self._can_use_fused(x_flat):
                fp16_rotation = x.dtype == torch.float16 and self._kotms_enabled
                return self._fused_forward(x_flat, fp16_rotation=fp16_rotation).reshape(out_shape)

            if x.dtype == torch.float16:
                return self._forward_torch(x_flat, torch.float32).to(x.dtype).reshape(out_shape)

            # A decoded TWLA coefficient is the sum of two finite FP16
            # values, so this bound leaves room for every product and the sum
            # of all groups before adding the bias.
            safe_max = torch.finfo(torch.float32).max / (2.0**18 * self.in_features)
            needs_wide = x_flat.detach().abs().amax() >= safe_max
            if dynamo_is_compiling():
                output = torch.cond(
                    needs_wide,
                    lambda x: self._forward_torch(x, torch.float64),
                    lambda x: self._forward_torch(x, torch.float32),
                    (x_flat,),
                )
            else:
                dtype = torch.float64 if bool(needs_wide) else torch.float32
                output = self._forward_torch(x_flat, dtype)
            return output.reshape(out_shape)

    def _forward_torch(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        output = torch.zeros((x.shape[0], self.out_features), dtype=dtype, device=x.device)
        for group in range(self.num_groups):
            start = 0 if self.group_size == -1 else group * self.group_size
            end = self.in_features if self.group_size == -1 else min(
                start + self.group_size, self.in_features
            )
            width = end - start
            if width <= 0:
                continue
            scale = self.scales[group].to(torch.float32).unsqueeze(0)
            shift = self.shifts[group].to(torch.float32).unsqueeze(0)
            if width <= _TWLA_FORWARD_TILE_THRESHOLD:
                codes = unpack_trits(
                    self.qweight[start // TRITS_PER_WORD : end // TRITS_PER_WORD],
                    width,
                )
                weight = codes.to(torch.float32).t()
                weight.mul_(scale)
                weight.add_(shift)
            else:
                # The per-channel form spans the whole input width. Build its
                # transposed [out, width] weight one bounded column tile at a
                # time, then pass the same transposed view the old expression
                # produced so the GEMM arithmetic is unchanged.
                weight_t = torch.empty(
                    (self.out_features, width), dtype=dtype, device=x.device
                )
                for tile_start in range(0, width, _TWLA_WEIGHT_TILE):
                    tile_end = min(tile_start + _TWLA_WEIGHT_TILE, width)
                    codes = unpack_trits(
                        self.qweight[
                            (start + tile_start) // TRITS_PER_WORD :
                            (start + tile_end) // TRITS_PER_WORD
                        ],
                        tile_end - tile_start,
                    )
                    tile = codes.to(torch.float32).t()
                    tile.mul_(scale)
                    tile.add_(shift)
                    weight_t[:, tile_start:tile_end] = tile.t()
                weight = weight_t.t()
                del weight_t
            output.add_(torch.matmul(x[:, start:end].to(dtype), weight.to(dtype)))
            del codes, weight
        if self.bias is not None:
            output.add_(self.bias.to(dtype))
        return output.to(x.dtype)


__all__ = ["TwlaTorchLinear"]
