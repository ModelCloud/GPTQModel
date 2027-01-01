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

#: Per-call byte budgets for the bounded inference scratch.  The portable
#: weight builder never materializes a full [out, in] FP32 plane; the forward
#: pipeline never materializes a full activation-sized rotation plane or
#: output accumulator.  Decode batches stay in one chunk, so the fused launch
#: count is unchanged for small-M decode.
_TWLA_WEIGHT_TILE_BYTES = 32 * 1024 * 1024
_TWLA_ACTIVATION_TILE_BYTES = 16 * 1024 * 1024
_TWLA_ACTIVATION_QUANT_TILE_BYTES = 64 * 1024 * 1024
_TWLA_MIN_FUSED_ROWS = 1024
#: Decode-sized batches build the transposed weight tile directly; larger
#: batches use a contiguous [width, columns] tile for the GEMM.
_TWLA_SMALL_BATCH_ROWS = 64
#: Portable single-group rows keep one bounded cast/result tile; this budget
#: is large enough that a 2048-row prefill stays in one chunk.
_TWLA_PORTABLE_ROW_TILE_BYTES = 64 * 1024 * 1024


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

    def _fused_forward(
        self,
        x_flat: torch.Tensor,
        *,
        fp16_rotation: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gemm = _twla_gpu_gemm()
        if out is None:
            return gemm(
                x_flat,
                self.qweight,
                self.scales,
                self.shifts,
                self.group_size,
                self.bias,
                fp16_rotation=fp16_rotation,
            )
        return gemm(
            x_flat,
            self.qweight,
            self.scales,
            self.shifts,
            self.group_size,
            self.bias,
            out=out,
            fp16_rotation=fp16_rotation,
        )

    def _activation_chunk_rows(self, rows: int, *, use_fused: bool) -> int:
        """Rows whose fused working planes fit one bounded activation tile.

        The fused launch decodes the weight inside the kernel, so splitting
        rows does not repeat Python-side weight decoding.  The portable loop
        decodes each group once per chunk, so it keeps all rows in one chunk
        and bounds its weight and accumulator planes internally instead.
        """

        if rows <= 0 or not use_fused or dynamo_is_compiling():
            return rows
        if not self._kotms_enabled and self._act_bits_int >= 16:
            return rows
        row_bytes = 4 * self.in_features
        if self._kotms_enabled:
            # Rotation keeps two FP32 working planes.  Keep each fused chunk
            # large enough to fill the GPU, and split once the two-plane
            # working set exceeds the rotation budget.
            chunk_rows = max(
                _TWLA_MIN_FUSED_ROWS,
                _TWLA_ACTIVATION_TILE_BYTES // max(1, row_bytes),
            )
        else:
            # Activation quantization needs one FP32 work plane; split only
            # when the full-batch plane is larger than the quant tile budget.
            chunk_rows = max(
                1,
                _TWLA_ACTIVATION_QUANT_TILE_BYTES // max(1, row_bytes),
            )
            if chunk_rows >= rows:
                return rows
        return min(rows, chunk_rows)

    def _needs_wide(self, x: torch.Tensor, safe_max: float) -> bool:
        """Check the overflow bound in bounded row slices."""

        rows, width = x.shape
        if dynamo_is_compiling():
            return bool(x.detach().abs().amax() >= safe_max)
        chunk_rows = max(
            1, _TWLA_ACTIVATION_TILE_BYTES // max(1, 4 * width)
        )
        for row_start in range(0, rows, chunk_rows):
            row_stop = min(row_start + chunk_rows, rows)
            if bool(
                x[row_start:row_stop].detach().abs().amax() >= safe_max
            ):
                return True
        return False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shape = x.shape[:-1] + (self.out_features,)
        rows = x.numel() // self.in_features
        if rows == 0 or self.out_features == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)
        x_flat = x.reshape(rows, self.in_features)

        with fp32_epilogue_context(x.device.type):
            use_fused = self._can_use_fused(x_flat)
            if self._kotms_enabled:
                # A finite FP16 input can rotate to an out-of-range FP16
                # coefficient even when the final linear result fits.
                rotation_dtype = torch.float32 if x.dtype == torch.float16 else x.dtype
                left = self.twla_l.to(dtype=rotation_dtype)
                right = self.twla_r.to(dtype=rotation_dtype)
            # A decoded TWLA coefficient is the sum of two finite FP16
            # values, so this bound leaves room for every product and the sum
            # of all groups before adding the bias.
            safe_max = torch.finfo(torch.float32).max / (2.0**18 * self.in_features)
            chunk_rows = self._activation_chunk_rows(rows, use_fused=use_fused)
            single_chunk = chunk_rows >= rows
            output = None
            if not single_chunk:
                output = torch.empty(
                    (rows, self.out_features), dtype=x.dtype, device=x.device
                )
            for row_start in range(0, rows, chunk_rows):
                row_stop = min(row_start + chunk_rows, rows)
                chunk = x_flat if single_chunk else x_flat[row_start:row_stop]
                if self._kotms_enabled:
                    if rotation_dtype != x.dtype:
                        # ``to`` produced a private FP32 copy for the FP16
                        # input; consume it instead of keeping a third
                        # rotated buffer.
                        chunk = _apply_kronecker_owned(
                            chunk.to(dtype=rotation_dtype), left, right
                        )
                    else:
                        chunk = apply_kronecker(chunk, left, right)
                if self._act_bits_int < 16:
                    chunk = quantize_activation(
                        chunk,
                        self._act_bits_int,
                        self._act_clip_float,
                        group_size=self.group_size,
                    )
                if use_fused:
                    fp16_rotation = x.dtype == torch.float16 and self._kotms_enabled
                    if single_chunk:
                        return self._fused_forward(
                            chunk, fp16_rotation=fp16_rotation
                        ).reshape(out_shape)
                    self._fused_forward(
                        chunk,
                        fp16_rotation=fp16_rotation,
                        out=output[row_start:row_stop],
                    )
                elif x.dtype == torch.float16:
                    if single_chunk:
                        return self._forward_torch(
                            chunk, torch.float32, out_dtype=x.dtype
                        ).reshape(out_shape)
                    self._forward_torch(
                        chunk,
                        torch.float32,
                        out=output[row_start:row_stop],
                        out_dtype=x.dtype,
                    )
                else:
                    if dynamo_is_compiling():
                        needs_wide = chunk.detach().abs().amax() >= safe_max
                        result = torch.cond(
                            needs_wide,
                            lambda value: self._forward_torch(
                                value, torch.float64, out_dtype=x.dtype
                            ),
                            lambda value: self._forward_torch(
                                value, torch.float32, out_dtype=x.dtype
                            ),
                            (chunk,),
                        )
                        if single_chunk:
                            return result.reshape(out_shape)
                        output[row_start:row_stop].copy_(result)
                    else:
                        dtype = (
                            torch.float64
                            if self._needs_wide(chunk, safe_max)
                            else torch.float32
                        )
                        if single_chunk:
                            return self._forward_torch(
                                chunk, dtype, out_dtype=x.dtype
                            ).reshape(out_shape)
                        self._forward_torch(
                            chunk,
                            dtype,
                            out=output[row_start:row_stop],
                            out_dtype=x.dtype,
                        )
            return output.reshape(out_shape)

    def _forward_torch(
        self,
        x: torch.Tensor,
        dtype: torch.dtype,
        *,
        out: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        target_dtype = x.dtype if out_dtype is None else out_dtype
        if self.num_groups == 1:
            return self._forward_torch_single(x, dtype, out, target_dtype)
        if (
            out is not None
            and out.dtype == dtype
            and out.device == x.device
            and tuple(out.shape) == (x.shape[0], self.out_features)
        ):
            output = out
            output.zero_()
        else:
            output = torch.zeros(
                (x.shape[0], self.out_features), dtype=dtype, device=x.device
            )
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
            full_weight_bytes = self.out_features * width * 4
            if full_weight_bytes > _TWLA_WEIGHT_TILE_BYTES:
                # Bound the decoded weight plane by tiling the output columns.
                # Each output column still contracts the full group width, so
                # the per-element reduction order and bias epilogue are intact.
                tile_columns = max(
                    1, _TWLA_WEIGHT_TILE_BYTES // max(1, width * 4)
                )
                x_group = x[:, start:end].to(dtype)
                codes = tile = None
                for column_start in range(0, self.out_features, tile_columns):
                    column_stop = min(column_start + tile_columns, self.out_features)
                    codes = unpack_trits(
                        self.qweight[
                            start // TRITS_PER_WORD : end // TRITS_PER_WORD,
                            column_start:column_stop,
                        ].contiguous(),
                        width,
                    )
                    tile = codes.to(torch.float32).t()
                    tile.mul_(scale[:, column_start:column_stop])
                    tile.add_(shift[:, column_start:column_stop])
                    output[:, column_start:column_stop].addmm_(
                        x_group, tile.to(dtype)
                    )
                del x_group
                del codes, tile
                continue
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
            output.addmm_(x[:, start:end].to(dtype), weight.to(dtype))
            del codes, weight
        if self.bias is not None:
            output.add_(self.bias.to(dtype))
        if out is not None and output is not out:
            out.copy_(output)
            return out
        return output.to(target_dtype)

    def _forward_torch_single(
        self,
        x: torch.Tensor,
        dtype: torch.dtype,
        out: Optional[torch.Tensor],
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        """One group: tile output columns and rows with no full weight plane."""

        rows = x.shape[0]
        width = self.in_features
        if out is None:
            out = torch.empty(
                (rows, self.out_features), dtype=target_dtype, device=x.device
            )
        if self.out_features == 0 or rows == 0 or width == 0:
            return out
        scale = self.scales[0].to(torch.float32)
        shift = self.shifts[0].to(torch.float32)
        tile_columns = max(1, _TWLA_WEIGHT_TILE_BYTES // max(1, width * 4))
        tile_columns = min(tile_columns, self.out_features)
        row_bytes = (width + tile_columns) * dtype.itemsize
        chunk_rows = max(
            1, _TWLA_PORTABLE_ROW_TILE_BYTES // max(1, row_bytes)
        )
        chunk_rows = min(chunk_rows, rows)
        for column_start in range(0, self.out_features, tile_columns):
            column_stop = min(column_start + tile_columns, self.out_features)
            scale_tile = scale[column_start:column_stop].unsqueeze(0)
            shift_tile = shift[column_start:column_stop].unsqueeze(0)
            if rows <= _TWLA_SMALL_BATCH_ROWS or x.device.type != "cuda":
                # Decode and CPU are bandwidth-bound on the decoded weight, so
                # decode one whole column tile per call and keep the
                # transposed view.
                codes = unpack_trits(
                    self.qweight[:, column_start:column_stop].contiguous(), width
                )
                tile = codes.to(torch.float32).t()
                tile.mul_(scale_tile)
                tile.add_(shift_tile)
                weight = tile if dtype == torch.float32 else tile.to(dtype)
                del codes, tile
            else:
                # Build the transposed [width, columns] weight tile directly in
                # row-major order.  Keeping it contiguous gives the GEMM the
                # same layout as the old full weight view instead of a
                # strided transpose, which measured slower for a half-width
                # tile.
                weight = torch.empty(
                    (width, column_stop - column_start),
                    dtype=dtype,
                    device=x.device,
                )
                for tile_start in range(0, width, _TWLA_WEIGHT_TILE):
                    tile_stop = min(tile_start + _TWLA_WEIGHT_TILE, width)
                    codes = unpack_trits(
                        self.qweight[
                            tile_start // TRITS_PER_WORD : tile_stop // TRITS_PER_WORD,
                            column_start:column_stop,
                        ].contiguous(),
                        tile_stop - tile_start,
                    )
                    tile = codes.to(torch.float32).t()
                    tile.mul_(scale_tile)
                    tile.add_(shift_tile)
                    weight[tile_start:tile_stop].copy_(tile)
                    del codes, tile
            for row_start in range(0, rows, chunk_rows):
                row_stop = min(row_start + chunk_rows, rows)
                result = torch.matmul(
                    x[row_start:row_stop].to(dtype), weight
                )
                if self.bias is not None:
                    result.add_(
                        self.bias[column_start:column_stop].to(dtype)
                    )
                out[
                    row_start:row_stop, column_start:column_stop
                ].copy_(result)
                del result
            del weight
        return out


__all__ = ["TwlaTorchLinear"]
