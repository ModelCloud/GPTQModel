# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 AlpinDale and the nf12 contributors
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from the nf12 reference implementation
# (https://github.com/dphnAI/nf12) by AlpinDale and the nf12 contributors.
"""NF12 (NyoomFloat12) inference linear layer.

NF12 is Together AI's lossless 12-bit BF16 weight format, implemented by
AlpinDale at https://github.com/dphnAI/nf12. This module stores the packed
NF12 weight as ``nf12_packed`` plus ``nf12_escapes`` and
``nf12_exp_base``, matching the upstream nf12 serialization names. On CUDA the vendored
fused decode-GEMM kernels run
directly from that storage; elsewhere a bounded decode feeds an FP32
accumulated matmul. No dense or dequantized weight is retained between
forwards.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.projection_traits import PackedShardTraits

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.nf12 import NF12QuantResult, quantize_nf12_weight, weight_to_matrix
from ...utils import nf12 as nf12_runtime
from ...utils import nf12_codec
from ...utils import nf12_hip as nf12_hip_runtime
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.torch import dynamo_is_compiling
from . import WeightOnlyQuantLinear, empty_linear_output
from ._adapter_output import finish_adapter, finish_flat_adapter
from ._checkpoint_layout import nf12_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import (
    autocast_active,
    bias_narrows_losslessly,
    linear_fp32_reduce,
    recover_nonfinite_cpu_linear,
)


log = setup_logger()

# Output-row tile budget for the decoded weight of the Torch fallback. The
# NF12 layout groups output rows in 16-row bands, so each tile is a multiple of
# 16 rows and only one tile is live beside the GEMM product. A 4096x4096 FP32
# decode is four tiles and a 11008x4096 layer is eleven.
_NF12_FALLBACK_TILE_BYTES = 16 * 1024 * 1024
# On accelerators the fallback only tiles where the column-split GEMM measured
# faster than the single full-width GEMM: short batches (decode and small
# prefills) on layers whose decoded weight plane is at least 96 MiB. Large-M
# prefill keeps the full-width GEMM because splitting its columns regressed
# latency on RTX 4090 and RTX 5090. CPU always tiles: it measured 1.1-3x faster
# and holds one tile instead of the full decoded weight.
_NF12_ACCEL_TILE_MAX_ROWS = 64
_NF12_ACCEL_TILE_MIN_WEIGHT_BYTES = 96 * 1024 * 1024


def _weight_dtype_is_lossless(activation_dtype: torch.dtype) -> bool:
    """Whether every BF16 NF12 weight survives a cast to the activation dtype.

    ``float64`` is included even though :attr:`CONSTRAINTS.dtypes` does not list it:
    a caller that already holds float64 activations must not have the decoded
    weight narrowed to float32 on an accelerator. CPU keeps its FP32 decode by
    design (see `forward` and `test_linear_fallback_keeps_float64_activation_precision`).
    """

    return activation_dtype in (torch.bfloat16, torch.float32, torch.float64)


def _autocast_enabled(device_type: str) -> bool:
    """Whether autocast is active, tolerating backends without autocast support.

    ``torch.is_autocast_enabled`` raises for a device type that the installed
    build does not know (for example ``npu`` on a stock Torch). Such a backend
    cannot hold an ambient autocast context, so report ``False`` rather than
    failing the fallback for a module that declares every device family.
    """

    try:
        return autocast_active(device_type)
    except (RuntimeError, TypeError):
        return False


def _autocast_narrows_weight_range(
    activation_dtype: torch.dtype, device_type: str
) -> bool:
    """Whether an active autocast context narrows BF16 NF12 weights.

    Autocast rewrites GEMM operands to its own dtype, so an FP16 context
    narrows a BF16 activation to FP16 before the product even though the
    activation dtype itself can hold every BF16 weight. The correctness of the
    narrow branch must follow the context's dtype, not the activation dtype.
    ``float64`` is exempt because autocast never narrows it.
    """

    if activation_dtype is torch.float64 or not _autocast_enabled(device_type):
        return False
    try:
        autocast_dtype = torch.get_autocast_dtype(device_type)
    except (AttributeError, TypeError, RuntimeError):
        # Autocast is active but its dtype cannot be queried: assume it narrows,
        # which only widens the GEMM this predicate protects.
        return True
    return not _weight_dtype_is_lossless(autocast_dtype)


def _as_normal_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Return a non-inference copy when ``tensor`` came from InferenceMode.

    ``pack_original()`` / ``load_quant_result()`` run under
    ``torch.inference_mode()`` and a loader can install a checkpoint inside one
    too, so the registered buffers would otherwise be inference tensors.
    Inference tensors cannot be saved for backward, which made every grad-mode
    forward fail at the decode matmul even though the packed weights are not
    trainable (#5211).
    """

    if not tensor.is_inference():
        return tensor
    with torch.inference_mode(False):
        return tensor.clone()


def _hip_path(device: torch.device | str) -> bool:
    """True when the device is an RDNA4 GPU that must use the HIP port.

    RDNA4 lacks ``mma.sync``/``wgmma``, so the CUDA kernels cannot be loaded
    there at all. Selecting by GPU family (not by ``IS_ROCM`` alone) keeps the
    fused CUDA MMA path on NVIDIA while routing AMD to the HIP decode port.
    """

    return nf12_hip_runtime.nf12_hip_supported(device)


class NF12Linear(WeightOnlyQuantLinear):
    """Weight-only NF12 linear layer.

    The packed representation is the checkpoint format. ``decode`` is exact,
    so this path is numerically identical to running the original BF16
    weights apart from the kernel's accumulation order.
    """

    tp_layout = PackedShardTraits(input_tile=64, output_tile=16, indexed_escapes=True)

    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "out_in"
    MODEL_FRAME_WEIGHT_DTYPE = torch.bfloat16

    # The packed mantissas, the escape table and the exponent base are the
    # complete NF12 payload. A layer with no escapes still publishes an empty
    # `nf12_escapes` (the writer keeps named empty buffers), so the table is
    # required even when it has zero rows: the live module's placeholder is
    # always empty, and only the checkpoint knows whether escapes were used.
    CHECKPOINT_REQUIRED_BUFFERS = ("nf12_packed", "nf12_escapes", "nf12_exp_base")
    # The escape table's row count is data-dependent, not a config size.
    VARIABLE_SHAPE_BUFFERS = ("nf12_escapes", "nf12_exp_base")

    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all pass. Two fixes got there: ``post_init()``
    # now resolves the exponent base to a Python int (the buffer stays a tensor
    # so a checkpoint round trip keeps it exact), and ``nf12_codec.decode``
    # selects escaped groups with a static-shape gather instead of
    # ``bool(escaped.any())`` / ``int(index.max())`` host reads. The decode is
    # bit-exact against eager, including checkpoints with escape rows.
    #
    # CUDA keeps ``EAGER``: the native ``gptqmodel_nfx.nf12.linear`` entry point was
    # not re-measured on this CPU-only host, so it does not raise the base
    # declaration.



    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
        backends=(BACKEND.NF12,),
        methods=(METHOD.NF12,),
        formats={FORMAT.NF12: 100},
        bits=(12,),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(16,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32, torch.int64),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )

    QUANT_TYPE = "nf12"

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return nf12_tensor_rules(module_config)

    def __init__(
        self,
        bits: int,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        group_size: int = -1,
        desc_act: bool = False,
        sym: bool = True,
        exp_base: Optional[int] = None,
        dtype: Optional[torch.dtype] = None,
        **kwargs,
    ):
        del group_size, desc_act, sym
        super().__init__(
            bits=int(bits),
            in_features=int(in_features),
            out_features=int(out_features),
            bias=bias,
            backend=kwargs.pop("backend", BACKEND.NF12),
            adapter=adapter,
            register_buffers=False,
            pack_dtype=pack_dtype,
            **kwargs,
        )
        self._compiled_forward = None
        self.requested_exp_base = exp_base
        self._exp_base_value: int | None = None
        self._exp_base_tensor: torch.Tensor | None = None
        self._exp_base_version: int | None = None
        if not bias:
            self.bias = None
        if register_buffers:
            self._allocate_buffers(bias=bias, bias_dtype=dtype or torch.bfloat16)

    @classmethod
    def _validate(cls, bits=12, group_size=-1, desc_act=False, sym=True, pack_dtype=None,
                  dtype=None, dynamic=None, in_features=None, out_features=None,
                  device=None, trainable=None, adapter=None):
        del group_size, desc_act, sym, dynamic
        ok, err = cls._validate_shared(
            pack_dtype=pack_dtype,
            dtype=dtype,
            device=device,
            trainable=trainable,
            adapter=adapter,
        )
        if not ok:
            return ok, err
        if bits not in cls.CONSTRAINTS.bits:
            return False, NotImplementedError(
                f"{cls} only supports `{cls.CONSTRAINTS.bits}` bits: actual bits = `{bits}`"
            )
        return cls._validate_shape_constraints(
            in_features=in_features,
            out_features=out_features,
        )

    # ------------------------------------------------------------------
    # storage
    # ------------------------------------------------------------------
    def _allocate_buffers(self, *, bias: bool, bias_dtype: torch.dtype) -> None:
        packed = torch.zeros(
            (self.out_features, self.in_features * 3 // 2),
            dtype=torch.uint8,
        )
        escapes = torch.zeros((0, 8), dtype=torch.int16)
        exp_base = torch.zeros((1,), dtype=torch.uint8)
        self.register_buffer("nf12_packed", packed)
        self.register_buffer("nf12_escapes", escapes)
        self.register_buffer("nf12_exp_base", exp_base)
        if bias:
            self.register_buffer("bias", torch.zeros(self.out_features, dtype=bias_dtype))
        else:
            self.bias = None

    def list_buffers(self):
        buffers = []
        for name in ("nf12_packed", "nf12_escapes", "nf12_exp_base", "bias"):
            tensor = getattr(self, name, None)
            if isinstance(tensor, torch.Tensor):
                buffers.append(tensor)
        return buffers

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
    ):
        name = prefix + "nf12_escapes"
        escapes = state_dict.get(name)
        current = self._buffers.get("nf12_escapes")
        if isinstance(escapes, torch.Tensor) and current is not None and escapes.shape != current.shape:
            rules = nf12_tensor_rules({"in_features": self.in_features, "out_features": self.out_features})
            if not rules["nf12_escapes"].accepts(tuple(escapes.shape), escapes.dtype):
                error_msgs.append(f"{name} has invalid NF12 shape or dtype")
                return
            packed = state_dict.get(prefix + "nf12_packed")
            if (
                isinstance(packed, torch.Tensor)
                and packed.device == escapes.device
                and packed.device.type != "meta"
                and rules["nf12_packed"].accepts(tuple(packed.shape), packed.dtype)
            ):
                from gptqmodel_nfx.nf12.api import validate_escape_indices

                try:
                    validate_escape_indices(packed, escapes)
                except ValueError as exc:
                    error_msgs.append(f"{name}: {exc}")
                    return
            self.nf12_escapes = current.new_empty(escapes.shape)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )

    def runtime_device(self):
        packed = getattr(self, "nf12_packed", None)
        return packed.device if isinstance(packed, torch.Tensor) else None

    def _invalidate_compiled(self) -> None:
        self._compiled_forward = None

    def clear_weight_cache(self) -> None:
        """Forget the exponent cached from a previous checkpoint or buffer value."""
        self._exp_base_value = None
        self._exp_base_tensor = None
        self._exp_base_version = None
        self._invalidate_compiled()

    def _normalize_inference_buffers(self) -> None:
        """Replace buffers installed under ``InferenceMode`` at load time.

        ``pack()``/``load_quant_result()`` already normalise what they install,
        but a checkpoint loader can assign the tensors directly inside
        ``torch.inference_mode()`` (#5211). ``dequantize_weight()`` used to
        re-check ``tensor.is_inference()`` on every forward; dynamo cannot trace
        that call, so it graph-broke every compiled CPU forward (#5299). The
        check runs once, when ``post_init()`` binds the checkpoint, so it stays
        out of ``forward``.
        """

        for name in ("nf12_packed", "nf12_escapes", "nf12_exp_base", "bias"):
            tensor = self._buffers.get(name)
            if isinstance(tensor, torch.Tensor) and tensor.is_inference():
                setattr(self, name, _as_normal_tensor(tensor))

    def _weight_to_matrix(self, linear: nn.Module) -> torch.Tensor:
        return weight_to_matrix(linear)

    def _exp_base(self) -> int:
        if dynamo_is_compiling():
            # ``int(tensor.item())`` is a data-dependent host read, a hard
            # dynamo graph break. ``post_init()`` (and every eager
            # ``clear_weight_cache()`` caller) resolves the value once, so a
            # traced graph reads the Python int instead.
            value = self._exp_base_value
            if value is None:
                raise RuntimeError(
                    "NF12Linear was compiled before its exponent base was resolved; "
                    "load the checkpoint (post_init) before torch.compile."
                )
            return value
        tensor = self.nf12_exp_base
        if self._exp_base_tensor is not tensor:
            self._exp_base_value = None
            self._exp_base_tensor = tensor
            try:
                self._exp_base_version = tensor._version
            except RuntimeError:
                # Inference tensors have no version counter. Buffer replacement
                # is still detected by identity; in-place updates need an
                # explicit clear_weight_cache() call.
                self._exp_base_version = None
        elif self._exp_base_version is not None and tensor._version != self._exp_base_version:
            self._exp_base_value = None
            self._exp_base_version = tensor._version
        if self._exp_base_value is None:
            self._exp_base_value = int(tensor.item())
        return self._exp_base_value

    def pack(self, linear, scales=None, zeros=None, g_idx=None, **kwargs):
        self.pack_original(linear, scales, zeros, g_idx, **kwargs)

    def pack_block(self, linear, scales=None, zeros=None, g_idx=None, block_in=8192, workers=1, **kwargs):
        del block_in, workers
        self.pack_original(linear, scales, zeros, g_idx, **kwargs)

    def pack_gpu(self, linear, scales=None, zeros=None, g_idx=None, block_in=8192, device=None, **kwargs):
        del block_in, device
        self.pack_original(linear, scales, zeros, g_idx, **kwargs)

    @torch.inference_mode()
    def pack_original(self, linear, scales=None, zeros=None, g_idx=None, *, smooth=None):
        """Encode ``linear.weight`` into the packed NF12 buffers."""

        del scales, zeros, g_idx
        if smooth is not None:
            raise ValueError(
                "NF12 is a lossless format and does not support smoothing; "
                "disable `smooth` for this method."
            )
        weight = weight_to_matrix(linear)
        result = quantize_nf12_weight(weight, exp_base=self.requested_exp_base)
        self._install_result(result, linear=linear)

    @torch.inference_mode()
    def load_quant_result(self, result: NF12QuantResult, *, bias: torch.Tensor | None = None):
        """Install a quantizer result without recomputing the encoding."""

        if result.packed.shape != (self.out_features, self.in_features * 3 // 2):
            raise ValueError(
                f"NF12Linear `{self.name}`: packed shape {tuple(result.packed.shape)} "
                f"does not match {(self.out_features, self.in_features * 3 // 2)}"
            )
        self._install_result(result, bias=bias)

    def _install_result(self, result: NF12QuantResult, *, linear=None, bias=None):
        if hasattr(self, "nf12_packed"):
            target_device = self.nf12_packed.device
        elif linear is not None:
            target_device = weight_to_matrix(linear).device
        elif isinstance(getattr(self, "bias", None), torch.Tensor):
            target_device = self.bias.device
        else:
            target_device = torch.device("cpu")
        packed = _as_normal_tensor(
            result.packed.to(device=target_device, dtype=torch.uint8).contiguous()
        )
        escapes = _as_normal_tensor(
            result.escapes.to(device=target_device, dtype=torch.int16).contiguous()
        )
        if "nf12_packed" in self._buffers:
            self.nf12_packed = packed
        else:
            self.register_buffer("nf12_packed", packed)
        if "nf12_escapes" in self._buffers:
            self.nf12_escapes = escapes
        else:
            self.register_buffer("nf12_escapes", escapes)
        base = _as_normal_tensor(
            torch.tensor([result.exp_base], dtype=torch.uint8, device=packed.device)
        )
        if "nf12_exp_base" in self._buffers:
            self.nf12_exp_base = base
        else:
            self.register_buffer("nf12_exp_base", base)
        source_bias = bias
        if source_bias is None and linear is not None:
            source_bias = getattr(linear, "bias", None)
        if source_bias is not None:
            value = _as_normal_tensor(
                source_bias.detach().to(device=packed.device).contiguous()
            )
            if "bias" in self._buffers:
                self.bias = value
            else:
                self.register_buffer("bias", value)
        else:
            self.bias = None
        self.clear_weight_cache()

    # ------------------------------------------------------------------
    # export / inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def dequantize_weight(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Return the exact decoded BF16 matrix.

        This is an explicit export API: callers receive a dense tensor, but it
        is never installed as an inference cache. ``no_grad`` (not
        ``inference_mode``) keeps the result usable as an autograd operand for
        the forward's wide path (#5211).
        """

        target = self.nf12_packed.device if device is None else torch.device(device)
        packed = self.nf12_packed.to(device=target)
        escapes = self.nf12_escapes.to(device=target)
        return self._decode_weight_rows(
            packed, escapes, self._exp_base(), 0, self.out_features, dtype
        )

    def _decode_weight_rows(
        self,
        packed: torch.Tensor,
        escapes: torch.Tensor,
        base: int,
        start: int,
        stop: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Decode a 16-row-aligned output slice, retaining no dense weight."""

        rows = stop - start
        target = packed.device
        tile = packed if start == 0 and rows == self.out_features else packed.narrow(0, start, rows)
        # FP32 consumers decode and widen in one pass, so no 2 B/element BF16
        # matrix is materialized and re-read. BF16 -> FP32 is exact, so the
        # result is bit-identical to decoding BF16 and casting.
        want_fp32 = dtype is torch.float32
        if target.type == "cuda" and _hip_path(target):
            try:
                if want_fp32 and hasattr(nf12_hip_runtime, "decode_fp32"):
                    weight = nf12_hip_runtime.decode_fp32(tile, escapes, base)
                else:
                    weight = nf12_hip_runtime.decode(tile, escapes, base)
            except Exception as exc:  # noqa: BLE001 - fall back to the codec
                log.warn.once(
                    f"NF12 HIP decode failed ({type(exc).__name__}: {exc}); "
                    "using the Torch codec."
                )
                weight = nf12_codec.decode(
                    tile, escapes, base, rows, self.in_features
                )
        elif target.type == "cuda" and nf12_runtime.available():
            try:
                if want_fp32 and hasattr(nf12_runtime, "decode_fp32"):
                    weight = nf12_runtime.decode_fp32(tile, escapes, base)
                else:
                    weight = nf12_runtime.decode(tile, escapes, base)
            except Exception as exc:  # noqa: BLE001 - fall back to the codec
                log.warn.once(
                    f"NF12 native decode failed ({type(exc).__name__}: {exc}); "
                    "using the Torch codec."
                )
                weight = nf12_codec.decode(
                    tile, escapes, base, rows, self.in_features
                )
        else:
            weight = nf12_codec.decode(
                tile, escapes, base, rows, self.in_features
            )
        # Deliberately no ``_as_normal_tensor`` here: it calls
        # ``tensor.is_inference()``, which dynamo cannot trace, so wrapping the
        # decode output graph-broke every compiled CPU forward (#5299). The
        # buffers are already normalised at install time (``pack`` /
        # ``load_quant_result``), which is what #5211 needed; when the caller
        # itself runs under ``inference_mode`` the decoded tensor is an
        # inference tensor, and that caller cannot need a gradient through it.
        return weight.to(dtype=dtype).contiguous()

    def _fallback_tile_rows(self, compute_dtype: torch.dtype) -> int:
        row_bytes = max(1, self.in_features * (torch.finfo(compute_dtype).bits // 8))
        budget_rows = max(1, _NF12_FALLBACK_TILE_BYTES // row_bytes)
        aligned = max(16, (budget_rows // 16) * 16)
        return min(self.out_features, aligned)

    def _fallback_should_tile(
        self, x: torch.Tensor, compute_dtype: torch.dtype, tile_rows: int
    ) -> bool:
        if tile_rows >= self.out_features:
            return False
        device_type = x.device.type
        if device_type == "cpu":
            return True
        if device_type != "cuda":
            return False
        rows = x.numel() // self.in_features
        if rows > _NF12_ACCEL_TILE_MAX_ROWS:
            return False
        item_bytes = torch.finfo(compute_dtype).bits // 8
        weight_bytes = self.out_features * self.in_features * item_bytes
        return weight_bytes >= _NF12_ACCEL_TILE_MIN_WEIGHT_BYTES

    def _fallback_tiled(
        self,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        wide: bool,
        compute_dtype: torch.dtype,
        tile_rows: int,
    ) -> torch.Tensor:
        """Decode output-row tiles and fill one activation-dtype result."""

        target = x.device
        packed = self.nf12_packed.to(device=target)
        escapes = self.nf12_escapes.to(device=target)
        base = self._exp_base()
        out_shape = x.shape[:-1] + (self.out_features,)
        out_dtype = x.dtype
        track_grad = torch.is_grad_enabled() and (
            x.requires_grad or (bias is not None and bias.requires_grad)
        )

        if not wide:
            parts = [] if track_grad else None
            if not track_grad:
                out = torch.empty(out_shape, dtype=out_dtype, device=target)
                out_flat = out.reshape(-1, self.out_features)
            for start in range(0, self.out_features, tile_rows):
                stop = min(start + tile_rows, self.out_features)
                weight = self._decode_weight_rows(
                    packed, escapes, base, start, stop, compute_dtype
                )
                tile_bias = None if bias is None else bias[start:stop]
                part = linear_fp32_reduce(x, weight, tile_bias)
                del weight, tile_bias
                if track_grad:
                    parts.append(part)
                else:
                    out_flat[:, start:stop].copy_(part.reshape(-1, stop - start))
                del part
            if track_grad:
                out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
                return out.reshape(out_shape)
            return out

        operand = x.reshape(-1, self.in_features).to(compute_dtype)
        compute_bias = None if bias is None else bias.to(compute_dtype)
        out_shape_flat = (operand.shape[0], self.out_features)
        parts = [] if track_grad else None
        if not track_grad:
            out = torch.empty(out_shape, dtype=out_dtype, device=target)
            out_flat = out.reshape(out_shape_flat)
        cpu_recovery = x.device.type == "cpu" and x.dtype in (
            torch.bfloat16,
            torch.float32,
        )
        compiling = dynamo_is_compiling()
        needs_cpu_retry = False
        all_finite = None
        autocast = (
            torch.autocast(device_type=x.device.type, enabled=False)
            if _autocast_enabled(x.device.type)
            else nullcontext()
        )
        with autocast:
            for start in range(0, self.out_features, tile_rows):
                stop = min(start + tile_rows, self.out_features)
                weight = self._decode_weight_rows(
                    packed, escapes, base, start, stop, compute_dtype
                )
                tile_bias = (
                    None if compute_bias is None else compute_bias[start:stop]
                )
                part = torch.mm(operand, weight.t())
                if tile_bias is not None:
                    part.add_(tile_bias)
                if cpu_recovery:
                    if compiling:
                        # Reduce before rounding to the activation dtype. The
                        # whole projection must share one FP64 retry decision.
                        finite = torch.isfinite(part).all()
                        all_finite = finite if all_finite is None else all_finite & finite
                    elif not needs_cpu_retry and not bool(
                        torch.isfinite(part).all()
                    ):
                        needs_cpu_retry = True
                if track_grad:
                    rounded = part.to(out_dtype)
                    parts.append(rounded)
                    del rounded
                else:
                    out_flat[:, start:stop].copy_(part)
                del weight, part, tile_bias

        if track_grad and not needs_cpu_retry:
            out = torch.cat(parts, dim=-1).reshape(out_shape)

        def retry():
            # Decode one tile at a time, including on the FP64 retry. Write
            # into a fresh result so torch.cond never mutates a branch input.
            if compiling or track_grad:
                retried = torch.empty(out_shape_flat, device=target, dtype=out_dtype)
            else:
                retried = out_flat
            operand64 = operand.double()
            for start in range(0, self.out_features, tile_rows):
                stop = min(start + tile_rows, self.out_features)
                weight = self._decode_weight_rows(
                    packed, escapes, base, start, stop, compute_dtype
                )
                tile_bias = None if compute_bias is None else compute_bias[start:stop].double()
                part = torch.nn.functional.linear(operand64, weight.double(), tile_bias)
                retried[:, start:stop].copy_(part.to(compute_dtype))
                del weight, part
            return retried.reshape(out_shape)

        if all_finite is not None:
            return torch.cond(all_finite, lambda: out.clone(), retry, ())
        return retry() if needs_cpu_retry else out

    def dequantize(self, *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return self.dequantize_weight(dtype=dtype)

    def _native_forward(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor | None:
        if not x.is_cuda or x.dtype != torch.bfloat16:
            return None
        # Neither `nf12::linear` nor `nf12_hip::linear` registers an Autograd
        # formula. Their output still carries a `WarnNotImplemented` grad_fn,
        # so a grad-mode call looks differentiable but returns `None` for
        # `x.grad` (with a one-time warning). Any LoRA/PEFT pass through an
        # NF12 projection would silently lose that gradient. Take the
        # differentiable decode + matmul path whenever the activation needs a
        # gradient; inference (`no_grad`/`inference_mode`) keeps the fused
        # kernel (#5305).
        if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
            return None
        hip_path = _hip_path(x.device)
        # Keep the checkpoint tensor in FP32. Recheck the live values each call
        # because ``bias.data.fill_`` changes storage without advancing
        # ``_version``; a cached verdict can therefore describe an older bias.
        # Exact FP32-to-BF16 eligibility remains CUDA-only; HIP keeps its
        # existing matching-dtype requirement.
        if bias is not None and bias.dtype != x.dtype:
            if hip_path or not bias_narrows_losslessly(bias, x.dtype):
                return None
            bias = bias.to(x.dtype)
        if self.nf12_packed.device != x.device:
            return None
        # RDNA4 has no mma.sync/wgmma, so the HIP port decodes to exact BF16 and
        # uses rocBLAS (SPEC.md 6.5). CUDA hosts keep the fused MMA kernel.
        if hip_path:
            if not nf12_hip_runtime.available(x.device):
                return None
            try:
                return nf12_hip_runtime.linear(
                    x.contiguous(),
                    self.nf12_packed,
                    self.nf12_escapes,
                    self._exp_base(),
                    bias,
                )
            except Exception as exc:  # noqa: BLE001 - optional accelerator
                log.warn.once(
                    f"NF12 HIP linear failed ({type(exc).__name__}: {exc}); "
                    "using decode + matmul."
                )
                return None
        if not nf12_runtime.available():
            return None
        try:
            return nf12_runtime.linear(
                x.contiguous(),
                self.nf12_packed,
                self.nf12_escapes,
                self._exp_base(),
                bias,
            )
        except Exception as exc:  # noqa: BLE001 - native kernels are optional
            log.warn.once(
                f"NF12 native linear failed ({type(exc).__name__}: {exc}); "
                "using decode + matmul."
            )
            return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor, *, apply_rotation: bool = True) -> torch.Tensor:
        """Run the packed GEMM, optionally consuming a pre-rotated operand."""

        bias = getattr(self, "bias", None)
        if x.device.type == "meta":
            # Metadata-only modules (lazy load, offload shells) have packed
            # buffers with no values. There is nothing to decode or multiply,
            # and materializing `exp_base` or a decoded matrix would raise on
            # a meta tensor. Answer before the online rotation as well: it
            # preserves shape/dtype/device but its native Hadamard op has no
            # meta kernel, so a rotation-enabled shell would still raise.
            # The zero-row `BaseQuantLinear.empty_linear_output` guard returns
            # None for nonempty logical tensors, so build the metadata output
            # directly and apply the adapter once.
            if x.ndim == 0 or x.shape[-1] != self.in_features:
                raise RuntimeError(
                    f"{type(self).__name__} expected input width {self.in_features}, "
                    f"got shape {tuple(x.shape)} for a meta input"
                )
            out = empty_linear_output(x, self.out_features)
            if self.adapter is not None:
                out = finish_flat_adapter(x, out, self.adapter, self.input_rows(x))
            return out

        if self.input_rows(x) == 0:
            return self.empty_linear_output(x, operands=(bias,))

        # Answer the empty-rows case before the online rotation. The rotation
        # used to run first and both its native and Torch implementations
        # rejected a zero-element operand.
        if apply_rotation and (self.online_full_had or self.online_partial_had):
            x = self._apply_rotation_to_input(x)

        out = self._native_forward(x, bias)
        if out is None:
            # Bounded scratch: the decoded matrix lives only for this forward.
            # NF12 checkpoints store BF16, whose range is far wider than
            # FP16. Narrowing the decoded weight to an FP16 activation dtype
            # before the product turns a finite BF16 value (for example 65536)
            # into `inf`, and flushes values below the FP16 subnormal range to
            # zero. Multiply wide whenever the activation dtype cannot hold
            # every BF16 weight exactly, and round only the final output.
            #
            # The wide scratch dtype follows the activation: float64 (outside
            # CONSTRAINTS.dtypes but accepted) must not be narrowed to float32,
            # while every other wide case uses FP32. CPU keeps its established
            # FP32 decode for every activation dtype (`test_linear_fallback_
            # keeps_float64_activation_precision` pins that contract), so only
            # an accelerator promotes float64. A mismatched bias dtype already
            # forces the wide branch.
            wide_dtype = (
                torch.float64
                if x.dtype is torch.float64 and x.device.type != "cpu"
                else torch.float32
            )
            wide = (
                x.device.type == "cpu"
                or not _weight_dtype_is_lossless(x.dtype)
                or _autocast_narrows_weight_range(x.dtype, x.device.type)
                or (bias is not None and bias.dtype != x.dtype)
            )
            compute_dtype = wide_dtype if wide else x.dtype
            tile_rows = self._fallback_tile_rows(compute_dtype)
            tileable = (
                self._fallback_should_tile(x, compute_dtype, tile_rows)
                and (
                    bias is None
                    or (bias.dim() == 1 and bias.shape[0] == self.out_features)
                )
            )
            if tileable:
                out = self._fallback_tiled(
                    x,
                    bias,
                    wide=wide,
                    compute_dtype=compute_dtype,
                    tile_rows=tile_rows,
                )
            else:
                weight = self.dequantize_weight(device=x.device, dtype=compute_dtype)
                if wide:
                    out_shape = x.shape[:-1] + (self.out_features,)
                    # Autocast would narrow this wide GEMM back to the autocast
                    # dtype and lose the weight range this branch exists to
                    # preserve. CPU autocast narrows an FP32 matmul just like the
                    # CUDA path, so the guard covers every device, not only
                    # accelerators.
                    autocast = (
                        torch.autocast(device_type=x.device.type, enabled=False)
                        if _autocast_enabled(x.device.type)
                        else nullcontext()
                    )
                    with autocast:
                        operand = x.reshape(-1, x.shape[-1]).to(compute_dtype)
                        out = torch.mm(operand, weight.t())
                        compute_bias = None if bias is None else bias.to(compute_dtype)
                        if compute_bias is not None:
                            out = out + compute_bias
                        if x.device.type == "cpu" and x.dtype in (torch.bfloat16, torch.float32):
                            out = recover_nonfinite_cpu_linear(out, operand, weight, compute_bias)
                    out = out.to(x.dtype).reshape(out_shape)
                else:
                    out = linear_fp32_reduce(x, weight, bias)
                del weight

        return finish_adapter(x, out, self.adapter)

    def post_init(self):
        super().post_init()
        # A checkpoint installed under ``InferenceMode`` hands us inference
        # tensors; replace them once here instead of checking in ``forward``
        # (#5211, #5299).
        self._normalize_inference_buffers()
        # Validate the loaded checkpoint's packing geometry once.
        if self.nf12_packed.shape != (self.out_features, self.in_features * 3 // 2):
            raise ValueError(
                f"NF12Linear `{self.name}`: unexpected `nf12_packed` shape "
                f"{tuple(self.nf12_packed.shape)}"
            )
        # Escape indices are read from the checkpoint's packed stream; reject
        # out-of-table values at load instead of decoding arbitrary memory.
        if self.nf12_packed.device.type != "meta":
            from gptqmodel_nfx.nf12.api import validate_escape_indices

            try:
                validate_escape_indices(self.nf12_packed, self.nf12_escapes)
            except ValueError as exc:
                raise ValueError(f"NF12Linear `{self.name}`: {exc}") from exc
            # Resolve the exponent base now: it is stored as a tensor so a
            # checkpoint round trip keeps it exact, but every forward needs a
            # Python int and `int(tensor.item())` cannot run inside a traced
            # graph.
            self._exp_base()

    def extra_repr(self) -> str:
        exponent = getattr(self, "nf12_exp_base", None)
        # Construction and disk offload can leave checkpoint buffers absent or
        # on meta; repr must not materialize a scalar from either state.
        available = (isinstance(exponent, torch.Tensor)
                     and exponent.device.type != "meta" and exponent.numel() == 1)
        exp_base = self._exp_base() if available else "unavailable"
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={getattr(self, 'bias', None) is not None}, "
            f"exp_base={exp_base}"
        )


__all__ = ["NF12Linear"]
