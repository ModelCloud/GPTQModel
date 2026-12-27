# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 (FP32) and NF57 (FP64) inference on CUDA and ROCm GPUs.

Both backends compile the same kernels from ``gptqmodel_ext/nfx``.  NF28
decodes to exact float32 and runs an fp32 FMA linear; NF57 decodes to exact
float64 and runs a native double-precision linear. Reduction order can differ
from a dense BLAS projection.
"""

from __future__ import annotations

import importlib.util
import threading

import torch

from . import _ext, format_for
from .core import encode_matrix, validate_escape_indices


_DEFAULT_MTILE = 8
_AUTO_LAYOUT_LOCK = threading.RLock()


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
    """Linear layer backed by an NF28 or NF57 packed weight on a GPU.

    With fp32_mode="compensated", supported Ada and RDNA4 projections use
    FP16 partial products and FP32 accumulation. The runtime planes decode
    bit-exactly and state_dict exports the standard NF28 checkpoint. Shapes
    outside the fused kernels reconstruct the weight for that call. The
    default "auto" mode can prepare the tiled layout at the first eligible prefill.
    """

    load_kernel = staticmethod(_ext.load)

    def __init__(
        self, *args, fast: bool = True, fast_min_rows: int | None = None, fp32_mode: str = "auto", **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if fp32_mode not in ("auto", "native", "compensated"):
            raise ValueError("fp32_mode must be 'auto', 'native' or 'compensated'")
        if fp32_mode == "compensated" and self.dtype != torch.float32:
            raise ValueError("compensated arithmetic requires NF28 weights")
        self.fp32_mode = fp32_mode
        self.fast = bool(fast)
        self.fast_min_rows = 64 if fast_min_rows is None else int(fast_min_rows)
        self._auto_min_rows = 16 if fast_min_rows is None else self.fast_min_rows
        self._plane_min_rows = 1 if fast_min_rows is None else self.fast_min_rows
        if self.fast_min_rows < 1:
            raise ValueError("fast_min_rows must be positive")
        self._linear57_options = ()
        self._restore_device = None
        for name in ("high", "mid", "tail", "outliers"):
            self.register_buffer("_plane_" + name, None, persistent=False)
        self._prepare_weight()
        self.register_load_state_dict_post_hook(self._check_loaded_weight)

    def _check_loaded_weight(self, module, incompatible_keys):
        self._prepare_weight()

    def _prepare_weight(self):
        self._validate_escape_indices()
        self._auto_pending = (self.fp32_mode == "auto" and self.dtype == torch.float32 and self.fast
                              and self.in_features in (4096, 8192) and self.out_features in (4096, 8192))
        if self.fp32_mode != "compensated" or not self.fast:
            return
        self._prepare_planes()

    def _prepare_planes(self):
        device = self.packed.device
        if (device.type != "cuda" or self.in_features % 64 or self.out_features % 64
                or importlib.util.find_spec("triton") is None):
            return
        if torch.version.hip:
            if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] not in ("gfx1200", "gfx1201"):
                return
        elif torch.cuda.get_device_capability(device) != (8, 9):
            return
        from ._nf28_planes import prepare_nf28_planes

        # A cold 4096² RDNA4 conversion fits within its dense BLAS peak. Wider RDNA4
        # and Ada projections stream the replacement to host before releasing the GPU source.
        staged = self._auto_pending and (not torch.version.hip or max(self.in_features, self.out_features) > 4096)
        planes = prepare_nf28_planes(
            self.packed, self.escapes, self.exp_base, self.out_features, self.in_features, host_output=staged,
        )
        if planes is not None and planes.wmma_safe:
            if self._auto_pending:
                # Earlier canonical forwards may still be running on other caller streams.
                torch.cuda.synchronize(device)
            if staged:
                # Preserve the source bytes until all four replacement tensors are ready.
                self.packed, self.escapes = self.packed.cpu(), self.escapes.cpu()
                try:
                    parts = planes.upload(device)
                except BaseException:
                    self._restore_device = device
                    self._restore_canonical()
                    raise
            else:
                parts = (planes.high, planes.mid, planes.tail, planes.outliers)
            for name, tensor in zip(("high", "mid", "tail", "outliers"), parts):
                setattr(self, "_plane_" + name, tensor)
            gemv_shape = self.in_features in (4096, 8192) and self.out_features in (4096, 8192)
            self._native_plane_gemv = (
                torch.version.hip is None and planes.tag == -2 and gemv_shape and _ext.available()
            )
            self._hip_plane_gemv = False
            if torch.version.hip and gemv_shape:
                from . import hip

                tiled_shape = planes.tag == -2 and (self.in_features, self.out_features) == (8192, 4096)
                self._hip_plane_gemv = (planes.tag >= -1 or tiled_shape) and hip.available()
            self._plane_tag = planes.tag
            self._plane_weight_scale = planes.weight_scale
            self.packed = self.escapes = None

    def _restore_canonical(self):
        # If a second allocation failure also prevented rollback, the host checkpoint
        # remains intact. A later call can retry after device memory becomes available.
        if self._restore_device is not None:
            self.packed, self.escapes = self.packed.to(self._restore_device), self.escapes.to(self._restore_device)
            self._restore_device = None

    def _apply(self, fn, recurse=True):
        original_device = self.packed.device if self.packed is not None else self._plane_high.device
        super()._apply(fn, recurse)
        self._restore_device = None
        if (self.packed is not None and self.packed.device != original_device
                and self.packed.is_cuda and self.fp32_mode == "compensated" and self.fast):
            self._prepare_weight()
        return self

    def _planes(self):
        from ._nf28_planes import NF28Planes

        return NF28Planes(
            self._plane_high, self._plane_mid, self._plane_tail, self._plane_outliers,
            self._plane_tag, self.exp_base, True, self._plane_weight_scale,
        )

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        with _AUTO_LAYOUT_LOCK:
            super()._save_to_state_dict(destination, prefix, keep_vars)
            if self.packed is None:
                destination[prefix + "packed"], destination[prefix + "escapes"], _ = self._planes().canonical()

    def _load_from_state_dict(self, state_dict, prefix, *args):
        if self.packed is None:
            self.packed, self.escapes, _ = self._planes().canonical()
            for name in ("high", "mid", "tail", "outliers"):
                setattr(self, "_plane_" + name, None)
        escapes = state_dict.get(prefix + "escapes")
        if (isinstance(escapes, torch.Tensor) and escapes.ndim == 2 and escapes.shape[1] == 8
                and escapes.shape != self.escapes.shape):
            self.escapes = self.escapes.new_empty(escapes.shape)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _validate_escape_indices(self):
        """Reject corrupt checkpoints once, before asynchronous inference."""

        validate_escape_indices(self.packed, self.escapes.shape[0], format_for(self.dtype).SPEC)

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

        if self._auto_pending and not torch.compiler.is_compiling():
            with _AUTO_LAYOUT_LOCK:
                self._restore_canonical()
                return self._decode()
        return self._decode()

    def _decode(self):
        if self.packed is None:
            return self._planes().decode()
        mod = self.load_kernel()
        if self.dtype == torch.float32:
            return mod.decode28(self.packed, self.escapes, self.exp_base, self.out_features, self.in_features)
        bits = mod.decode57_bits(
            self.packed, self.escapes, self.exp_base, self.out_features, self.in_features
        )
        return bits.view(torch.float64)

    def _packed_panel_linear(self, x, packed, escapes):
        from ._fp64_panels import packed_linear

        mod = self.load_kernel()
        decode = mod.decode57_bits if self.dtype == torch.float64 else mod.decode28
        return packed_linear(x, packed, escapes, self.exp_base, self.bias, decode)

    def _prefill(self, x: torch.Tensor) -> torch.Tensor:
        if self.in_features * self.out_features >= 2**21 and (
            self.dtype == torch.float64 or (self.fp32_mode == "auto" and self.packed is not None)
        ):
            return self._packed_panel_linear(x, self.packed, self.escapes)
        return torch.nn.functional.linear(x, self.decode(), self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._auto_pending and not torch.compiler.is_compiling():
            # Serialize canonical users until layout selection finishes. Warm forwards
            # access the immutable published buffers without a Python lock.
            with _AUTO_LAYOUT_LOCK:
                self._restore_canonical()
                return self._forward(x)
        return self._forward(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != self.dtype:
            raise TypeError(f"expected {self.dtype} activations, got {x.dtype}")
        device = self._plane_high.device if self.packed is None else self.packed.device
        if x.ndim < 1 or x.shape[-1] != self.in_features or x.device != device:
            raise ValueError("expected activations with final dimension K on the packed weight device")
        shape = (*x.shape[:-1], self.out_features)
        x = x.reshape(-1, self.in_features)
        bias = self.bias
        needs_grad = torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad))
        # Raw native writes cannot carry canonical forward-mode tangents.
        if needs_grad or (self.packed is not None and torch.autograd.forward_ad._current_level >= 0):
            packed, escapes = self.packed, self.escapes
            if packed is None:
                packed, escapes, _ = self._planes().canonical()
            with torch.autocast(device.type, enabled=False):
                return self._packed_panel_linear(x, packed, escapes).reshape(shape)

        full_precision = self.dtype == torch.float64 or (
            torch.get_float32_matmul_precision() == "highest"
            and not torch.is_autocast_enabled(x.device.type)
        )
        if self._auto_pending and x.is_cuda and not torch.compiler.is_compiling():
            with torch.cuda.device(x.device):
                if torch.cuda.is_current_stream_capturing():
                    # Captured kernels keep the addresses of the canonical buffers for replay.
                    self._auto_pending = False
                elif full_precision and self._auto_min_rows <= x.shape[0] <= 1024:
                    self._prepare_planes()
                    self._auto_pending = False
        packed, escapes = self.packed, self.escapes
        if packed is None:
            if (
                self._native_plane_gemv and self.fast and full_precision and x.shape[0] == 1
                and x.is_cuda and torch.cuda.get_device_capability(x.device) == (8, 9)
            ):
                output = _ext.load().tiled28_gemv(
                    x.resolve_neg().contiguous(), self._plane_high, self._plane_mid, self._plane_tail,
                    self._plane_outliers, self.exp_base, bias.resolve_neg().contiguous() if bias is not None else None,
                )
                return output.reshape(shape)
            if (
                self._hip_plane_gemv and self.fast and full_precision and x.shape[0] == 1 and x.is_cuda
                and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] in ("gfx1200", "gfx1201")
            ):
                from . import hip

                module = hip.load()
                args = (x.resolve_neg().contiguous(), self._plane_high, self._plane_mid, self._plane_tail,
                        self._plane_outliers, self.exp_base)
                bias = bias.resolve_neg().contiguous() if bias is not None else None
                output = (module.tiled28_gemv(*args, bias) if self._plane_tag == -2
                          else module.flat28_gemv(*args, self._plane_tag, bias))
                return output.reshape(shape)
            planes = self._planes()
            if self.fast and full_precision and (0 < x.shape[0] <= 4 or x.shape[0] >= self._plane_min_rows):
                from ._nf28_triton import try_linear

                bias = self.bias.resolve_neg() if self.bias is not None else None
                result = try_linear(x.resolve_neg(), planes, bias)
                if result is not None:
                    return result.reshape(shape)
            if full_precision:
                return torch.nn.functional.linear(x, planes.decode(), self.bias).reshape(shape)
            packed, escapes, _ = planes.canonical()
        elif self.fast and x.shape[0] >= self.fast_min_rows and full_precision:
            return self._prefill(x).reshape(shape)
        x = x.resolve_neg().contiguous()
        if x.data_ptr() % 16:
            # An offset view can be contiguous yet unaligned for vector loads.
            x = x.clone()
        if bias is not None:
            bias = bias.resolve_neg().contiguous()
        elif torch.version.hip is not None:
            # The separately tuned ROCm extension still takes a bias tensor.
            bias = torch.zeros(self.out_features, dtype=self.dtype, device=x.device)
        mod = self.load_kernel()
        if self.dtype == torch.float32:
            out = mod.linear28(x, packed, escapes, self.exp_base, bias, self.mtile)
        else:
            out = mod.linear57(x, self.packed, self.escapes, self.exp_base, bias, self.mtile, *self._linear57_options)
        return out.reshape(shape)


__all__ = ["NfxDeviceLinear", "available"]
