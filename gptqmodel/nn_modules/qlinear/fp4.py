# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import DeviceConstraints

from ...models._const import DEVICE
from ...quantization.dtype import dequantize_f4_e2m1
from ...utils.torch import dynamo_is_compiling
from ..forward_dtype_lock import ForwardDtypeLockMixin
from . import empty_linear_output
from ._numerics import (
    autocast_active,
    bias_narrows_losslessly,
    linear_needs_wide_bias,
    linear_wide_bias,
    promote_bias,
)


try:
    from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
except Exception:
    NVFP4Tensor = None


# Bound for the transient decoded-weight scratch of the wide fallback. A full
# FP32 copy of a large projection would be hundreds of MiB, so the fallback
# decodes output-channel tiles and releases each one after its own product.
# The tile is kept small because the decoder holds several equally sized
# intermediates while it unpacks codes and applies block scales.
_WIDE_DECODE_TILE_BYTES = 16 * 1024 * 1024

# Magnitudes of the E2M1 code set. ``6`` is the largest and ``0.5`` the smallest
# non-zero code, so ``scale * code`` for one block is bounded by these.
_E2M1_MAX_CODE = 6.0
_E2M1_MIN_CODE = 0.5


def _tensor_version(tensor: torch.Tensor) -> int:
    """Return ``tensor._version`` or ``-1`` when the counter is unavailable.

    A checkpoint tensor materialized under ``torch.inference_mode`` raises
    ``RuntimeError`` for this attribute. That state cannot observe an in-place
    rewrite either, so it reuses the recorded answer exactly like a captured
    graph does instead of failing the forward.
    """

    try:
        return int(tensor._version)
    except RuntimeError:
        return -1

# E4M3 itself bounds an NVFP4 block scale to ``[2**-9, 448]``. ``448 * 6`` and
# ``2**-9 * 0.5`` are both inside FP16's finite range, so a checkpoint that
# stores its scales in E4M3 needs no scan at all. Every other scale dtype
# (E8M0, or the FP32 effective scale after a ModelOpt fold) can leave the range
# and is checked.
_BOUNDED_SCALE_DTYPES = tuple(
    dtype for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
    ) if dtype is not None
)


class TorchFP4Linear(ForwardDtypeLockMixin, nn.Module):
    """Execute one linear layer directly from NVFP4-packed checkpoint weights."""

    # CPU uses the portable decode; accelerator execution uses torchao NVFP4,
    # whose NVIDIA path has no validated HIP implementation.
    CONSTRAINTS = DeviceConstraints((DEVICE.CPU, DEVICE.CUDA))

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_block_size: int,
        orig_dtype: torch.dtype,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_block_size = int(weight_block_size)
        self.orig_dtype = orig_dtype
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        # Recorded for graph capture/tracing and reused on accelerator devices,
        # where re-deriving the answer would synchronize the host every forward.
        # CPU forwards re-derive it from the live buffer on every call.
        self._narrow_decode_scale_key: Optional[tuple[torch.dtype, int, str]] = None
        self._narrow_decode_at_load = self._narrow_decode_decidable(orig_dtype)
        # A traced/captured CPU forward replays this load-time answer, exactly
        # like `_narrow_decode_at_load` above. Eager CPU forwards re-derive it.
        self._cpu_narrow_decode_at_load = (
            self._cpu_narrow_decode_decidable(orig_dtype)
            if self.weight.device.type == "cpu" and self.weight_scale.device.type == "cpu"
            else self._narrow_decode_at_load
        )
        if isinstance(bias, torch.Tensor):
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def _native_weight(self) -> "NVFP4Tensor":
        """Wrap the stored packed weight buffers into the torchao NVFP4 tensor view."""

        if NVFP4Tensor is None:
            raise RuntimeError("TorchFP4Linear requires torchao NVFP4Tensor support.")
        return NVFP4Tensor(
            self.weight,
            self.weight_scale,
            block_size=self.weight_block_size,
            orig_dtype=self.orig_dtype,
        )

    def _epilogue_bias(
        self, x: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor | None, bool]:
        """Return the bias for the narrow epilogue plus whether it must stay wide.

        ``TorchFP4Linear`` keeps the checkpoint bias at its stored width, which
        is normally FP32. The epilogue only has to go wide when a stored value
        is not exactly representable in the activation dtype: an exact cast
        returns the same bias, so the cheap low-precision epilogue still applies.
        The comparison is a few microseconds against a full-weight decode, so it
        is computed per call rather than cached; caching it would go stale after
        an in-place ``.data`` write, which does not bump the version counter.
        """

        if not linear_needs_wide_bias(x, bias):
            return promote_bias(x, bias), False
        if bias_narrows_losslessly(bias, x.dtype):
            return bias.to(dtype=x.dtype), False
        return bias, True

    def _narrow_decode_decidable(self, dtype: torch.dtype) -> bool:
        """Return :meth:`_narrow_decode_in_range` for the stored scale grid."""

        if not dtype.is_floating_point or dtype in (torch.float32, torch.float64):
            return True
        scale = self.weight_scale
        if scale.numel() == 0 or scale.dtype in _BOUNDED_SCALE_DTYPES:
            return True
        return self._scale_grid_in_range(scale, dtype)

    def _scale_grid_in_range(self, scale: torch.Tensor, dtype: torch.dtype) -> bool:
        """Whether ``[0.5, 6] * scale`` stays inside ``dtype``'s finite range."""

        info = torch.finfo(dtype)
        # Smallest sub-normal: a non-zero weight below it decodes to zero.
        smallest = info.tiny * info.eps
        # The stored scale may be an FP8 dtype, which has no `abs` kernel.
        # Reuse the widened grid only when the cast owns its storage.
        magnitudes = scale.abs() if scale.dtype == torch.float32 else scale.float().abs_()
        low, high = torch.aminmax(magnitudes)
        low = float(low)
        if low == 0.0:
            # A zero block decodes to zeros, so it binds neither bound; find the
            # smallest non-zero scale for the underflow test.
            # The absolute values are private. Mask zeros in place instead
            # of gathering the remaining scales through an int64 index grid.
            # An all-zero grid then has low=inf and high=0, passing both bounds.
            magnitudes.masked_fill_(magnitudes == 0, float("inf"))
            low = float(magnitudes.amin())
        return (
            float(high) * _E2M1_MAX_CODE <= info.max
            and low * _E2M1_MIN_CODE >= smallest
        )

    def _scale_grid_exact(self, scale: torch.Tensor, dtype: torch.dtype) -> bool:
        """Whether every ``code * |scale|`` is exactly representable in ``dtype``.

        The narrow decode rounds the effective weight to ``dtype`` before the
        reduction, so an inexact product is lost even when the final, biased
        projection is representable (#5696). The wide path multiplies exact
        BF16 codes by the FP32 scale, so the FP32 product is the value the
        narrow path must reproduce. Only ``0.5``, ``1``, ``1.5`` and ``3``
        need checking: ``2``, ``4`` and ``6`` are exponent shifts of those
        (the range gate keeps ``6 * scale`` finite) and the other codes are
        their negatives.
        """

        if not dtype.is_floating_point or dtype in (torch.float32, torch.float64):
            return True
        magnitudes = scale.to(torch.float32).abs()
        # Only the values matter here. Flatten before boolean indexing so
        # each active scale needs one INT64 index instead of a coordinate pair.
        magnitudes = magnitudes.flatten()
        nonzero = magnitudes[magnitudes > 0]
        del magnitudes
        if nonzero.numel() == 0:
            return True
        for code in (0.5, 1.0, 1.5, 3.0):
            product = nonzero * code
            if not torch.equal(product.to(dtype).to(torch.float32), product):
                return False
        return True

    def _active_block_scales(self) -> Optional[torch.Tensor]:
        """Scales of blocks holding at least one non-zero E2M1 code.

        A block whose packed bytes are all zero decodes to zeros whatever its
        stored scale is, so that scale must not influence the decode-precision
        decision (#5696). Returns ``None`` when the packed layout cannot be
        mapped onto the scale grid; callers then treat every scale as active.
        """

        packed = self.weight
        scale = self.weight_scale
        block_size = self.weight_block_size
        if (
            not self._block_scaled_tiles()
            or block_size % 2
            or packed.device != scale.device
            or not packed.is_contiguous()
        ):
            return None
        if packed.dtype is torch.int8:
            packed = packed.view(torch.uint8)
        elif packed.dtype is not torch.uint8:
            if packed.dtype != getattr(torch, "float4_e2m1fn_x2", None):
                return None
            packed = packed.view(torch.uint8)
        blocks = packed.reshape(packed.shape[0], scale.shape[1], block_size // 2)
        active = blocks.any(dim=-1).bool()
        if bool(active.all()):
            return scale
        return scale[active]

    def _cpu_narrow_decode_decidable(self, dtype: torch.dtype) -> bool:
        """Whether decoding straight to ``dtype`` is lossless for a CPU forward.

        Extends the range gate with the two conditions the CPU decode needs:

        * a block whose codes are all zero decodes to zeros, so its scale is
          ignored by both checks;
        * every ``code * scale`` must be exactly representable in ``dtype``.
          An in-range but inexact scale (``64.03125`` in FP16) used to round
          the active weight before a cancelling bias could recover the exact
          projection (#5696).

        The full grid is checked first, so the common exact pack pays no extra
        reduction. Only a pack that fails that check inspects the packed bytes
        to find the blocks whose scale actually binds.
        """

        if not dtype.is_floating_point or dtype in (torch.float32, torch.float64):
            return True
        scale = self.weight_scale
        if scale.numel() == 0 or scale.dtype in _BOUNDED_SCALE_DTYPES:
            return True
        if self._scale_grid_in_range(scale, dtype) and self._scale_grid_exact(scale, dtype):
            return True
        active = self._active_block_scales()
        if active is None:
            return False
        if active.numel() == 0:
            return True
        if active is scale:
            return False
        return self._scale_grid_in_range(active, dtype) and self._scale_grid_exact(active, dtype)

    def _narrow_decode_in_range(self, dtype: torch.dtype) -> bool:
        """Whether decoding the weight directly to ``dtype`` is lossless in range.

        The effective weight is ``e2m1_code * effective_scale``, and ModelOpt
        folds ``weight_scale_2`` into that scale, so neither term is bounded by
        the E4M3 range of the stored ``weight_scale``. One block spans
        ``[0.5, 6] * scale``; if any bound leaves ``dtype``'s finite range or
        collapses a non-zero weight to zero, decoding straight to ``dtype``
        destroys information that the final, representable dot product needed.
        Only the pack-level scale extremes are inspected, never the decoded
        weight, and an E4M3-stored scale is bounded by E4M3 itself
        (``[2**-9, 448]``), whose extremes still fit FP16. A CPU forward
        re-reads the live scale every call, so even an
        in-place ``.data`` write (which does not bump a version counter) is
        observed. A device forward must round-trip the reduction to the host,
        so it reuses the recorded answer until the stored scale is rewritten or
        moved (reported by its version counter).

        A captured or traced graph cannot reduce the scale on the host at all,
        so it replays the load-time answer, exactly like
        ``bias_narrows_losslessly`` keeps the wide epilogue when compiling.
        Mutating the scale after load is therefore observed eagerly but not
        inside an already-captured graph.
        """

        if dynamo_is_compiling():
            return self._narrow_decode_at_load
        scale = self.weight_scale
        if scale.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return self._narrow_decode_at_load
        if scale.device.type == "cpu":
            # No host sync, so read the live buffer and observe `.data` writes
            # that do not bump a version counter.
            return self._narrow_decode_decidable(dtype)
        # A device reduction must come back to the host to branch. Reuse the
        # recorded answer until the stored scale is rewritten or moved, which
        # is what a version bump reports.
        key = (dtype, _tensor_version(scale), str(scale.device))
        if key != self._narrow_decode_scale_key:
            self._narrow_decode_at_load = self._narrow_decode_decidable(dtype)
            self._narrow_decode_scale_key = key
        return self._narrow_decode_at_load

    def _block_scaled_tiles(self) -> bool:
        """Whether ``weight``/``weight_scale`` form one scale per input block."""

        packed = self.weight
        scale = self.weight_scale
        block_size = self.weight_block_size
        return (
            packed.dim() == 2
            and scale.dim() == 2
            and scale.shape[0] == packed.shape[0]
            and scale.shape[1] > 0
            and block_size > 0
            and packed.shape[1] * 2 == scale.shape[1] * block_size
        )

    def _wide_weight_tile(self, start: int, stop: int) -> torch.Tensor:
        """Decode output channels ``[start, stop)`` to FP32 without narrowing.

        Every E2M1 code is exact in BF16, so decoding the codes and applying
        the FP32 block scale afterwards performs a single rounding of the
        effective weight instead of one that can saturate to ``inf`` or
        underflow to zero before the scale is applied.
        """

        packed = self.weight[start:stop]
        scale = self.weight_scale[start:stop]
        if self._block_scaled_tiles():
            rows, blocks = scale.shape
            codes = dequantize_f4_e2m1(
                packed,
                scale=None,
                axis=None,
                target_dtype=torch.bfloat16,
            ).to(torch.float32)
            # Apply the block scale in place so the tile costs one FP32 buffer
            # plus the exact BF16 codes, not three copies of the weight.
            blocks_view = codes.view(rows, blocks, self.weight_block_size)
            blocks_view.mul_(scale.to(torch.float32).unsqueeze(-1))
            return blocks_view.view(rows, -1)
        # Any other scale layout is decoded by the shared reference so its
        # broadcast rules apply to the whole weight at once.
        return dequantize_f4_e2m1(
            packed,
            scale=scale,
            axis=None,
            target_dtype=torch.float32,
        )

    def _wide_forward(self, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        """Multiply, add the stored bias, and round once to ``x.dtype``.

        The decoded weight, the reduction, and the bias stay wide, so a
        representable result is never produced from a weight that saturated to
        ``inf`` or underflowed to zero. Each dense tile is local to its own
        product, so no expanded weight survives the call.
        """

        compute_dtype = (
            torch.float64
            if x.dtype == torch.float64
            or (isinstance(bias, torch.Tensor) and bias.dtype == torch.float64)
            else torch.float32
        )
        if self.weight.dim() != 2:
            # A pack without the ``[out_features, in_features / 2]`` layout has
            # no output-channel axis to tile; decode it in one piece.
            weight = dequantize_f4_e2m1(
                self.weight,
                scale=self.weight_scale,
                axis=None,
                target_dtype=compute_dtype,
            )
            return linear_wide_bias(x, weight, bias)
        out_features = int(self.weight.shape[0])
        out_shape = x.shape[:-1] + (out_features,)
        if x.numel() == 0 or out_features == 0:
            return torch.empty(out_shape, dtype=x.dtype, device=x.device)
        flat_in = x.shape[-1]
        rows = x.numel() // flat_in
        element_size = 8 if compute_dtype == torch.float64 else 4
        # A layout the tiled decoder cannot express is decoded in one piece.
        if self._block_scaled_tiles():
            # Bound both the decoded weight tile and the wide product tile.
            tile_rows = max(
                1,
                _WIDE_DECODE_TILE_BYTES // max(1, flat_in * element_size, rows * element_size),
            )
        else:
            tile_rows = out_features
        output = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
        # Autocast would narrow the FP32 operands again, which is exactly
        # the round this path exists to defer.
        with torch.autocast(device_type=x.device.type, enabled=False):
            flat_x = x.reshape(-1, flat_in).to(compute_dtype)
            if isinstance(bias, torch.Tensor):
                wide_bias = bias.to(device=x.device, dtype=compute_dtype)
            else:
                wide_bias = None
            for start in range(0, out_features, tile_rows):
                stop = min(out_features, start + tile_rows)
                tile = self._wide_weight_tile(start, stop).to(compute_dtype)
                piece = torch.mm(flat_x, tile.t())
                if wide_bias is not None:
                    piece.add_(wide_bias[start:stop])
                # ``copy_`` rounds straight to the activation dtype, so the wide
                # piece never overlaps a second full-precision output.
                output[:, start:stop].copy_(piece)
                del tile, piece
        return output.reshape(out_shape)

    def _cpu_forward(self, x: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
        """Decode live FP4 buffers on CPU and round only the visible output."""

        narrow = (
            self._cpu_narrow_decode_at_load
            if dynamo_is_compiling()
            else self._cpu_narrow_decode_decidable(x.dtype)
        )
        if not narrow:
            return self._wide_forward(x, bias)
        weight = dequantize_f4_e2m1(
            self.weight,
            scale=self.weight_scale,
            axis=None,
            target_dtype=x.dtype,
        )
        bias, wide = self._epilogue_bias(x, bias)
        if wide:
            return linear_wide_bias(x, weight, bias)
        return F.linear(x, weight, bias)

    def _can_use_native_cuda(self, x: torch.Tensor) -> bool:
        # The native kernel consumes the ordinary row-major packed bytes.
        # TorchAO also accepts other metadata dtypes, which keep its fallback.
        if (
            not x.is_cuda or torch.version.hip is not None
            or x.dtype not in (torch.float16, torch.bfloat16) or autocast_active("cuda")
            or x.ndim == 0 or x.shape[-1] != self.in_features
            or self.weight.device != x.device or self.weight_scale.device != x.device
            or self.weight.dtype not in (torch.float4_e2m1fn_x2, torch.uint8, torch.int8)
            or self.weight_scale.dtype != torch.float8_e4m3fn
            or self.weight_block_size != 16 or not self._block_scaled_tiles()
            or self.weight.shape[0] != self.out_features or self.weight.shape[1] * 2 != self.in_features
            or (self.bias is not None and (
                self.bias.device != x.device or self.bias.shape != (self.out_features,)
                or self.bias.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            ))
        ):
            return False
        if torch.is_grad_enabled() and (
            x.requires_grad or self.weight_scale.requires_grad
            or (self.bias is not None and self.bias.requires_grad)
        ):
            return False
        from ...utils.nvfp4_triton import nvfp4_w4a16_available

        return nvfp4_w4a16_available(x.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dispatch one dense linear projection through the NVFP4 tensor wrapper."""

        bias = self.bias
        if (
            x.ndim > 0 and x.shape[-1] == self.in_features and x.numel() == 0
            and x.device == self.weight.device
            and (bias is None or (bias.device == x.device and not (torch.is_grad_enabled() and bias.requires_grad)))
        ):
            return empty_linear_output(x, self.out_features)

        if self._can_use_native_cuda(x):
            from ...utils.nvfp4_triton import nvfp4_w4a16_linear

            global_scale = torch.ones((), dtype=torch.float32, device=x.device)
            return nvfp4_w4a16_linear(x, self.weight.view(torch.uint8), self.weight_scale, global_scale, bias=bias)

        if x.device.type == "cpu" and self.weight.device.type == "cpu":
            return self._cpu_forward(x, bias)
        # The torchao wrapper dequantizes at ``orig_dtype``; an activation of any
        # other dtype has no native execution and would round the weight twice.
        if x.dtype != self.orig_dtype or not self._narrow_decode_in_range(x.dtype):
            return self._wide_forward(x, bias)
        bias, wide = self._epilogue_bias(x, bias)
        if wide:
            # The activation dtype cannot represent the stored bias, and the
            # torchao wrapper would narrow it before the reduction. Decode the
            # packed buffers wide only for this call and keep the epilogue wide.
            return self._wide_forward(x, bias)
        return F.linear(x, self._native_weight(), bias)
