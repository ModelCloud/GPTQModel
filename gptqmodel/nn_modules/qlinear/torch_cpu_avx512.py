# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...extension import op as extension_op
from ...extension import register_fake
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.cpu_features import avx512_bf16_error, has_avx512_bf16
from ...utils.logger import setup_logger
from . import detach_cpu_operand
from ._compile_support import COMPILE_LEVEL
from ._cpu_int4pack_layout import (
    bounded_checkpoint_gptq_weight,
    int4pack_decode_dtype,
)
from ._fused_train_state import finalize_fused_train_state
from ._fusion_layout import FusionKernelSpec
from .torch_aten_kernel import TorchAtenLinear


log = setup_logger()

# One packed-code window for the tiled AVX512 decode. Keeping the unpack
# window larger than one affine group bounds the scratch without paying a
# separate unpack launch per group.
_AVX512_UNPACK_TILE_BYTES = 2 * 1024 * 1024
# One checkpoint-byte tile for the inverse packer; keeps the nibble
# reconstruction and transpose temporaries bounded beside the result.
_AVX512_CHECKPOINT_TILE_BYTES = 1024 * 1024
# One packed-nibble tile for the forward HF int4 packer.
_AVX512_PACK_TILE_BYTES = 1024 * 1024


def _avx512_unpack_rows_per_tile(out_features: int) -> int:
    rows = max(2, _AVX512_UNPACK_TILE_BYTES // max(1, out_features))
    return rows - (rows % 2)


def _fake_gemm_int4_qzero_group_scaled(input, weight, zeros, absmax, blocksize, bias=None):
    """FakeTensor shape for the AVX512 int4 GEMM (see ``extension.register_fake``)."""

    # ``weight`` is ``[out_features, in_features // 2]`` for the GPTQ layout but
    # ``[in_features, out_features // 2]`` for the AWQ layout, so its leading
    # dimension is not the output width. ``absmax``/``scales`` is always
    # ``[groups, out_features]``; the traced reshape needs the real width.
    return input.new_empty((input.shape[0], absmax.shape[-1]))


def pack_hf_int4(codes: torch.Tensor) -> torch.Tensor:
    """Pack ``[out_features, in_features]`` uint4 codes for the HF CPU ABI."""

    if codes.ndim != 2:
        raise ValueError(f"codes must be 2D, got shape={tuple(codes.shape)}")
    if codes.dtype != torch.uint8:
        raise TypeError(f"codes must be uint8, got {codes.dtype}")

    out_features, in_features = codes.shape
    if out_features % 32 != 0:
        raise ValueError("out_features must be divisible by 32")
    if in_features % 2 != 0:
        raise ValueError("in_features must be even")

    groups = out_features // 32
    half_in = in_features // 2
    grouped = codes.reshape(groups, 32, half_in, 2)
    tile_groups = max(1, _AVX512_PACK_TILE_BYTES // max(1, 32 * half_in))
    result = torch.empty(
        (out_features, half_in), dtype=torch.uint8, device=codes.device
    )
    for group_start in range(0, groups, tile_groups):
        group_stop = min(group_start + tile_groups, groups)
        block = grouped[group_start:group_stop]
        low_rows = block[:, :16]
        high_rows = block[:, 16:]
        tile = (low_rows | (high_rows << 4)).permute(0, 2, 1, 3)
        result[group_start * 32 : group_stop * 32].copy_(
            tile.reshape((group_stop - group_start) * 32, half_in)
        )
        del tile
    return result


def unpack_hf_int4(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    *,
    row_start: int = 0,
    row_stop: int | None = None,
) -> torch.Tensor:
    """Inverse of :func:`pack_hf_int4`.

    The kernel-facing tensor is shaped ``[out_features, in_features // 2]``,
    but its flat layout is grouped as ``[out_features // 32, in_features // 2,
    32 bytes]``. Reshape through the same grouping before splitting nibbles.

    ``row_start``/``row_stop`` select an even-aligned input-row range so a
    tiled decode unpacks only the rows it is about to consume.
    """

    if packed.ndim != 2:
        raise ValueError(f"packed must be 2D, got shape={tuple(packed.shape)}")
    if out_features % 32 != 0:
        raise ValueError("out_features must be divisible by 32")
    if in_features % 2 != 0:
        raise ValueError("in_features must be even")
    if packed.shape != (out_features, in_features // 2):
        raise ValueError(
            "packed shape does not match the requested layer: "
            f"expected {(out_features, in_features // 2)}, got {tuple(packed.shape)}"
        )
    if row_stop is None:
        row_stop = in_features
    if row_start < 0 or row_stop > in_features or row_start > row_stop:
        raise ValueError(
            f"invalid input-row range [{row_start}, {row_stop}) for "
            f"in_features={in_features}"
        )
    if row_start % 2 != 0 or row_stop % 2 != 0:
        raise ValueError("unpack_hf_int4 row bounds must be even")

    groups = out_features // 32
    half_in = in_features // 2
    pair_start = row_start // 2
    pair_stop = row_stop // 2
    pairs = pair_stop - pair_start
    # The flat packed layout is ``[groups, half_in, 16, 2]``: the first 16
    # rows of a group carry the low nibble and rows 16..31 the high nibble,
    # while the last axis pairs two adjacent input channels. Read those two
    # lanes as strided views and transpose only the 16 x half_in block instead
    # of walking the whole 4-D view twice (issue #4884).
    grouped = packed.reshape(groups, half_in, 16, 2)
    if pairs != half_in:
        grouped = grouped[:, pair_start:pair_stop]
    low = grouped[..., 0]
    high = grouped[..., 1]
    codes = torch.empty(
        (groups, 32, pairs, 2), dtype=torch.uint8, device=packed.device
    )
    codes[:, :16, :, 0] = torch.bitwise_and(low, 0x0F).transpose(1, 2)
    codes[:, :16, :, 1] = torch.bitwise_and(high, 0x0F).transpose(1, 2)
    codes[:, 16:, :, 0] = torch.bitwise_right_shift(low, 4).transpose(1, 2)
    codes[:, 16:, :, 1] = torch.bitwise_right_shift(high, 4).transpose(1, 2)
    return codes.reshape(out_features, row_stop - row_start)


def avx512_checkpoint_bytes(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Rebuild the checkpoint's packed bytes from the AVX512 runtime words.

    The result is the checkpoint byte layout ``[out_features, in_features //
    2]``: one byte holds two adjacent input-channel nibbles, and four of those
    bytes little-endian form one ``int32`` checkpoint word. Building the bytes
    directly avoids the old ``codes.t().reshape(...)`` plus eight strided
    shift/OR passes over an ``int32`` expansion (issue #4884).
    """

    if packed.ndim != 2:
        raise ValueError(f"packed must be 2D, got shape={tuple(packed.shape)}")
    if out_features % 32 != 0:
        raise ValueError("out_features must be divisible by 32")
    if in_features % 2 != 0:
        raise ValueError("in_features must be even")
    if packed.shape != (out_features, in_features // 2):
        raise ValueError(
            "packed shape does not match the requested layer: "
            f"expected {(out_features, in_features // 2)}, got {tuple(packed.shape)}"
        )

    groups = out_features // 32
    half_in = in_features // 2
    grouped = packed.reshape(groups, half_in, 16, 2)
    # Rows 0..15 take the low nibble, rows 16..31 the high nibble, and each
    # byte pairs the two adjacent input channels of one output row.
    tile_groups = max(
        1, _AVX512_CHECKPOINT_TILE_BYTES // max(1, 32 * half_in)
    )
    checkpoint = torch.empty(
        (out_features, half_in), dtype=torch.uint8, device=packed.device
    )
    for group_start in range(0, groups, tile_groups):
        group_stop = min(group_start + tile_groups, groups)
        block = grouped[group_start:group_stop]
        low = block[..., 0]
        high = block[..., 1]
        low_bytes = torch.bitwise_or(
            torch.bitwise_and(low, 0x0F),
            torch.bitwise_left_shift(torch.bitwise_and(high, 0x0F), 4),
        )
        high_bytes = torch.bitwise_or(
            torch.bitwise_right_shift(low, 4),
            torch.bitwise_and(high, 0xF0),
        )
        tile = torch.empty(
            (group_stop - group_start, 32, half_in),
            dtype=torch.uint8,
            device=packed.device,
        )
        tile[:, :16] = low_bytes.transpose(1, 2)
        tile[:, 16:] = high_bytes.transpose(1, 2)
        del low_bytes, high_bytes
        checkpoint[group_start * 32 : group_stop * 32].copy_(
            tile.reshape((group_stop - group_start) * 32, half_in)
        )
        del tile
    return checkpoint


def _avx512_launch_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """Widen checkpoint bias values for the shared native epilogue."""
    return None if bias is None else bias.to(torch.float32).contiguous()


class TorchCpuAvx512Linear(TorchAtenLinear):
    # The AVX512 kernel consumes the ragged final group; unlike ATen's
    # int4pack op it does not require in_features % group_size == 0.
    FUSION_LAYOUT = FusionKernelSpec("cpu_avx512", shared_input_index="g_idx", fields=('_cpu_transformed', '_cpu_transform_dtype', 'linear_mode'))
    CPU_INT4PACK_REQUIRES_DIVISIBLE_IN_FEATURES = False

    """CPU GPTQ W4A16 kernel using AVX512-BF16."""

    # The fused kernel has no backward path, but training mode uses the same
    # dequantized matmul as TorchAtenLinear. BACKEND.AUTO selects this kernel
    # (e.g. HF/PEFT loading), so it must stay trainable.
    # The AVX512 kernel walks full groups and requires in_features % group_size == 0.

    # The ported HF kernel is BF16-only: its public entrypoint and SIMD core
    # both consume/produce BF16. FP16 checkpoints use the native ATen FP16
    # int4pack backend instead.


    # Measured on an x86-64 AVX512-BF16 host, torch 2.16.0.dev20261021+cpu:
    # eager=True, graph_breaks=0, dynamo/aot_eager/inductor all reach it for the
    # BF16 fused path itself: the AVX512 extension GEMM has a registered
    # FakeTensor impl, and the RLock-guarded one-time transform inherited from
    # TorchAtenLinear is skipped while tracing. CPU-only, so no CUDA-graph
    # capture applies.
    TRAITS = frozenset({
        KERNEL_TRAIT.REQUIRES_FORMAT_V2,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTQ_TORCH_CPU_AVX512,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 120, FORMAT.GPTQ_V2: 120},
        bits=(4,),
        group_sizes=(16, 32, 64, 128, 256, 512),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(2,),
        out_features_divisible_by=(32,),
        devices=(DEVICE.CPU,),
        platforms=(PLATFORM.LINUX,),
        pack_dtypes=(torch.int32,),
        adapters=TorchAtenLinear.CONSTRAINTS.adapters,
        dtypes=(torch.bfloat16,),
        compile_level=COMPILE_LEVEL.INDUCTOR,
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
    )

    QUANT_TYPE = "torch_cpu_avx512"

    # Only transformed checkpoint operands need a snapshot for reload or save.
    _FUSED_TRAIN_STATE_NAMES = ("qweight", "qzeros", "scales")
    # ``unpack_hf_int4`` is the verified inverse of ``pack_hf_int4``, so the
    # checkpoint ``qweight`` is rebuilt on save instead of kept resident. The
    # remaining snapshot entries are per-column metadata, not the packed weight.
    _FUSED_TRAIN_STATE_REBUILD = "avx512_gptq"

    #: ``dequantize_weight`` already restores the checkpoint input order.
    _runtime_dense_weight_is_checkpoint_order = True

    def _runtime_dense_weight(
        self,
        activation_dtype: torch.dtype | None = None,
        *,
        use_zero_codes: bool = False,
    ):
        """Decode the live AVX512 layout without restoring the checkpoint layout.

        ``transform_cpu`` rewrites ``qzeros`` to the checkpoint's integer zero
        codes, not the ATen affine offsets, so ``use_zero_codes`` already
        describes the installed form and reads the same tensor.

        ``activation_dtype`` selects a decode dtype that holds every stored
        weight for a grad-requiring fallback. ``None`` keeps the export
        behavior and the checkpoint scale dtype.
        """
        if activation_dtype is None:
            return self.dequantize_weight()
        return self.dequantize_weight(
            dtype=int4pack_decode_dtype(self, activation_dtype)
        )

    gemm_int4_qzero_group_scaled_cpu_kernel = None
    pack_gptq_int4_kernel = None
    _fused_op_handles_bias = True

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.GPTQ_TORCH_CPU_AVX512)
        super().__init__(*args, **kwargs)
        self._cpu_transformed = False

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not has_avx512_bf16():
            cls.gemm_int4_qzero_group_scaled_cpu_kernel = None
            err = RuntimeError(avx512_bf16_error())
            log.warning(str(err))
            return False, err

        try:
            cls.gemm_int4_qzero_group_scaled_cpu_kernel = extension_op(
                "int4_qzero_group_scaled_cpu", "gemm_int4_qzero_group_scaled_cpu_forward"
            )
            register_fake(
                "int4_qzero_group_scaled_cpu",
                "gemm_int4_qzero_group_scaled_cpu_forward",
                _fake_gemm_int4_qzero_group_scaled,
            )
            cls.pack_gptq_int4_kernel = extension_op(
                "int4_qzero_group_scaled_cpu", "pack_gptq_int4"
            )
        except Exception as exc:
            cls.gemm_int4_qzero_group_scaled_cpu_kernel = None
            cls.pack_gptq_int4_kernel = None
            return False, exc
        return True, None

    def _cpu_fused_available(self) -> bool:
        if self.gemm_int4_qzero_group_scaled_cpu_kernel is not None:
            return True
        ok, _ = type(self).cached_validate_once()
        return ok

    def _fused_input_dtype(self, x: torch.Tensor) -> bool:
        return x.dtype == torch.bfloat16

    def train(self, mode: bool = True):
        # forward() caches the fused-vs-dequantized dispatch decision. Reset it
        # on mode changes so an eval forward cannot pin later training forwards
        # to the no-grad fused kernel.
        if mode != self.training:
            self.linear_mode = None
        return super().train(mode=mode)

    def transform_cpu(self, dtype: torch.dtype | None = None):
        if self._cpu_transformed:
            return
        if dtype not in (None, torch.bfloat16):
            raise RuntimeError(
                f"{self.__class__.__name__} only supports bfloat16 fused activations, got {dtype}."
            )

        self._dequant_scales_dtype = self.scales.dtype
        # Keep scales in FP32. BF16 scale rounding alone consumes most of the
        # 2e-3 inference error budget on small-K layers; the dot product still
        # uses BF16 inputs with FP32 accumulation.
        #
        # ``to`` returns the same tensor when the dtype already matches, which
        # would leave scales as a view of the checkpoint mapping (#4785).
        scales = self.scales.to(torch.float32)
        if scales.data_ptr() == self.scales.data_ptr():
            scales = detach_cpu_operand(scales)
        self.scales = scales.contiguous()
        self.bias = detach_cpu_operand(self.bias)

        if self.pack_gptq_int4_kernel is None:
            ok, err = type(self).cached_validate_once()
            if not ok:
                raise RuntimeError(str(err))

        ret_idx = (
            torch.empty(0, dtype=torch.int32)
            if self._ret_idx_is_identity()
            else self._build_ret_idx()
        )
        self.qweight, self.qzeros = self.pack_gptq_int4_kernel(
            self.qweight,
            self.qzeros,
            ret_idx,
            self.out_features,
            self.in_features,
        )
        self._cpu_transform_dtype = torch.bfloat16
        self._cpu_transformed = True
        # ``g_idx`` still aliases the checkpoint mapping and would pin the whole
        # shard even though ``qweight``/``qzeros`` are now private (#4785).
        self.g_idx = detach_cpu_operand(getattr(self, "g_idx", None))
        # ``unpack_hf_int4`` inverts ``pack_hf_int4``, so the checkpoint
        # ``qweight`` can be rebuilt on save. Drop the resident clone once that
        # inverse reproduces the bytes captured before the transform; a layout
        # this build cannot invert keeps it (#4783).
        finalize_fused_train_state(self)

    def dequantize_weight(
        self, num_itr: int = 1, dtype: torch.dtype | None = None
    ):
        if not self._cpu_transformed:
            # The checkpoint layout shares the base decoder, including the
            # range-safe ``dtype`` selection a half-precision fallback needs.
            bounded = bounded_checkpoint_gptq_weight(
                self, num_itr=num_itr, dtype=dtype
            )
            if bounded is not None:
                return bounded
            return super().dequantize_weight(num_itr=num_itr, dtype=dtype)
        if num_itr != 1:
            raise NotImplementedError(
                f"{self.__class__.__name__}.dequantize_weight only supports num_itr=1"
            )

        # ``transform_cpu`` installs the extension's packed nibbles and the
        # checkpoint's integer zero codes, so the live affine identity is
        # ``(code - zero) * scale``. Apply the requested dtype before the
        # arithmetic: a half fallback asks for a dtype that holds every
        # decoded weight, while ``None`` keeps the export behavior (FP32
        # arithmetic, checkpoint scale dtype on return).
        in_features = self.in_features
        out_features = self.out_features
        group_size = max(int(self.group_size), 1)
        compute_dtype = torch.float32 if dtype is None else dtype
        out_dtype = self._dequant_scales_dtype if dtype is None else dtype
        tiled_unpack = in_features % 2 == 0
        codes = None
        if not tiled_unpack:
            codes = unpack_hf_int4(
                self.qweight,
                out_features=out_features,
                in_features=in_features,
            )
        device = self.qweight.device
        # ``transform_cpu`` sorts input channels by GPTQ group before packing.
        # Restore the checkpoint's original channel order for nn.Linear users.
        identity = self._ret_idx_is_identity()
        ret_idx = (
            None
            if identity
            else self._build_ret_idx().to(device=device, dtype=torch.long)
        )
        num_groups = self.qzeros.shape[0]
        if (
            self.scales.shape[0] != num_groups
            or (
                in_features > 0
                and (in_features - 1) // group_size >= num_groups
            )
        ):
            raise RuntimeError(
                f"{self.__class__.__name__} metadata does not cover the packed "
                f"weight: in_features={in_features}, group_size={group_size}, "
                f"groups={num_groups}"
            )
        weight = torch.empty(
            (in_features, out_features), dtype=out_dtype, device=device
        )
        track_grad = torch.is_grad_enabled() and any(
            isinstance(tensor, torch.Tensor) and tensor.requires_grad
            for tensor in (self.scales, self.qzeros)
        )
        # Decode one bounded row tile at a time, broadcasting the group's scale
        # and integer zero code instead of expanding both to full-weight planes.
        unpack_rows = (
            _avx512_unpack_rows_per_tile(out_features) if tiled_unpack else 0
        )
        chunks = (
            range(0, in_features, unpack_rows) if tiled_unpack else (0,)
        )
        for chunk_start in chunks:
            chunk_stop = (
                min(chunk_start + unpack_rows, in_features)
                if tiled_unpack
                else in_features
            )
            if tiled_unpack:
                chunk_codes = unpack_hf_int4(
                    self.qweight,
                    out_features=out_features,
                    in_features=in_features,
                    row_start=chunk_start,
                    row_stop=chunk_stop,
                )
            else:
                chunk_codes = codes
            for group in range(chunk_start // group_size, num_groups):
                group_start = group * group_size
                if group_start >= chunk_stop:
                    break
                group_stop = min(group_start + group_size, in_features)
                tile_start = max(group_start, chunk_start)
                tile_stop = min(group_stop, chunk_stop)
                if tile_start >= tile_stop:
                    continue
                scale_row = self.scales[group].to(compute_dtype)
                zero_row = self.qzeros[group].to(compute_dtype)
                tile = torch.empty(
                    (tile_stop - tile_start, out_features),
                    dtype=compute_dtype,
                    device=device,
                )
                tile.copy_(
                    chunk_codes[
                        :, tile_start - chunk_start : tile_stop - chunk_start
                    ].t()
                )
                if track_grad:
                    tile = (tile - zero_row) * scale_row
                else:
                    tile.sub_(zero_row)
                    tile.mul_(scale_row)
                if out_dtype != compute_dtype:
                    tile = tile.to(out_dtype)
                if identity:
                    if track_grad:
                        weight[tile_start:tile_stop] = tile
                    else:
                        weight[tile_start:tile_stop].copy_(tile)
                else:
                    weight[ret_idx[tile_start:tile_stop]] = tile
            if tiled_unpack:
                del chunk_codes
        return weight

    @torch.no_grad
    def _fused_op_forward(self, x):
        if not self._ret_idx_is_identity():
            x = x[:, self.ret_idx].contiguous()
        elif not x.is_contiguous():
            x = x.contiguous()
        if x.device.type != "cpu":
            raise NotImplementedError

        if not self._fused_input_dtype(x):
            raise RuntimeError(
                f"{self.__class__.__name__} requires bfloat16 activations, got {x.dtype}."
            )
        # Source metadata may be column views into a fused allocation. The
        # native ABI requires compact metadata; keep these copies local.
        zeros = self.qzeros if self.qzeros.is_contiguous() else self.qzeros.contiguous()
        scales = self.scales if self.scales.is_contiguous() else self.scales.contiguous()
        out = self.gemm_int4_qzero_group_scaled_cpu_kernel(
            x,
            self.qweight,
            zeros,
            scales,
            self.group_size,
            _avx512_launch_bias(self.bias),
        )
        return out


__all__ = [
    "TorchCpuAvx512Linear",
    "avx512_checkpoint_bytes",
    "pack_hf_int4",
    "unpack_hf_int4",
]
