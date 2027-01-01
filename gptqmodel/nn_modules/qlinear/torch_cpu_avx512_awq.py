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
from ...quantization.awq.utils.packing_utils import dequantize_gemm
from ...utils.backend import BACKEND
from ...utils.cpu_features import avx512_bf16_error, has_avx512_bf16
from ...utils.logger import setup_logger
from ...utils.torch import dynamo_is_compiling
from . import AWQuantLinear, detach_cpu_operand
from ._adapter_output import finish_adapter
from ._awq_decode import AwqDecodeRangeMixin
from ._compile_support import COMPILE_LEVEL
from ._fused_train_state import (
    capture_fused_train_state,
    empty_fused_linear_output,
    ensure_cpu_inference_layout,
    finalize_fused_train_state,
    fused_autograd_needs_dense,
    fused_autograd_requires_dense,
    refinalize_fused_state_after_apply,
)
from ._fusion_layout import FusionKernelSpec
from ._numerics import cpu_matmul_preserve_dtype, matmul_fp32_reduce
from .torch_aten_kernel import TorchAtenLinear
from .torch_cpu_avx512 import (
    _avx512_launch_bias,
    _avx512_unpack_rows_per_tile,
    _fake_gemm_int4_qzero_group_scaled,
    unpack_hf_int4,
)


log = setup_logger()


class TorchCpuAvx512AwqLinear(AwqDecodeRangeMixin, AWQuantLinear):
    """AWQ W4A16 adapter for the shared AVX512-BF16 int4 GEMM."""
    FUSION_LAYOUT = FusionKernelSpec("cpu_avx512", transform_accepts_dtype=False, fields=('_cpu_transformed', 'linear_mode'))


    # Only transformed checkpoint operands need a snapshot for reload or save.
    _FUSED_TRAIN_STATE_NAMES = ("qweight", "qzeros", "scales")
    # ``pack_awq_int4`` is a pure nibble permutation whose inverse is
    # ``rebuild_avx512_awq_qweight`` (pure Torch), so the checkpoint ``qweight``
    # is rebuilt on save instead of kept resident (#5013).
    _FUSED_TRAIN_STATE_REBUILD = "avx512_awq"
    # Training mode uses the dequantized matmul fallback in forward().
    # Shared with the BF16-only AVX512-BF16 GPTQ kernel. FP16 AWQ checkpoints
    # use the native ATen FP16 int4pack backend.


    QUANT_TYPE = "torch_cpu_avx512_awq"
    PACK_ARGS = ()  # its QUANT_TYPE never routed pack_module to pack()

    # Measured on an x86-64 AVX512-BF16 host, torch 2.16.0.dev20261021+cpu:
    # eager=True, graph_breaks=0, dynamo/aot_eager/inductor all reach it. The
    # `_cpu_transform_lock` RLock around the one-time layout rewrite is skipped
    # while tracing. CPU-only, so no CUDA-graph capture applies.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_TORCH_CPU_AVX512,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 120},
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

    gemm_int4_qzero_group_scaled_cpu_kernel = None
    pack_awq_int4_kernel = None
    _fused_op_handles_bias = True

    def __init__(
        self,
        bits: int,
        group_size: int,
        sym: bool,
        desc_act: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter=None,
        register_buffers: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("backend", BACKEND.AWQ_TORCH_CPU_AVX512)
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs,
        )
        self._cpu_transformed = False
        self.linear_mode = None
        self._refresh_decode_range_fits()

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        if not has_avx512_bf16():
            cls.gemm_int4_qzero_group_scaled_cpu_kernel = None
            cls.pack_awq_int4_kernel = None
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
            cls.pack_awq_int4_kernel = extension_op("int4_qzero_group_scaled_cpu", "pack_awq_int4")
        except Exception as exc:
            cls.gemm_int4_qzero_group_scaled_cpu_kernel = None
            cls.pack_awq_int4_kernel = None
            return False, exc
        return True, None

    def _cpu_fused_available(self) -> bool:
        if self.gemm_int4_qzero_group_scaled_cpu_kernel is not None:
            return True
        ok, _ = type(self).cached_validate_once()
        return ok

    def _fused_input_dtype(self, x: torch.Tensor) -> bool:
        return x.dtype == torch.bfloat16

    def _prepare_cpu_inference_layout(self, dtype) -> bool:
        """Install the AVX512 AWQ runtime layout outside a traced graph (#5515).

        This kernel's eager branch uses a device-only ``transform()`` and a
        string ``linear_mode``, so it cannot share the generic sequence.
        """

        if self.linear_mode is not None or self.training:
            return False
        if dtype != torch.bfloat16 or not self._cpu_fused_available():
            return False
        qweight = getattr(self, "qweight", None)
        if not isinstance(qweight, torch.Tensor) or qweight.device.type != "cpu":
            return False
        with self._cpu_transform_lock:
            if self.linear_mode is not None or self.training:
                return False
            capture_fused_train_state(self)
            self.transform("cpu")
            self.linear_mode = "inference"
        return True

    def _prepare_fused_inference_layout(self, x: torch.Tensor) -> bool:
        """Install the AVX512 AWQ inference layout once under ``_cpu_transform_lock``."""
        if x.device.type != "cpu" or not self._fused_input_dtype(x):
            return False
        return self._prepare_cpu_inference_layout(x.dtype)

    def post_init(self):
        # The decode range is read by a compiled graph as a Python constant, so
        # it must be computed before the first traced forward.
        self._refresh_decode_range_fits()
        super().post_init()

    def train(self, mode: bool = True):
        # forward() caches the fused-vs-dequantized dispatch decision. Reset it
        # on mode changes so an eval forward cannot pin later training forwards
        # to the no-grad fused kernel.
        if mode != self.training:
            self.linear_mode = None
        return super().train(mode=mode)

    def transform_cpu(self):
        if self._cpu_transformed:
            return
        if getattr(self, "_fused_train_state", None) is None:
            # A direct ``transform_cpu`` (outside ``forward``) still needs the
            # checkpoint snapshot so a later ``meta``/``to_empty`` move can
            # restore the checkpoint layout instead of the runtime one.
            capture_fused_train_state(self)

        self._dequant_scales_dtype = self.scales.dtype
        if self.pack_awq_int4_kernel is None:
            ok, err = type(self).cached_validate_once()
            if not ok:
                raise RuntimeError(str(err))

        # Keep the checkpoint scales in FP32. The shared AVX512 kernel uses
        # BF16 activations and weights with FP32 accumulation; rounding scales
        # to BF16 first would consume most of the inference error budget.
        # ``to`` returns the same tensor when the dtype already matches, which
        # would leave the operand as a view of the checkpoint mapping (#4785).
        scales = self.scales.to(torch.float32)
        if scales.data_ptr() == self.scales.data_ptr():
            scales = detach_cpu_operand(scales)
        self.scales = scales.contiguous()
        self.bias = detach_cpu_operand(self.bias)
        self.qweight, self.qzeros = self.pack_awq_int4_kernel(
            self.qweight,
            self.qzeros,
            self.out_features,
            self.in_features,
        )
        # ``g_idx`` still aliases the checkpoint mapping and would pin the whole
        # shard even though ``qweight``/``qzeros`` are now private (#4785).
        self.g_idx = detach_cpu_operand(getattr(self, "g_idx", None))
        self._cpu_transformed = True
        # ``qweight`` now holds the extension's packed nibbles: drop the
        # checkpoint clone if the pure-Torch inverse reproduces exactly the
        # bytes captured before the pack (#5013).
        finalize_fused_train_state(self)

    def _apply(self, fn, recurse: bool = True):
        """Re-finalize the checkpoint layout after a device move.

        ``transform_cpu`` packs the weight for this device and keeps
        ``scales`` in FP32 for the AVX512 kernel. A device move
        (including ``meta``) invalidates the packed layout, so the checkpoint
        snapshot is restored and the next forward re-transforms. Weight dtypes
        are frozen after the first forward (contracts/kernel/forward-dtype.md),
        so no dtype-move handling is needed.
        """

        if not getattr(self, "_cpu_transformed", False):
            return super()._apply(fn, recurse=recurse)
        previous_device = self.scales.device if isinstance(getattr(self, "scales", None), torch.Tensor) else None
        result = super()._apply(fn, recurse=recurse)
        refinalize_fused_state_after_apply(self, previous_device)
        self._refresh_decode_range_fits()
        return result

    def clear_weight_cache(self) -> None:
        """Restore the FP32 kernel ABI after a load or explicit cache clear.

        ``_apply`` above preserves the operands exactly, but a checkpoint load
        may still install narrower ``scales``.
        The packed codes are already in the kernel layout, so only the affine
        dtype needs re-establishing. The checkpoint snapshot is not restored
        here; only an explicit checkpoint load, export, or training resume does
        that.
        """

        self._refresh_decode_range_fits()
        if not getattr(self, "_cpu_transformed", False):
            return
        if self.scales.dtype != torch.float32:
            self.scales = self.scales.to(torch.float32).contiguous()

    def transform(self, device):
        if device == "cpu":
            self.transform_cpu()
        else:
            raise NotImplementedError(
                "TorchCpuAvx512AwqLinear only supports fused transforms on CPU devices."
            )

    def dequantize_weight(self, num_itr: int = 1, dtype: torch.dtype | None = None):
        if not self._cpu_transformed:
            # ``dequantize_gemm`` multiplies the integer codes by the scales,
            # so a half-precision decode can overflow before the result is
            # widened. Convert the temporary scales first; the checkpoint
            # buffer keeps its loaded dtype.
            scales = self.scales
            if dtype is not None and scales.dtype != dtype:
                scales = scales.to(dtype=dtype)
            weight = dequantize_gemm(
                qweight=self.qweight,
                qzeros=self.qzeros,
                scales=scales,
                bits=self.bits,
                group_size=self.group_size,
            )
            return weight if dtype is None else weight.to(dtype=dtype)
        if num_itr != 1:
            raise NotImplementedError(
                f"{self.__class__.__name__}.dequantize_weight only supports num_itr=1"
            )

        in_features = self.in_features
        out_features = self.out_features
        group_size = max(int(self.group_size), 1)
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
        # Decode one bounded row tile at a time, broadcasting the group's zero
        # row and scale row instead of expanding both to full-weight planes.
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
                zero_row = self.qzeros[group].float()
                scale_row = self.scales[group].float()
                tile = torch.empty(
                    (tile_stop - tile_start, out_features),
                    dtype=torch.float32,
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
                if out_dtype != torch.float32:
                    tile = tile.to(out_dtype)
                if track_grad:
                    weight[tile_start:tile_stop] = tile
                else:
                    weight[tile_start:tile_stop].copy_(tile)
            if tiled_unpack:
                del chunk_codes
        return weight

    def _checkpoint_scale_dtype(self):
        """The checkpoint scale width, not the FP32 runtime layout's.

        ``transform_cpu`` widens ``self.scales`` in place for the fused kernel,
        so the live buffer always reads FP32 after the first forward.
        """

        recorded = getattr(self, "_dequant_scales_dtype", None)
        return recorded if recorded is not None else super()._checkpoint_scale_dtype()

    def awq_weight_dequantize(self, device, dtype):
        # The dense fallback's natural decode dtype is the checkpoint scale
        # dtype (or the transformed layout's recorded width). Widen only when
        # that dtype cannot hold the decoded weight, then cast to the activation
        # dtype as before.
        natural = self._dequant_scales_dtype if self._cpu_transformed else self.scales.dtype
        decode_dtype = self._decode_dtype_for_activation(natural)
        if decode_dtype == natural:
            weight = self.dequantize_weight()
        else:
            weight = self.dequantize_weight(dtype=decode_dtype)
        return weight.to(device=device, dtype=dtype)

    @torch.no_grad()
    def _fused_op_forward(self, x):
        if not x.is_contiguous():
            x = x.contiguous()
        if x.device.type != "cpu":
            raise NotImplementedError

        if not self._fused_input_dtype(x):
            raise RuntimeError(
                f"{self.__class__.__name__} requires bfloat16 activations, got {x.dtype}."
            )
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

    def _dense_weight_for_activation(self, x: torch.Tensor) -> torch.Tensor:
        """Dense weight for a call that cannot use the fused op.

        ``awq_weight_dequantize`` decodes the live runtime layout when the
        module is transformed and the checkpoint layout otherwise, without
        restoring or rewriting either (#5509).
        """
        return self.awq_weight_dequantize(device=x.device, dtype=x.dtype)

    def forward(self, x: torch.Tensor):
        empty_out = empty_fused_linear_output(self, x)
        if empty_out is not None:
            return empty_out

        out_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1])
        grad_needs_dense = fused_autograd_requires_dense(self, x_flat)
        dense_override = False
        dense_weight = None
        if dynamo_is_compiling():
            # ``_cpu_transform_lock`` is an ``RLock``: dynamo cannot enter it (a
            # hard graph break), and the one-time ``transform()`` rewrites the
            # packed ``qweight``/``qzeros`` buffers in place, which a traced
            # graph must not do. The transform runs on the first eager forward
            # and in ``optimize()``'s warmup, so the graph only reads the
            # resolved ``linear_mode``.
            # A grad call must not take the fused op; decode instead (#5369, #5569).
            dense_override = fused_autograd_needs_dense(self, x_flat)
            if (
                self.linear_mode is None
                and not self.training
                and not grad_needs_dense
                and self._cpu_fused_available()
                and x_flat.device.type == "cpu"
                and self._fused_input_dtype(x_flat)
            ):
                # A cold trace must not bake in the dense branch: install the
                # runtime layout here and retrace into the fused path (#5515).
                ensure_cpu_inference_layout(self, x_flat.dtype)
            linear_mode = self.linear_mode
        else:
            with self._cpu_transform_lock:
                force_dense = fused_autograd_needs_dense(self, x_flat)
                if force_dense:
                    # The fused op has no backward, so this call needs a dense
                    # weight. Decode the live runtime layout instead of
                    # restoring the checkpoint layout: the restore rewrites the
                    # packed buffers a concurrent no-grad forward is reading,
                    # so alternating grad/no-grad calls raced (#5509).
                    dense_override = True
                    dense_weight = self._dense_weight_for_activation(x_flat)
                elif (
                    self.linear_mode is None
                    and not self.training
                    and grad_needs_dense
                ):
                    # A concurrent first no-grad forward may install the runtime
                    # layout while this call decodes the checkpoint layout.
                    # Snapshot the weight under the lock so that transform
                    # cannot swap the buffers mid-read (#5509).
                    dense_weight = self._dense_weight_for_activation(x_flat)
                if not force_dense:
                    if self.linear_mode is None and not grad_needs_dense:
                        self._prepare_fused_inference_layout(x_flat)
                    if self.linear_mode is None and self.training:
                        # Only a training-mode forward pins the dense path until
                        # `eval()` clears the latch. An eval-mode grad forward takes
                        # the dense path for this call only: latching here made every
                        # later no-grad forward dequantize the weight (#5392).
                        self.linear_mode = "train"
            linear_mode = self.linear_mode

        if linear_mode == "inference" and not dense_override:
            if not self._fused_input_dtype(x_flat):
                raise RuntimeError(
                    f"{self.__class__.__name__} was transformed for bfloat16 "
                    f"but received {x_flat.dtype} activations."
                )
            out = self._fused_op_forward(x_flat).reshape(out_shape)
        else:
            if dense_weight is None:
                dense_weight = self._dense_weight_for_activation(x_flat)
            weight = dense_weight
            if self.bias is not None:
                # transform_cpu() keeps the fused kernel's bias in FP32. Keep
                # the product and the bias in FP32 so a cancelling bias is
                # applied before the single output cast.
                out = matmul_fp32_reduce(x_flat, weight, self.bias).reshape(out_shape)
            else:
                out = cpu_matmul_preserve_dtype(x_flat, weight).reshape(out_shape)
        return finish_adapter(x, out, self.adapter)


__all__ = ["TorchCpuAvx512AwqLinear"]
