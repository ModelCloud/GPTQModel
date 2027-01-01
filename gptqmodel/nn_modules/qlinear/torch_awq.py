# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq

from typing import Optional

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.awq import _AWQ_AFFINE_TILE_ELEMENTS, awq_affine_codes
from gptqmodel_torch.projection_bias import ProjectionBias

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.awq.utils.packing_utils import (
    dequantize_gemm,
    pack_awq,
    source_weight_out_in,
)
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from . import AWQuantLinear
from ._adapter_output import adapter_base_dtype, finish_adapter
from ._awq_decode import AwqDecodeRangeMixin
from ._checkpoint_layout import awq_gemm_tensor_rules
from ._compile_support import COMPILE_LEVEL
from ._numerics import autocast_active, linear_wide_bias, matmul_fp32_reduce, rocm_wide_prefill_input
from ._pack_validation import validate_pack_tensor
from ._runtime_cache import carry_decode_ranges, tensor_cache_key


log = setup_logger()

# The portable AWQ forward reconstructs one weight tile at a time for large
# layers. Keep the per-call tile bounded in the same way for both the
# reconstructed weight and the wide reduction's temporary product.
_AWQ_TORCH_TILE_THRESHOLD_BYTES = 32 * 1024 * 1024
_AWQ_TORCH_TILE_BUDGET_BYTES = 64 * 1024 * 1024
_AWQ_TORCH_TILE_MAX_ROWS = 2048
_AWQ_TORCH_SMALL_ROW_MAX = 64
_AWQ_TORCH_TILE_MAX_COLUMNS = 4096
_AWQ_TORCH_SMALL_ROW_TILE_MAX_COLUMNS = 8192
_AWQ_TORCH_TILE_MIN_OUT_FEATURES = 8192

_AWQ_TORCH_DTYPE_BYTES = {
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
}


def _awq_torch_tile_columns(
    in_features: int,
    out_features: int,
    *,
    rows: int,
    decode_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    bias_dtype: Optional[torch.dtype],
) -> int:
    """Return the output-column width for a bounded AWQ Torch forward.

    The full path stays in use unless the layer is wide enough to benefit,
    its packed layout can be sliced at a word boundary, the batch is not in
    the large-prefill range where tiling measured slower, and gradients are
    inactive. The returned width is a multiple of the INT4 pack factor.
    """

    if out_features <= _AWQ_TORCH_TILE_MIN_OUT_FEATURES:
        return out_features
    if out_features % 8 != 0 or in_features <= 0 or rows <= 0:
        return out_features
    if rows > _AWQ_TORCH_TILE_MAX_ROWS:
        return out_features

    # A wide bias or decode dtype may promote the reconstructed tile again
    # inside the reduction epilogue. Budget for the widest operand that can
    # be materialized for the tile.
    dtypes = [decode_dtype, compute_dtype]
    if bias_dtype is not None:
        dtypes.append(bias_dtype)
    itemsize = max(_AWQ_TORCH_DTYPE_BYTES.get(dtype, 4) for dtype in dtypes)
    full_bytes = in_features * out_features * itemsize
    if full_bytes <= _AWQ_TORCH_TILE_THRESHOLD_BYTES:
        return out_features

    max_columns = (
        _AWQ_TORCH_SMALL_ROW_TILE_MAX_COLUMNS
        if rows <= _AWQ_TORCH_SMALL_ROW_MAX
        else _AWQ_TORCH_TILE_MAX_COLUMNS
    )
    bytes_per_column = in_features * itemsize
    columns = min(
        max_columns,
        _AWQ_TORCH_TILE_BUDGET_BYTES // max(bytes_per_column, 1),
        out_features,
    )
    columns = max(8, (columns // 8) * 8)
    return out_features if columns >= out_features else columns


class AwqTorchLinear(AwqDecodeRangeMixin, AWQuantLinear):
    # Measured, not assumed: the reporter of #4669 saw a static-cache
    # `generate()` improve from 1.36 s to 0.76 s on Llama-3.2-1B (4090), and
    # this host's tiny Llama fixture measured parity (0.167 s dynamic vs
    # 0.155 s static steady state). The eager dequantize path is slow enough
    # that compiling it is not a pessimization, unlike the custom-op kernels.
    # Measured on NVIDIA GB10 (sm_121), torch 2.11.0+cu130: dynamo, aot_eager,
    # inductor and reduce-overhead all pass. Eager CUDA-graph capture used to
    # fail because dequantize_gemm built its shift table with a host-to-device
    # copy; #5094 keeps that table out of the global cache during capture, and
    # the eager forward now captures and replays on RTX 4090 (sm_89), torch
    # 2.15.0+cu132 (tests/test_awq_shift_capture_5094.py).
    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all reach it. CUDA-graph capture is CUDA-only,
    # so the CPU forward's ceiling is INDUCTOR.

    # `post_init` only refreshes derived decode metadata; the persistent packed
    # tensors stay exactly as loaded, so the offload hook may keep them in an offload
    # map while the layer is materialized for `post_init`.


    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.CPU_OFFLOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_TORCH,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 10},
        bits=(2, 3, 4, 5, 6, 7, 8),
        group_sizes=(-1, 16, 32, 64, 128),
        desc_act=(True, False),
        sym=(True, False),
        compile_level=COMPILE_LEVEL.CUDAGRAPH,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        in_features_divisible_by=(1,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
    )

    QUANT_TYPE = "awq_torch"
    # The bias is added after a wide reduction (`matmul_fp32_reduce`), so it
    # keeps its checkpoint dtype like the scales.
    MODEL_DTYPE_BUFFERS = ()

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        return awq_gemm_tensor_rules(module_config)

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
        adapter: Adapter = None,
        register_buffers: bool = False,
        **kwargs,
    ):
        self.compute_dtype = kwargs.get("dtype") or torch.float16
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.AWQ_TORCH),
            adapter=adapter,
            register_buffers=register_buffers,
            **kwargs,
        )
        if register_buffers:
            if self.scales is not None and self.scales.dtype != self.compute_dtype:
                self.scales = self.scales.to(dtype=self.compute_dtype)
            if self.bias is not None and self.bias.dtype != self.compute_dtype:
                self.bias = self.bias.to(dtype=self.compute_dtype)
        self._init_runtime_state(self)

    @classmethod
    def _init_runtime_state(cls, module) -> None:
        """Install the per-instance state ``__init__`` normally builds.

        ``_switch_quant_linear_class`` assigns ``__class__`` without running
        ``__init__``, so a module reinterpreted from another packed layout
        (AWQ Marlin) must install every attribute its decode path reads.
        """

        module.compute_dtype = getattr(module, "compute_dtype", None) or torch.float16
        module._cpu_packed_qweight = None
        module._cpu_packed_qzeros = None
        module._cpu_packed_scales = None
        module._cpu_packed_bias = None
        module._cpu_packed_key = None
        module._cpu_packed_warning_logged = False
        module._decode_range_key = None
        module._decode_range_fits = True
        module._decode_range_fits_by_dtype = {}
        module._decode_exact_key = None
        module._decode_exact_fits = True
        module._decode_exact_fits_by_dtype = {}
        module._decode_exact_fits_by_dtype_key = None

    _direct_cpu_product = False

    def post_init(self):
        # `scales` and `bias` keep the precision they were loaded with. The
        # activation dtype is applied to temporary operands inside `forward`,
        # never written back to the stored buffers.
        self.clear_weight_cache()
        super().post_init()
        # Only a resolved source projection can opt into direct CPU mm.
        # Converted shells and subclasses retain the generic epilogue.
        self._direct_cpu_product = (
            type(self) is AwqTorchLinear
            and getattr(self, "projection_bias", None) is ProjectionBias.FORBIDDEN
            and self.adapter is None
        )

    def train(self, mode: bool = True):
        # A training transition never touches the scales; keep their range
        # answers instead of re-reducing them (#6605).
        with carry_decode_ranges(self, self._decode_range_snapshot()):
            self.clear_weight_cache()
        return super().train(mode=mode)

    def _apply(self, fn, recurse: bool = True):
        # A device move or same-dtype ``to()`` copies the scale values exactly,
        # so the range answers carry over instead of re-reducing the scales on
        # every ``Module.to`` (an offloaded layer moves twice per forward) (#6605).
        with carry_decode_ranges(self, self._decode_range_snapshot()):
            return super()._apply(fn, recurse=recurse)

    def clear_weight_cache(self) -> None:
        self._cpu_packed_qweight = None
        self._cpu_packed_qzeros = None
        self._cpu_packed_scales = None
        self._cpu_packed_bias = None
        self._cpu_packed_key = None
        self._cpu_packed_warning_logged = False
        self._decode_range_key = None
        self._decode_range_fits = True
        self._refresh_decode_range_fits()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, bits={self.bits}, group_size={self.group_size}"
        )

    def pack(self, linear: torch.nn.Module, scales: torch.Tensor, zeros: torch.Tensor, g_idx: torch.Tensor = None):
        del g_idx
        assert scales is not None and zeros is not None

        weight = source_weight_out_in(linear)
        n, k = weight.shape
        shape = (n, (k + self.group_size - 1) // self.group_size)
        for field, value in (("scales", scales), ("zeros", zeros)):
            validate_pack_tensor(value, context="Torch AWQ", field=field, shape=shape, dtype=None)

        def pack_rows(rows: slice):
            codes = awq_affine_codes(
                weight[rows], scales[rows], zeros[rows], self.group_size, (1 << self.bits) - 1,
            )
            return pack_awq(codes.t(), zeros[rows].t().to(torch.int32), self.bits)

        # Every 32 output rows end on a word boundary for all supported
        # widths. Only the last tile can require bit-stream padding.
        tile_rows = 32 * max(1, _AWQ_AFFINE_TILE_ELEMENTS // max(32 * k, 1))
        if n <= tile_rows:
            qweight, qzeros = pack_rows(slice(None))
        else:
            words = (n * self.bits + 31) // 32
            qweight = weight.new_empty((k, words), dtype=torch.int32)
            qzeros = zeros.new_empty((shape[1], words), dtype=torch.int32)
            for start in range(0, n, tile_rows):
                stop = min(n, start + tile_rows)
                packed, packed_zeros = pack_rows(slice(start, stop))
                columns = slice(start * self.bits // 32, (stop * self.bits + 31) // 32)
                qweight[:, columns].copy_(packed)
                qzeros[:, columns].copy_(packed_zeros)
                del packed, packed_zeros

        # Torch AWQ converts scales for each forward, so packing need not
        # narrow a source scale before writing the checkpoint.
        self.register_buffer("scales", scales.t().contiguous().clone())
        if linear.bias is not None:
            # The bias is added after a wide reduction, so keep the source
            # precision even when AWQ scales are stored in half precision.
            self.register_buffer("bias", linear.bias.clone())
        else:
            self.bias = None

        self.register_buffer("qweight", qweight)
        self.register_buffer("qzeros", qzeros)

    def _scales_for_compute(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return the stored scales converted for this computation only.

        ``self.scales`` keeps the checkpoint dtype so a re-saved checkpoint
        recovers the original scale bit-exactly. The activation dtype is locked
        for the run (contracts/kernel/forward-dtype.md).
        """
        scales = self.scales
        if scales.device != device or scales.dtype != dtype or not scales.is_contiguous():
            scales = scales.to(device=device, dtype=dtype).contiguous()
        return scales

    def _bias_for_compute(self, *, device: torch.device) -> torch.Tensor | None:
        """Return the bias on ``device`` without narrowing its stored dtype.

        ``matmul_fp32_reduce`` adds a bias that is wider than the activation
        dtype after a wide reduction, so the checkpoint value is never rounded
        (or overflowed) before it cancels the product.
        """
        bias = self.bias
        if bias is None:
            return None
        if bias.device != device or not bias.is_contiguous():
            bias = bias.to(device=device).contiguous()
        return bias

    def _dequantize_weight_for_inference(
        self,
        x_flat: torch.Tensor,
        *,
        dtype: torch.dtype,
        qweight: Optional[torch.Tensor] = None,
        qzeros: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        col_start: Optional[int] = None,
        col_stop: Optional[int] = None,
    ) -> torch.Tensor:
        # `dequantize_gemm` multiplies the integer codes by the scales, so the
        # weight follows the temporary scale dtype. The Torch AWQ forward uses
        # a half compute dtype, while Paro's dense fallback can use FP32.
        # Keep FP32 scales in FP32 there: a half intermediate could underflow
        # or overflow before the finished weight is widened again.
        if scales is None:
            scales = self._scales_for_compute(device=x_flat.device, dtype=dtype)
        if col_start is not None or col_stop is not None:
            start = 0 if col_start is None else col_start
            stop = self.out_features if col_stop is None else col_stop
            if self.bits != 4 or start % 8 != 0 or stop % 8 != 0:
                raise ValueError("AWQ Torch weight tiles require 4-bit word-aligned columns")
            word_start, word_stop = start // 8, stop // 8
            qweight = (
                self.qweight if qweight is None else qweight
            )[:, word_start:word_stop]
            qzeros = (
                self.qzeros if qzeros is None else qzeros
            )[:, word_start:word_stop]
            scales = scales[:, start:stop]
        weight = dequantize_gemm(
            qweight=self.qweight if qweight is None else qweight,
            qzeros=self.qzeros if qzeros is None else qzeros,
            scales=scales,
            bits=self.bits,
            group_size=self.group_size,
        )
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise AssertionError(
                f"weight {weight.dtype} is not float16, bfloat16, float32, or float64"
            )
        if weight.dtype != dtype or weight.device != x_flat.device or not weight.is_contiguous():
            weight = weight.to(device=x_flat.device, dtype=dtype).contiguous()
        return weight

    def _tile_columns_for(
        self,
        x_flat: torch.Tensor,
        *,
        decode_dtype: torch.dtype,
        bias: Optional[torch.Tensor],
    ) -> int:
        if self.bits != 4:
            return self.out_features
        if torch.is_grad_enabled() and (
            x_flat.requires_grad
            or self.scales.requires_grad
            or (bias is not None and bias.requires_grad)
        ):
            return self.out_features
        return _awq_torch_tile_columns(
            self.in_features,
            self.out_features,
            rows=x_flat.shape[0],
            decode_dtype=decode_dtype,
            compute_dtype=x_flat.dtype,
            bias_dtype=None if bias is None else bias.dtype,
        )

    def _forward_tiled(
        self,
        x_flat: torch.Tensor,
        *,
        decode_dtype: torch.dtype,
        bias: Optional[torch.Tensor],
        tile_columns: int,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run the dense product one output-column tile at a time."""

        compute_dtype = x_flat.dtype
        scales = self._scales_for_compute(device=x_flat.device, dtype=decode_dtype)
        half_compute = compute_dtype in (torch.float16, torch.bfloat16)
        wide_autocast_bias = (
            bias is not None and half_compute and autocast_active(x_flat.device.type)
        )
        output = torch.empty(
            (x_flat.shape[0], self.out_features),
            dtype=output_dtype,
            device=x_flat.device,
        )
        for start in range(0, self.out_features, tile_columns):
            stop = min(start + tile_columns, self.out_features)
            weight = self._dequantize_weight_for_inference(
                x_flat,
                dtype=decode_dtype,
                scales=scales,
                col_start=start,
                col_stop=stop,
            )
            tile_bias = None if bias is None else bias[start:stop]
            if (
                half_compute
                and weight.dtype == compute_dtype
                and not wide_autocast_bias
            ):
                tile = matmul_fp32_reduce(
                    x_flat, weight, bias=tile_bias, out_dtype=output_dtype
                )
            else:
                tile = linear_wide_bias(
                    x_flat, weight.t(), tile_bias, out_dtype=output_dtype
                )
            output[:, start:stop].copy_(tile)
            del weight, tile
        return output

    def _cpu_avx512_shape_supported(self) -> bool:
        """Whether the packed shape fits the AVX512 int4 GEMM."""
        return (
            self.bits == 4
            and self.group_size > 0
            and self.group_size <= 512
            and self.in_features % 2 == 0
            and self.in_features % self.group_size == 0
            and self.out_features % 32 == 0
        )

    def _cpu_avx512_eligible(self, x_flat: torch.Tensor) -> bool:
        return (
            x_flat.device.type == "cpu"
            and not self.training
            and not x_flat.requires_grad
            and x_flat.shape[-1] == self.in_features
            and x_flat.dtype == torch.bfloat16
            and self._cpu_avx512_shape_supported()
        )

    def _ensure_cpu_packed(self) -> bool:
        key = (
            tensor_cache_key(self.qweight),
            tensor_cache_key(self.qzeros),
            tensor_cache_key(self.scales),
            tensor_cache_key(self.bias) if self.bias is not None else None,
            self.bits,
            self.group_size,
            self.out_features,
            self.in_features,
        )
        if self._cpu_packed_key == key and self._cpu_packed_qweight is not None:
            return True

        from .torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear

        ok, _ = TorchCpuAvx512AwqLinear.cached_validate_once()
        packer = TorchCpuAvx512AwqLinear.pack_awq_int4_kernel
        if not ok or packer is None:
            return False

        try:
            packed_qweight, packed_qzeros = packer(
                self.qweight.contiguous(),
                self.qzeros.contiguous(),
                self.out_features,
                self.in_features,
            )
        except Exception as exc:
            if not self._cpu_packed_warning_logged:
                log.warning(
                    "AWQ CPU AVX512 packing unavailable for `%s`; using dense fallback: %s",
                    self.name,
                    exc,
                )
                self._cpu_packed_warning_logged = True
            return False

        self._cpu_packed_qweight = packed_qweight
        self._cpu_packed_qzeros = packed_qzeros
        self._cpu_packed_scales = self.scales.to(dtype=torch.float32).contiguous()
        self._cpu_packed_bias = (
            self.bias.to(dtype=torch.float32).contiguous()
            if self.bias is not None
            else None
        )
        self._cpu_packed_key = key
        return True

    def _forward_cpu_avx512(
        self,
        x_flat: torch.Tensor,
        *,
        enabled: bool = True,
    ) -> torch.Tensor | None:
        if not enabled or not self._cpu_avx512_eligible(x_flat) or not self._ensure_cpu_packed():
            return None

        from .torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear

        gemm = TorchCpuAvx512AwqLinear.gemm_int4_qzero_group_scaled_cpu_kernel
        if gemm is None:
            return None

        original_dtype = x_flat.dtype
        kernel_input = x_flat
        if not kernel_input.is_contiguous():
            kernel_input = kernel_input.contiguous()

        output = gemm(
            kernel_input,
            self._cpu_packed_qweight,
            self._cpu_packed_qzeros,
            self._cpu_packed_scales,
            self.group_size,
            self._cpu_packed_bias,
        )
        if output.dtype != original_dtype:
            output = output.to(dtype=original_dtype)
        return output

    def forward(self, x: torch.Tensor):
        # An empty batch has no values to compute, so the shared helper skips
        # decoding the dense weight (#10260), validates the feature width before
        # any decode, and keeps trainable operands and the adapter connected.
        out = self.empty_linear_output(
            x, operands=(getattr(self, "scales", None), getattr(self, "bias", None))
        )
        if out is not None:
            return out

        input_dtype = x.dtype
        compute_dtype = (
            input_dtype
            if input_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            else torch.float16
        )
        original_shape = x.shape[:-1] + (self.out_features,)
        device = x.device
        x_flat = x.reshape(-1, x.shape[-1])
        if x_flat.dtype != compute_dtype or x_flat.device != device:
            x_flat = x_flat.to(device=device, dtype=compute_dtype)
        elif not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()

        # This is the portable/reference AWQ implementation.  Its arithmetic
        # must remain the dense dequantize + matmul oracle; the BF16-only
        # AVX512 path is selected explicitly through TorchCpuAvx512AwqLinear.
        # Subclasses such as Paro use the shared dequantize helper.
        # The decode dtype follows the stored checkpoint range, not only the
        # activation dtype: narrowing an overflowing or underflowing weight
        # first produces `inf`/`0`, which no later FP32 reduction recovers.
        decode_dtype = self._decode_dtype_for_activation(compute_dtype)
        bias = self._bias_for_compute(device=device)
        base_dtype = adapter_base_dtype(x_flat, bias, self.adapter)
        if self.adapter is not None:
            # An FP64 decode can leave a residual that FP32 would round away.
            base_dtype = torch.promote_types(base_dtype, decode_dtype)
        tile_columns = self._tile_columns_for(
            x_flat, decode_dtype=decode_dtype, bias=bias
        )
        if tile_columns < self.out_features:
            output = self._forward_tiled(
                x_flat,
                decode_dtype=decode_dtype,
                bias=bias,
                tile_columns=tile_columns,
                output_dtype=base_dtype,
            )
        else:
            weight = self._dequantize_weight_for_inference(
                x_flat, dtype=decode_dtype
            )
            # An ambient autocast context disables the fused ``addmm`` epilogue
            # inside ``matmul_fp32_reduce``, because autocast would narrow its
            # operands. What remains is a plain matmul, which rounds the product
            # before the stored bias cancels it: an exact 1 comes back as 0. The
            # wide epilogue disables autocast for this call only and restores the
            # caller's context (#5753).
            half_compute = compute_dtype in (torch.float16, torch.bfloat16)
            wide_autocast_bias = (
                bias is not None and half_compute and autocast_active(device.type)
            )
            if (
                self._direct_cpu_product and bias is None and device.type == "cpu"
                and half_compute and compute_dtype == weight.dtype
                and base_dtype == compute_dtype
                and not autocast_active("cpu")
            ):
                # CPU half and BF16 use the same product as matmul_fp32_reduce.
                # Skip its device and bias dispatch for this resolved projection.
                output = torch.matmul(x_flat, weight)
            elif half_compute and weight.dtype == compute_dtype and not wide_autocast_bias:
                matmul_input = x_flat
                if base_dtype == torch.float32:
                    matmul_input = rocm_wide_prefill_input(x_flat, weight)
                output = matmul_fp32_reduce(
                    matmul_input, weight, bias=bias, out_dtype=base_dtype
                )
            else:
                # Reduce in FP32 or FP64 with the stored bias before rounding to
                # the activation dtype. The reconstructed weight stays call-local.
                output = linear_wide_bias(
                    x_flat, weight.t(), bias, out_dtype=base_dtype
                )

        output = finish_adapter(x_flat, output, self.adapter, output_dtype=input_dtype)
        output = output.reshape(original_shape)

        return output

__all__ = ["AwqTorchLinear"]
