# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from typing import Optional, Union

import torch
from torch import nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.awq import AWQ_ORDER, AWQ_REVERSE_ORDER, awq_affine_codes

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization import FORMAT, METHOD
from ...quantization.awq.utils.packing_utils import (
    _unpack_columnwise,
    source_weight_out_in,
)
from ...utils.backend import BACKEND
from ...utils.host import to_cpu
from ...utils.packing_math import scale_to_storage_dtype
from ._compile_support import COMPILE_LEVEL
from .bitblas import (
    BITBLAS_AWQ_CODE_TILE_BYTES,
    BITBLAS_OPTIMIZE_FEATURES,
    BITBLAS_PACK_CHUNK_BYTES,
    BITBLAS_PROPAGATE_WEIGHTS,
    BITBLAS_REPACK_CHUNK_BYTES,
    BITBLAS_UNPACK_CHUNK_BYTES,
    BitblasBaseQuantLinear,
    BitblasQuantizationConfig,
    _pack_bitblas_codes,
)


def _awq_reverse_shifts(device: torch.device, bits: int) -> torch.Tensor:
    return torch.tensor(
        [bits * lane for lane in AWQ_REVERSE_ORDER],
        dtype=torch.int32,
        device=device,
    )


def _awq_affine_codes_tiled(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
    bits: int,
    *,
    compress: bool,
) -> torch.Tensor:
    """Compute AWQ affine codes one bounded output-row tile at a time.

    ``awq_affine_codes`` promotes its rounded quotient to FP32, so evaluating
    the full weight at once materializes a full-layer FP32 plane beside the
    INT8 codes.  Row tiles keep the arithmetic identical while bounding that
    transient plane to ``BITBLAS_AWQ_CODE_TILE_BYTES``.
    """
    rows, cols = weight.shape
    max_code = (1 << bits) - 1
    # Native transforms need every code. Otherwise retain only packed bytes.
    width = cols // (8 // bits) if compress else cols
    codes = torch.empty((rows, width), dtype=torch.int8, device=weight.device)
    if rows == 0 or cols == 0:
        return codes

    tile_rows = max(1, BITBLAS_AWQ_CODE_TILE_BYTES // max(1, 4 * cols))
    for start in range(0, rows, tile_rows):
        stop = min(rows, start + tile_rows)
        chunk = awq_affine_codes(
            weight[start:stop],
            scales[start:stop],
            zeros[start:stop],
            group_size,
            max_code,
        )
        if compress:
            chunk = _pack_bitblas_codes(chunk, bits)
        codes[start:stop].copy_(chunk)
        del chunk
    return codes


def _unpack_awq_codes_chunked(
    qtensor: torch.Tensor,
    bits: int,
    *,
    transpose: bool,
    shifts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode AWQ words into INT8 codes one bounded INT32 row chunk at a time.

    ``transpose`` selects the weight layout ``(out, in)`` from the stored
    ``(in, words)`` tensor; zero points keep their ``(groups, out)`` layout.
    """
    rows = qtensor.shape[0]
    out_cols = qtensor.shape[1] * (32 // bits)
    if transpose:
        out = torch.empty((out_cols, rows), dtype=torch.int8, device=qtensor.device)
        chunk_rows = max(1, min(rows, BITBLAS_REPACK_CHUNK_BYTES // max(1, out_cols * 4)))
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            codes = _unpack_columnwise(qtensor[start:stop], bits, dtype=torch.int32, shifts=shifts)
            out[:, start:stop].copy_(codes.t())
            del codes
        return out

    out = torch.empty((rows, out_cols), dtype=torch.int8, device=qtensor.device)
    chunk_rows = max(1, min(rows, BITBLAS_UNPACK_CHUNK_BYTES // max(1, out_cols * 4)))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        codes = _unpack_columnwise(qtensor[start:stop], bits, dtype=torch.int32, shifts=shifts)
        out[start:stop].copy_(codes)
        del codes
    return out


def _awq_zeros_group_out(zeros: torch.Tensor) -> torch.Tensor:
    """Cast ``[out, groups]`` zero points into the transposed INT8 layout.

    Integer inputs narrow in one contiguous copy.  Floating inputs round in
    bounded group-row tiles so the rounded temporary cannot grow with the
    whole zero-point table.
    """
    out_features, groups = zeros.shape
    transposed = zeros.t()
    if not zeros.dtype.is_floating_point:
        return transposed.to(torch.int8, memory_format=torch.contiguous_format)

    out = torch.empty((groups, out_features), dtype=torch.int8, device=zeros.device)
    if groups == 0 or out_features == 0:
        return out
    tile_rows = max(1, BITBLAS_AWQ_CODE_TILE_BYTES // max(1, 4 * out_features))
    for start in range(0, groups, tile_rows):
        stop = min(groups, start + tile_rows)
        rounded = transposed[start:stop].round()
        out[start:stop].copy_(rounded)
        del rounded
    return out


def _pack_awq_weight_direct(qweight: torch.Tensor, bits: int) -> torch.Tensor:
    """Convert AWQ INT4 words directly into BitBLAS storage bytes.

    Source words pack eight output codes in AWQ lane order. BitBLAS stores
    ``[out_features, in_features / 2]`` bytes, each holding two input codes.
    Pair input rows and write one natural-order output lane at a time so the
    full unpacked INT32 weight is never materialized.
    """
    if bits != 4:
        raise ValueError(f"Direct AWQ BitBLAS packing requires 4-bit codes, got bits={bits}")
    if qweight.dtype != torch.int32:
        qweight = qweight.to(torch.int32)
    in_features, words = qweight.shape
    if in_features % 2 != 0:
        raise ValueError(f"AWQ BitBLAS packing requires even in_features, got {in_features}")

    out_features = words * 8
    out = torch.empty(
        (out_features, in_features // 2),
        dtype=torch.uint8,
        device=qweight.device,
    )
    pair_rows = in_features // 2
    chunk_pairs = max(1, min(pair_rows, BITBLAS_PACK_CHUNK_BYTES // max(1, out_features)))
    for pair_start in range(0, pair_rows, chunk_pairs):
        pair_stop = min(pair_rows, pair_start + chunk_pairs)
        even = qweight[pair_start * 2 : pair_stop * 2 : 2]
        odd = qweight[pair_start * 2 + 1 : pair_stop * 2 : 2]
        for lane, output_offset in enumerate(AWQ_ORDER):
            shift = bits * lane
            # Both shifts produce private storage. Reuse it for the two nibbles.
            packed = (even >> shift).bitwise_and_(0xF)
            high = (odd >> shift).bitwise_and_(0xF).bitwise_left_shift_(4)
            packed.bitwise_or_(high)
            out[output_offset::8, pair_start:pair_stop].copy_(packed.t())
            del packed, high
    return out.view(torch.int8)


class AWQBitBlasKernel(BitblasBaseQuantLinear):



    QUANT_TYPE = "awq_bitblas"
    PACK_ARGS = ("scales", "zeros", "g_idx")

    # bitblas is not installed here. The inherited BitBLAS forward reads
    # `data_ptr()` on the host (so no CUDA-graph capture) and dispatches a
    # generated matmul without a fake/meta kernel, so dynamo breaks.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_BITBLAS,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMM: 0, FORMAT.BITBLAS: 30},
        bits=(4,),
        group_sizes=(-1, 32, 64, 128),
        desc_act=(False, True),
        sym=(False, True),
        in_features_divisible_by=(16,),
        out_features_divisible_by=(16,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    def __init__(
        self,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        dtype: torch.dtype = torch.float16,
        adapter: Adapter = None,
        enable_tuning: bool = False,
        fast_decoding: bool = True,
        propagate_b: bool = BITBLAS_PROPAGATE_WEIGHTS,
        opt_features: Union[int, list[int]] = BITBLAS_OPTIMIZE_FEATURES,
        layout: str = "nt",
        register_buffers: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            dtype=dtype,
            adapter=adapter,
            enable_tuning=enable_tuning,
            fast_decoding=fast_decoding,
            propagate_b=propagate_b,
            opt_features=opt_features,
            layout=layout,
            register_buffers=register_buffers,
            backend=kwargs.pop("backend", BACKEND.AWQ_BITBLAS),
            **kwargs,
        )

    def _build_quant_config(
        self,
        *,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        dtype: torch.dtype,
    ) -> BitblasQuantizationConfig:
        del sym

        # AWQ stores unsigned weight codes plus zero-points, even for symmetric checkpoints.
        return BitblasQuantizationConfig(
            weight_bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            is_sym=False,
            torch_dtype=dtype,
            quant_method="awq",
        )

    @torch.inference_mode()
    def pack(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: Optional[torch.Tensor] = None,
    ) -> None:
        del g_idx

        if scales is None or zeros is None:
            raise ValueError("AWQBitBlasKernel.pack requires both scales and zeros.")

        stored_scales = scale_to_storage_dtype(scales, self.compute_dtype, label="AWQ BitBLAS scales")
        weight = source_weight_out_in(linear)
        compress = self.bitblas_matmul.weight_transform is None
        codes = _awq_affine_codes_tiled(
            weight, stored_scales, zeros, self.group_size, self.bits, compress=compress,
        )

        self._load_bitblas_quant_state(
            intweight_out_in=None if compress else codes,
            qweight_out_in=codes if compress else None,
            scales_out_group=stored_scales,
            intzeros_group_out=_awq_zeros_group_out(zeros),
            bias=linear.bias.detach() if linear.bias is not None else None,
        )

    @torch.inference_mode()
    def repack_from_awq(self, awq_module) -> None:
        qzeros = getattr(awq_module, "qzeros", None)
        if qzeros is None:
            raise ValueError("AWQBitBlasKernel requires qzeros to repack AWQ checkpoints.")

        stored_scales = scale_to_storage_dtype(
            awq_module.scales.detach(),
            self.compute_dtype,
            label="AWQ BitBLAS scales",
        )
        qweight = awq_module.qweight.detach()
        qzeros = qzeros.detach()
        bits = self.bits
        shifts = _awq_reverse_shifts(qweight.device, bits)
        intweight = None
        packed_weight = None
        bitblas_matmul = getattr(self, "bitblas_matmul", None)
        if bitblas_matmul is not None and bitblas_matmul.weight_transform is None and bits == 4:
            packed_weight = _pack_awq_weight_direct(qweight, bits)
        else:
            intweight = _unpack_awq_codes_chunked(qweight, bits, transpose=True, shifts=shifts)
            if bitblas_matmul is not None and bitblas_matmul.weight_transform is not None:
                # Drop device codes before the transformed weight returns from CPU.
                intweight = to_cpu(intweight)

        intzeros = _unpack_awq_codes_chunked(qzeros, bits, transpose=False, shifts=shifts)

        self._load_bitblas_quant_state(
            intweight_out_in=intweight,
            qweight_out_in=packed_weight,
            scales_out_group=stored_scales.t(),
            intzeros_group_out=intzeros,
            bias=awq_module.bias.detach() if getattr(awq_module, "bias", None) is not None else None,
        )
        # The source AWQ payload was replaced by BitBLAS-compressed runtime
        # words; it cannot be inverted back to the checkpoint tensors.
        self._native_shuffled = True


AwqBitBLASLinear = AWQBitBlasKernel

__all__ = ["AWQBitBlasKernel", "AwqBitBLASLinear"]
