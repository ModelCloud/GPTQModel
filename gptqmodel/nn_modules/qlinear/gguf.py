# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...quantization.config import (
    FORMAT,
    METHOD,
    Fallback,
    FallbackStrategy,
    GGUFBits,
    SmoothMethod,
    _normalize_quant_bits,
)
from ...quantization.fallback_smooth import smooth_block
from ...quantization.mlx_gguf import MLX_GGUF_QTYPES
from ...utils.backend import BACKEND
from ...utils.cpu_features import cpu_bf16x3_matmul
from ...utils.host import to_cpu
from ...utils.kernel import resolve_kernel_config
from ...utils.logger import setup_logger
from ...utils.mlx_runtime import mlx_quantization_available as _mlx_quantization_available
from ...utils.rocm import IS_ROCM
from ...utils.tensor import _weight_to_matrix
from ...utils.torch import _torch_right_shift, dynamo_is_compiling
from . import WeightOnlyQuantLinear
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import (
    _addmm_fp32_bias,
    autocast_active,
    fp32_bias_operand,
    fp32_epilogue_context,
    linear_wide_bias,
    matmul_fp32_reduce,
    repair_nonfinite_linear_output,
)
from ._runtime_cache import tensor_cache_key


try:
    import gguf as gguf_lib

    _GGUF_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    gguf_lib = None
    _GGUF_AVAILABLE = False


setup_logger()

_GGUF_TYPE_INFO = {
    "F32": {"bits": 32, "block_size": 1, "type_size": 4},
    "F16": {"bits": 16, "block_size": 1, "type_size": 2},
    "BF16": {"bits": 16, "block_size": 1, "type_size": 2},
    "Q1_0": {"bits": 1, "block_size": 128, "type_size": 18},
    "Q1_0_g128": {"bits": 1, "block_size": 128, "type_size": 18},
    "Q2_0": {"bits": 2, "block_size": 64, "type_size": 18},
    "Q4_0": {"bits": 4, "block_size": 32, "type_size": 18},
    "Q4_1": {"bits": 4, "block_size": 32, "type_size": 20},
    "Q5_0": {"bits": 5, "block_size": 32, "type_size": 22},
    "Q5_1": {"bits": 5, "block_size": 32, "type_size": 24},
    "Q8_0": {"bits": 8, "block_size": 32, "type_size": 34},
    "Q8_1": {"bits": 8, "block_size": 32, "type_size": 36},
    "Q2_K": {"bits": 2, "block_size": 256, "type_size": 84},
    "Q3_K": {"bits": 3, "block_size": 256, "type_size": 110},
    "Q4_K": {"bits": 4, "block_size": 256, "type_size": 144},
    "Q5_K": {"bits": 5, "block_size": 256, "type_size": 176},
    "Q6_K": {"bits": 6, "block_size": 256, "type_size": 210},
    "Q8_K": {"bits": 8, "block_size": 256, "type_size": 292},
    "IQ1_S": {"bits": 1, "block_size": 256, "type_size": 50},
    "IQ1_M": {"bits": 1, "block_size": 256, "type_size": 56},
    "IQ2_XXS": {"bits": 2, "block_size": 256, "type_size": 66},
    "IQ2_XS": {"bits": 2, "block_size": 256, "type_size": 74},
    "IQ2_S": {"bits": 2, "block_size": 256, "type_size": 82},
    "IQ3_XXS": {"bits": 3, "block_size": 256, "type_size": 98},
    "IQ3_S": {"bits": 3, "block_size": 256, "type_size": 110},
    "IQ4_NL": {"bits": 4, "block_size": 32, "type_size": 18},
    "IQ4_XS": {"bits": 4, "block_size": 256, "type_size": 136},
    "TQ1_0": {"bits": 1, "block_size": 256, "type_size": 54},
    "TQ2_0": {"bits": 2, "block_size": 256, "type_size": 66},
    "MXFP4": {"bits": 4, "block_size": 32, "type_size": 17},
    "NVFP4": {"bits": 4, "block_size": 64, "type_size": 36},
    # Raw storage types are resolvable for GGUF loading/dequant but are
    # never exposed as quantize targets through bits aliases.
    "I8": {"bits": 8, "block_size": 1, "type_size": 1},
    "I16": {"bits": 16, "block_size": 1, "type_size": 2},
    "I32": {"bits": 32, "block_size": 1, "type_size": 4},
    "I64": {"bits": 64, "block_size": 1, "type_size": 8},
    "F64": {"bits": 64, "block_size": 1, "type_size": 8},
    # OCP FP8 E4M3 scalar type added in ggml 1.0 (one byte per element).
    "F8_E4M3": {"bits": 8, "block_size": 1, "type_size": 1},
}
_GGUF_BITS_ALIAS_TO_TENSOR_QTYPE = {
    "q1_0": "Q1_0",
    "q1_0_g128": "Q1_0_g128",
    "q2_0": "Q2_0",
    "q4_0": "Q4_0",
    "q4_1": "Q4_1",
    "q5_0": "Q5_0",
    "q5_1": "Q5_1",
    "q8_0": "Q8_0",
    "q8_1": "Q8_1",
    "q2_k": "Q2_K",
    "q2_k_s": "Q2_K",
    "q2_k_m": "Q2_K",
    "q3_k": "Q3_K",
    "q3_k_s": "Q3_K",
    "q3_k_m": "Q3_K",
    "q3_k_l": "Q3_K",
    "q4_k": "Q4_K",
    "q4_k_s": "Q4_K",
    "q4_k_m": "Q4_K",
    "q5_k": "Q5_K",
    "q5_k_s": "Q5_K",
    "q5_k_m": "Q5_K",
    "q6_k": "Q6_K",
    "q8_k": "Q8_K",
    "iq1_s": "IQ1_S",
    "iq1_m": "IQ1_M",
    "iq2_xxs": "IQ2_XXS",
    "iq2_xs": "IQ2_XS",
    "iq2_s": "IQ2_S",
    "iq3_xxs": "IQ3_XXS",
    "iq3_s": "IQ3_S",
    "iq4_nl": "IQ4_NL",
    "iq4_xs": "IQ4_XS",
    "tq1_0": "TQ1_0",
    "tq2_0": "TQ2_0",
    "mxfp4": "MXFP4",
    "nvfp4": "NVFP4",
}
_GGUF_SCALE_QUANT_MAX = 63
_GGUF_Q6_SCALE_QUANT_MAX = 127
_GGUF_K_QTYPES = {"Q4_K", "Q5_K", "Q6_K"}
# GGML tensor types that are not valid quantize targets / inference layouts for
# the linear path (raw numeric storage and ARM repack variants are excluded).
_GGUF_QUANT_QTYPES = {
    "Q1_0", "Q1_0_g128", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K",
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S",
    "IQ4_NL", "IQ4_XS",
    "TQ1_0", "TQ2_0", "MXFP4", "NVFP4",
}
PRISM_Q1_0_G128_NAME = "Q1_0_g128"
PRISM_Q1_0_G128_VALUE = 41
PRISM_Q1_0_G128_BLOCK_SIZE = 128
PRISM_Q1_0_G128_TYPE_SIZE = 18
_GGUF_SIGN_ONLY_TYPE_INFO = {
    "Q1_0": {
        "block_size": PRISM_Q1_0_G128_BLOCK_SIZE,
        "type_size": PRISM_Q1_0_G128_TYPE_SIZE,
    },
    PRISM_Q1_0_G128_NAME: {
        "block_size": PRISM_Q1_0_G128_BLOCK_SIZE,
        "type_size": PRISM_Q1_0_G128_TYPE_SIZE,
    },
}
_GGUF_TENSOR_QTYPE_BY_VALUE = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    PRISM_Q1_0_G128_VALUE: PRISM_Q1_0_G128_NAME,
    42: "Q2_0",
    43: "F8_E4M3",
}
_GGUF_SIGN_ONLY_LUT = (
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little").astype(np.int8) * 2 - 1
)
_GGUF_SIGN_ONLY_TORCH_LUT: dict[tuple[str, torch.dtype], torch.Tensor] = {}
_MLX_GGUF_MIN_ELEMENTS = 2 * 1024 * 1024

# Transient row-chunk budgets for the NumPy packer and the sign-only decoders.
# Quantizer and sign-only math is independent per output row, so processing
# rows in chunks leaves every byte and bit unchanged while bounding the
# full-size float64/float32 temporaries those routines used to allocate.
_GGUF_PACK_CHUNK_ELEMENTS = 1 << 20
_GGUF_SCAN_CHUNK_ELEMENTS = 1 << 20
_GGUF_SIGN_ONLY_TORCH_CHUNK_BYTES = 12 * 1024 * 1024
_GGUF_SIGN_ONLY_NUMPY_CHUNK_BYTES = 4 * 1024 * 1024

# Dense fallback tiling. The full decoded weight plane is only materialized
# for small layers; larger layers decode output-feature column tiles and row
# chunks so the weight, activation and FP32 product stay bounded per call.
_GGUF_DENSE_WIDE_TILE_BYTES = 24 * 1024 * 1024
_GGUF_DENSE_NARROW_TILE_BYTES = 16 * 1024 * 1024
_GGUF_DENSE_ROW_CHUNK_BYTES = 32 * 1024 * 1024
_GGUF_DENSE_TILE_MIN_BYTES = 16 * 1024 * 1024
_GGUF_DENSE_TILE_ALIGN = 64


def _gguf_tile_width(
    in_features: int,
    out_features: int,
    element_bytes: int,
    budget_bytes: int | None = None,
) -> int:
    if budget_bytes is None:
        budget_bytes = _GGUF_DENSE_WIDE_TILE_BYTES
    per_column = max(1, in_features * element_bytes)
    raw = max(1, budget_bytes // per_column)
    if raw >= _GGUF_DENSE_TILE_ALIGN:
        raw = (raw // _GGUF_DENSE_TILE_ALIGN) * _GGUF_DENSE_TILE_ALIGN
    return max(1, min(out_features, raw))


def _gguf_row_chunk_rows(rows: int, row_bytes: int, budget_bytes: int) -> int:
    if rows <= 0:
        return 0
    budget_rows = max(1, budget_bytes // max(1, row_bytes))
    if rows <= budget_rows:
        return rows
    # Balance the chunks without a chunk-count cap: every chunk stays at or
    # below the row budget even for very large prefill row counts.
    chunks = max(1, (rows + budget_rows - 1) // budget_rows)
    return (rows + chunks - 1) // chunks


def _gguf_slice_bias(
    bias: torch.Tensor | None, start: int, stop: int
) -> torch.Tensor | None:
    if bias is None:
        return None
    if bias.numel() == 1:
        return bias
    return bias[start:stop]


def _gguf_quantize_weight_mlx_to_torch(weight: torch.Tensor, tensor_qtype: str) -> torch.Tensor:

    from gptqmodel_torch.linalg._bridge import array_to_torch, to_mx

    from ...quantization.mlx_gguf import gguf_quantize_weight_mlx

    packed = gguf_quantize_weight_mlx(to_mx(weight), tensor_qtype)
    return array_to_torch(packed).contiguous()


def _normalize_gguf_bits(bits) -> tuple[GGUFBits, str]:
    bits_spec = _normalize_quant_bits(bits, format_value=FORMAT.GGUF)
    tensor_qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE.get(bits_spec.name)
    if tensor_qtype is None:
        supported = ", ".join(sorted(_GGUF_BITS_ALIAS_TO_TENSOR_QTYPE))
        raise ValueError(f"Unsupported GGUF bits `{bits}`. Supported values: {supported}.")

    qtype_info = _GGUF_TYPE_INFO[tensor_qtype]
    if qtype_info["bits"] != bits_spec.width:
        raise ValueError(
            f"GGUF bits `{bits_spec.name}` require {qtype_info['bits']}-bit GGUF packing, but got bits={bits_spec.width}."
        )

    return bits_spec, tensor_qtype


def gguf_tensor_qtype(bits) -> str:
    """Return the concrete ggml tensor layout a GGUF bits spec resolves to.

    A bit width alone is ambiguous (width 4 is Q4_0, Q4_K or IQ4_NL), so kernel
    selection must compare the resolved layout, not just the width.
    """

    return _normalize_gguf_bits(bits)[1]


#: llama.cpp's ``fallback_type_for``: a type whose block does not divide a
#: tensor's column count falls back to the block-32 type with the closest
#: quality. Types without a row here (``Q8_K``, the FP4 types) have no
#: in-tree equivalent and keep the padded-row behaviour.
_GGUF_BLOCK_FALLBACK_QTYPE = {
    "IQ1_S": "IQ4_NL",
    "IQ1_M": "IQ4_NL",
    "IQ2_XXS": "IQ4_NL",
    "IQ2_XS": "IQ4_NL",
    "IQ2_S": "IQ4_NL",
    "IQ3_XXS": "IQ4_NL",
    "IQ3_S": "IQ4_NL",
    "IQ4_XS": "IQ4_NL",

    "Q2_0": "Q4_0",
    "Q2_K": "Q4_0",
    "Q3_K": "Q4_0",
    "TQ1_0": "Q4_0",
    "TQ2_0": "Q4_0",
    "Q4_K": "Q5_0",
    "Q5_K": "Q5_1",
    "Q6_K": "Q8_0",
}

#: The canonical ``dynamic`` alias recorded for a fallback type. The alias
#: fixes both the width and the layout, so a reload resolves the same kernel.
_GGUF_QTYPE_TO_ALIAS = {
    "IQ4_NL": "iq4_nl",
    "Q4_0": "q4_0",
    "Q5_0": "q5_0",
    "Q5_1": "q5_1",
    "Q8_0": "q8_0",
}


def gguf_block_fallback_alias(bits_alias: str, in_features: int) -> Optional[str]:
    """Return the block-32 alias llama.cpp would quantize this row with.

    A K-quant or IQ type packs rows in blocks of 256 (``Q2_0`` and friends in
    blocks of 64/128), so a projection whose input width is not a multiple of
    that block cannot be packed without padding the row. llama.cpp demotes
    such tensors to the block-32 type with the closest quality instead
    (``llama-quant.cpp`` ``tensor_type_fallback``), and this mirrors that
    table so the checkpoint stores a type every GGUF loader understands.

    ``None`` means "no fallback applies": either the width already divides,
    the type is already block 32, or the 32-element fallback does not divide
    either. The caller keeps the existing padded-row behaviour in that case.
    """

    qtype = _GGUF_BITS_ALIAS_TO_TENSOR_QTYPE.get(str(bits_alias).strip().lower())
    if qtype is None:
        return None
    block_size = _GGUF_TYPE_INFO[qtype]["block_size"]
    if block_size <= 32 or in_features % block_size == 0:
        return None
    fallback_qtype = _GGUF_BLOCK_FALLBACK_QTYPE.get(qtype)
    if fallback_qtype is None:
        return None
    if in_features % _GGUF_TYPE_INFO[fallback_qtype]["block_size"] != 0:
        return None
    return _GGUF_QTYPE_TO_ALIAS[fallback_qtype]


def _apply_optional_smoother(
    weight: torch.Tensor,
    *,
    smooth: SmoothMethod | None,
    group_size: int,
    maxq: int | None = None,
) -> torch.Tensor:
    if smooth is None:
        return weight

    effective_group_size = weight.shape[1] if group_size == -1 else group_size
    if effective_group_size <= 0:
        effective_group_size = weight.shape[1]

    fallback = Fallback(
        strategy=FallbackStrategy.RTN,
        threshold=True,
        smooth=smooth,
    )
    smoothed = weight.clone()

    for start in range(0, weight.shape[1], effective_group_size):
        end = min(start + effective_group_size, weight.shape[1])
        block, scale_factor = smooth_block(
            smoothed[:, start:end],
            fallback,
            group_size=effective_group_size,
            maxq=maxq,
        )
        if scale_factor is not None:
            raise ValueError(
                "GGUF direct packing does not support smoothers that require post-quant rescaling."
            )
        smoothed[:, start:end] = block

    return smoothed


# Smallest positive FP16 subnormal. A nonzero FP32 scale below this casts to
# zero in FP16 and erases the whole block: K-quant superblock bases (#5628)
# and the simple block formats below both clamp it and rebuild their codes.
_FP16_MIN_SUBNORMAL = np.float16(2.0**-24)
# Largest block peak whose nearest representable value is zero: half the
# smallest FP16 subnormal, the smallest nonzero magnitude a stored scale encodes.
_FP16_ZERO_NEAREST_PEAK = np.float32(2.0**-25)


def _clamp_fp16_scale(scale: np.ndarray) -> np.ndarray:
    """Keep a nonzero FP32 scale representable in FP16 before codes are built.

    A simple block stores its scale as a bare FP16 field. Casting a nonzero
    FP32 scale below the smallest FP16 subnormal produces zero, and every code
    then decodes to zero. Raise such a scale to the smallest subnormal in FP32
    so the codes are computed against the value that will be stored. Zero stays
    zero (an all-zero block) and the sign is preserved.
    """

    scale = np.asarray(scale, dtype=np.float32)
    minimum = np.float32(_FP16_MIN_SUBNORMAL)
    underflow = (scale != 0) & (np.abs(scale) < minimum)
    return np.where(underflow, np.sign(scale) * minimum, scale).astype(np.float32)


def _gguf_quantize_q4_0(blocks: np.ndarray) -> np.ndarray:
    # Keep the FP64 rounding plane within 1 MiB, including for large exports.
    chunk = 4096
    if len(blocks) <= chunk:
        return _quantize_q4_0_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["Q4_0"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_q4_0_chunk(blocks[start:start + chunk])
    return packed


def _quantize_q4_0_chunk(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    block_size = _GGUF_TYPE_INFO["Q4_0"]["block_size"]

    imax = np.abs(blocks).argmax(axis=-1, keepdims=True)
    max_vals = np.take_along_axis(blocks, imax, axis=-1)

    d = _clamp_fp16_scale(max_vals / -8.0)
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)

    # Match ggml's q4_0 reference path by truncating after the +8.5 offset.
    scaled = np.multiply(blocks, inv_d, dtype=np.float64)
    scaled += 8.5
    qs = np.trunc(scaled, out=scaled).astype(np.uint8)
    qs = np.clip(qs, 0, 15)
    qs = qs.reshape((n_blocks, 2, block_size // 2))
    qs = qs[:, 0, :] | (qs[:, 1, :] << np.uint8(4))

    d = d.astype(np.float16).view(np.uint8)
    return np.concatenate([d, qs], axis=-1)


def _gguf_quantize_q4_1(blocks: np.ndarray) -> np.ndarray:
    # Bound the FP64 rounding temporaries without changing the block arithmetic.
    chunk = 4096
    if len(blocks) <= chunk:
        return _quantize_q4_1_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["Q4_1"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_q4_1_chunk(blocks[start:start + chunk])
    return packed


def _quantize_q4_1_chunk(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    block_size = _GGUF_TYPE_INFO["Q4_1"]["block_size"]

    max_vals = blocks.max(axis=-1, keepdims=True)
    min_vals = blocks.min(axis=-1, keepdims=True)

    # block_q4_1 = { fp16 d, fp16 m, uint8 qs[16] }; value = d * q + m.
    d = _clamp_fp16_scale((max_vals - min_vals) / 15.0)
    m = _clamp_fp16_scale(min_vals)
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)

    qs = np.trunc((blocks.astype(np.float64) - m.astype(np.float64)) * inv_d.astype(np.float64) + 0.5)
    qs = np.clip(qs, 0, 15).astype(np.uint8)
    qs = qs.reshape((n_blocks, 2, block_size // 2))
    qs = qs[:, 0, :] | (qs[:, 1, :] << np.uint8(4))

    d = d.astype(np.float16).view(np.uint8)
    m = m.astype(np.float16).view(np.uint8)
    return np.concatenate([d, m, qs], axis=-1)


def _gguf_quantize_q5_0(blocks: np.ndarray) -> np.ndarray:
    # Bound the FP64 rounding temporaries without changing the block arithmetic.
    chunk = 4096
    if len(blocks) <= chunk:
        return _quantize_q5_0_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["Q5_0"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_q5_0_chunk(blocks[start:start + chunk])
    return packed


def _quantize_q5_0_chunk(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    block_size = _GGUF_TYPE_INFO["Q5_0"]["block_size"]

    imax = np.abs(blocks).argmax(axis=-1, keepdims=True)
    max_vals = np.take_along_axis(blocks, imax, axis=-1)

    d = _clamp_fp16_scale(max_vals / -16.0)
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)

    # Match ggml's q5_0 reference path: an unsigned 0..31 code centered at 16,
    # truncated after the +16.5 offset.
    q = np.trunc(blocks.astype(np.float64) * inv_d.astype(np.float64) + 16.5).astype(np.uint8)
    q = np.clip(q, 0, 31)

    qs = q.reshape((n_blocks, 2, block_size // 2))
    qs = (qs[:, 0, :] & np.uint8(0x0F)) | (qs[:, 1, :] << np.uint8(4))
    qh = np.packbits((q >> np.uint8(4)).astype(np.uint8), axis=-1, bitorder="little").reshape(n_blocks, 4)

    d = d.astype(np.float16).view(np.uint8)
    return np.concatenate([d, qh, qs], axis=-1)


def _gguf_quantize_q5_1(blocks: np.ndarray) -> np.ndarray:
    # Bound the FP64 rounding temporaries without changing the block arithmetic.
    chunk = 4096
    if len(blocks) <= chunk:
        return _quantize_q5_1_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["Q5_1"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_q5_1_chunk(blocks[start:start + chunk])
    return packed


def _quantize_q5_1_chunk(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    block_size = _GGUF_TYPE_INFO["Q5_1"]["block_size"]

    max_vals = blocks.max(axis=-1, keepdims=True)
    min_vals = blocks.min(axis=-1, keepdims=True)

    # block_q5_1 = { fp16 d, fp16 m, uint8 qh[4], uint8 qs[16] };
    # value = d * q + m with q in [0, 31].
    d = _clamp_fp16_scale((max_vals - min_vals) / 31.0)
    m = _clamp_fp16_scale(min_vals)
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)

    q = np.trunc((blocks.astype(np.float64) - m.astype(np.float64)) * inv_d.astype(np.float64) + 0.5)
    q = np.clip(q, 0, 31).astype(np.uint8)

    qs = q.reshape((n_blocks, 2, block_size // 2))
    qs = (qs[:, 0, :] & np.uint8(0x0F)) | (qs[:, 1, :] << np.uint8(4))
    qh = np.packbits((q >> np.uint8(4)).astype(np.uint8), axis=-1, bitorder="little").reshape(n_blocks, 4)

    d = d.astype(np.float16).view(np.uint8)
    m = m.astype(np.float16).view(np.uint8)
    return np.concatenate([d, m, qh, qs], axis=-1)


def _gguf_quantize_q8_0(blocks: np.ndarray) -> np.ndarray:
    # Bound the scaled values and roundf temporaries without changing the block arithmetic.
    chunk = 4096
    if len(blocks) <= chunk:
        return _quantize_q8_0_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["Q8_0"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_q8_0_chunk(blocks[start:start + chunk])
    return packed


def _quantize_q8_0_chunk(blocks: np.ndarray) -> np.ndarray:
    d = _clamp_fp16_scale(np.abs(blocks).max(axis=-1, keepdims=True) / 127.0)
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)
    # ggml's Q8_0 reference rounds ties away from zero, not to nearest-even.
    # The optional `gguf` package packs Q8_0 with that rule, so the fallback
    # must emit the same bytes when that dependency is missing.
    qs = _gguf_roundf(blocks * inv_d).astype(np.int8).view(np.uint8)
    d = d.astype(np.float16).view(np.uint8)
    return np.concatenate([d, qs], axis=-1)


_IQ4_NL_VALUES = np.array(
    (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113),
    dtype=np.float64,
)
_IQ4_NL_MIDPOINTS = np.float64(0.5) * (_IQ4_NL_VALUES[:-1] + _IQ4_NL_VALUES[1:])


def _gguf_quantize_iq4_nl(blocks: np.ndarray) -> np.ndarray:
    # Limit both FP64 scaled values and searchsorted indices to 1 MiB each.
    chunk = 4096
    if len(blocks) <= chunk:
        return _quantize_iq4_nl_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["IQ4_NL"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_iq4_nl_chunk(blocks[start:start + chunk])
    return packed


def _quantize_iq4_nl_chunk(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    block_size = _GGUF_TYPE_INFO["IQ4_NL"]["block_size"]

    imax = np.abs(blocks).argmax(axis=-1, keepdims=True)
    max_vals = np.take_along_axis(blocks, imax, axis=-1)

    # block_iq4_nl = { fp16 d, uint8 qs[16] }; value = d * kvalues[code].
    # ggml picks d = -max / 127 before searching the codebook.
    d = _clamp_fp16_scale(max_vals / -127.0)
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)

    scaled = blocks.astype(np.float64) * inv_d.astype(np.float64)
    codes = np.searchsorted(_IQ4_NL_MIDPOINTS, scaled).astype(np.uint8)
    qs = codes.reshape((n_blocks, 2, block_size // 2))
    qs = qs[:, 0, :] | (qs[:, 1, :] << np.uint8(4))

    d = d.astype(np.float16).view(np.uint8)
    return np.concatenate([d, qs], axis=-1)


def _gguf_quantize_sign_only(blocks: np.ndarray, *, block_size: int) -> np.ndarray:
    # block_q1_0 = { fp16 d, uint8 qs[16] }; value = sign(bit) * d. The stored
    # scale is the block's mean magnitude, so a nonzero block whose mean is
    # below the smallest FP16 subnormal would publish d = 0 and decode to all
    # zeros. Clamp before the cast so the signs stay readable.
    packed = np.empty((blocks.shape[0], 2 + (block_size // 8)), dtype=np.uint8)
    # Limit the FP32 magnitude temporary to 512 KiB for 128-value blocks.
    chunk = 1024
    for start in range(0, len(blocks), chunk):
        tile = blocks[start:start + chunk]
        scales = _clamp_fp16_scale(np.mean(np.abs(tile), axis=-1)).astype(np.float16, copy=False)
        packed[start:start + chunk, :2] = scales.view(np.uint8).reshape(-1, 2)
        packed[start:start + chunk, 2:] = np.packbits(tile >= 0, axis=-1, bitorder="little")
    return packed


def _pad_sign_only_tail(
    weight: torch.Tensor,
    *,
    padded_in_features: int,
    block_size: int,
) -> torch.Tensor:
    """Zero-pad a sign-only weight without diluting its final partial block.

    ``_gguf_quantize_sign_only`` stores one scale per block: the mean magnitude
    over all ``block_size`` columns. Filling the synthetic tail with the real
    tail's mean magnitude keeps that mean unchanged, so the packed scale is the
    least-squares optimum over the real columns. Forward paths always zero-pad
    activations, so the filled columns never contribute to a result.
    """
    padding = padded_in_features - weight.shape[1]
    if padding <= 0:
        return weight
    tail_columns = weight.shape[1] % block_size
    if tail_columns == 0:  # pragma: no cover - padding implies a partial block
        tail_scale = weight.new_zeros((weight.shape[0], 1))
    else:
        tail_scale = weight[:, -tail_columns:].abs().mean(dim=1, keepdim=True)
    return torch.cat((weight, tail_scale.expand(-1, padding)), dim=1)


def _gguf_roundf(values: np.ndarray) -> np.ndarray:
    absolute = np.abs(values)
    floored = np.floor(absolute)
    # Reuse the two private planes for the half-away-from-zero adjustment
    # and sign. Keep the subtraction before doubling for near-tie inputs.
    absolute -= floored
    absolute *= 2
    np.floor(absolute, out=absolute)
    floored += absolute
    np.sign(values, out=absolute)
    floored *= absolute
    return floored


def _gguf_quantize_q2_0(blocks: np.ndarray) -> np.ndarray:
    # Bound the scaled values and roundf temporaries without changing the block arithmetic.
    chunk = 2048
    if len(blocks) <= chunk:
        return _quantize_q2_0_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["Q2_0"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_q2_0_chunk(blocks[start:start + chunk])
    return packed


def _quantize_q2_0_chunk(blocks: np.ndarray) -> np.ndarray:
    d = _clamp_fp16_scale(np.abs(blocks).max(axis=-1, keepdims=True))
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)
    qs = np.clip(_gguf_roundf(blocks * inv_d).astype(np.int8) + 1, 0, 3).astype(np.uint8)
    qs = qs.reshape(blocks.shape[0], 16, 4)
    packed = qs[..., 0] | (qs[..., 1] << 2) | (qs[..., 2] << 4) | (qs[..., 3] << 6)
    return np.concatenate([d.astype(np.float16).view(np.uint8), packed], axis=-1)


def _pack_ternary_blocks(
    blocks: np.ndarray, qtype: str, encode: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    # Limit each FP32 rounding array to 512 blocks of 256 values (512 KiB).
    chunk = 512
    if len(blocks) <= chunk:
        return encode(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO[qtype]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = encode(blocks[start:start + chunk])
    return packed


def _gguf_quantize_tq1_0(blocks: np.ndarray) -> np.ndarray:
    return _pack_ternary_blocks(blocks, "TQ1_0", _quantize_tq1_0_chunk)


def _quantize_tq1_0_chunk(blocks: np.ndarray) -> np.ndarray:
    d = _clamp_fp16_scale(np.abs(blocks).max(axis=-1, keepdims=True))
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)
    qs = (_gguf_roundf(blocks * inv_d).astype(np.int8) + 1).astype(np.uint8)

    qs0, qs1, qh = qs[..., :160], qs[..., 160:240], qs[..., 240:]
    qs0 = qs0.reshape(blocks.shape[0], -1, 5, 32) * np.array([81, 27, 9, 3, 1], dtype=np.uint8).reshape(1, 1, 5, 1)
    qs1 = qs1.reshape(blocks.shape[0], -1, 5, 16) * np.array([81, 27, 9, 3, 1], dtype=np.uint8).reshape(1, 1, 5, 1)
    qh = qh.reshape(blocks.shape[0], -1, 4, 4) * np.array([81, 27, 9, 3], dtype=np.uint8).reshape(1, 1, 4, 1)
    qs = np.concatenate(
        [
            np.sum(qs0, axis=-2).reshape(blocks.shape[0], -1),
            np.sum(qs1, axis=-2).reshape(blocks.shape[0], -1),
            np.sum(qh, axis=-2).reshape(blocks.shape[0], -1),
        ],
        axis=-1,
    )
    qs = ((qs.astype(np.uint16) * 256 + 242) // 243).astype(np.uint8)
    return np.concatenate([qs, d.astype(np.float16).view(np.uint8)], axis=-1)


def _gguf_quantize_tq2_0(blocks: np.ndarray) -> np.ndarray:
    return _pack_ternary_blocks(blocks, "TQ2_0", _quantize_tq2_0_chunk)


def _quantize_tq2_0_chunk(blocks: np.ndarray) -> np.ndarray:
    d = _clamp_fp16_scale(np.abs(blocks).max(axis=-1, keepdims=True))
    with np.errstate(divide="ignore"):
        inv_d = np.where(d == 0, 0, 1.0 / d)
    qs = (_gguf_roundf(blocks * inv_d).astype(np.int8) + 1).astype(np.uint8)
    qs = qs.reshape(blocks.shape[0], -1, 4, 32)
    packed = qs[..., 0, :] | (qs[..., 1, :] << 2) | (qs[..., 2, :] << 4) | (qs[..., 3, :] << 6)
    return np.concatenate([packed.reshape(blocks.shape[0], -1), d.astype(np.float16).view(np.uint8)], axis=-1)


_GGUF_FP4_VALUES = np.array((0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12), dtype=np.int8)


def _gguf_e8m0_to_fp32_half(values: np.ndarray) -> np.ndarray:
    bits = np.where(
        values < 2,
        np.uint32(0x00200000) << values.astype(np.uint32),
        (values.astype(np.uint32) - 1) << np.uint32(23),
    )
    return bits.view(np.float32)


def _gguf_quantize_mxfp4(blocks: np.ndarray) -> np.ndarray:
    # Each FP32 block compares 32 values against 16 levels. Keep that
    # temporary within 4 MiB while preserving argmin's first-match tie rule.
    chunk = 2048
    if len(blocks) <= chunk:
        return _quantize_mxfp4_chunk(blocks)
    packed = np.empty((len(blocks), _GGUF_TYPE_INFO["MXFP4"]["type_size"]), dtype=np.uint8)
    for start in range(0, len(blocks), chunk):
        packed[start:start + chunk] = _quantize_mxfp4_chunk(blocks[start:start + chunk])
    return packed


def _quantize_mxfp4_chunk(blocks: np.ndarray) -> np.ndarray:
    d = np.abs(blocks).max(axis=-1, keepdims=True)
    with np.errstate(divide="ignore"):
        # Negative exponents must saturate at the smallest E8M0 scale, not
        # wrap to a large unsigned exponent (255 is reserved for NaN).
        e = np.clip(np.where(d > 0, np.floor(np.log2(d)) - 2 + 127, 0), 0, 254).astype(np.uint8)
    scales = _gguf_e8m0_to_fp32_half(e)
    errors = (
        scales.reshape(blocks.shape[0], 1, 1) * _GGUF_FP4_VALUES.astype(np.float32).reshape(1, 1, 16)
        - blocks.reshape(blocks.shape[0], 32, 1)
    )
    np.abs(errors, out=errors)
    best = np.argmin(errors, axis=-1).reshape(blocks.shape[0], 2, 16).astype(np.uint8)
    packed = best[:, 0] | (best[:, 1] << 4)
    return np.concatenate([e, packed], axis=-1)


def _pack_q4_k_scale_min(scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    scales = scales.astype(np.uint8, copy=False)
    mins = mins.astype(np.uint8, copy=False)

    d = (scales[:, :4] & np.uint8(0x3F)) | ((scales[:, 4:] & np.uint8(0x30)) << np.uint8(2))
    m = (mins[:, :4] & np.uint8(0x3F)) | ((mins[:, 4:] & np.uint8(0x30)) << np.uint8(2))
    md = (scales[:, 4:] & np.uint8(0x0F)) | ((mins[:, 4:] & np.uint8(0x0F)) << np.uint8(4))

    return np.concatenate([d, m, md], axis=-1)


def _unpack_q4_k_scale_min(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    packed = scales.astype(np.uint8, copy=False).reshape((-1, 3, 4))
    d, m, md = np.split(packed, 3, axis=-2)

    sc = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], axis=-1)
    mins = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=-1)
    return sc.reshape((-1, 8)), mins.reshape((-1, 8))


def _unpack_q4_k_scale_min_torch(scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    packed = scales.reshape(*scales.shape[:-1], 3, 4)
    d = packed[..., 0, :]
    m = packed[..., 1, :]
    md = packed[..., 2, :]

    sc = torch.cat((d & 0x3F, (md & 0x0F) | (_torch_right_shift(d, 2) & 0x30)), dim=-1)
    mins = torch.cat((m & 0x3F, _torch_right_shift(md, 4) | (_torch_right_shift(m, 2) & 0x30)), dim=-1)
    return sc, mins


def _stored_k_base(base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cast a superblock base to FP16 without erasing a nonzero block.

    Returns ``(stored, underflow)``. ``underflow`` marks rows whose FP32 base
    is positive but rounds to zero in FP16; those rows are clamped to the
    smallest positive FP16 subnormal so their scale codes can be rebuilt.
    """

    stored = base.astype(np.float16)
    underflow = (base > 0) & (stored == 0)
    stored = np.where(underflow, _FP16_MIN_SUBNORMAL, stored).astype(np.float16)
    return stored, underflow


def _rebuild_underflow_scale_codes(
    subblocks: np.ndarray,
    base: np.ndarray,
    *,
    maxq: int,
    scale_quant_max: int,
    signed: bool,
    eff_min: np.ndarray | None = None,
) -> np.ndarray:
    """Pick the scale code that best reconstructs a clamped-base superblock.

    The normal path derives the scale codes from the FP32 base. When the base
    had to be clamped to the smallest FP16 subnormal, those codes can erode to
    zero or overflow ``maxq`` and saturate the values. Search every
    representable scale code instead and keep the grid with the smallest
    reconstruction error (#5628).
    """

    base = base.astype(np.float32)
    best_error = np.full(subblocks.shape[:2], np.inf, dtype=np.float64)
    best_code = np.ones(subblocks.shape[:2], dtype=np.int32)
    # Score one candidate code at a time so the temporaries stay proportional
    # to the block instead of the number of candidate codes.
    for code in range(1, scale_quant_max + 1):
        eff_scale = base[:, :, None] * np.float32(code)
        if signed:
            q = np.clip(np.rint(subblocks / eff_scale), -32, 31)
            reconstructed = q * eff_scale
        else:
            assert eff_min is not None
            shifted = subblocks + eff_min[..., None]
            q = np.clip(np.rint(shifted / eff_scale), 0, maxq)
            reconstructed = q * eff_scale - eff_min[..., None]
        error = np.abs(reconstructed - subblocks).sum(axis=-1)
        better = error < best_error
        best_error[better] = error[better]
        best_code[better] = code
    return best_code


def _quantize_k_subblocks(
    subblocks: np.ndarray,
    *,
    maxq: int,
    scale_quant_max: int,
    signed: bool,
) -> tuple[np.ndarray, ...]:
    if signed:
        scale = np.abs(subblocks).max(axis=-1) / maxq
        base_f32 = scale.max(axis=-1, keepdims=True) / scale_quant_max
        base, underflow = _stored_k_base(base_f32)
        with np.errstate(divide="ignore", invalid="ignore"):
            quant_scales = np.where(base_f32 > 0, np.rint(scale / base_f32), 0.0)
        quant_scales = np.clip(quant_scales, 0, scale_quant_max).astype(np.int32)
        underflow_rows = np.flatnonzero(underflow.reshape(-1))
        if underflow_rows.size:
            quant_scales[underflow_rows] = _rebuild_underflow_scale_codes(
                subblocks[underflow_rows],
                base[underflow_rows],
                maxq=maxq,
                scale_quant_max=scale_quant_max,
                signed=True,
            )
        effective_base = np.where(underflow, base.astype(np.float32), base_f32)
        eff_scale = effective_base * quant_scales.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(eff_scale[..., None] > 0, np.rint(subblocks / eff_scale[..., None]), 0.0)
        q = np.clip(q, -32, 31).astype(np.int8)
        return base, quant_scales.astype(np.int8), q

    mins = np.maximum(-subblocks.min(axis=-1), 0.0)
    scale = (subblocks.max(axis=-1) + mins) / maxq

    base_f32 = scale.max(axis=-1, keepdims=True) / scale_quant_max
    min_base_f32 = mins.max(axis=-1, keepdims=True) / scale_quant_max
    base, underflow = _stored_k_base(base_f32)
    min_base, min_underflow = _stored_k_base(min_base_f32)

    with np.errstate(divide="ignore", invalid="ignore"):
        quant_scales = np.where(base_f32 > 0, np.rint(scale / base_f32), 0.0)
        quant_mins = np.where(min_base_f32 > 0, np.rint(mins / min_base_f32), 0.0)

    quant_scales = np.clip(quant_scales, 0, scale_quant_max).astype(np.uint8)
    quant_mins = np.clip(quant_mins, 0, scale_quant_max).astype(np.uint8)

    min_underflow_rows = np.flatnonzero(min_underflow.reshape(-1))
    if min_underflow_rows.size:
        # Rebuild the minimum codes against the clamped base so a nonzero
        # minimum does not erode to zero either (#5628).
        with np.errstate(divide="ignore", invalid="ignore"):
            rebuilt_mins = np.where(
                min_base[min_underflow_rows].astype(np.float32) > 0,
                np.rint(
                    mins[min_underflow_rows]
                    / min_base[min_underflow_rows].astype(np.float32)
                ),
                0.0,
            )
        quant_mins[min_underflow_rows] = np.clip(
            rebuilt_mins, 0, scale_quant_max
        ).astype(np.uint8)

    effective_base = np.where(underflow, base.astype(np.float32), base_f32)
    effective_min_base = np.where(
        min_underflow, min_base.astype(np.float32), min_base_f32
    )
    eff_min = effective_min_base * quant_mins.astype(np.float32)

    underflow_rows = np.flatnonzero(underflow.reshape(-1))
    if underflow_rows.size:
        quant_scales[underflow_rows] = _rebuild_underflow_scale_codes(
            subblocks[underflow_rows],
            base[underflow_rows],
            maxq=maxq,
            scale_quant_max=scale_quant_max,
            signed=False,
            eff_min=eff_min[underflow_rows],
        ).astype(np.uint8)

    # The rebuilt codes change the effective scale, so derive it afterwards:
    # the stored values must be quantized against the scale that is decoded.
    eff_scale = effective_base * quant_scales.astype(np.float32)

    shifted = subblocks + eff_min[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(eff_scale[..., None] > 0, np.rint(shifted / eff_scale[..., None]), 0.0)
    q = np.clip(q, 0, maxq).astype(np.uint8)

    return base, min_base, quant_scales, quant_mins, q


def _gguf_quantize_q4_k(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    subblocks = blocks.reshape(n_blocks, 8, 32)
    d, dmin, sc, mins, q = _quantize_k_subblocks(
        subblocks,
        maxq=15,
        scale_quant_max=_GGUF_SCALE_QUANT_MAX,
        signed=False,
    )
    scales = _pack_q4_k_scale_min(sc, mins)
    q_pairs = q.reshape(n_blocks, 4, 2, 32)
    qs = q_pairs[:, :, 0, :] | (q_pairs[:, :, 1, :] << np.uint8(4))
    return np.concatenate(
        [
            d.view(np.uint8),
            dmin.view(np.uint8),
            scales,
            qs.reshape(n_blocks, 128),
        ],
        axis=-1,
    )


def _gguf_quantize_q5_k(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    subblocks = blocks.reshape(n_blocks, 8, 32)
    d, dmin, sc, mins, q = _quantize_k_subblocks(
        subblocks,
        maxq=31,
        scale_quant_max=_GGUF_SCALE_QUANT_MAX,
        signed=False,
    )
    scales = _pack_q4_k_scale_min(sc, mins)
    q_pairs = q.reshape(n_blocks, 4, 2, 32)
    qs = (q_pairs[:, :, 0, :] & np.uint8(0x0F)) | ((q_pairs[:, :, 1, :] & np.uint8(0x0F)) << np.uint8(4))
    qh = np.sum(
        (((q >> np.uint8(4)) & np.uint8(0x01)).astype(np.uint16) << np.arange(8, dtype=np.uint16).reshape(1, 8, 1)),
        axis=1,
        dtype=np.uint16,
    ).astype(np.uint8)
    return np.concatenate(
        [
            d.view(np.uint8),
            dmin.view(np.uint8),
            scales,
            qh,
            qs.reshape(n_blocks, 128),
        ],
        axis=-1,
    )


def _gguf_quantize_q6_k(blocks: np.ndarray) -> np.ndarray:
    n_blocks = blocks.shape[0]
    subblocks = blocks.reshape(n_blocks, 16, 16)
    d, scales, q = _quantize_k_subblocks(
        subblocks,
        maxq=31,
        scale_quant_max=_GGUF_Q6_SCALE_QUANT_MAX,
        signed=True,
    )
    q_raw = (q.astype(np.int16) + 32).astype(np.uint8).reshape(n_blocks, 8, 32)

    ql = np.empty((n_blocks, 128), dtype=np.uint8)
    qh = np.empty((n_blocks, 64), dtype=np.uint8)

    for group in range(2):
        base_q = group * 4
        base_ql = group * 64
        base_qh = group * 32

        ql[:, base_ql : base_ql + 32] = (
            (q_raw[:, base_q + 0, :] & np.uint8(0x0F))
            | ((q_raw[:, base_q + 2, :] & np.uint8(0x0F)) << np.uint8(4))
        )
        ql[:, base_ql + 32 : base_ql + 64] = (
            (q_raw[:, base_q + 1, :] & np.uint8(0x0F))
            | ((q_raw[:, base_q + 3, :] & np.uint8(0x0F)) << np.uint8(4))
        )

        qh[:, base_qh : base_qh + 32] = (
            ((q_raw[:, base_q + 0, :] >> np.uint8(4)) & np.uint8(0x03))
            | (((q_raw[:, base_q + 1, :] >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(2))
            | (((q_raw[:, base_q + 2, :] >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(4))
            | (((q_raw[:, base_q + 3, :] >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(6))
        )

    return np.concatenate(
        [
            ql,
            qh,
            scales.view(np.uint8),
            d.view(np.uint8),
        ],
        axis=-1,
    )


_Q8_1_STORED_FIELD_LABELS = ("block scale d", "auxiliary scale-sum s")


def _q8_1_unrepresentable_field(
    field: int, index: int, blocks: int, value: float | None
) -> ValueError:
    label = _Q8_1_STORED_FIELD_LABELS[field]
    source = "" if value is None else f" (block value {value:.7g})"
    return ValueError(
        f"GGUF Q8_1 cannot store the {label} in FP16: block {index} of {blocks}{source} "
        f"falls outside the finite FP16 range +/-{np.finfo(np.float16).max:g}. "
        "Pack a format whose stored fields cover the block magnitude (for example Q8_0 "
        "or Q8_K), or keep the block in range."
    )


def _check_q8_1_stored_fields(d: np.ndarray, s: np.ndarray) -> None:
    """Reject a Q8_1 block whose FP16 fields cannot hold its values.

    ``block_q8_1`` stores ``d`` and ``s = d * sum(qs)`` as FP16. A block of 32
    values of 3000 has a finite FP16 scale (``d = 23.62``) but a scale-sum of
    96000, so the cast publishes ``inf`` and any reader that folds ``s`` into
    the dot product gets a non-finite result. The block dtype is fixed by the
    format, so the supported input range is narrowed instead of publishing
    those bytes.
    """

    for field, value in enumerate((d, s)):
        with np.errstate(over="ignore", invalid="ignore"):
            representable = np.isfinite(value.astype(np.float16))
        if representable.all():
            continue
        # d and s are per-block (N, 1), so a flat index is the block index.
        flat = ~representable.reshape(-1)
        index = int(np.flatnonzero(flat)[0])
        raise _q8_1_unrepresentable_field(
            field, index, int(value.shape[0]), float(value.reshape(-1)[index])
        )


def _check_packed_q8_1_fields(packed: np.ndarray) -> None:
    """Validate the FP16 ``d``/``s`` header fields of packed Q8_1 bytes.

    Q8_1 is part of the shared ``_GGUF_FP16_HEADER_FIELDS`` table, so this
    historical entry point delegates to the validator that runs on the bytes
    published by every packer.
    """

    # Q8_1 is in the shared table, so one implementation validates ``d`` and
    # the auxiliary ``s`` for every packer.
    _check_packed_fp16_fields(packed, "Q8_1")


# ``qtype -> ((header byte offset, field label), ...)`` for every block format
# that stores a header field as FP16. A non-finite ``d``, ``dmin``, ``m`` or
# Q8_1 ``s`` makes the whole block unreadable: the decoder multiplies it into
# every code, so the block decodes to ``inf``/``NaN``. The field dtype is fixed
# by the format, so the supported input range is narrowed instead of publishing
# those bytes.
#
# The offsets follow the ggml block layouts that the decoders in this module and
# the ``gguf`` reference package read. Formats whose header is FP32 (``Q8_K``),
# FP8/E8M0 (``MXFP4``, ``NVFP4``) or split across nibbles (``IQ1_M``) are not
# listed here; ``IQ1_M`` is validated separately below.
_GGUF_FP16_HEADER_FIELDS = {
    "Q1_0": ((0, "block scale d"),),
    "Q1_0_g128": ((0, "block scale d"),),
    "Q2_0": ((0, "block scale d"),),
    "Q4_0": ((0, "block scale d"),),
    "Q4_1": ((0, "block scale d"), (2, "block min m")),
    "Q5_0": ((0, "block scale d"),),
    "Q5_1": ((0, "block scale d"), (2, "block min m")),
    "Q8_0": ((0, "block scale d"),),
    "Q8_1": ((0, "block scale d"), (2, "auxiliary scale-sum s")),
    "Q2_K": ((80, "block scale d"), (82, "block min dmin")),
    "Q3_K": ((108, "block scale d"),),
    "Q4_K": ((0, "block scale d"), (2, "block min dmin")),
    "Q5_K": ((0, "block scale d"), (2, "block min dmin")),
    "Q6_K": ((208, "block scale d"),),
    "IQ1_S": ((0, "block scale d"),),
    "IQ2_XXS": ((0, "block scale d"),),
    "IQ2_XS": ((0, "block scale d"),),
    "IQ2_S": ((0, "block scale d"),),
    "IQ3_XXS": ((0, "block scale d"),),
    "IQ3_S": ((0, "block scale d"),),
    "IQ4_NL": ((0, "block scale d"),),
    "IQ4_XS": ((0, "block scale d"),),
    "TQ1_0": ((52, "block scale d"),),
    "TQ2_0": ((64, "block scale d"),),
}

# ``block_iq1_m`` has no contiguous FP16 field. Its scale is the 16-bit value
# assembled from the high nibble of each of the four little-endian ``uint16``
# words at the end of the block (``scales``), which the reference decoder then
# reinterprets as ``fp16``. An overflowing scale still publishes ``inf``/``NaN``.
_IQ1_M_SCALE_OFFSETS = (48, 50, 52, 54)


def _simple_unrepresentable_field(qtype: str, label: str, index: int, blocks: int) -> ValueError:
    return ValueError(
        f"GGUF {qtype} cannot store the {label} in FP16: block {index} of {blocks} "
        f"falls outside the finite FP16 range +/-{np.finfo(np.float16).max:g}. "
        "Pack a format whose stored fields cover the block magnitude (for example Q8_K), "
        "or keep the block in range."
    )


def _check_packed_fp16_fields(packed: np.ndarray | torch.Tensor, qtype: str) -> None:
    """Reject published bytes whose FP16 header field is not finite.

    Every format stores its scale (and, where present, ``dmin``/``m``/``s``) by
    casting a finite FP32 value, so a block above the FP16 range publishes
    ``inf`` and decodes to ``inf``/``NaN`` code products. The field dtype is
    fixed by the format, and every packer (the ``gguf`` reference package, the
    NumPy fallback, the native ggml bridge and MLX) emits the same bytes, so the
    range is enforced on the packed header at the shared exit rather than in one
    packer.

    ``packed`` may be the NumPy bytes from ``_pack_gguf_tensor_numpy`` or the
    MLX packer's Torch result, which is why the check reads only the stored
    header bytes.
    """

    fields = _GGUF_FP16_HEADER_FIELDS.get(qtype)
    split_offsets = _IQ1_M_SCALE_OFFSETS if qtype == "IQ1_M" else ()
    if not fields and not split_offsets:
        return
    if torch.is_tensor(packed):
        packed = to_cpu(packed.detach(), dtype=torch.uint8).contiguous().numpy()
    type_size = _GGUF_TYPE_INFO[qtype]["type_size"]
    blocks = np.asarray(packed, dtype=np.uint8).reshape(-1, type_size)
    for offset, label in fields or ():
        # The stored bytes are already non-finite, so no finite value is recoverable.
        stored = blocks[:, offset : offset + 2].copy().view(np.float16).reshape(-1)
        unrepresentable = ~np.isfinite(stored)
        if not unrepresentable.any():
            continue
        raise _simple_unrepresentable_field(
            qtype, label, int(np.flatnonzero(unrepresentable)[0]), int(blocks.shape[0])
        )
    if split_offsets:
        words = np.stack(
            [
                blocks[:, offset : offset + 2].copy().view(np.uint16).reshape(-1)
                for offset in split_offsets
            ],
            axis=1,
        )
        # The first word supplies bits 3..0, then 7..4, 11..8 and 15..12.
        shifts = np.array([12, 8, 4, 0], dtype=np.uint16)
        raw = np.bitwise_or.reduce((words & np.uint16(0xF000)) >> shifts, axis=1).astype(
            np.uint16
        )
        unrepresentable = ~np.isfinite(raw.view(np.float16))
        if unrepresentable.any():
            raise _simple_unrepresentable_field(
                qtype,
                "block scale d",
                int(np.flatnonzero(unrepresentable)[0]),
                int(blocks.shape[0]),
            )


# ``qtype -> (stored d byte offset, stored m byte offset or None)`` for the
# simple blocks that store a bare FP16 scale. Q1_0/Q1_0_g128 use the block's
# mean magnitude as a sign-only scale. Q4_1/Q5_1 also store an FP16 offset
# ``m``; TQ1_0/TQ2_0 keep their scale at the end of the block.
_SIMPLE_FP16_SCALE_FIELDS = {
    "Q1_0": (0, None),
    "Q1_0_g128": (0, None),
    "Q2_0": (0, None),
    "Q4_0": (0, None),
    "Q4_1": (0, 2),
    "Q5_0": (0, None),
    "Q5_1": (0, 2),
    "Q8_0": (0, None),
    "Q8_1": (0, None),
    "IQ4_NL": (0, None),
    "TQ1_0": (52, None),
    "TQ2_0": (64, None),
}


def _simple_scale_underflow_error(qtype: str, index: int, blocks: int, peak: float) -> ValueError:
    return ValueError(
        f"GGUF {qtype} cannot represent block {index} of {blocks} in FP16: "
        f"its nonzero scale/offset underflows the smallest FP16 subnormal "
        f"({float(_FP16_MIN_SUBNORMAL):.3e}) and the block (peak {peak:.3e}) has no "
        "nonzero code after clamping. Pack a format with a wider stored scale "
        "(for example Q8_K or F16), or keep the block in range."
    )


def _repack_simple_blocks(blocks: np.ndarray, qtype: str) -> np.ndarray:
    if qtype in _GGUF_SIGN_ONLY_TYPE_INFO:
        return _gguf_quantize_sign_only(
            blocks,
            block_size=_GGUF_SIGN_ONLY_TYPE_INFO[qtype]["block_size"],
        )
    if qtype == "Q2_0":
        return _gguf_quantize_q2_0(blocks)
    if qtype == "Q4_0":
        return _gguf_quantize_q4_0(blocks)
    if qtype == "Q4_1":
        return _gguf_quantize_q4_1(blocks)
    if qtype == "Q5_0":
        return _gguf_quantize_q5_0(blocks)
    if qtype == "Q5_1":
        return _gguf_quantize_q5_1(blocks)
    if qtype == "Q8_0":
        return _gguf_quantize_q8_0(blocks)
    if qtype == "Q8_1":
        return _gguf_quantize_q8_1(blocks)
    if qtype == "IQ4_NL":
        return _gguf_quantize_iq4_nl(blocks)
    if qtype == "TQ1_0":
        return _gguf_quantize_tq1_0(blocks)
    if qtype == "TQ2_0":
        return _gguf_quantize_tq2_0(blocks)
    raise NotImplementedError(f"Unsupported simple GGUF qtype: {qtype}")


def _repair_simple_scale_underflow(
    weight: np.ndarray,
    packed: np.ndarray,
    qtype: str,
) -> np.ndarray:
    """Rebuild simple blocks whose stored FP16 scale underflowed to zero.

    The ``gguf`` reference quantizer and the native ggml bridge cast a finite
    FP32 block scale directly into a bare FP16 field. A nonzero scale below
    the smallest FP16 subnormal therefore publishes ``d = 0``, and the block
    decodes to all zeros even though its codes were built from the original
    scale. Sign-only Q1_0/Q1_0_g128 blocks store the mean magnitude, so the
    same cast erases a sparse block even when its largest element is
    representable. The scale and codes must be rebuilt together, so this
    repairs only the affected blocks against the source values and leaves
    every in-range block byte-identical.

    A block that still has no nonzero code after clamping cannot be
    represented in the format and raises with its block index instead of
    publishing a silently zeroed block.
    """

    fields = _SIMPLE_FP16_SCALE_FIELDS.get(qtype)
    if fields is None:
        return packed
    info = _GGUF_TYPE_INFO[qtype]
    block_size = info["block_size"]
    type_size = info["type_size"]
    source = np.asarray(weight, dtype=np.float32)
    if source.ndim != 2 or source.shape[1] % block_size != 0:
        return packed

    source_blocks = np.ascontiguousarray(source).reshape(-1, block_size)
    packed_array = np.asarray(packed, dtype=np.uint8)
    blocks = np.ascontiguousarray(packed_array).reshape(-1, type_size)

    d_offset, m_offset = fields
    peaks, nonzero = _block_abs_peaks_and_nonzero(source_blocks)
    stored_d = _stored_fp16_field(blocks, d_offset)
    underflow = nonzero & (stored_d == 0)
    if m_offset is not None:
        stored_m = _stored_fp16_field(blocks, m_offset)
        source_min = source_blocks.min(axis=-1)
        source_max = source_blocks.max(axis=-1)
        underflow = nonzero & (
            ((stored_d == 0) & (source_max != source_min))
            | ((stored_m == 0) & (source_min != 0))
        )

    suspicious = _simple_zero_code_suspects(
        qtype, source_blocks, blocks, d_offset, m_offset, peak=peaks, nonzero=nonzero
    )
    if not underflow.any() and not suspicious.any():
        return packed

    blocks = blocks.copy()
    rows = np.flatnonzero(underflow)
    if rows.size:
        blocks[rows] = _repack_simple_blocks(source_blocks[rows], qtype)

    # A fallback packer can clamp the scale and still round every code to the
    # zero code. Decode only the blocks close enough to zero to be suspect.
    suspicious = _simple_zero_code_suspects(
        qtype, source_blocks, blocks, d_offset, m_offset, peak=peaks, nonzero=nonzero
    )
    check_rows = np.union1d(rows, np.flatnonzero(suspicious))
    if check_rows.size:
        decoded = np.asarray(_dequantize_gguf_tensor_numpy(blocks[check_rows], qtype)).reshape(
            check_rows.size, block_size
        )
        zero_rows = ~np.any(decoded != 0, axis=-1)
        if zero_rows.any():
            check_peaks = peaks[check_rows]
            # Zero is the nearest representable block only when every source
            # value is within half of the smallest nonzero magnitude the format
            # can decode. Stored scales and offsets are FP16 and every code is
            # an integer, so that magnitude is the smallest FP16 subnormal for
            # any scale. The stored scale cannot be the bound: a block is only
            # checked because its peak is below half that scale, so a packer
            # that stores a large scale and rounds every code to zero would
            # always pass. Keep failing closed for those lost codes.
            lost_codes = zero_rows & (check_peaks > _FP16_ZERO_NEAREST_PEAK)
            if lost_codes.any():
                bad = int(check_rows[np.flatnonzero(lost_codes)[0]])
                peak = float(peaks[bad])
                raise _simple_scale_underflow_error(qtype, bad, int(source_blocks.shape[0]), peak)

    return blocks.reshape(packed_array.shape)


def _block_abs_peaks_and_nonzero(
    source_blocks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-block peak magnitude and nonzero mask in bounded chunks."""

    n_blocks, block_size = source_blocks.shape
    peaks = np.empty(n_blocks, dtype=source_blocks.dtype)
    nonzero = np.empty(n_blocks, dtype=bool)
    chunk_blocks = max(1, _GGUF_SCAN_CHUNK_ELEMENTS // max(1, block_size))
    for start in range(0, n_blocks, chunk_blocks):
        end = min(start + chunk_blocks, n_blocks)
        chunk = source_blocks[start:end]
        peaks[start:end] = np.abs(chunk).max(axis=-1)
        nonzero[start:end] = np.any(chunk != 0, axis=-1)
    return peaks, nonzero


def _stored_fp16_field(blocks: np.ndarray, offset: int) -> np.ndarray:
    return blocks[:, offset : offset + 2].copy().view(np.float16).astype(np.float32).reshape(-1)


def _simple_zero_code_suspects(
    qtype: str,
    source_blocks: np.ndarray,
    blocks: np.ndarray,
    d_offset: int,
    m_offset: int | None,
    *,
    peak: np.ndarray | None = None,
    nonzero: np.ndarray | None = None,
) -> np.ndarray:
    """Blocks close enough to zero that every code may have rounded to zero."""

    if peak is None or nonzero is None:
        peak, nonzero = _block_abs_peaks_and_nonzero(source_blocks)
    stored_d = _stored_fp16_field(blocks, d_offset)
    half_scale = np.float32(0.5) * np.abs(stored_d)
    if qtype in ("Q4_1", "Q5_1"):
        assert m_offset is not None
        stored_m = _stored_fp16_field(blocks, m_offset)
        return nonzero & (stored_m == 0) & (stored_d != 0) & (peak < half_scale)
    if qtype == "IQ4_NL":
        # Every codebook entry is nonzero, so a nonzero scale cannot erase the
        # block through a zero code.
        return np.zeros_like(nonzero)
    if qtype in _GGUF_SIGN_ONLY_TYPE_INFO:
        # Every element decodes to +/-d, so a nonzero stored scale cannot
        # erase a nonzero block through a zero code.
        return np.zeros_like(nonzero)
    return nonzero & (stored_d != 0) & (peak < half_scale)


def _gguf_quantize_q8_1(blocks: np.ndarray) -> np.ndarray:
    # block_q8_1 = { fp16 d, fp16 s, int8 qs[32] }; s = sum(d * q), used by
    # upstream dot kernels that fold the scale-sum into int8 dot products.
    rows = blocks.shape[0]
    chunk = 4096
    if rows <= chunk:
        d, s, codes = _quantize_q8_1_chunk(blocks)
        _check_q8_1_stored_fields(d, s)
        out = np.empty((rows, _GGUF_TYPE_INFO["Q8_1"]["type_size"]), dtype=np.uint8)
        out[:, 4:] = codes.reshape(rows, -1)
    else:
        out = np.empty((rows, _GGUF_TYPE_INFO["Q8_1"]["type_size"]), dtype=np.uint8)
        # Keep both fields for global scale-first validation and block indices.
        d = np.empty((rows, 1), dtype=np.float32)
        s = np.empty_like(d)
        for start in range(0, rows, chunk):
            tile = slice(start, start + chunk)
            d[tile], s[tile], out[tile, 4:] = _quantize_q8_1_chunk(blocks[tile])
        _check_q8_1_stored_fields(d, s)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(rows, 2)
    out[:, 2:4] = s.astype(np.float16).view(np.uint8).reshape(rows, 2)
    return out


def _quantize_q8_1_chunk(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    amax = np.abs(blocks).max(axis=1, keepdims=True)
    d = _clamp_fp16_scale(np.where(amax == 0, np.float32(0.0), amax / np.float32(127.0)))
    safe_d = np.where(d == 0, 1.0, d)
    scaled = blocks * (np.float32(1.0) / safe_d)
    magnitude = np.abs(scaled)
    integral = np.trunc(magnitude)
    # ggml's reference uses roundf (ties away from zero), not nearest-even.
    q = np.copysign(integral + (magnitude - integral >= 0.5), scaled).astype(np.int8)
    s = q.astype(np.float32).sum(axis=1, keepdims=True) * d
    return d, s, q.view(np.uint8)


def _gguf_quantize_q8_k(blocks: np.ndarray) -> np.ndarray:
    # A single tiny block can trigger FP64 division. Bound that fallback to
    # 1 MiB per wide plane and write each tile into the final packed array.
    out = np.empty((len(blocks), _GGUF_TYPE_INFO["Q8_K"]["type_size"]), dtype=np.uint8)
    chunk = 512
    for start in range(0, len(blocks), chunk):
        _pack_q8_k_chunk(blocks[start:start + chunk], out[start:start + chunk])
    return out


def _pack_q8_k_chunk(blocks: np.ndarray, out: np.ndarray) -> None:
    # block_q8_K = { fp32 d, int8 qs[256], int16 bsums[16] }; bsums[i] is the
    # int8 code sum of group i (16 elements), used by upstream dot kernels.
    signed_max = np.take_along_axis(blocks, np.abs(blocks).argmax(axis=1, keepdims=True), axis=1)
    nonzero = signed_max != 0
    # ggml derives the stored scale as the reciprocal of -127/peak. For a very
    # small but nonzero peak that reciprocal overflows to Inf in fp32, and
    # 1/Inf is zero even though -peak/127 is a representable subnormal fp32.
    # Keep the reciprocal path wherever it is finite so ordinary blocks stay
    # bit-exact with ggml, and use the direct quotient only for those blocks.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        iscale = np.divide(
            np.float32(-127.0), signed_max, out=np.zeros_like(signed_max), where=nonzero
        )
        reciprocal_overflow = np.isinf(iscale)
        d = np.divide(
            np.float32(1.0),
            iscale,
            out=np.zeros_like(iscale),
            where=nonzero & ~reciprocal_overflow,
        )
    if np.any(reciprocal_overflow):
        direct_d = np.divide(
            -signed_max, np.float32(127.0), out=np.zeros_like(signed_max), where=nonzero
        )
        d = np.where(reciprocal_overflow, direct_d, d)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled = blocks * iscale
    if np.any(reciprocal_overflow):
        # Codes for an overflowing block must come from the stored scale; using
        # the Inf reciprocal would saturate every nonzero element to +/-127.
        # The wide division also keeps a subnormal stored scale usable on hosts
        # that flush subnormal operands.
        safe_d = np.where(d == 0, np.float32(1.0), d)
        direct = blocks.astype(np.float64) / safe_d.astype(np.float64)
        scaled = np.where(reciprocal_overflow, direct, scaled)
    q = np.clip(np.rint(scaled), -127, 127).astype(np.int8)
    bsums = q.reshape(-1, 16, 16).sum(axis=2).astype(np.int16)
    rows = blocks.shape[0]
    out[:, :4] = d.reshape(rows, 1).view(np.uint8).reshape(rows, 4)
    out[:, 4:260] = q.view(np.uint8).reshape(rows, -1)
    out[:, 260:] = bsums.view(np.uint8).reshape(rows, 32)


def _fallback_gguf_quantize(weight: np.ndarray, tensor_qtype: str) -> np.ndarray:
    if weight.ndim != 2:
        raise ValueError(f"GGUF quantization expects a 2D weight matrix, got shape {weight.shape}.")
    qtype_info = _GGUF_TYPE_INFO[tensor_qtype]
    block_size = qtype_info["block_size"]
    if weight.shape[1] % block_size != 0:
        raise ValueError(
            f"GGUF quantization expects the input dimension to be divisible by {block_size}, got {weight.shape[1]}."
        )

    blocks = weight.reshape(-1, block_size)
    if tensor_qtype in _GGUF_SIGN_ONLY_TYPE_INFO:
        quantized_blocks = _gguf_quantize_sign_only(blocks, block_size=block_size)
    elif tensor_qtype == "Q2_0":
        quantized_blocks = _gguf_quantize_q2_0(blocks)
    elif tensor_qtype == "Q4_0":
        quantized_blocks = _gguf_quantize_q4_0(blocks)
    elif tensor_qtype == "Q5_0":
        quantized_blocks = _gguf_quantize_q5_0(blocks)
    elif tensor_qtype == "Q8_0":
        quantized_blocks = _gguf_quantize_q8_0(blocks)
    elif tensor_qtype == "Q4_K":
        quantized_blocks = _gguf_quantize_q4_k(blocks)
    elif tensor_qtype == "Q5_K":
        quantized_blocks = _gguf_quantize_q5_k(blocks)
    elif tensor_qtype == "Q6_K":
        quantized_blocks = _gguf_quantize_q6_k(blocks)
    elif tensor_qtype == "TQ1_0":
        quantized_blocks = _gguf_quantize_tq1_0(blocks)
    elif tensor_qtype == "TQ2_0":
        quantized_blocks = _gguf_quantize_tq2_0(blocks)
    elif tensor_qtype == "MXFP4":
        quantized_blocks = _gguf_quantize_mxfp4(blocks)
    elif tensor_qtype == "Q8_1":
        quantized_blocks = _gguf_quantize_q8_1(blocks)
    elif tensor_qtype == "Q8_K":
        quantized_blocks = _gguf_quantize_q8_k(blocks)
    else:  # pragma: no cover - guarded by class CONSTRAINTS.bits
        raise NotImplementedError(f"Unsupported GGUF qtype: {tensor_qtype}")

    bytes_per_block = qtype_info["type_size"]
    rows = weight.shape[0]
    return quantized_blocks.reshape(rows, (weight.shape[1] // block_size) * bytes_per_block)


def _gguf_quantize(weight: np.ndarray, tensor_qtype: str) -> np.ndarray:
    return _quantize_gguf_tensor_numpy(weight, tensor_qtype)


def _ggml_native_quantize(weight: np.ndarray, tensor_qtype: str) -> np.ndarray | None:
    """Quantize via llama.cpp's ggml runtime; ``None`` when llama-cpp is absent."""

    try:
        from .gguf_cpp import _get_ggml_bridge
    except Exception:
        return None
    try:
        bridge = _get_ggml_bridge()
    except Exception:
        return None
    return bridge.quantize_chunk(weight, tensor_qtype)


def _ggml_native_dequantize(data: np.ndarray, tensor_qtype: str) -> np.ndarray | None:
    """Dequantize via llama.cpp's ggml runtime; ``None`` when llama-cpp is absent."""

    try:
        from .gguf_cpp import _get_ggml_bridge
    except Exception:
        return None
    try:
        bridge = _get_ggml_bridge()
    except Exception:
        return None
    qtype_info = _GGUF_TYPE_INFO.get(tensor_qtype)
    if qtype_info is None:
        return None
    type_size = qtype_info["type_size"]
    block_size = qtype_info["block_size"]
    raw = np.ascontiguousarray(data, dtype=np.uint8)
    if raw.shape[-1] % type_size != 0:
        return None
    out_shape = (*raw.shape[:-1], raw.shape[-1] // type_size * block_size)
    try:
        return bridge.dequantize_rows(raw, tensor_qtype, out_shape)
    except Exception:
        return None


def _resolve_gguf_tensor_qtype(tensor_type) -> str:
    if isinstance(tensor_type, str):
        normalized = tensor_type.strip()
        if normalized in _GGUF_TYPE_INFO or normalized in _GGUF_SIGN_ONLY_TYPE_INFO:
            return normalized
        raise NotImplementedError(f"Unsupported GGUF qtype: {tensor_type}")

    tensor_name = getattr(tensor_type, "name", None)
    if tensor_name in _GGUF_TYPE_INFO or tensor_name in _GGUF_SIGN_ONLY_TYPE_INFO:
        return tensor_name

    try:
        tensor_value = int(tensor_type)
    except (TypeError, ValueError):
        tensor_value = None

    if tensor_value is None:
        raise NotImplementedError(f"Unsupported GGUF qtype: {tensor_type}")

    resolved = _GGUF_TENSOR_QTYPE_BY_VALUE.get(tensor_value)
    if resolved is None:
        raise NotImplementedError(f"Unsupported GGUF qtype value: {tensor_value}")
    return resolved


def _is_prism_q1_0_g128(tensor_type) -> bool:
    return _resolve_gguf_tensor_qtype(tensor_type) in {"Q1_0", PRISM_Q1_0_G128_NAME}


def _dequantize_sign_only_numpy(
    data: np.ndarray,
    *,
    block_size: int,
    type_size: int,
) -> np.ndarray:
    rows = np.asarray(data, dtype=np.uint8)
    if rows.shape[-1] % type_size != 0:
        raise ValueError(
            f"GGUF sign-only row byte width must be divisible by {type_size}, got "
            f"{rows.shape[-1]} for shape {rows.shape}."
        )

    n_blocks = rows.shape[-1] // type_size
    output_cols = n_blocks * block_size
    flat_rows = rows.reshape(-1, rows.shape[-1])
    output = np.empty((flat_rows.shape[0], output_cols), dtype=np.float32)
    if flat_rows.shape[0]:
        row_bytes = output_cols * np.dtype(np.float32).itemsize
        chunk_rows = max(
            1,
            min(
                flat_rows.shape[0],
                _GGUF_SIGN_ONLY_NUMPY_CHUNK_BYTES // max(1, row_bytes),
            ),
        )
        for start in range(0, flat_rows.shape[0], chunk_rows):
            end = min(start + chunk_rows, flat_rows.shape[0])
            blocks = flat_rows[start:end].reshape(-1, n_blocks, type_size)
            scales = np.ascontiguousarray(blocks[..., :2]).view(np.float16).astype(np.float32)[..., 0]
            sign_bits = np.unpackbits(blocks[..., 2:], axis=-1, bitorder="little")
            output[start:end].reshape(end - start, n_blocks, block_size)[...] = np.where(
                sign_bits, scales[..., None], -scales[..., None]
            )
    return output.reshape(*rows.shape[:-1], output_cols)


def _get_sign_only_torch_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    lut = _GGUF_SIGN_ONLY_TORCH_LUT.get(key)
    if lut is None or lut.device != device:
        lut = torch.from_numpy(_GGUF_SIGN_ONLY_LUT).to(device=device, dtype=dtype)
        _GGUF_SIGN_ONLY_TORCH_LUT[key] = lut
    return lut


def _dequantize_sign_only_torch(
    data: np.ndarray | torch.Tensor,
    *,
    block_size: int,
    type_size: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if torch.is_tensor(data):
        rows = data
        if rows.dtype != torch.uint8:
            rows = rows.to(dtype=torch.uint8)
    else:
        rows = torch.from_numpy(np.array(data, dtype=np.uint8, copy=True, order="C"))

    target_device = rows.device if device is None else torch.device(device)
    if rows.device != target_device:
        rows = rows.to(device=target_device, non_blocking=rows.device.type == "cpu" and target_device.type == "cuda")
    if not rows.is_contiguous():
        rows = rows.contiguous()

    if rows.shape[-1] % type_size != 0:
        raise ValueError(
            f"GGUF sign-only row byte width must be divisible by {type_size}, got "
            f"{rows.shape[-1]} for shape {tuple(rows.shape)}."
        )

    n_blocks = rows.shape[-1] // type_size
    output_cols = n_blocks * block_size
    flat_rows = rows.reshape(-1, rows.shape[-1])
    output = torch.empty(
        (flat_rows.shape[0], output_cols), dtype=dtype, device=target_device
    )
    if flat_rows.shape[0]:
        row_bytes = output_cols * torch.empty(0, dtype=dtype).element_size()
        chunk_rows = max(
            1,
            min(
                flat_rows.shape[0],
                _GGUF_SIGN_ONLY_TORCH_CHUNK_BYTES // max(1, row_bytes),
            ),
        )
        sign_lut = _get_sign_only_torch_lut(target_device, dtype)
        for start in range(0, flat_rows.shape[0], chunk_rows):
            end = min(start + chunk_rows, flat_rows.shape[0])
            blocks = flat_rows[start:end].reshape(-1, n_blocks, type_size)
            scales = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1)
            if scales.dtype != dtype:
                scales = scales.to(dtype)
            # The dtype-specific LUT returns signs directly in the output dtype;
            # the in-place scale multiply keeps one chunk plane beside the owned
            # output instead of a widened index plane, int8 gather and product.
            signs = sign_lut[blocks[..., 2:].to(dtype=torch.int64)].reshape(end - start, n_blocks, block_size)
            signs.mul_(scales.unsqueeze(-1))
            output[start:end].copy_(signs.reshape(end - start, output_cols))
            # Drop the 12 MiB sign tile before gathering the next one.
            del signs, scales
    return output.reshape(*rows.shape[:-1], output_cols)


def _dequantize_prism_q1_0_g128(data: np.ndarray) -> np.ndarray:
    return _dequantize_sign_only_numpy(
        data,
        block_size=PRISM_Q1_0_G128_BLOCK_SIZE,
        type_size=PRISM_Q1_0_G128_TYPE_SIZE,
    )


def _dequantize_prism_q1_0_g128_torch(
    data: np.ndarray | torch.Tensor,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return _dequantize_sign_only_torch(
        data,
        block_size=PRISM_Q1_0_G128_BLOCK_SIZE,
        type_size=PRISM_Q1_0_G128_TYPE_SIZE,
        device=device,
        dtype=dtype,
    )


def _quantize_gguf_tensor_numpy(weight: np.ndarray, tensor_qtype) -> np.ndarray:
    resolved_qtype = _resolve_gguf_tensor_qtype(tensor_qtype)
    packed = _pack_gguf_tensor_numpy(weight, resolved_qtype)
    # The reference quantizer and the native bridge write a bare FP16 scale, so
    # a nonzero scale below the smallest subnormal still publishes ``d = 0``.
    # Rebuild those blocks against the source values before validating bytes.
    packed = _repair_simple_scale_underflow(weight, packed, resolved_qtype)
    # Covers whichever packer served the call, including the installed ``gguf``
    # reference quantizer and the native ggml bridge.
    _check_packed_fp16_fields(packed, resolved_qtype)
    return packed


def _pack_gguf_tensor_numpy(weight: np.ndarray, resolved_qtype: str) -> np.ndarray:
    weight = np.asarray(weight)
    info = _GGUF_TYPE_INFO.get(resolved_qtype)
    if (
        info is not None
        and weight.ndim == 2
        and weight.flags.c_contiguous
        and weight.shape[1] > 0
        and weight.shape[1] % info["block_size"] == 0
    ):
        rows, cols = weight.shape
        chunk_rows = max(1, _GGUF_PACK_CHUNK_ELEMENTS // cols)
        if rows > chunk_rows:
            row_bytes = (cols // info["block_size"]) * info["type_size"]
            packed = np.empty((rows, row_bytes), dtype=np.uint8)
            for start in range(0, rows, chunk_rows):
                end = min(start + chunk_rows, rows)
                packed[start:end] = _pack_gguf_tensor_rows(
                    weight[start:end], resolved_qtype
                )
            return packed
    return _pack_gguf_tensor_rows(weight, resolved_qtype)


def _pack_gguf_tensor_rows(weight: np.ndarray, resolved_qtype: str) -> np.ndarray:
    """Pack a row slice; the caller has already bounded the row count."""

    # ggml's native Q8_0 quantizer emits the same bytes as the reference
    # package and is 1.5-1.8x faster on real module shapes. Keep the other
    # formats on the reference order: the native K-quant quantizers are slower
    # (Q4_K is ~6x slower) and are only a fallback.
    if resolved_qtype == "Q8_0":
        packed = _ggml_native_quantize(weight, resolved_qtype)
        if packed is not None:
            return packed
    if _GGUF_AVAILABLE:
        qtype = getattr(gguf_lib.GGMLQuantizationType, resolved_qtype, None)
        try:
            if qtype is not None:
                return gguf_lib.quantize(weight, qtype)
        except NotImplementedError:
            pass
    try:
        return _fallback_gguf_quantize(weight, resolved_qtype)
    except NotImplementedError:
        pass
    packed = _ggml_native_quantize(weight, resolved_qtype)
    if packed is None:
        raise NotImplementedError(
            f"Unsupported GGUF quantize target `{resolved_qtype}`: install "
            "`llama-cpp-python` for native ggml quantization of this format."
        )
    return packed


def _dequantize_q4_k_numpy(qweight: np.ndarray) -> np.ndarray:
    rows = qweight.shape[0]
    type_size = _GGUF_TYPE_INFO["Q4_K"]["type_size"]
    blocks = qweight.reshape(-1, type_size)

    d = blocks[:, :2].view(np.float16).astype(np.float32)
    dmin = blocks[:, 2:4].view(np.float16).astype(np.float32)
    scales = blocks[:, 4:16]
    qs = blocks[:, 16:]

    sc, mins = _unpack_q4_k_scale_min(scales)
    d = (d * sc.astype(np.float32)).reshape((-1, 8, 1))
    dm = (dmin * mins.astype(np.float32)).reshape((-1, 8, 1))

    q = qs.reshape((-1, 4, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    q &= np.uint8(0x0F)
    q = q.reshape((-1, 8, 32))
    out = q.astype(np.float32)
    del q
    out *= d
    out -= dm

    return out.reshape(rows, -1)


def _gguf_dequantized_shape(qweight: np.ndarray, tensor_qtype: str) -> tuple[int, ...]:
    block_size = _GGUF_TYPE_INFO[tensor_qtype]["block_size"]
    type_size = _GGUF_TYPE_INFO[tensor_qtype]["type_size"]
    if qweight.ndim == 0 or qweight.shape[-1] % type_size != 0:
        raise ValueError(
            f"GGUF {tensor_qtype} row byte width must be divisible by {type_size}, got "
            f"{qweight.shape[-1] if qweight.ndim else 0} for shape {qweight.shape}."
        )
    return (*qweight.shape[:-1], qweight.shape[-1] // type_size * block_size)


def _dequantize_q2_0_numpy(qweight: np.ndarray) -> np.ndarray:
    output_shape = _gguf_dequantized_shape(qweight, "Q2_0")
    blocks = qweight.reshape(-1, _GGUF_TYPE_INFO["Q2_0"]["type_size"])
    d = blocks[:, :2].view(np.float16).astype(np.float32)
    qs = blocks[:, 2:].reshape(-1, 16, 1)
    values = qs >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4)
    values &= np.uint8(0x03)
    out = values.reshape(-1, 64).astype(np.float32)
    del values
    out -= 1.0
    out *= d
    return out.reshape(output_shape)


def _dequantize_tq1_0_numpy(qweight: np.ndarray) -> np.ndarray:
    output_shape = _gguf_dequantized_shape(qweight, "TQ1_0")
    blocks = qweight.reshape(-1, _GGUF_TYPE_INFO["TQ1_0"]["type_size"])
    qs, qh, d = blocks[:, :48], blocks[:, 48:52], blocks[:, 52:]
    d = d.view(np.float16).astype(np.float32)
    n_blocks = blocks.shape[0]
    factors = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
    codes = np.empty((n_blocks, 256), dtype=np.uint8)
    qs0 = qs[:, :32].reshape(n_blocks, 1, 32) * factors.reshape(1, 5, 1)
    codes[:, :160] = qs0.reshape(n_blocks, 160)
    del qs0
    qs1 = qs[:, 32:].reshape(n_blocks, 1, 16) * factors.reshape(1, 5, 1)
    codes[:, 160:240] = qs1.reshape(n_blocks, 80)
    del qs1
    qh = qh.reshape(n_blocks, 1, 4) * np.array([1, 3, 9, 27], dtype=np.uint8).reshape(1, 4, 1)
    codes[:, 240:] = qh.reshape(n_blocks, 16)
    del qh
    scaled = codes.astype(np.uint16)
    del codes
    scaled *= np.uint16(3)
    scaled >>= np.uint16(8)
    signed = scaled.astype(np.int8)
    del scaled
    signed -= np.int8(1)
    out = signed.astype(np.float32)
    del signed
    out *= d
    return out.reshape(output_shape)


def _dequantize_tq2_0_numpy(qweight: np.ndarray) -> np.ndarray:
    output_shape = _gguf_dequantized_shape(qweight, "TQ2_0")
    blocks = qweight.reshape(-1, _GGUF_TYPE_INFO["TQ2_0"]["type_size"])
    qs, d = blocks[:, :64], blocks[:, 64:]
    d = d.view(np.float16).astype(np.float32)
    values = qs.reshape(-1, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    values &= np.uint8(0x03)
    out = values.reshape(-1, 256).astype(np.float32)
    del values
    out -= 1.0
    out *= d
    return out.reshape(output_shape)


def _dequantize_mxfp4_numpy(qweight: np.ndarray) -> np.ndarray:
    output_shape = _gguf_dequantized_shape(qweight, "MXFP4")
    blocks = qweight.reshape(-1, _GGUF_TYPE_INFO["MXFP4"]["type_size"])
    d = _gguf_e8m0_to_fp32_half(blocks[:, :1])
    qs = blocks[:, 1:].reshape(-1, 1, 16) >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)
    qs &= np.uint8(0x0F)
    values = _GGUF_FP4_VALUES[qs].reshape(-1, 32)
    del qs
    out = values.astype(np.float32)
    del values
    out *= d
    return out.reshape(output_shape)


def _gguf_ue4m3_to_fp32(values: np.ndarray) -> np.ndarray:
    exponent = ((values >> 3) & 0x0F).astype(np.int32)
    mantissa = (values & 0x07).astype(np.float32)
    decoded = np.where(
        exponent == 0,
        mantissa * (2.0**-9),
        (1.0 + mantissa / 8.0) * (2.0 ** (exponent.astype(np.float32) - 7)),
    )
    return np.where((values == 0) | (values == 0x7F), 0.0, decoded * 0.5)


def _dequantize_nvfp4_numpy(qweight: np.ndarray) -> np.ndarray:
    output_shape = _gguf_dequantized_shape(qweight, "NVFP4")
    blocks = qweight.reshape(-1, _GGUF_TYPE_INFO["NVFP4"]["type_size"])
    scales = _gguf_ue4m3_to_fp32(blocks[:, :4]).reshape(-1, 4, 1)
    qs = blocks[:, 4:].reshape(-1, 4, 8)
    codes = np.empty((qs.shape[0], 4, 16), dtype=np.uint8)
    codes[:, :, :8] = qs & np.uint8(0x0F)
    codes[:, :, 8:] = qs >> np.uint8(4)
    values = _GGUF_FP4_VALUES[codes].reshape(-1, 4, 16)
    del codes
    out = values.astype(np.float32)
    del values
    out *= scales
    return out.reshape(output_shape)


def _dequantize_q5_k_numpy(qweight: np.ndarray) -> np.ndarray:
    rows = qweight.shape[0]
    type_size = _GGUF_TYPE_INFO["Q5_K"]["type_size"]
    blocks = qweight.reshape(-1, type_size)

    d = blocks[:, :2].view(np.float16).astype(np.float32)
    dmin = blocks[:, 2:4].view(np.float16).astype(np.float32)
    scales = blocks[:, 4:16]
    qh = blocks[:, 16:48]
    qs = blocks[:, 48:]

    sc, mins = _unpack_q4_k_scale_min(scales)
    d = (d * sc.astype(np.float32)).reshape((-1, 8, 1))
    dm = (dmin * mins.astype(np.float32)).reshape((-1, 8, 1))

    ql = qs.reshape((-1, 4, 1, 32)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    qh = qh.reshape((-1, 1, 1, 32)) >> np.arange(8, dtype=np.uint8).reshape((1, 1, 8, 1))

    ql &= np.uint8(0x0F)
    qh &= np.uint8(0x01)
    ql = ql.reshape((-1, 8, 32))
    qh = qh.reshape((-1, 8, 32))
    qh <<= np.uint8(4)
    ql |= qh
    del qh
    out = ql.astype(np.float32)
    del ql
    out *= d
    out -= dm

    return out.reshape(rows, -1)


def _dequantize_q6_k_numpy(qweight: np.ndarray) -> np.ndarray:
    rows = qweight.shape[0]
    type_size = _GGUF_TYPE_INFO["Q6_K"]["type_size"]
    blocks = qweight.reshape(-1, type_size)

    ql = blocks[:, :128]
    qh = blocks[:, 128:192]
    scales = blocks[:, 192:208].view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].view(np.float16).astype(np.float32)
    d = (d * scales).reshape((-1, 16, 1))

    ql = ql.reshape((-1, 2, 1, 64)) >> np.array([0, 4], dtype=np.uint8).reshape((1, 1, 2, 1))
    ql &= np.uint8(0x0F)
    ql = ql.reshape((-1, 8, 32))
    qh = qh.reshape((-1, 2, 1, 32)) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape((1, 1, 4, 1))
    qh &= np.uint8(0x03)
    qh = qh.reshape((-1, 8, 32))
    qh <<= np.uint8(4)
    ql |= qh
    del qh
    q = ql.astype(np.int16)
    del ql
    q -= np.int16(32)
    q = q.reshape((-1, 16, 16))
    out = q.astype(np.float32)
    del q
    out *= d
    return out.reshape(rows, -1)


def _dequantize_q8_1_numpy(qweight: np.ndarray) -> np.ndarray:
    # block_q8_1 = { fp16 d, fp16 s, int8 qs[32] }; s is a dot-product
    # auxiliary sum and is unused for weight reconstruction.
    output_shape = _gguf_dequantized_shape(qweight, "Q8_1")
    blocks = qweight.reshape(-1, _GGUF_TYPE_INFO["Q8_1"]["type_size"])
    d = blocks[:, :2].view(np.float16).astype(np.float32)
    q = blocks[:, 4:].view(np.int8).astype(np.float32)
    q *= d
    return q.reshape(output_shape)


def _dequantize_q8_k_numpy(qweight: np.ndarray) -> np.ndarray:
    # block_q8_K = { fp32 d, int8 qs[256], int16 bsums[16] }; bsums is a
    # dot-product auxiliary and is unused for weight reconstruction.
    output_shape = _gguf_dequantized_shape(qweight, "Q8_K")
    blocks = qweight.reshape(-1, _GGUF_TYPE_INFO["Q8_K"]["type_size"])
    d = blocks[:, :4].view(np.float32)
    q = blocks[:, 4:260].view(np.int8).astype(np.float32)
    q *= d
    return q.reshape(output_shape)


_GGUF_RAW_NUMPY_DTYPES = {
    "I8": np.int8,
    "I16": np.int16,
    "I32": np.int32,
    "I64": np.int64,
    "F64": np.float64,
}


def _decode_gguf_bf16(data: np.ndarray) -> np.ndarray:
    """Reinterpret GGUF BF16 storage bytes as little-endian uint16 pairs."""

    array = np.asarray(data)
    if array.dtype == np.uint8:
        if array.ndim == 0 or array.shape[-1] % 2:
            raise ValueError("BF16 byte storage must have an even final dimension")
        rows = np.ascontiguousarray(array).view(np.uint16)
    else:
        rows = np.asarray(array, dtype=np.uint16)
    # One owned uint32 buffer: fill it in place instead of allocating a
    # uint32 copy and a second left-shift result.
    output = np.empty(rows.shape, dtype=np.uint32)
    np.left_shift(rows, np.uint32(16), out=output)
    return output.view(np.float32)


def _dequantize_q5_0_numpy(data: np.ndarray) -> np.ndarray:
    """Decode ggml Q5_0 blocks: fp16 scale, 32 high bits, 16 packed nibbles."""

    rows = np.asarray(data, dtype=np.uint8)
    type_size = _GGUF_TYPE_INFO["Q5_0"]["type_size"]
    blocks = rows.reshape(-1, type_size)
    d = blocks[:, :2].view(np.float16).astype(np.float32)
    qh = blocks[:, 2:6].view(np.uint32).reshape(-1)
    qs = blocks[:, 6:]
    codes = np.empty((blocks.shape[0], 32), dtype=np.uint8)
    codes[:, :16] = qs & np.uint8(0x0F)
    codes[:, 16:] = qs >> np.uint8(4)
    bit_words = np.ascontiguousarray(qh).astype("<u4", copy=False)
    bit_bytes = bit_words.view(np.uint8).reshape(blocks.shape[0], 4)
    high_bits = np.unpackbits(bit_bytes, axis=1, bitorder="little")
    high_bits <<= np.uint8(4)
    codes |= high_bits
    del high_bits
    out = codes.astype(np.float32)
    del codes
    out -= 16.0
    out *= d
    return out.reshape(rows.shape[0], -1)


def _dequantize_f8_e4m3_numpy(qweight: np.ndarray) -> np.ndarray:
    if not hasattr(torch, "float8_e4m3fn"):
        raise NotImplementedError(
            "Dequantizing GGUF F8_E4M3 requires a Torch build with torch.float8_e4m3fn."
        )
    # GGUFReader hands back a read-only view, so copy before wrapping it.
    rows = np.array(qweight, dtype=np.uint8, copy=True, order="C")
    return torch.from_numpy(rows).view(torch.float8_e4m3fn).to(torch.float32).numpy()


def _dequantize_gguf_tensor_numpy(data: np.ndarray, tensor_type) -> np.ndarray:
    # ``data`` may be a strided view (the Triton backend keeps its packed weight
    # in a transposed storage, #4811) and the block decoders reinterpret the
    # last axis, which needs a contiguous buffer.
    data = np.ascontiguousarray(data)
    resolved_qtype = _resolve_gguf_tensor_qtype(tensor_type)

    if resolved_qtype == "F32":
        return np.asarray(data, dtype=np.float32)
    if resolved_qtype == "F8_E4M3":
        return _dequantize_f8_e4m3_numpy(data)
    if resolved_qtype == "F16":
        return np.asarray(data, dtype=np.float16).astype(np.float32)
    if resolved_qtype == "BF16":
        return _decode_gguf_bf16(data)
    raw_dtype = _GGUF_RAW_NUMPY_DTYPES.get(resolved_qtype)
    if raw_dtype is not None:
        return np.asarray(data, dtype=raw_dtype).astype(np.float32)
    if resolved_qtype == "Q4_0":
        rows = np.asarray(data, dtype=np.uint8)
        type_size = _GGUF_TYPE_INFO["Q4_0"]["type_size"]
        blocks = rows.reshape(-1, type_size)
        d = blocks[:, :2].view(np.float16).astype(np.float32)
        qs = blocks[:, 2:]
        out = np.empty((qs.shape[0], 32), dtype=np.float32)
        out[:, :16] = qs & np.uint8(0x0F)
        out[:, 16:] = qs >> np.uint8(4)
        out -= 8.0
        out *= d
        return out.reshape(rows.shape[0], -1)
    if resolved_qtype == "Q5_0":
        return _dequantize_q5_0_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "Q8_0":
        # ggml's SIMD dequantizer is 4-6x faster than the NumPy product and
        # returns the same FP32 values; the NumPy branch stays the fallback.
        dequantized = _ggml_native_dequantize(np.asarray(data, dtype=np.uint8), resolved_qtype)
        if dequantized is not None:
            return dequantized
        rows = np.asarray(data, dtype=np.uint8)
        type_size = _GGUF_TYPE_INFO["Q8_0"]["type_size"]
        blocks = rows.reshape(-1, type_size)
        d = blocks[:, :2].view(np.float16).astype(np.float32)
        q = blocks[:, 2:].view(np.int8).astype(np.float32)
        q *= d
        return q.reshape(rows.shape[0], -1)
    if resolved_qtype == "Q2_0":
        return _dequantize_q2_0_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "Q4_K":
        return _dequantize_q4_k_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "Q5_K":
        return _dequantize_q5_k_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "Q6_K":
        return _dequantize_q6_k_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "TQ1_0":
        return _dequantize_tq1_0_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "TQ2_0":
        return _dequantize_tq2_0_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "MXFP4":
        return _dequantize_mxfp4_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "NVFP4":
        return _dequantize_nvfp4_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "Q1_0":
        return _dequantize_sign_only_numpy(
            data,
            block_size=_GGUF_SIGN_ONLY_TYPE_INFO["Q1_0"]["block_size"],
            type_size=_GGUF_SIGN_ONLY_TYPE_INFO["Q1_0"]["type_size"],
        )
    if resolved_qtype == PRISM_Q1_0_G128_NAME:
        return _dequantize_prism_q1_0_g128(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "Q8_1":
        return _dequantize_q8_1_numpy(np.asarray(data, dtype=np.uint8))
    if resolved_qtype == "Q8_K":
        return _dequantize_q8_k_numpy(np.asarray(data, dtype=np.uint8))

    # Remaining formats (Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, all IQ variants):
    # prefer llama.cpp's native SIMD dequantizer when available, then fall
    # back to the pure-numpy `gguf` reference implementation.
    dequantized = _ggml_native_dequantize(np.asarray(data, dtype=np.uint8), resolved_qtype)
    if dequantized is not None:
        return dequantized
    if _GGUF_AVAILABLE:
        qtype = getattr(gguf_lib.GGMLQuantizationType, resolved_qtype, None)
        if qtype is not None:
            try:
                return gguf_lib.dequantize(np.asarray(data, dtype=np.uint8), qtype)
            except NotImplementedError:
                pass

    raise NotImplementedError(f"Unsupported GGUF qtype: {resolved_qtype}")


class GGUFTorchLinear(WeightOnlyQuantLinear):
    MODEL_FRAME_WEIGHT_SUPPORTED = True
    MODEL_FRAME_WEIGHT_LAYOUT = "in_out"
    MODEL_FRAME_WEIGHT_DTYPE = torch.float32

    # GGUF publishes its quantized block payload as the module's only tensor.
    CHECKPOINT_REQUIRED_BUFFERS = ("qweight",)

    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager runs and an explicit
    # torch.cuda.graph capture succeeds, but dynamo breaks on
    # `tensor.is_inference()` in `tensor_cache_key`, so only EAGER is reachable.
    #
    # The capture claim covers the formats whose dense dequant runs entirely on
    # the device (`GRAPH_CAPTURE_QTYPES`: Q4_0/Q8_0 and the K-quants Q4_K/Q5_K/
    # Q6_K, i.e. the default `q_k_m`). Q2_K/Q3_K and the remaining codebook
    # formats dequantize through numpy on the host, so they cannot be captured;
    # `supports_graph_capture()` answers that per instance (#5014).
    #
    # Compile level: CUDA/BF16 is EAGER, so the class-wide default records the
    # measured CUDA ceiling and CPU is raised through the per-device override.
    # CPU, torch 2.11.0+cu130: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all reach it after two fixes -- the
    # AVX512-BF16/oneDNN capability probes now publish a process-constant bool
    # instead of reading `/proc/cpuinfo` (`open()`) and mutating the global
    # matmul precision under an `RLock` inside the traced region, and
    # `cpu_bf16x3_matmul()` no longer enters that scope while tracing (the
    # compiled path runs IEEE FP32, which is the more accurate direction and far
    # inside the 4-bit quantization error). The CUDA declaration follows the
    # measurement above: declaring base INDUCTOR over-claimed it (#5110).

    #: GGUF tensor types whose eager forward is safe under an explicit
    #: ``torch.cuda.CUDAGraph`` capture. Every other type dequantizes through
    #: numpy on the host and therefore cannot be captured.
    GRAPH_CAPTURE_QTYPES = frozenset({"Q4_0", "Q8_0", "Q4_K", "Q5_K", "Q6_K"})




    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.TRAINING,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        compile_eager_reason="static-cache generate() auto-compile stays off: no CPU win was measured "
            "for this kernel in this change; the INDUCTOR level is opt-in via "
            "optimize() (#4984 policy unchanged).",
        backends=(BACKEND.GGUF_TORCH,),
        methods=(METHOD.GGUF,),
        formats={FORMAT.GGUF: 15},
        bits=(1, 2, 3, 4, 5, 6, 8),
        in_features_divisible_by=(1,),
        out_features_divisible_by=(1,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int8, torch.int16, torch.int32),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16, torch.float32),
    )
    # The fused-vs-dense forward is selected by the static shape gates alone.
    # Timing the two implementations made the arithmetic a module used depend on
    # unrelated CPU/GPU load, so two identical runs returned different logits
    # (#4590). `autotune_enabled` therefore has nothing to decide here.
    AUTOTUNE = False

    QUANT_TYPE = "gguf"
    # Defaults for the fused forward. Per-instance overrides come from
    # ``KernelConfig``; a positive chunk block count is an explicit override and
    # zero selects the byte-budgeted default.
    GGUF_FUSED_CUDA_MAX_ROWS = 32
    GGUF_FUSED_CUDA_MIN_MATRIX_ELEMENTS = 8_388_608
    GGUF_FUSED_CPU_MAX_ROWS = 64
    GGUF_FUSED_CPU_MIN_MATRIX_ELEMENTS = 0
    GGUF_FUSED_CHUNK_BLOCKS = 0
    GGUF_FUSED_CHUNK_BYTES = 32 * 1024 * 1024

    def __init__(
        self,
        bits,
        group_size: int,
        sym: bool,
        desc_act: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        **kwargs,
    ):
        bits_spec, self.gguf_tensor_qtype = _normalize_gguf_bits(bits)
        qtype_info = _GGUF_TYPE_INFO[self.gguf_tensor_qtype]
        self.gguf_block_size = qtype_info["block_size"]
        self.gguf_type_size = qtype_info["type_size"]
        self.padded_in_features = math.ceil(in_features / self.gguf_block_size) * self.gguf_block_size
        kernel = resolve_kernel_config(kwargs.get("kernel") or kwargs.get("backend"))
        self.gguf_fused_cuda_max_rows = kernel.gguf_fused_cuda_max_rows
        self.gguf_fused_cuda_min_matrix_elements = kernel.gguf_fused_cuda_min_matrix_elements
        self.gguf_fused_cpu_max_rows = kernel.gguf_fused_cpu_max_rows
        self.gguf_fused_cpu_min_matrix_elements = kernel.gguf_fused_cpu_min_matrix_elements
        self.gguf_fused_chunk_blocks = kernel.gguf_fused_chunk_blocks
        self.gguf_fused_chunk_bytes = kernel.gguf_fused_chunk_bytes
        self._k_scale_overflow_cache: dict[tuple, bool] = {}
        self._k_scale_overflow_cache_source_key = None
        # Device-resident `uint8` shift tables for the K-quant dequantizers,
        # keyed by `(device.type, device.index)` then by the shift tuple.
        # Rebuilding them per forward is a pageable H2D copy that CUDA graph
        # capture rejects (#5014); `clear_weight_cache` drops them so a device
        # move or a reload rebuilds on the new device.
        self._u8_shift_tables: dict[tuple[str, int | None], dict[tuple[int, ...], torch.Tensor]] = {}

        super().__init__(
            bits=int(bits_spec),
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=kwargs.pop("backend", BACKEND.GGUF_TORCH),
            adapter=adapter,
            register_buffers=False,
            pack_dtype=pack_dtype,
            **kwargs,
        )

        self.bits = bits_spec

        if register_buffers:
            self._allocate_buffers(bias=bias)

    def _bytes_per_row(self) -> int:
        return (self.padded_in_features // self.gguf_block_size) * self.gguf_type_size

    def smooth_block_size(self) -> int:
        return self.gguf_block_size

    def _allocate_buffers(self, *, bias: bool) -> None:
        bytes_per_row = self._bytes_per_row()
        qweight = torch.zeros((self.out_features, bytes_per_row), dtype=torch.uint8)
        if "qweight" in self._buffers:
            self.qweight = qweight
        else:
            self.register_buffer("qweight", qweight)

        if bias:
            # Keep FP32 source/checkpoint bias values before the forward path
            # chooses its compute dtype.
            bias_tensor = torch.zeros(self.out_features, dtype=torch.float32)
            if "bias" in self._buffers:
                self.bias = bias_tensor
            else:
                self.register_buffer("bias", bias_tensor)
        else:
            self.bias = None

    def clear_weight_cache(self) -> None:
        self._k_scale_overflow_cache = {}
        self._k_scale_overflow_cache_source_key = None
        self._u8_shift_tables = {}

    def post_init(self):
        self.clear_weight_cache()
        super().post_init()

    def train(self, mode: bool = True):
        self.clear_weight_cache()
        return super().train(mode=mode)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, bits={self.bits}"
        )

    def _weight_to_matrix(self, linear: nn.Module) -> torch.Tensor:
        return _weight_to_matrix(linear)

    def _pad_pack_rows(self, weight: torch.Tensor) -> torch.Tensor:
        if weight.shape[1] == self.padded_in_features:
            return weight
        if self.gguf_tensor_qtype in _GGUF_SIGN_ONLY_TYPE_INFO:
            return _pad_sign_only_tail(
                weight,
                padded_in_features=self.padded_in_features,
                block_size=self.gguf_block_size,
            )
        return torch.nn.functional.pad(weight, (0, self.padded_in_features - weight.shape[1]))

    def _pack_weight_tensor(
        self,
        linear: nn.Module,
        *,
        smooth: SmoothMethod | None = None,
    ) -> torch.Tensor:
        source = self._weight_to_matrix(linear)
        # Stage FP32 only for the rows the NumPy packer is about to consume.
        # Smoothing and MLX retain their whole-matrix preparation.
        if (
            smooth is None
            and source.device.type in ("cpu", "cuda")
            and source.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and source.ndim == 2
            and source.shape[1] <= self.padded_in_features
            # Aligned contiguous CPU FP32 already feeds NumPy without a copy.
            and not (
                source.dtype == torch.float32
                and source.device.type == "cpu"
                and source.shape[1] == self.padded_in_features
                and source.is_contiguous()
            )
            and source.numel() > _GGUF_PACK_CHUNK_ELEMENTS
            and not _mlx_quantization_available()
        ):
            chunk_rows = max(1, _GGUF_PACK_CHUNK_ELEMENTS // self.padded_in_features)
            packed = np.empty((source.shape[0], self._bytes_per_row()), dtype=np.uint8)
            for start in range(0, source.shape[0], chunk_rows):
                rows = source[start:start + chunk_rows]
                weight = self._pad_pack_rows(to_cpu(rows, dtype=torch.float32)).contiguous()
                packed[start:start + chunk_rows] = _gguf_quantize(weight.numpy(), self.gguf_tensor_qtype)
                del weight
            return torch.from_numpy(packed)

        weight = to_cpu(source, dtype=torch.float32)
        weight = _apply_optional_smoother(
            weight,
            smooth=smooth,
            group_size=self.smooth_block_size(),
            maxq=2 ** int(self.bits) - 1,
        )
        weight = self._pad_pack_rows(weight).contiguous()
        if (
            _mlx_quantization_available()
            and self.gguf_tensor_qtype in MLX_GGUF_QTYPES
            and weight.numel() >= _MLX_GGUF_MIN_ELEMENTS
        ):
            packed = _gguf_quantize_weight_mlx_to_torch(weight, self.gguf_tensor_qtype)
            _check_packed_fp16_fields(packed, self.gguf_tensor_qtype)
            return packed

        quantized = _gguf_quantize(weight.numpy(), self.gguf_tensor_qtype)
        return torch.from_numpy(np.ascontiguousarray(quantized)).to(torch.uint8)

    def pack(self, linear: nn.Module, scales: torch.Tensor, zeros: torch.Tensor, g_idx: torch.Tensor = None):
        self.pack_original(linear=linear, scales=scales, zeros=zeros, g_idx=g_idx)

    def pack_block(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor = None,
        block_in: int = 8192,
        workers: int = 1,
    ):
        del block_in, workers
        self.pack_original(linear=linear, scales=scales, zeros=zeros, g_idx=g_idx)

    def pack_gpu(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor = None,
        *,
        block_in: int = 8192,
        device: torch.device | None = None,
    ):
        del block_in, device
        self.pack_original(linear=linear, scales=scales, zeros=zeros, g_idx=g_idx)

    @torch.inference_mode()
    def pack_original(
        self,
        linear: nn.Module,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        g_idx: torch.Tensor = None,
        *,
        smooth: SmoothMethod | None = None,
    ):
        del scales, zeros, g_idx

        qweight = self._pack_weight_tensor(linear, smooth=smooth)
        expected_shape = (self.out_features, self._bytes_per_row())
        if tuple(qweight.shape) != expected_shape:
            raise RuntimeError(
                f"{self.__class__.__name__} produced an invalid GGUF packed shape {tuple(qweight.shape)}; "
                f"expected {expected_shape} for padded_in_features={self.padded_in_features}."
            )
        if "qweight" in self._buffers:
            self.qweight = qweight
        else:
            self.register_buffer("qweight", qweight)

        if linear.bias is not None:
            bias = to_cpu(linear.bias.detach()).contiguous()
            if "bias" in self._buffers:
                self.bias = bias
            else:
                self.register_buffer("bias", bias)
        else:
            self.bias = None

        self.clear_autotune()
        self.clear_weight_cache()

    def _resolve_dequant_target(
        self,
        *,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> tuple[torch.device, torch.dtype]:
        target_device = self.qweight.device if device is None else torch.device(device)
        target_dtype = torch.float32 if dtype is None else dtype
        if target_dtype not in self.CONSTRAINTS.dtypes:
            supported = ", ".join(str(dt).removeprefix("torch.") for dt in self.CONSTRAINTS.dtypes)
            raise ValueError(
                f"{self.__class__.__name__} only supports GGUF dequantization dtypes {{{supported}}}, got `{target_dtype}`."
            )
        return target_device, target_dtype

    def _reshape_blocks(
        self,
        *,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, int, int]:
        target_device = self.qweight.device if device is None else torch.device(device)
        qweight = self.qweight if self.qweight.device == target_device else self.qweight.to(device=target_device)
        rows = qweight.shape[0]
        num_blocks = qweight.shape[1] // self.gguf_type_size
        blocks = qweight.contiguous().view(rows, num_blocks, self.gguf_type_size)
        return blocks, rows, num_blocks

    def _u8_shift(self, values: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Return the immutable ``uint8`` shift table for ``values`` on ``device``.

        The K-quant dequantizers right-shift packed codes by a fixed vector of
        bit counts. Building that vector with ``torch.tensor(..., device=...)``
        on every forward issues a pageable host-to-device copy per call: an
        explicit ``torch.cuda.graph`` capture of a K-quant layer then fails with
        "Cannot copy between CPU and CUDA tensors during CUDA graph capture
        unless the CPU tensor is pinned", and outside capture the same code
        costs one to three small copies per layer per forward (#5014).

        The tables are two to eight bytes and never change, so keep one
        allocation per device for the module's lifetime. `clear_weight_cache`
        drops them; it only runs on load/train transitions, never per forward,
        so a warmed-up module captures with a stable allocation.
        """

        device = torch.device(device)
        # Key on the device identity rather than on the created tensor:
        # `torch.device("cuda")` has no index while the tensor lands on
        # `cuda:N`, and comparing the two would rebuild the table every call.
        key = (device.type, device.index)
        all_tables = getattr(self, "_u8_shift_tables", None)
        if all_tables is None:
            # A rehomed module (class swap) may not have run `__init__`.
            all_tables = {}
            self._u8_shift_tables = all_tables
        tables = all_tables.get(key)
        if tables is None:
            tables = {}
            all_tables[key] = tables
        table = tables.get(values)
        if table is None:
            table = torch.tensor(values, dtype=torch.uint8, device=device)
            tables[values] = table
        return table

    def supports_graph_capture(self) -> bool:
        """Whether *this* instance's eager forward is CUDA-graph capturable.

        The class declares ``KERNEL_FEATURE.GRAPH_CAPTURE`` for the formats
        whose dequant runs on the device. A checkpoint stored in one of the
        host-dequantized formats (Q2_K/Q3_K and the remaining codebook types)
        still cannot be captured, so callers that capture a specific layer ask
        the instance instead of the class (#5014).

        A subclass that turns the class claim off (``GGUFCppKernel``,
        ``GGUFCudaKernel``) keeps ``False``: this hook may only narrow the
        declaration, never widen it.
        """

        if KERNEL_FEATURE.GRAPH_CAPTURE not in type(self).SUPPORTS:
            return False
        return self.gguf_tensor_qtype in self.GRAPH_CAPTURE_QTYPES

    def _dequantize_q4_0(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_device, target_dtype = self._resolve_dequant_target(device=device, dtype=dtype)
        blocks, rows, _ = self._reshape_blocks(device=target_device)
        return self._dequantize_q4_0_blocks(blocks, target_dtype).reshape(
            rows, self.padded_in_features
        )

    def _dequantize_q4_0_blocks(
        self,
        blocks: torch.Tensor,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        rows, num_blocks = blocks.shape[0], blocks.shape[1]

        d = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1)
        if d.dtype != target_dtype:
            d = d.to(target_dtype)

        qs = blocks[..., 2:]
        half = self.gguf_block_size // 2
        # Fill one target-dtype tensor in place instead of materializing low,
        # high, their concatenation and an int16 code tensor together.
        weight = torch.empty(
            (rows, num_blocks, self.gguf_block_size),
            dtype=target_dtype,
            device=blocks.device,
        )
        weight[..., :half].copy_(torch.bitwise_and(qs, 0x0F))
        weight[..., half:].copy_(_torch_right_shift(qs, 4))
        weight.sub_(8)
        weight.mul_(d.unsqueeze(-1))
        return weight.reshape(rows, num_blocks * self.gguf_block_size)

    def _dequantize_q8_0(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_device, target_dtype = self._resolve_dequant_target(device=device, dtype=dtype)
        blocks, rows, _ = self._reshape_blocks(device=target_device)
        return self._dequantize_q8_0_blocks(blocks, target_dtype).reshape(
            rows, self.padded_in_features
        )

    def _dequantize_q8_0_blocks(
        self,
        blocks: torch.Tensor,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        rows, num_blocks = blocks.shape[0], blocks.shape[1]

        d = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1)
        if d.dtype != target_dtype:
            d = d.to(target_dtype)

        # Reinterpret the packed code bytes in place and cast once into the
        # output buffer; the old cast-then-multiply allocated both.
        codes = blocks.view(torch.int8)[..., 2:]
        weight = torch.empty(
            (rows, num_blocks, self.gguf_block_size),
            dtype=target_dtype,
            device=blocks.device,
        )
        weight.copy_(codes)
        weight.mul_(d.unsqueeze(-1))
        return weight.reshape(rows, num_blocks * self.gguf_block_size)

    def _dequantize_sign_only(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_device, target_dtype = self._resolve_dequant_target(device=device, dtype=dtype)
        weight = _dequantize_sign_only_torch(
            # ``qweight`` may be a permuted-storage view (#4811); the torch
            # helper reshapes it, which needs the canonical contiguous order.
            self.qweight.contiguous(),
            block_size=self.gguf_block_size,
            type_size=self.gguf_type_size,
            device=target_device,
            dtype=target_dtype,
        )
        return weight.reshape(self.out_features, self.padded_in_features)

    def _dequantize_numpy(
        self,
        fn,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_device, target_dtype = self._resolve_dequant_target(device=device, dtype=dtype)
        qweight = to_cpu(self.qweight.detach()).numpy()
        weight = fn(qweight)
        tensor = torch.from_numpy(np.ascontiguousarray(weight))
        if tensor.device != target_device or tensor.dtype != target_dtype:
            tensor = tensor.to(device=target_device, dtype=target_dtype)
        return tensor

    def _dequantize_q4_k_blocks(
        self,
        blocks: torch.Tensor,
        target_dtype: torch.dtype,
        *,
        compute_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        rows, num_blocks = blocks.shape[0], blocks.shape[1]
        if compute_dtype is None:
            compute_dtype = target_dtype

        d = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1).to(compute_dtype)
        dmin = blocks[..., 2:4].contiguous().view(torch.float16).squeeze(-1).to(compute_dtype)
        scales = blocks[..., 4:16]
        qs = blocks[..., 16:]

        sc, mins = _unpack_q4_k_scale_min_torch(scales)
        d = d.unsqueeze(-1) * sc.to(compute_dtype)
        dm = dmin.unsqueeze(-1) * mins.to(compute_dtype)

        q = qs.reshape(rows, num_blocks, 4, 1, 32)
        q = _torch_right_shift(
            q,
            self._u8_shift((0, 4), device=blocks.device).view(1, 1, 1, 2, 1),
        )
        q.bitwise_and_(0x0F)
        q = q.reshape(rows, num_blocks, 8, 32)

        weight = torch.empty_like(q, dtype=compute_dtype)
        weight.copy_(q)
        del q
        weight.mul_(d.unsqueeze(-1))
        weight.sub_(dm.unsqueeze(-1))
        if weight.dtype != target_dtype:
            weight = weight.to(target_dtype)
        return weight.reshape(rows, num_blocks * 256)

    def _dequantize_q5_k_blocks(
        self,
        blocks: torch.Tensor,
        target_dtype: torch.dtype,
        *,
        compute_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        rows, num_blocks = blocks.shape[0], blocks.shape[1]
        if compute_dtype is None:
            compute_dtype = target_dtype

        d = blocks[..., :2].contiguous().view(torch.float16).squeeze(-1).to(compute_dtype)
        dmin = blocks[..., 2:4].contiguous().view(torch.float16).squeeze(-1).to(compute_dtype)
        scales = blocks[..., 4:16]
        qh = blocks[..., 16:48]
        qs = blocks[..., 48:]

        sc, mins = _unpack_q4_k_scale_min_torch(scales)
        d = d.unsqueeze(-1) * sc.to(compute_dtype)
        dm = dmin.unsqueeze(-1) * mins.to(compute_dtype)

        ql = qs.reshape(rows, num_blocks, 4, 1, 32)
        ql = _torch_right_shift(
            ql,
            self._u8_shift((0, 4), device=blocks.device).view(1, 1, 1, 2, 1),
        )
        ql.bitwise_and_(0x0F)
        ql = ql.reshape(rows, num_blocks, 8, 32)

        qh = _torch_right_shift(
            qh.unsqueeze(-2),
            self._u8_shift(tuple(range(8)), device=blocks.device).view(1, 1, 8, 1),
        )
        qh.bitwise_and_(0x01)
        qh.mul_(16)
        ql.bitwise_or_(qh)
        del qh

        weight = torch.empty_like(ql, dtype=compute_dtype)
        weight.copy_(ql)
        del ql
        weight.mul_(d.unsqueeze(-1))
        weight.sub_(dm.unsqueeze(-1))
        if weight.dtype != target_dtype:
            weight = weight.to(target_dtype)
        return weight.reshape(rows, num_blocks * 256)

    def _dequantize_q6_k_blocks(self, blocks: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        rows, num_blocks = blocks.shape[0], blocks.shape[1]

        ql = blocks[..., :128]
        qh = blocks[..., 128:192]
        scales = blocks[..., 192:208].contiguous().view(torch.int8)
        d = blocks[..., 208:210].contiguous().view(torch.float16).squeeze(-1).to(target_dtype)

        ql = ql.reshape(rows, num_blocks, 2, 1, 64)
        ql = _torch_right_shift(
            ql,
            self._u8_shift((0, 4), device=blocks.device).view(1, 1, 1, 2, 1),
        )
        ql.bitwise_and_(0x0F)
        ql = ql.reshape(rows, num_blocks, 8, 32)

        qh = qh.reshape(rows, num_blocks, 2, 1, 32)
        qh = _torch_right_shift(
            qh,
            self._u8_shift((0, 2, 4, 6), device=blocks.device).view(1, 1, 1, 4, 1),
        )
        qh.bitwise_and_(0x03)
        qh = qh.reshape(rows, num_blocks, 8, 32)
        qh.mul_(16)
        ql.bitwise_or_(qh)
        del qh

        q = ql.to(torch.int16)
        del ql
        q.sub_(32)
        # Multiply the two exact integer factors first: |q| <= 32 and
        # |scales| <= 127, so the int16 product cannot overflow and a zero
        # code stays exactly zero. Only then widen to the target dtype, where
        # a genuinely out-of-range weight rounds to inf instead of turning
        # 0 * inf into NaN. Keeping both operands int16 also avoids the much
        # slower mixed int16 x int8 broadcast on ROCm.
        scales_i16 = scales.to(torch.int16)
        q = q.reshape(rows, num_blocks, 16, 16)
        q.mul_(scales_i16.unsqueeze(-1))
        weight = q.to(target_dtype)
        del q
        weight.mul_(d.unsqueeze(-1).unsqueeze(-1))
        return weight.reshape(rows, num_blocks * 256)

    def _dequantize_numpy_rows(
        self,
        qweight: torch.Tensor,
        fn,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        packed = to_cpu(qweight.detach()).numpy()
        weight = fn(packed)
        tensor = torch.from_numpy(np.ascontiguousarray(weight))
        if tensor.device != device or tensor.dtype != dtype:
            tensor = tensor.to(device=device, dtype=dtype)
        return tensor

    def _dequantize_rows(
        self,
        qweight: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        transpose: bool = True,
        k_wide: bool | None = None,
    ) -> torch.Tensor:
        target_device, output_dtype = self._resolve_dequant_target(device=device, dtype=dtype)
        # Q4_K/Q5_K subtract a per-subblock minimum from a scale product. That
        # product can exceed the target range even when the final weight is
        # representable, so those formats compute in FP32 and cast the final
        # result. Other formats only multiply by an integer code; if that
        # product overflows the target dtype, so does the final weight. CPU
        # keeps FP32 reconstruction to match the existing dense fallback.
        compute_dtype = torch.float32 if target_device.type == "cpu" else output_dtype
        dtype = compute_dtype
        rows = qweight.shape[0]

        def moved_rows() -> torch.Tensor:
            if qweight.device == target_device:
                return qweight
            return qweight.to(device=target_device)

        def block_view(rows_qweight: torch.Tensor) -> torch.Tensor:
            num_blocks = qweight.shape[1] // self.gguf_type_size
            return rows_qweight.contiguous().view(rows, num_blocks, self.gguf_type_size)

        if self.gguf_tensor_qtype == "Q4_0":
            weight = self._dequantize_q4_0_blocks(block_view(moved_rows()), dtype)
        elif self.gguf_tensor_qtype == "Q8_0":
            weight = self._dequantize_q8_0_blocks(block_view(moved_rows()), dtype)
        elif self.gguf_tensor_qtype in _GGUF_SIGN_ONLY_TYPE_INFO:
            weight = _dequantize_sign_only_torch(
                moved_rows().contiguous(),
                block_size=self.gguf_block_size,
                type_size=self.gguf_type_size,
                device=target_device,
                dtype=dtype,
            ).reshape(rows, self.padded_in_features)
        elif self.gguf_tensor_qtype == "Q2_0":
            weight = self._dequantize_numpy_rows(
                qweight, _dequantize_q2_0_numpy, device=target_device, dtype=dtype
            )
        elif self.gguf_tensor_qtype in ("Q4_K", "Q5_K"):
            blocks = block_view(moved_rows())
            target_device, target_dtype = self._resolve_dequant_target(
                device=device, dtype=output_dtype
            )
            # Only widen when a scale product can actually leave range. CPU
            # keeps the FP32 dense fallback contract unconditionally.
            wide = (
                k_wide
                if k_wide is not None
                else target_device.type == "cpu"
                or self._k_scale_overflows(blocks, target_dtype)
            )
            compute_dtype = torch.float32 if wide else target_dtype
            if self.gguf_tensor_qtype == "Q4_K":
                weight = self._dequantize_q4_k_blocks(
                    blocks, target_dtype, compute_dtype=compute_dtype
                )
            else:
                weight = self._dequantize_q5_k_blocks(
                    blocks, target_dtype, compute_dtype=compute_dtype
                )
        elif self.gguf_tensor_qtype == "Q6_K":
            blocks = block_view(moved_rows())
            target_device, target_dtype = self._resolve_dequant_target(device=device, dtype=dtype)
            weight = self._dequantize_q6_k_blocks(blocks, target_dtype)
        else:
            weight = self._dequantize_numpy_rows(
                qweight,
                lambda packed: _dequantize_gguf_tensor_numpy(packed, self.gguf_tensor_qtype),
                device=target_device,
                dtype=dtype,
            )
        weight = weight[:, : self.in_features]
        if transpose:
            weight = weight.transpose(0, 1)
            if weight.dtype != output_dtype:
                # One copy both casts and materializes the transposed view.
                return weight.to(output_dtype, memory_format=torch.contiguous_format)
            return weight.contiguous()
        if weight.dtype != output_dtype:
            return weight.to(output_dtype, memory_format=torch.contiguous_format)
        return weight.contiguous()

    def dequantize_weight(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self._dequantize_rows(self.qweight, device=device, dtype=dtype)

    def dequantize_weight_range(
        self,
        start: int,
        stop: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        k_wide: bool | None = None,
    ) -> torch.Tensor:
        """Decode output-feature rows ``[start, stop)`` into ``[in, stop-start]``."""
        start = int(start)
        stop = int(stop)
        if start < 0 or stop > self.out_features or start > stop:
            raise ValueError(
                f"Invalid output row range [{start}, {stop}) for out_features={self.out_features}."
            )
        if start == stop:
            target_device, output_dtype = self._resolve_dequant_target(
                device=device, dtype=dtype
            )
            return torch.empty(
                (self.in_features, 0), dtype=output_dtype, device=target_device
            )
        if k_wide is None:
            target_device, output_dtype = self._resolve_dequant_target(
                device=device, dtype=dtype
            )
            k_wide = self._dense_k_wide(target_device, output_dtype)
        return self._dequantize_rows(
            self.qweight[start:stop],
            device=device,
            dtype=dtype,
            k_wide=k_wide,
        )

    def _dense_k_wide(
        self,
        device: torch.device,
        dtype: torch.dtype,
    ) -> bool | None:
        if self.gguf_tensor_qtype not in ("Q4_K", "Q5_K"):
            return None
        return device.type == "cpu" or self._k_scale_overflows(
            None, dtype, device=device
        )

    def _is_fused_k_forward_candidate(self, x_flat: torch.Tensor) -> bool:
        if x_flat.device.type == "cuda":
            max_rows = self.gguf_fused_cuda_max_rows
            min_matrix_elements = self.gguf_fused_cuda_min_matrix_elements
        elif x_flat.device.type == "cpu":
            max_rows = self.gguf_fused_cpu_max_rows
            min_matrix_elements = self.gguf_fused_cpu_min_matrix_elements
        else:
            return False

        return (
            self.gguf_tensor_qtype in _GGUF_QUANT_QTYPES
            and self.adapter is None
            and not self.training
            and not (torch.is_grad_enabled() and x_flat.requires_grad)
            and max_rows > 0
            and (self.in_features * self.out_features) >= min_matrix_elements
            and x_flat.shape[0] <= max_rows
        )

    def _should_use_fused_k_forward(self, x_flat: torch.Tensor) -> bool:
        """Whether this forward takes the fused K-quant path.

        The decision is a pure function of the module's static shape gates and
        the activation shape. It never times either implementation (#4590): a
        wall-clock race made the arithmetic depend on unrelated process load,
        so the two paths -- which are not bitwise equivalent, the CPU fused
        reduction runs inside ``cpu_bf16x3_matmul()`` while the dense one is
        IEEE FP32 -- produced different logits for the same input.

        Both paths stay within the documented GGUF Torch tolerance of an FP64
        dequantized-weight oracle, so picking one statically is a performance
        decision only. The gates below are tuned offline with
        ``scripts/benchmark_gguf_fused_thresholds.py``.
        """

        return self._is_fused_k_forward_candidate(x_flat)

    def _use_fp32_gguf_weight(
        self,
        activation_dtype: torch.dtype,
        *,
        blocks: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> bool:
        if activation_dtype == torch.bfloat16:
            return True
        if activation_dtype != torch.float16 or self.gguf_tensor_qtype in _GGUF_SIGN_ONLY_TYPE_INFO:
            return False
        if self.gguf_tensor_qtype in ("Q2_0", "Q4_0", "Q8_0", "Q8_K", "Q4_K", "Q5_K", "Q6_K"):
            return self._k_scale_overflows(blocks, activation_dtype, device=device)
        # Other GGUF formats have more complex scale/minimum or codebook math.
        # Reconstruct them wide rather than rounding an out-of-range weight.
        return True

    def _can_tile_dense(
        self,
        x_flat: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        weight_element_bytes: int,
    ) -> bool:
        if self.in_features <= 0 or self.out_features <= 0:
            return False
        if torch.is_grad_enabled() and (
            x_flat.requires_grad or (bias is not None and bias.requires_grad)
        ):
            return False
        if bias is not None and not (
            bias.ndim == 1
            and (bias.shape[0] == self.out_features or bias.numel() == 1)
        ):
            return False
        full_bytes = (
            self.in_features * self.out_features * weight_element_bytes
        )
        return full_bytes > _GGUF_DENSE_TILE_MIN_BYTES

    def _forward_narrow_tiled(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Narrow dense matmul with output-column tiles and row chunks.

        Each tile reconstructs only its own output-feature columns of the
        packed weight and feeds the existing ``matmul_fp32_reduce`` epilogue,
        so rounding, wide-bias and ROCm/CPU rules stay identical while the
        decoded weight and product planes stay bounded.
        """
        rows, in_features = x_flat.shape
        out_features = self.out_features
        dtype = x_flat.dtype
        result = torch.empty(
            (rows, out_features), dtype=dtype, device=x_flat.device
        )
        if rows == 0 or out_features == 0:
            return result
        if bias is not None and bias.device != x_flat.device:
            bias = bias.to(device=x_flat.device)
        element_bytes = torch.empty(0, dtype=dtype).element_size()
        tile_width = _gguf_tile_width(
            in_features,
            out_features,
            element_bytes,
            _GGUF_DENSE_NARROW_TILE_BYTES,
        )
        # ``matmul_fp32_reduce`` stages an FP32 product for CUDA low-precision
        # operands; the public-dtype output tile is smaller.
        product_bytes = max(4, element_bytes)
        k_wide = self._dense_k_wide(x_flat.device, dtype)
        chunk_rows = _gguf_row_chunk_rows(
            rows,
            max(1, tile_width) * product_bytes,
            _GGUF_DENSE_ROW_CHUNK_BYTES,
        )
        for out_start in range(0, out_features, tile_width):
            out_stop = min(out_start + tile_width, out_features)
            weight_tile = self.dequantize_weight_range(
                out_start,
                out_stop,
                device=x_flat.device,
                dtype=dtype,
                k_wide=k_wide,
            )
            bias_tile = _gguf_slice_bias(bias, out_start, out_stop)
            direct = (
                x_flat.device.type == "cuda"
                and not IS_ROCM
                and dtype in (torch.float16, torch.bfloat16)
                and not autocast_active(x_flat.device.type)
                and not dynamo_is_compiling()
                and (
                    bias_tile is None
                    or (
                        bias_tile.ndim == 1
                        and bias_tile.shape[0] == out_stop - out_start
                        and bias_tile.dtype
                        in (torch.float16, torch.bfloat16, torch.float32)
                    )
                )
            )
            for row_start in range(0, rows, chunk_rows):
                row_stop = min(row_start + chunk_rows, rows)
                x_chunk = x_flat[row_start:row_stop]
                if not x_chunk.is_contiguous():
                    x_chunk = x_chunk.contiguous()
                if direct:
                    with fp32_epilogue_context(x_flat.device.type):
                        if bias_tile is not None:
                            product = torch.addmm(
                                _addmm_fp32_bias(bias_tile, x_chunk),
                                x_chunk,
                                weight_tile,
                                out_dtype=torch.float32,
                            )
                        else:
                            product = torch.mm(
                                x_chunk, weight_tile, out_dtype=torch.float32
                            )
                    # The copy casts the FP32 product straight into the
                    # activation-dtype result, avoiding a second tile plane.
                    result[row_start:row_stop, out_start:out_stop].copy_(product)
                    del product
                else:
                    tile = matmul_fp32_reduce(x_chunk, weight_tile, bias=bias_tile)
                    result[row_start:row_stop, out_start:out_stop].copy_(tile)
                    del tile
            del weight_tile
        return result

    def _forward_wide_dequant_tiled(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Wide FP32 reduction over bounded output-column and row tiles.

        Every tile reproduces ``_forward_wide_dequant``: FP32 operands, the
        stored bias promoted into the product dtype and added in place, one
        final cast to the activation dtype, and the CPU non-finite repair
        applied to the tile before it is copied into the result.
        """
        rows, in_features = x_flat.shape
        out_features = self.out_features
        result = torch.empty(
            (rows, out_features), dtype=x_flat.dtype, device=x_flat.device
        )
        if rows == 0 or out_features == 0:
            return result
        if bias is not None and bias.device != x_flat.device:
            bias = bias.to(device=x_flat.device)
        bias_addend = None if bias is None else fp32_bias_operand(bias)
        weight_dtype = torch.float32
        compute_dtype = torch.promote_types(
            torch.promote_types(x_flat.dtype, weight_dtype), torch.float32
        )
        if bias_addend is not None:
            compute_dtype = torch.promote_types(compute_dtype, bias_addend.dtype)
        compute_bytes = torch.empty(0, dtype=compute_dtype).element_size()
        k_wide = self._dense_k_wide(x_flat.device, torch.float32)
        tile_width = _gguf_tile_width(
            in_features,
            out_features,
            torch.float32.itemsize,
            _GGUF_DENSE_WIDE_TILE_BYTES,
        )
        chunk_rows = _gguf_row_chunk_rows(
            rows,
            max(in_features, tile_width) * compute_bytes,
            _GGUF_DENSE_ROW_CHUNK_BYTES,
        )
        # Widen the activation once when every row fits in a single chunk.
        # Repeated per-output-tile casts would multiply the activation traffic
        # without changing the peak, because the widened activation is live
        # beside one weight tile either way.
        wide_x = (
            x_flat.to(
                compute_dtype, memory_format=torch.contiguous_format
            )
            if rows <= chunk_rows and compute_dtype != x_flat.dtype
            else None
        )
        needs_repair = bias is not None and x_flat.device.type == "cpu"
        with fp32_epilogue_context(x_flat.device.type):
            for out_start in range(0, out_features, tile_width):
                out_stop = min(out_start + tile_width, out_features)
                weight_tile = self.dequantize_weight_range(
                    out_start,
                    out_stop,
                    device=x_flat.device,
                    dtype=torch.float32,
                    k_wide=k_wide,
                )
                weight_compute = (
                    weight_tile
                    if weight_tile.dtype == compute_dtype
                    else weight_tile.to(compute_dtype)
                )
                bias_add_tile = _gguf_slice_bias(bias_addend, out_start, out_stop)
                bias_repair_tile = _gguf_slice_bias(bias, out_start, out_stop)
                for row_start in range(0, rows, chunk_rows):
                    row_stop = min(row_start + chunk_rows, rows)
                    x_chunk = x_flat[row_start:row_stop]
                    if not x_chunk.is_contiguous():
                        x_chunk = x_chunk.contiguous()
                    wide_chunk = (
                        wide_x[row_start:row_stop]
                        if wide_x is not None
                        else x_chunk.to(compute_dtype)
                    )
                    product = torch.mm(wide_chunk, weight_compute)
                    if bias_add_tile is not None:
                        product.add_(bias_add_tile)
                    if needs_repair:
                        tile = product.to(x_flat.dtype)
                        del product
                        tile = repair_nonfinite_linear_output(
                            tile, x_chunk, weight_tile, bias_repair_tile
                        )
                        result[row_start:row_stop, out_start:out_stop].copy_(tile)
                        del tile
                    else:
                        # Copying the FP32 tile into the activation-dtype
                        # result casts once, without a separate cast plane.
                        result[row_start:row_stop, out_start:out_stop].copy_(
                            product
                        )
                        del product
                del weight_tile
                del weight_compute
        return result

    def _forward_dequant_matmul(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if (
            x_flat.device.type == "cpu"
            and x_flat.dtype in (torch.float16, torch.bfloat16)
            and bias is not None
        ):
            # CPU autocast would round the FP32 dot to BF16 before the bias
            # can cancel it.  The wide fallback disables that autocast, adds
            # the bias in place, and keeps the weight for the non-finite
            # repair.
            return self._forward_wide_dequant(x_flat, bias)
        if self._use_fp32_gguf_weight(x_flat.dtype, device=x_flat.device):
            return self._forward_wide_dequant(x_flat, bias)
        if self._can_tile_dense(
            x_flat,
            bias,
            weight_element_bytes=torch.empty(0, dtype=x_flat.dtype).element_size(),
        ):
            return self._forward_narrow_tiled(x_flat, bias)
        weight = self.dequantize_weight(device=x_flat.device, dtype=x_flat.dtype)
        return matmul_fp32_reduce(x_flat, weight, bias=bias)

    def _forward_wide_dequant(
        self, x_flat: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        """Wide FP32 fallback with in-place bias add and released weight.

        The dense FP32 weight and FP32 output are already the largest live
        tensors of this fallback.  Adding the bias out of place allocated a
        second full FP32 output while the first was still alive; the bias add
        is elementwise and produces identical bits when applied in place.  On
        non-CPU devices the weight is released before that add and the final
        output cast, so it cannot overlap either stage.  Autograd keeps the
        original out-of-place path.
        """

        needs_wide_autograd = torch.is_grad_enabled() and (
            x_flat.requires_grad
            or (bias is not None and bias.requires_grad)
        )
        if needs_wide_autograd:
            weight = self.dequantize_weight(device=x_flat.device, dtype=torch.float32)
            output = linear_wide_bias(x_flat, weight.t(), bias)
            if bias is not None and x_flat.device.type == "cpu":
                output = repair_nonfinite_linear_output(output, x_flat, weight, bias)
            return output
        if self._can_tile_dense(
            x_flat, bias, weight_element_bytes=torch.float32.itemsize
        ):
            return self._forward_wide_dequant_tiled(x_flat, bias)

        # Keep the temporary dense fallback wide until the output (including
        # bias) is rounded once, even under an ambient autocast.
        weight = self.dequantize_weight(device=x_flat.device, dtype=torch.float32)
        with fp32_epilogue_context(x_flat.device.type):
            if bias is not None and bias.device != x_flat.device:
                bias = bias.to(device=x_flat.device)
            bias_addend = None if bias is None else fp32_bias_operand(bias)
            compute_dtype = torch.promote_types(
                torch.promote_types(x_flat.dtype, weight.dtype), torch.float32
            )
            if bias_addend is not None:
                compute_dtype = torch.promote_types(compute_dtype, bias_addend.dtype)
            if (
                x_flat.device.type == "cuda"
                and compute_dtype == torch.float32
                and x_flat.dtype == weight.dtype
                and x_flat.dtype in (torch.float16, torch.bfloat16)
            ):
                output = torch.mm(x_flat, weight, out_dtype=torch.float32)
            else:
                output = torch.mm(
                    x_flat.to(compute_dtype), weight.to(compute_dtype)
                )
            needs_repair = bias is not None and x_flat.device.type == "cpu"
            if not needs_repair:
                # The GEMM no longer needs the reconstructed weight; releasing
                # it keeps the bias add and cast from overlapping it.
                del weight
            if bias_addend is not None:
                output.add_(bias_addend)
            output = output.to(x_flat.dtype)
            if needs_repair:
                output = repair_nonfinite_linear_output(output, x_flat, weight, bias)
            return output

    def _fused_chunk_blocks(self, num_blocks: int, compute_dtype: torch.dtype) -> int:
        if self.gguf_fused_chunk_blocks > 0:
            return self.gguf_fused_chunk_blocks
        # Budget the widest intermediate: out_features x chunk-K values in the
        # dequantization compute dtype. The GEMM accumulator and its FP32
        # output are bounded by the same rows x columns shape.
        element_bytes = torch.finfo(compute_dtype).bits // 8
        bytes_per_block = self.out_features * self.gguf_block_size * element_bytes
        budget_blocks = self.gguf_fused_chunk_bytes // max(1, bytes_per_block)
        return min(num_blocks, max(1, budget_blocks))

    def _k_scale_overflows(
        self,
        blocks: torch.Tensor | None,
        target_dtype: torch.dtype,
        *,
        device: torch.device | None = None,
    ) -> bool:
        # Cache by the packed source, not by this temporary blocks view. The
        # shared key tracks normal in-place writes and supports inference
        # tensors, which have no version counter and require an explicit clear.
        source_key = tensor_cache_key(self.qweight)
        if source_key != self._k_scale_overflow_cache_source_key:
            self._k_scale_overflow_cache.clear()
            self._k_scale_overflow_cache_source_key = source_key
        shape = (
            tuple(blocks.shape)
            if blocks is not None
            else (self.qweight.shape[0], self.qweight.shape[1] // self.gguf_type_size, self.gguf_type_size)
        )
        key = (shape, target_dtype)
        cached = self._k_scale_overflow_cache.get(key)
        if cached is None:
            if blocks is None:
                blocks, _, _ = self._reshape_blocks(device=device)
            cached = self._compute_k_scale_overflow(blocks, target_dtype)
            self._k_scale_overflow_cache[key] = cached
        return cached

    def _compute_k_scale_overflow(self, blocks: torch.Tensor, target_dtype: torch.dtype) -> bool:
        """True when a guarded GGUF decoded term can leave the target range.

        Q4_K/Q5_K reconstruct `d * scale * code - d_min * min`. Both terms
        peak at `d_max * 63 * code_max`, with `code_max` 15 for Q4_K and 31
        for Q5_K, so a product that still fits at `d * 63` can overflow once
        the code is applied. Bounding `d * 63` alone is therefore unsound and
        lets an out-of-range weight saturate to inf on the narrow path. Only
        the per-block `d`/`d_min` columns and two extremes are inspected, so
        the check stays O(num_blocks) rather than O(weights).

        Q6_K uses signed codes in [-32, 31]. Its per-block bound multiplies
        |d| by the largest absolute signed subscale and 32, allowing the
        chunked and dense CUDA paths to keep finite dots for wide weights.

        Q4_0 and Q8_0 only multiply their FP16 scale by a signed code. Their
        code magnitudes are bounded by 8 and 128 respectively, so inspecting
        the packed block scales detects out-of-range decoded weights without
        dequantizing a full layer.

        Q2_0 uses a signed code in [-1, 2] with an FP16 scale, while Q8_K
        uses a signed int8 code with an FP32 scale. Their overflow bounds are
        2 and 128 times the absolute block scale. Q8_K additionally reports a
        block whose FP32 scale would round its smallest nonzero code to zero
        in FP16, because that erasure happens at decode time, not at pack time.
        """
        if not target_dtype.is_floating_point:
            return True
        if self.gguf_tensor_qtype in ("Q2_0", "Q8_K"):
            if self.gguf_tensor_qtype == "Q2_0":
                d = blocks[..., :2].contiguous().view(torch.float16).float().abs()
                return bool(((d * 2) > torch.finfo(target_dtype).max).any())
            d = blocks[..., :4].contiguous().view(torch.float32).abs()
            if bool(((d * 128) > torch.finfo(target_dtype).max).any()):
                return True
            # Q8_K keeps an FP32 block scale, so a tiny nonzero block survives
            # packing and is only erased when the decoded weights are narrowed
            # to FP16. Inspect the codes only for blocks whose smallest
            # possible magnitude (|d| * 1) rounds to zero; an all-zero block
            # stays narrow.
            tiny = d.reshape(-1) <= float(_FP16_MIN_SUBNORMAL) / 2.0
            if not bool(tiny.any()):
                return False
            # Signed and unsigned bytes share zero. Reduce the strided code
            # view directly so neither codes nor a per-weight mask are copied.
            nonzero = blocks[..., 4:260].any(dim=-1).bool()
            return bool((tiny & nonzero.reshape(-1)).any())
        if self.gguf_tensor_qtype in ("Q4_0", "Q8_0"):
            d = blocks[..., :2].contiguous().view(torch.float16).float().abs()
            # Signed codes reach -8 in Q4_0 and -128 in Q8_0.
            code_max = 8 if self.gguf_tensor_qtype == "Q4_0" else 128
            return bool(((d * code_max) > torch.finfo(target_dtype).max).any())
        if self.gguf_tensor_qtype == "Q6_K":
            d = blocks[..., 208:210].contiguous().view(torch.float16).squeeze(-1).float().abs()
            # The signed byte view shares storage. Widen before abs so -128
            # becomes 128, then reuse that private FP32 allocation.
            subscale = blocks[..., 192:208].view(torch.int8).float().abs_().amax(dim=-1)
            return bool(((d * subscale) * 32 > torch.finfo(target_dtype).max).any())
        code_max = 31.0 if self.gguf_tensor_qtype == "Q5_K" else 15.0
        saturation = code_max * 63.0
        for column in (slice(0, 2), slice(2, 4)):
            raw = blocks[..., column].contiguous().view(torch.float16).reshape(blocks.shape[0], -1)
            peak = raw.to(torch.float32).abs().amax(dim=-1).mul_(saturation)
            if bool((peak > torch.finfo(target_dtype).max).any()):
                return True
        return False

    def _forward_fused_k(
        self,
        x_flat: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_dtype = x_flat.dtype
        is_cpu = x_flat.device.type == "cpu"
        accum_dtype = torch.float32
        # BF16 decoded weights can lose cancellation accuracy; FP16 decoded
        # weights can overflow before a finite dot product is accumulated.
        blocks, _, num_blocks = self._reshape_blocks(device=x_flat.device)
        # FP16 uses a packed bound where available. Other quantized formats
        # reconstruct wide because their FP16 range is not established here.
        use_fp32_operands = is_cpu or self._use_fp32_gguf_weight(target_dtype, blocks=blocks)
        weight_dtype = accum_dtype if use_fp32_operands else target_dtype
        chunk_blocks = self._fused_chunk_blocks(num_blocks, accum_dtype)

        if x_flat.shape[-1] != self.padded_in_features:
            x_work = F.pad(x_flat, (0, self.padded_in_features - x_flat.shape[-1]))
        else:
            x_work = x_flat

        if use_fp32_operands:
            x_work = x_work.to(accum_dtype)
        output = torch.empty((x_flat.shape[0], self.out_features), device=x_flat.device, dtype=accum_dtype)
        precision_context = cpu_bf16x3_matmul() if is_cpu else nullcontext()

        with precision_context:
            for start in range(0, num_blocks, chunk_blocks):
                end = min(start + chunk_blocks, num_blocks)
                block_chunk = blocks[:, start:end, :]

                if self.gguf_tensor_qtype == "Q4_K":
                    weight_chunk = self._dequantize_q4_k_blocks(
                        block_chunk,
                        weight_dtype,
                        compute_dtype=accum_dtype if use_fp32_operands else weight_dtype,
                    )
                elif self.gguf_tensor_qtype == "Q5_K":
                    weight_chunk = self._dequantize_q5_k_blocks(
                        block_chunk,
                        weight_dtype,
                        compute_dtype=accum_dtype if use_fp32_operands else weight_dtype,
                    )
                elif self.gguf_tensor_qtype == "Q6_K":
                    weight_chunk = self._dequantize_q6_k_blocks(block_chunk, weight_dtype)
                elif self.gguf_tensor_qtype == "Q4_0":
                    weight_chunk = self._dequantize_q4_0_blocks(block_chunk, weight_dtype)
                elif self.gguf_tensor_qtype == "Q8_0":
                    weight_chunk = self._dequantize_q8_0_blocks(block_chunk, weight_dtype)
                elif self.gguf_tensor_qtype in _GGUF_SIGN_ONLY_TYPE_INFO:
                    weight_chunk = _dequantize_sign_only_torch(
                        block_chunk.reshape(block_chunk.shape[0], -1),
                        block_size=self.gguf_block_size,
                        type_size=self.gguf_type_size,
                        device=x_flat.device,
                        dtype=weight_dtype,
                    )
                else:
                    # Generic chunked numpy dequant for every remaining GGUF
                    # format; keeps dequantization bounded per chunk.
                    packed_chunk = to_cpu(block_chunk.reshape(block_chunk.shape[0], -1)).numpy()
                    weight_chunk = torch.from_numpy(
                        np.ascontiguousarray(
                            _dequantize_gguf_tensor_numpy(packed_chunk, self.gguf_tensor_qtype)
                        )
                    ).to(device=x_flat.device, dtype=weight_dtype)
                    del packed_chunk

                x_chunk = x_work[
                    :, start * self.gguf_block_size : end * self.gguf_block_size
                ]
                if use_fp32_operands:
                    # beta=0 on the first chunk avoids reading the uninitialized output.
                    output.addmm_(x_chunk, weight_chunk.transpose(0, 1), beta=0 if start == 0 else 1)
                else:
                    # Low-precision operands use tensor cores on CUDA and the
                    # equivalent matrix path on ROCm, while out_dtype keeps
                    # the accumulation and epilogue in FP32.  Writing into the
                    # existing output plane avoids allocating a second output
                    # per chunk.
                    torch.addmm(
                        output,
                        x_chunk,
                        weight_chunk.transpose(0, 1),
                        beta=0 if start == 0 else 1,
                        out_dtype=accum_dtype,
                        out=output,
                    )
                # Drop the decoded chunk before the next iteration allocates
                # its replacement (and before the bias epilogue and cast), so
                # at most one weight chunk is live at a time.
                del weight_chunk, x_chunk

        # The activation copy is no longer needed once the chunks have been
        # consumed; release it before the bias epilogue and final cast.
        del x_work
        if bias is not None:
            bias_addend = bias.to(device=x_flat.device, dtype=accum_dtype)
            if torch.is_grad_enabled() and (output.requires_grad or bias.requires_grad):
                output = output + bias_addend
            else:
                output.add_(bias_addend)

        return output.to(target_dtype)

    def forward(self, x: torch.Tensor):
        # Zero input columns can leave a nonempty output when rows are present.
        if self.in_features == 0 and self.out_features != 0 and x.ndim != 0 and self.input_rows(x) != 0:
            raise RuntimeError(f"{type(self).__name__} requires positive input width when rows are present")

        out = self.empty_linear_output(x, operands=(self.bias,))
        if out is not None:
            return out

        original_shape = x.shape[:-1] + (self.out_features,)
        x_flat = x.reshape(-1, x.shape[-1])

        if self._should_use_fused_k_forward(x_flat):
            output = self._forward_fused_k(x_flat, bias=self.bias)
        else:
            bias = self.bias
            if bias is not None and bias.device != x_flat.device:
                bias = bias.to(device=x_flat.device)
            output = self._forward_dequant_matmul(x_flat, bias=bias)
            if output.dtype != x_flat.dtype:
                output = output.to(dtype=x_flat.dtype)

        return finish_adapter(x_flat, output, self.adapter).reshape(original_shape)


__all__ = ["GGUFTorchLinear"]
