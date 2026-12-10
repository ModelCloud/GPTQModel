# SPDX-FileCopyrightText: 2026 AlpinDale and the nf12 contributors
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF12: lossless 12-bit BF16 weights, codec plus native inference API.

Two layers live here:

* :mod:`gptqmodel_nfx.nf12.codec` -- the pure-Torch reference codec. It is
  importable without CUDA and is what quantization and CPU inference use.
* This module -- the native inference API. Its CUDA libraries are built from
  GPTQModel's vendored sources on first use, so importing it does not
  initialize the full GPT-QModel framework.
"""

from . import codec  # pure-Torch reference codec, also reachable as .codec
from ._library import available, available_ops, has_ops, library_path, load, require
from .api import (
    NF12Weight,
    decode,
    decode_fp32,
    embedding,
    embedding_repeat4,
    encode,
    linear,
    linear_bf16_fp32,
    linear_bf16t,
    linear_fp32,
    linear_fp32_gate_rows,
    linear_fp32_staged_b1,
    linear_staged_b1,
    pack_bf16t,
    prepare_fp32_gate,
    rowmajor_embedding,
    rowmajor_pack,
    sub_fp32,
)
from .moe import (
    NF12MoEWeight,
    encode_moe,
    fused_moe,
    moe_align,
    moe_combine,
    moe_linear,
    moe_linear_bf16t,
    moe_silu_mul,
    pack_bf16t_moe,
)
from .nn import NF12Embedding, NF12Linear, verify_weights


__version__ = "1.1.0"

__all__ = [
    "NF12Embedding",
    "NF12Linear",
    "NF12MoEWeight",
    "NF12Weight",
    "available",
    "available_ops",
    "codec",
    "decode",
    "decode_fp32",
    "embedding",
    "embedding_repeat4",
    "encode",
    "encode_moe",
    "fused_moe",
    "has_ops",
    "library_path",
    "linear",
    "linear_bf16_fp32",
    "linear_bf16t",
    "linear_fp32",
    "linear_fp32_gate_rows",
    "linear_fp32_staged_b1",
    "linear_staged_b1",
    "load",
    "moe_align",
    "moe_combine",
    "moe_linear",
    "moe_linear_bf16t",
    "moe_silu_mul",
    "pack_bf16t",
    "pack_bf16t_moe",
    "prepare_fp32_gate",
    "require",
    "rowmajor_embedding",
    "rowmajor_pack",
    "sub_fp32",
    "verify_weights",
]
