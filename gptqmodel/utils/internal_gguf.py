# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GGUF format: ggml-org/llama.cpp, MIT, https://github.com/ggml-org/llama.cpp

from __future__ import annotations

import math
import os
import stat
import struct
from collections import OrderedDict
from enum import IntEnum
from functools import lru_cache
from typing import Any, Literal, NamedTuple, TypeVar, Union

import numpy as np
import numpy.typing as npt
import pcre
import torch

from ..nn_modules.qlinear.gguf import (
    _decode_gguf_bf16,
    _dequantize_gguf_tensor_numpy,
    _dequantize_sign_only_torch,
    _quantize_gguf_tensor_numpy,
)
from .artifact_security import MAX_TEMPLATE_BYTES, UnsafeModelArtifactError, validate_chat_template
from .kernel import KernelConfig, resolve_kernel_config


__version__ = "0.19.0"

GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
QK_K = 256
READER_SUPPORTED_VERSIONS = (2, GGUF_VERSION)


class GGMLQuantizationType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q1_0_g128 = Q1_0
    Q2_0 = 42
    F8_E4M3 = 43


class GGUFEndian(IntEnum):
    LITTLE = 0
    BIG = 1


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


GGML_QUANT_SIZES: dict[GGMLQuantizationType, tuple[int, int]] = {
    GGMLQuantizationType.F32: (1, 4),
    GGMLQuantizationType.F16: (1, 2),
    GGMLQuantizationType.Q4_0: (32, 2 + 16),
    GGMLQuantizationType.Q4_1: (32, 2 + 2 + 16),
    GGMLQuantizationType.Q5_0: (32, 2 + 4 + 16),
    GGMLQuantizationType.Q5_1: (32, 2 + 2 + 4 + 16),
    GGMLQuantizationType.Q8_0: (32, 2 + 32),
    GGMLQuantizationType.Q8_1: (32, 2 + 2 + 32),
    GGMLQuantizationType.Q2_K: (256, 2 + 2 + QK_K // 16 + QK_K // 4),
    GGMLQuantizationType.Q3_K: (256, 2 + QK_K // 4 + QK_K // 8 + 12),
    GGMLQuantizationType.Q4_K: (256, 2 + 2 + QK_K // 2 + 12),
    GGMLQuantizationType.Q5_K: (256, 2 + 2 + QK_K // 2 + QK_K // 8 + 12),
    GGMLQuantizationType.Q6_K: (256, 2 + QK_K // 2 + QK_K // 4 + QK_K // 16),
    GGMLQuantizationType.Q8_K: (256, 4 + QK_K + QK_K // 8),
    GGMLQuantizationType.IQ2_XXS: (256, 2 + QK_K // 4),
    GGMLQuantizationType.IQ2_XS: (256, 2 + QK_K // 4 + QK_K // 32),
    GGMLQuantizationType.IQ3_XXS: (256, 2 + QK_K // 4 + QK_K // 8),
    GGMLQuantizationType.IQ1_S: (256, 2 + QK_K // 8 + QK_K // 16),
    GGMLQuantizationType.IQ4_NL: (32, 2 + 16),
    GGMLQuantizationType.IQ3_S: (256, 2 + QK_K // 4 + QK_K // 8 + QK_K // 32 + 4),
    GGMLQuantizationType.IQ2_S: (256, 2 + QK_K // 4 + QK_K // 16),
    GGMLQuantizationType.IQ4_XS: (256, 2 + 2 + QK_K // 2 + QK_K // 64),
    GGMLQuantizationType.I8: (1, 1),
    GGMLQuantizationType.I16: (1, 2),
    GGMLQuantizationType.I32: (1, 4),
    GGMLQuantizationType.I64: (1, 8),
    GGMLQuantizationType.F64: (1, 8),
    GGMLQuantizationType.IQ1_M: (256, QK_K // 8 + QK_K // 16 + QK_K // 32),
    GGMLQuantizationType.BF16: (1, 2),
    GGMLQuantizationType.TQ1_0: (256, 2 + 4 * 13),
    GGMLQuantizationType.TQ2_0: (256, 2 + 64),
    GGMLQuantizationType.MXFP4: (32, 1 + 16),
    GGMLQuantizationType.NVFP4: (64, 4 + 32),
    GGMLQuantizationType.Q1_0: (128, 2 + 16),
    GGMLQuantizationType.Q2_0: (64, 2 + 16),
    # ggml 1.0 added the OCP FP8 E4M3 scalar type (ggml/include/ggml.h: 43).
    GGMLQuantizationType.F8_E4M3: (1, 1),
}
_TORCH_SIGN_ONLY_QTYPES: dict[GGMLQuantizationType, tuple[int, int]] = {
    GGMLQuantizationType.Q1_0: GGML_QUANT_SIZES[GGMLQuantizationType.Q1_0],
}

MODEL_ARCH_QWEN3 = "qwen3"
MODEL_ARCH_NAMES = {
    MODEL_ARCH_QWEN3: "qwen3",
}

_GGUF_SCALAR_TO_NP: dict[GGUFValueType, type[np.generic]] = {
    GGUFValueType.UINT8: np.uint8,
    GGUFValueType.INT8: np.int8,
    GGUFValueType.UINT16: np.uint16,
    GGUFValueType.INT16: np.int16,
    GGUFValueType.UINT32: np.uint32,
    GGUFValueType.INT32: np.int32,
    GGUFValueType.FLOAT32: np.float32,
    GGUFValueType.UINT64: np.uint64,
    GGUFValueType.INT64: np.int64,
    GGUFValueType.FLOAT64: np.float64,
    GGUFValueType.BOOL: np.bool_,
}

_DENSE_DECODER_DIRECT_NAME_MAP = {
    "model.token_embedding": "token_embd",
    "model.final_layernorm": "output_norm",
    "model.norm": "output_norm",
    "transformer.token_embedding": "token_embd",
    "transformer.token_embedding_layernorm": "token_embd_norm",
    "transformer.wpe": "position_embd",
    "transformer.final_layernorm": "output_norm",
    "lm_head": "output",
}
_DENSE_DECODER_BLOCK_PATTERNS: tuple[tuple[pcre.Pattern, str], ...] = (
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.q$"), "blk.{bid}.attn_q"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.k$"), "blk.{bid}.attn_k"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.v$"), "blk.{bid}.attn_v"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.out$"), "blk.{bid}.attn_output"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.q_norm$"), "blk.{bid}.attn_q_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.k_norm$"), "blk.{bid}.attn_k_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.gate$"), "blk.{bid}.ffn_gate"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.up$"), "blk.{bid}.ffn_up"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.down$"), "blk.{bid}.ffn_down"),
    (pcre.compile(r"^model\.layers\.(\d+)\.input_layernorm$"), "blk.{bid}.attn_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.post_attn_layernorm$"), "blk.{bid}.ffn_norm"),
)
_GEMMA2_BLOCK_PATTERNS: tuple[tuple[pcre.Pattern, str], ...] = (
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.q$"), "blk.{bid}.attn_q"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.k$"), "blk.{bid}.attn_k"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.v$"), "blk.{bid}.attn_v"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.out$"), "blk.{bid}.attn_output"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.gate$"), "blk.{bid}.ffn_gate"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.up$"), "blk.{bid}.ffn_up"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.down$"), "blk.{bid}.ffn_down"),
    (pcre.compile(r"^model\.layers\.(\d+)\.input_layernorm$"), "blk.{bid}.attn_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.post_attn_layernorm$"), "blk.{bid}.post_attention_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.pre_feedforward_layernorm$"), "blk.{bid}.ffn_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.post_feedforward_layernorm$"), "blk.{bid}.post_ffw_norm"),
)
_GEMMA3_BLOCK_PATTERNS: tuple[tuple[pcre.Pattern, str], ...] = _GEMMA2_BLOCK_PATTERNS + (
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.q_norm$"), "blk.{bid}.attn_q_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.k_norm$"), "blk.{bid}.attn_k_norm"),
)
_PHI3_BLOCK_PATTERNS: tuple[tuple[pcre.Pattern, str], ...] = (
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.fused_qkv$"), "blk.{bid}.attn_qkv"),
    (pcre.compile(r"^model\.layers\.(\d+)\.self_attn\.out$"), "blk.{bid}.attn_output"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.gate_up_proj$"), "blk.{bid}.ffn_up"),
    (pcre.compile(r"^model\.layers\.(\d+)\.mlp\.down$"), "blk.{bid}.ffn_down"),
    (pcre.compile(r"^model\.layers\.(\d+)\.input_layernorm$"), "blk.{bid}.attn_norm"),
    (pcre.compile(r"^model\.layers\.(\d+)\.post_attn_layernorm$"), "blk.{bid}.ffn_norm"),
)
_GPT2_BLOCK_PATTERNS: tuple[tuple[pcre.Pattern, str], ...] = (
    (pcre.compile(r"^transformer\.h\.(\d+)\.input_layernorm$"), "blk.{bid}.attn_norm"),
    (pcre.compile(r"^transformer\.h\.(\d+)\.self_attn\.fused_qkv$"), "blk.{bid}.attn_qkv"),
    (pcre.compile(r"^transformer\.h\.(\d+)\.self_attn\.out$"), "blk.{bid}.attn_output"),
    (pcre.compile(r"^transformer\.h\.(\d+)\.post_attn_layernorm$"), "blk.{bid}.ffn_norm"),
    (pcre.compile(r"^transformer\.h\.(\d+)\.mlp\.up$"), "blk.{bid}.ffn_up"),
    (pcre.compile(r"^transformer\.h\.(\d+)\.mlp\.down$"), "blk.{bid}.ffn_down"),
)
_TENSOR_NAME_PATTERNS_BY_ARCH: dict[str, tuple[tuple[pcre.Pattern, str], ...]] = {
    "llama": _DENSE_DECODER_BLOCK_PATTERNS,
    "mistral": _DENSE_DECODER_BLOCK_PATTERNS,
    "gemma2": _GEMMA2_BLOCK_PATTERNS,
    "gemma3": _GEMMA3_BLOCK_PATTERNS,
    "qwen2": _DENSE_DECODER_BLOCK_PATTERNS,
    "qwen3": _DENSE_DECODER_BLOCK_PATTERNS,
    "phi3": _PHI3_BLOCK_PATTERNS,
    "gpt2": _GPT2_BLOCK_PATTERNS,
}
_TRANSFORMER_H_SUFFIX_MAP: dict[str, dict[str, str]] = {
    "bloom": {
        "input_layernorm": "attn_norm",
        "self_attn.fused_qkv": "attn_qkv",
        "self_attn.out": "attn_output",
        "post_attn_layernorm": "ffn_norm",
        "mlp.up": "ffn_up",
        "mlp.down": "ffn_down",
    },
    "falcon": {
        "input_layernorm": "attn_norm",
        "ln_attn": "attn_norm_2",
        "ln_mlp": "attn_norm",
        "post_attn_layernorm": "ffn_norm",
        "self_attn.fused_qkv": "attn_qkv",
        "self_attn.out": "attn_output",
        "mlp.up": "ffn_up",
        "mlp.down": "ffn_down",
    },
}
_MODEL_LAYER_SUFFIX_MAP: dict[str, dict[str, str]] = {
    "stablelm": {
        "self_attn.q": "attn_q",
        "self_attn.k": "attn_k",
        "self_attn.v": "attn_v",
        "self_attn.out": "attn_output",
        "mlp.gate": "ffn_gate",
        "mlp.up": "ffn_up",
        "mlp.down": "ffn_down",
        "input_layernorm": "attn_norm",
        "post_attn_layernorm": "ffn_norm",
    },
    "starcoder2": {
        "self_attn.q": "attn_q",
        "self_attn.k": "attn_k",
        "self_attn.v": "attn_v",
        "self_attn.out": "attn_output",
        "mlp.up": "ffn_up",
        "mlp.down": "ffn_down",
        "input_layernorm": "attn_norm",
        "post_attn_layernorm": "ffn_norm",
    },
}
_QWEN3_LINEAR_TENSOR_RE = pcre.compile(
    r"^blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$"
)
_GGUF_BITS_ALIAS_BY_QTYPE: dict[GGMLQuantizationType, str] = {
    GGMLQuantizationType.Q1_0: "q1_0",
    GGMLQuantizationType.Q2_0: "q2_0",
    GGMLQuantizationType.Q4_0: "q4_0",
    GGMLQuantizationType.Q4_1: "q4_1",
    GGMLQuantizationType.Q5_0: "q5_0",
    GGMLQuantizationType.Q5_1: "q5_1",
    GGMLQuantizationType.Q8_0: "q8_0",
    GGMLQuantizationType.Q8_1: "q8_1",
    GGMLQuantizationType.Q2_K: "q2_k",
    GGMLQuantizationType.Q3_K: "q3_k",
    GGMLQuantizationType.Q4_K: "q4_k",
    GGMLQuantizationType.Q5_K: "q5_k",
    GGMLQuantizationType.Q6_K: "q6_k",
    GGMLQuantizationType.Q8_K: "q8_k",
    GGMLQuantizationType.IQ1_S: "iq1_s",
    GGMLQuantizationType.IQ1_M: "iq1_m",
    GGMLQuantizationType.IQ2_XXS: "iq2_xxs",
    GGMLQuantizationType.IQ2_XS: "iq2_xs",
    GGMLQuantizationType.IQ2_S: "iq2_s",
    GGMLQuantizationType.IQ3_XXS: "iq3_xxs",
    GGMLQuantizationType.IQ3_S: "iq3_s",
    GGMLQuantizationType.IQ4_NL: "iq4_nl",
    GGMLQuantizationType.IQ4_XS: "iq4_xs",
    GGMLQuantizationType.TQ1_0: "tq1_0",
    GGMLQuantizationType.TQ2_0: "tq2_0",
    GGMLQuantizationType.MXFP4: "mxfp4",
    GGMLQuantizationType.NVFP4: "nvfp4",
}


class GGUFQuantizedCheckpointSpec(NamedTuple):
    model_type: str
    bits_alias: str
    tensor_qtype: GGMLQuantizationType
    lm_head_quantized: bool


def quant_shape_to_byte_shape(shape: tuple[int, ...] | list[int], quant_type: GGMLQuantizationType) -> tuple[int, ...]:
    block_size, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(int(quant_type))]
    if shape[-1] % block_size != 0:
        raise ValueError(
            f"Quantized tensor row size ({shape[-1]}) is not a multiple of {quant_type.name} block size ({block_size})"
        )
    return (*shape[:-1], shape[-1] // block_size * type_size)


def quantize(data: np.ndarray, qtype: GGMLQuantizationType) -> np.ndarray:
    return _quantize_gguf_tensor_numpy(np.asarray(data), GGMLQuantizationType(int(qtype)))


def native_quantized_loader_enabled(policy: KernelConfig | None = None) -> bool:
    """Report whether the native quantized checkpoint parser is selected.

    The choice is a ``KernelConfig`` field, never an environment variable.
    ``None`` reads the policy the current load installed.
    """
    resolved = resolve_kernel_config(policy)
    return bool(resolved.gguf_native_quantized_loader)


def _reader_field_value(reader: "GGUFReader", key: str):
    field = reader.get_field(key)
    if field is None:
        return None
    return field.contents()


def inspect_quantized_checkpoint(
    source: "GGUFReader | os.PathLike[str] | str",
) -> GGUFQuantizedCheckpointSpec | None:
    if hasattr(source, "tensors") and hasattr(source, "get_field"):
        reader = source
    else:
        reader = GGUFReader(source)
    architecture = _reader_field_value(reader, "general.architecture")
    if architecture != MODEL_ARCH_QWEN3:
        return None

    linear_qtypes = {
        GGMLQuantizationType(int(tensor.tensor_type))
        for tensor in reader.tensors
        if _QWEN3_LINEAR_TENSOR_RE.fullmatch(tensor.name)
    }
    if len(linear_qtypes) != 1:
        return None

    tensor_qtype = next(iter(linear_qtypes))
    bits_alias = _GGUF_BITS_ALIAS_BY_QTYPE.get(tensor_qtype)
    if bits_alias is None:
        return None

    lm_head_quantized = any(
        tensor.name == "output.weight" and GGMLQuantizationType(int(tensor.tensor_type)) == tensor_qtype
        for tensor in reader.tensors
    )
    return GGUFQuantizedCheckpointSpec(
        model_type=MODEL_ARCH_QWEN3,
        bits_alias=bits_alias,
        tensor_qtype=tensor_qtype,
        lm_head_quantized=lm_head_quantized,
    )


def _resolve_torch_dequant_device(policy: KernelConfig | None = None) -> torch.device | None:
    """Return the configured Torch dequant target, or ``None`` for the NumPy path.

    An unusable target (an accelerator this process cannot address) is rejected
    rather than silently downgraded: the caller asked for that device, and a
    silent fallback to CPU changes the memory and dtype path of the same load.
    """
    resolved = resolve_kernel_config(policy)
    raw = resolved.gguf_dequant_device
    if raw is None:
        return None

    device = torch.device(raw)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"KernelConfig.gguf_dequant_device={raw!r} requests a CUDA device, but this "
                "process has no available CUDA device."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"KernelConfig.gguf_dequant_device={raw!r} names a device ordinal outside the "
                f"{torch.cuda.device_count()} device(s) this process can address."
            )
    return device


def _resolve_torch_dequant_chunk_rows(
    *,
    packed_row_bytes: int,
    block_size: int,
    type_size: int,
    policy: KernelConfig | None = None,
) -> int:
    output_row_bytes = packed_row_bytes // type_size * block_size * np.dtype(np.float32).itemsize
    if output_row_bytes <= 0:
        return 1

    byte_limit = resolve_kernel_config(policy).gguf_dequant_chunk_bytes
    return max(1, byte_limit // output_row_bytes)


def _dequantize_sign_only_torch_to_numpy(
    data: np.ndarray,
    *,
    block_size: int,
    type_size: int,
    device: torch.device,
    policy: KernelConfig | None = None,
) -> np.ndarray:
    rows = np.asarray(data, dtype=np.uint8)
    if rows.shape[-1] % type_size != 0:
        raise ValueError(
            f"GGUF sign-only row byte width must be divisible by {type_size}, got "
            f"{rows.shape[-1]} for shape {rows.shape}."
        )

    packed_cols = rows.shape[-1]
    output_cols = packed_cols // type_size * block_size
    flat_rows = rows.reshape(-1, packed_cols)
    flat_output = np.empty((flat_rows.shape[0], output_cols), dtype=np.float32)
    chunk_rows = _resolve_torch_dequant_chunk_rows(
        packed_row_bytes=packed_cols,
        block_size=block_size,
        type_size=type_size,
        policy=policy,
    )

    for start in range(0, flat_rows.shape[0], chunk_rows):
        end = min(start + chunk_rows, flat_rows.shape[0])
        chunk = _dequantize_sign_only_torch(
            flat_rows[start:end],
            block_size=block_size,
            type_size=type_size,
            device=device,
            dtype=torch.float32,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device=device)
        # Copy synchronously into the final NumPy allocation. Release this
        # chunk before the next decode allocates its output.
        torch.from_numpy(flat_output[start:end]).copy_(chunk)
        del chunk

    return flat_output.reshape(*rows.shape[:-1], output_cols)


def dequantize_to_torch(
    data: np.ndarray,
    qtype: GGMLQuantizationType,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    resolved_qtype = GGMLQuantizationType(int(qtype))
    target_device = torch.device("cpu") if device is None else torch.device(device)

    sign_only_info = _TORCH_SIGN_ONLY_QTYPES.get(resolved_qtype)
    if sign_only_info is not None:
        block_size, type_size = sign_only_info
        return _dequantize_sign_only_torch(
            np.asarray(data, dtype=np.uint8),
            block_size=block_size,
            type_size=type_size,
            device=target_device,
            dtype=dtype,
        ).contiguous()

    if resolved_qtype == GGMLQuantizationType.F32:
        tensor = torch.from_numpy(np.array(data, dtype=np.float32, copy=True, order="C"))
    elif resolved_qtype == GGMLQuantizationType.F16:
        if (
            dtype == torch.float32
            and isinstance(data, np.ndarray)
            and data.dtype == np.float16
            and data.dtype.isnative
            and data.flags.c_contiguous
        ):
            # ``torch.asarray`` widens directly into the owned FP32 tensor. It
            # accepts the read-only memmap returned by ``GGUFReader`` without an
            # intermediate narrow copy, so the old 32 MiB FP16 staging buffer
            # no longer overlaps the 64 MiB result.
            tensor = torch.asarray(data, dtype=torch.float32)
        elif dtype == torch.float32:
            narrow = torch.from_numpy(np.array(data, dtype=np.float16, copy=True, order="C"))
            tensor = narrow.to(torch.float32)
        else:
            narrow = torch.from_numpy(np.array(data, dtype=np.float16, copy=True, order="C"))
            # A same-dtype destination needs only the owned narrow copy;
            # widening to FP32 first doubles the traffic for no precision
            # gain (#8697).
            tensor = narrow if dtype == torch.float16 else narrow.to(torch.float32)
    elif resolved_qtype == GGMLQuantizationType.BF16:
        if dtype == torch.bfloat16:
            # BF16 bit patterns pass through unchanged; NumPy's FP32 expansion
            # would allocate a full-width copy only to narrow it again (#8697).
            raw = np.asarray(data)
            if raw.dtype == np.uint8:
                bits = np.ascontiguousarray(raw).view(np.uint16)
            else:
                bits = np.ascontiguousarray(raw, dtype=np.uint16)
            tensor = torch.from_numpy(bits.copy()).view(torch.bfloat16)
        else:
            # _decode_gguf_bf16 fills a fresh uint32 buffer in place; copying
            # it again would overlap a second full FP32 output.
            tensor = torch.from_numpy(_decode_gguf_bf16(data))
    else:
        tensor = torch.from_numpy(np.ascontiguousarray(_dequantize_gguf_tensor_numpy(np.asarray(data), resolved_qtype)))

    if tensor.device != target_device or tensor.dtype != dtype:
        tensor = tensor.to(device=target_device, dtype=dtype)
    return tensor.contiguous()


def dequantize(
    data: np.ndarray,
    qtype: GGMLQuantizationType,
    *,
    policy: KernelConfig | None = None,
) -> np.ndarray:
    resolved_qtype = GGMLQuantizationType(int(qtype))
    device = _resolve_torch_dequant_device(policy)
    sign_only_info = _TORCH_SIGN_ONLY_QTYPES.get(resolved_qtype)
    if device is not None and sign_only_info is not None:
        block_size, type_size = sign_only_info
        return _dequantize_sign_only_torch_to_numpy(
            np.asarray(data, dtype=np.uint8),
            block_size=block_size,
            type_size=type_size,
            device=device,
            policy=policy,
        )

    return _dequantize_gguf_tensor_numpy(np.asarray(data), resolved_qtype)


_DENSE_LAYER_SUFFIX = {
    "self_attn.q": "attn_q",
    "self_attn.k": "attn_k",
    "self_attn.v": "attn_v",
    "self_attn.out": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "mlp.gate": "ffn_gate",
    "mlp.up": "ffn_up",
    "mlp.down": "ffn_down",
    "mlp.router": "ffn_gate_inp",
    "mlp.shared_expert.gate": "ffn_gate_shexp",
    "mlp.shared_expert.up": "ffn_up_shexp",
    "mlp.shared_expert.down": "ffn_down_shexp",
    "input_layernorm": "attn_norm",
    "post_attn_layernorm": "ffn_norm",
}
_QWEN35_LAYER_SUFFIX = {
    **_DENSE_LAYER_SUFFIX,
    "post_attn_layernorm": "post_attention_norm",
}
_GPT_OSS_LAYER_SUFFIX = dict(_QWEN35_LAYER_SUFFIX)
_LFM2_LAYER_SUFFIX = {
    **_DENSE_LAYER_SUFFIX,
    "operator_norm": "attn_norm",
    "ffn_norm": "ffn_norm",
    "conv.in_proj": "shortconv.in_proj",
    "conv.out_proj": "shortconv.out_proj",
    "conv.conv": "shortconv.conv",
}
_MAMBA_LAYER_SUFFIX = {
    "norm": "attn_norm",
    "mixer.in_proj": "ssm_in",
    "mixer.out_proj": "ssm_out",
    "mixer.x_proj": "ssm_x",
    "mixer.dt_proj": "ssm_dt",
    "mixer.conv1d": "ssm_conv1d",
    "mixer.A_log": "ssm_a",
    "mixer.D": "ssm_d",
}
_MAMBA_DIRECT_NAME = {
    "backbone.embeddings": "token_embd",
    "backbone.final_layernorm": "output_norm",
    "lm_head": "output",
}
_LFM2_DIRECT_NAME = {
    "model.token_embedding": "token_embd",
    "model.embedding_norm": "token_embd_norm",
    "lm_head": "output",
}
_QWEN35_LINEAR_ATTN_SUFFIX = {
    "A_log": "ssm_a",
    "dt_bias": "ssm_dt.bias",
    "in_proj_a": "ssm_alpha",
    "in_proj_b": "ssm_beta",
    "in_proj_z": "attn_gate",
    "in_proj_qkv": "attn_qkv",
    "conv1d": "ssm_conv1d",
    "norm": "ssm_norm",
    "out_proj": "ssm_out",
}
_LAYER_SUFFIX_MAPS = {
    "qwen2_moe": _DENSE_LAYER_SUFFIX,
    "qwen3_moe": _DENSE_LAYER_SUFFIX,
    "minimax_m2": _DENSE_LAYER_SUFFIX,
    "deci": _DENSE_LAYER_SUFFIX,
    "nemotron": _DENSE_LAYER_SUFFIX,
    "qwen3_5": _QWEN35_LAYER_SUFFIX,
    "qwen3_5_moe": _QWEN35_LAYER_SUFFIX,
    "gpt_oss": _GPT_OSS_LAYER_SUFFIX,
}
_ARCH_ALIASES = {
    "qwen2moe": "qwen2_moe",
    "qwen3moe": "qwen3_moe",
    "gpt-oss": "gpt_oss",
    "minimax-m2": "minimax_m2",
    "qwen35": "qwen3_5",
    "qwen35moe": "qwen3_5_moe",
}


def _split_suffix(name):
    for suffix in (".weight", ".bias"):
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    return name, ""


class _MinimalTensorNameMap:
    def __init__(self, arch: str, n_blocks: int):
        self.arch = arch
        self.n_blocks = n_blocks

    def _layer_prefixes(self):
        if self.arch == "mamba":
            return (("backbone.layers.", _MAMBA_LAYER_SUFFIX),)
        if self.arch == "lfm2":
            return (("model.layers.", _LFM2_LAYER_SUFFIX),)
        suffix_map = _LAYER_SUFFIX_MAPS.get(self.arch)
        if suffix_map is None:
            return ()
        return (("model.layers.", suffix_map),)

    def _direct_map(self):
        if self.arch == "mamba":
            return _MAMBA_DIRECT_NAME
        if self.arch == "lfm2":
            return _LFM2_DIRECT_NAME
        return _DENSE_DECODER_DIRECT_NAME_MAP

    def _map_prefixed(self, name: str, prefix: str, suffix_map: dict[str, str]):
        if not name.startswith(prefix):
            return None
        layer, separator, suffix = name[len(prefix):].partition(".")
        if not separator or not layer.isdigit() or int(layer) >= self.n_blocks:
            return None
        mapped = suffix_map.get(suffix)
        return None if mapped is None else f"blk.{layer}.{mapped}"

    def get_name(self, hf_name: str):
        special = self._special_name(hf_name)
        if special is not None:
            return special

        direct = self._direct_map().get(hf_name)
        if direct is not None:
            return direct

        if self.arch in _TRANSFORMER_H_SUFFIX_MAP:
            return self._map_prefixed(hf_name, "transformer.h.", _TRANSFORMER_H_SUFFIX_MAP[self.arch])
        if self.arch in _MODEL_LAYER_SUFFIX_MAP:
            return self._map_prefixed(hf_name, "model.layers.", _MODEL_LAYER_SUFFIX_MAP[self.arch])
        for prefix, suffix_map in self._layer_prefixes():
            mapped = self._map_prefixed(hf_name, prefix, suffix_map)
            if mapped is not None:
                return mapped

        patterns = _TENSOR_NAME_PATTERNS_BY_ARCH.get(self.arch)
        if patterns is None:
            return None

        for pattern, template in patterns:
            match = pattern.fullmatch(hf_name)
            if match is None:
                continue
            block_id = int(match.group(1))
            if block_id >= self.n_blocks:
                return None
            return template.format(bid=block_id)

        return None

    def _special_name(self, hf_name: str):
        match = pcre.fullmatch(r"model\.layers\.(\d+)\.linear_attn\.(.+)", hf_name)
        if match is not None and self.arch in {"qwen3_5", "qwen3_5_moe"}:
            layer = int(match.group(1))
            if layer < self.n_blocks:
                linear = _QWEN35_LINEAR_ATTN_SUFFIX.get(match.group(2))
                if linear is not None:
                    return f"blk.{layer}.{linear}"
        match = pcre.fullmatch(r"model\.layers\.(\d+)\.self_attn\.sinks", hf_name)
        if match is not None and self.arch == "gpt_oss":
            layer = int(match.group(1))
            if layer < self.n_blocks:
                return f"blk.{layer}.attn_sinks.weight"
        match = pcre.fullmatch(r"model\.layers\.(\d+)\.mlp\.e_score_correction_bias", hf_name)
        if match is not None and self.arch == "minimax_m2":
            layer = int(match.group(1))
            if layer < self.n_blocks:
                return f"blk.{layer}.exp_probs_b.bias"
        return None

    def _part_for(self, base: str, suffix: str):
        if self.arch in {"qwen3_5", "qwen3_5_moe"}:
            if suffix == ".weight" and (
                base == "model.norm"
                or base.endswith(("input_layernorm", "post_attn_layernorm", "self_attn.q_norm", "self_attn.k_norm"))
            ):
                return "subtract_one"
            match = pcre.fullmatch(r"model\.layers\.\d+\.linear_attn\.(.+)", base)
            if match is not None:
                tail = match.group(1)
                if tail == "A_log":
                    return "qwen35_a_log"
                if tail == "dt_bias":
                    return "qwen35_per_head"
                if tail in {"in_proj_a", "in_proj_b"}:
                    return "qwen35_per_head"
                if tail == "in_proj_z":
                    return "qwen35_per_value"
                if tail == "in_proj_qkv":
                    return "qwen35_qkv"
                if tail == "conv1d" and suffix == ".weight":
                    return "qwen35_conv"
                if tail == "out_proj" and suffix == ".weight":
                    return "qwen35_out"
            return None
        if self.arch == "nemotron":
            if suffix == ".weight" and (
                base == "model.norm"
                or base.endswith(("input_layernorm", "post_attn_layernorm"))
            ):
                return "subtract_one"
            return None
        if self.arch == "mamba":
            match = pcre.fullmatch(r"backbone\.layers\.\d+\.mixer\.(.+)", base)
            if match is not None:
                tail = match.group(1)
                if tail == "A_log":
                    return "log_negate"
                if tail == "conv1d" and suffix == ".weight":
                    return "unsqueeze1"
            return None
        if self.arch == "lfm2":
            if suffix == ".weight" and pcre.fullmatch(r"model\.layers\.\d+\.conv\.conv", base):
                return "unsqueeze1"
            return None
        return None

    def _special_source_variants(self, base: str, suffix: str):
        match = pcre.fullmatch(r"model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj", base)
        if match is not None and suffix == "":
            layer = int(match.group(1))
            if layer >= self.n_blocks:
                return ()
            if self.arch == "gpt_oss":
                return (
                    ((f"blk.{layer}.ffn_gate_up_exps.weight", "gpt_oss_fused_gate_up"),),
                    (
                        (f"blk.{layer}.ffn_gate_exps.weight", "gpt_oss_gate"),
                        (f"blk.{layer}.ffn_up_exps.weight", "gpt_oss_up"),
                    ),
                )
            if self.arch == "qwen3_5_moe":
                return (
                    ((f"blk.{layer}.ffn_gate_up_exps.weight", None),),
                    (
                        (f"blk.{layer}.ffn_gate_exps.weight", "moe_gate"),
                        (f"blk.{layer}.ffn_up_exps.weight", "moe_up"),
                    ),
                )
            if self.arch in {"qwen2_moe", "qwen3_moe", "minimax_m2"}:
                return (
                    ((f"blk.{layer}.ffn_gate_up_exps.weight", None),),
                    (
                        (f"blk.{layer}.ffn_gate_exps.weight", "moe_gate"),
                        (f"blk.{layer}.ffn_up_exps.weight", "moe_up"),
                    ),
                )
            return ()

        match = pcre.fullmatch(r"model\.layers\.(\d+)\.mlp\.experts\.gate_up_proj_bias", base)
        if match is not None and suffix == "" and self.arch == "gpt_oss":
            layer = int(match.group(1))
            if layer < self.n_blocks:
                return (
                    (
                        (f"blk.{layer}.ffn_gate_exps.bias", "gpt_oss_gate_bias"),
                        (f"blk.{layer}.ffn_up_exps.bias", "gpt_oss_up_bias"),
                    ),
                )
            return ()

        match = pcre.fullmatch(r"(model\.layers\.(\d+))\.mlp\.experts\.down", base)
        if match is not None and suffix == "":
            layer = int(match.group(2))
            if layer < self.n_blocks and self.arch in {
                "qwen2_moe", "qwen3_moe", "qwen3_5_moe", "minimax_m2", "gpt_oss",
            }:
                part = "gpt_oss_down" if self.arch == "gpt_oss" else None
                return (((f"blk.{layer}.ffn_down_exps.weight", part),),)
            return ()

        match = pcre.fullmatch(r"(model\.layers\.(\d+))\.mlp\.experts\.down_proj_bias", base)
        if match is not None and suffix == "" and self.arch == "gpt_oss":
            layer = int(match.group(2))
            if layer < self.n_blocks:
                return (((f"blk.{layer}.ffn_down_exps.bias", None),),)
            return ()

        match = pcre.fullmatch(
            r"model\.layers\.(\d+)\.mlp\.shared_expert_gate", base
        )
        if match is not None and suffix == ".weight" and self.arch in {"qwen2_moe", "qwen3_5_moe"}:
            layer = int(match.group(1))
            if layer < self.n_blocks:
                return (((f"blk.{layer}.ffn_gate_inp_shexp.weight", "expand0"),),)
            return ()

        match = pcre.fullmatch(
            r"model\.layers\.(\d+)\.linear_attn\.(.+)", base
        )
        if match is not None and self.arch in {"qwen3_5", "qwen3_5_moe"}:
            layer = int(match.group(1))
            tail = match.group(2)
            if layer >= self.n_blocks:
                return ()
            if tail == "A_log" and suffix == "":
                return (((f"blk.{layer}.ssm_a", "qwen35_a_log"),),)
            if tail == "dt_bias" and suffix == "":
                return (((f"blk.{layer}.ssm_dt.bias", "qwen35_per_head"),),)
            if tail == "in_proj_a" and suffix == ".weight":
                return (
                    ((f"blk.{layer}.ssm_beta_alpha.weight", "qwen35_alpha_from_fused"),),
                    ((f"blk.{layer}.ssm_alpha.weight", "qwen35_per_head"),),
                )
            if tail == "in_proj_b" and suffix == ".weight":
                return (
                    ((f"blk.{layer}.ssm_beta_alpha.weight", "qwen35_beta_from_fused"),),
                    ((f"blk.{layer}.ssm_beta.weight", "qwen35_per_head"),),
                )
            if tail == "in_proj_z" and suffix == ".weight":
                return (
                    ((f"blk.{layer}.attn_qkv_gate.weight", "qwen35_z_from_fused"),),
                    ((f"blk.{layer}.attn_gate.weight", "qwen35_per_value"),),
                )
            if tail == "in_proj_qkv" and suffix == ".weight":
                return (
                    ((f"blk.{layer}.attn_qkv_gate.weight", "qwen35_qkv_from_fused"),),
                    ((f"blk.{layer}.attn_qkv.weight", "qwen35_qkv"),),
                )
            if tail == "conv1d" and suffix == ".weight":
                return (((f"blk.{layer}.ssm_conv1d.weight", "qwen35_conv"),),)
            if tail == "norm" and suffix == ".weight":
                return (((f"blk.{layer}.ssm_norm.weight", None),),)
            if tail == "out_proj" and suffix == ".weight":
                return (((f"blk.{layer}.ssm_out.weight", "qwen35_out"),),)
            return ()
        return None

    def get_source_variants(self, hf_name: str):
        base, suffix = _split_suffix(hf_name)
        special = self._special_source_variants(base, suffix)
        if special is not None:
            return special
        gguf_base = self.get_name(base)
        if gguf_base is None:
            return ()
        if suffix and not gguf_base.endswith((".weight", ".bias")):
            gguf_name = gguf_base + suffix
        else:
            gguf_name = gguf_base
        return (((gguf_name, self._part_for(base, suffix)),),)

    def get_sources(self, hf_name: str):
        variants = self.get_source_variants(hf_name)
        return variants[0] if variants else ()


def get_tensor_name_map(arch, n_blocks: int):
    arch = _ARCH_ALIASES.get(str(arch), str(arch))
    return _MinimalTensorNameMap(arch, int(n_blocks))


class ReaderField(NamedTuple):
    offset: int
    name: str
    parts: list[npt.NDArray[Any]]
    data: list[int]
    types: list[GGUFValueType]

    def contents(self, index_or_slice: int | slice = slice(None)) -> Any:
        if not self.types:
            return None

        def _to_string(part: npt.NDArray[Any]) -> str:
            return part.tobytes().decode("utf-8")

        main_type = self.types[0]
        if main_type == GGUFValueType.ARRAY:
            sub_type = self.types[-1]
            indices = self.data[index_or_slice]
            if isinstance(index_or_slice, int):
                index_items = [indices]
            else:
                index_items = list(indices)

            if sub_type == GGUFValueType.STRING:
                values = [_to_string(self.parts[idx]) for idx in index_items]
            else:
                values = [self.parts[idx].tolist()[0] for idx in index_items]
            return values[0] if isinstance(index_or_slice, int) else values

        if main_type == GGUFValueType.STRING:
            return _to_string(self.parts[-1])
        return self.parts[-1].tolist()[0]


class ReaderTensor(NamedTuple):
    name: str
    tensor_type: GGMLQuantizationType
    shape: npt.NDArray[np.uint32]
    n_elements: int
    n_bytes: int
    data_offset: int
    data: npt.NDArray[Any]
    field: ReaderField


class GGUFReader:
    byte_order: Literal["I", "S"] = "I"
    alignment: int = GGUF_DEFAULT_ALIGNMENT
    data_offset: int

    _DT = TypeVar("_DT", bound=npt.DTypeLike)

    def __init__(self, path: os.PathLike[str] | str, mode: Literal["r", "r+", "c"] = "r", *, _inspect_only=False):
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise UnsafeModelArtifactError("Unsafe GGUF: expected a regular file")
        self.data = np.memmap(path, mode=mode)
        self._inspect_only = _inspect_only
        self._array_items = 0
        self.fields: OrderedDict[str, ReaderField] = OrderedDict()
        self.tensors: list[ReaderTensor] = []

        offset = 0
        if self._get(offset, np.uint32, override_order="<")[0] != GGUF_MAGIC:
            raise ValueError("GGUF magic invalid")
        offset += 4

        version_array = self._get(offset, np.uint32)
        if version_array[0] & 0xFFFF == 0:
            self.byte_order = "S"
            version_array = version_array.view(version_array.dtype.newbyteorder(self.byte_order))
        version = int(version_array[0])
        if version not in READER_SUPPORTED_VERSIONS:
            raise ValueError(f"Unsupported GGUF version {version}")
        self.endianess = GGUFEndian.BIG if self.byte_order == "S" else GGUFEndian.LITTLE
        offset += self._push_field(ReaderField(offset, "GGUF.version", [version_array], [0], [GGUFValueType.UINT32]))

        counts = self._get(offset, np.uint64, 2)
        offset += self._push_field(ReaderField(offset, "GGUF.tensor_count", [counts[:1]], [0], [GGUFValueType.UINT64]))
        offset += self._push_field(ReaderField(offset, "GGUF.kv_count", [counts[1:]], [0], [GGUFValueType.UINT64]))
        tensor_count, kv_count = (int(counts[0]), int(counts[1]))

        if tensor_count > 100_000 or kv_count > 100_000:
            raise UnsafeModelArtifactError("Unsafe GGUF: excessive tensor or metadata count")
        offset = self._read_metadata_fields(offset, kv_count)
        offset, tensor_fields = self._read_tensor_fields(offset, tensor_count)

        alignment_field = self.fields.get("general.alignment")
        if alignment_field is not None:
            if alignment_field.types != [GGUFValueType.UINT32]:
                raise ValueError("Bad type for general.alignment field")
            self.alignment = int(alignment_field.parts[-1][0])
            if self.alignment == 0 or (self.alignment & (self.alignment - 1)) != 0:
                raise ValueError("Invalid alignment: expected a non-zero power of two")
            if self.alignment > 1024 * 1024:
                raise UnsafeModelArtifactError("Unsafe GGUF: alignment exceeds the inspection limit")

        data_start = offset + (-offset % self.alignment)
        if tensor_fields or offset != len(self.data):
            self._check_padding(offset, data_start)
        else:
            data_start = offset  # An unpadded, metadata-only file.
        self.data_offset = data_start
        self._read_tensors(data_start, tensor_fields)

        end = data_start
        for tensor in sorted(self.tensors, key=lambda t: (t.data_offset, t.n_bytes)):
            self._check_padding(end, tensor.data_offset)
            end = tensor.data_offset + tensor.n_bytes
        if end != len(self.data):
            self._check_padding(end, len(self.data))

    def _check_padding(self, end: int, next_offset: int) -> None:
        if next_offset != end + (-end % self.alignment) or next_offset > len(self.data):
            raise UnsafeModelArtifactError("Unsafe GGUF: unexpected gap, overlap or trailing data")
        if self.data[end:next_offset].any():
            raise UnsafeModelArtifactError("Unsafe GGUF: nonzero alignment padding")

    def get_field(self, key: str) -> Union[ReaderField, None]:
        return self.fields.get(key)

    def get_tensor(self, idx: int) -> ReaderTensor:
        return self.tensors[idx]

    def _get(
        self,
        offset: int,
        dtype: npt.DTypeLike,
        count: int = 1,
        override_order: None | Literal["I", "S", "<"] = None,
    ) -> npt.NDArray[Any]:
        count = int(count)
        itemsize = int(np.empty([], dtype=dtype).itemsize)
        end_offset = offset + itemsize * count
        if end_offset > len(self.data):
            raise UnsafeModelArtifactError("Unsafe GGUF: declared data extends beyond end of file")
        array = self.data[offset:end_offset].view(dtype=dtype)[:count]
        return array.view(array.dtype.newbyteorder(self.byte_order if override_order is None else override_order))

    def _push_field(self, field: ReaderField, *, include_size: bool = True) -> int:
        if field.name in self.fields:
            raise KeyError(f"Duplicate GGUF field `{field.name}` at offset {field.offset}")
        self.fields[field.name] = field
        return sum(int(part.nbytes) for part in field.parts) if include_size else 0

    def _read_string(self, offset: int) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint8]]:
        length = self._get(offset, np.uint64)
        return length, self._get(offset + 8, np.uint8, length[0])

    def _parse_value(
        self,
        offset: int,
        raw_type: int,
    ) -> tuple[int, list[npt.NDArray[Any]], list[int], list[GGUFValueType]]:
        value_type = GGUFValueType(raw_type)
        if value_type == GGUFValueType.STRING:
            parts = list(self._read_string(offset))
            return sum(int(part.nbytes) for part in parts), parts, [1], [value_type]

        scalar_dtype = _GGUF_SCALAR_TO_NP.get(value_type)
        if scalar_dtype is not None:
            value = self._get(offset, scalar_dtype)
            return int(value.nbytes), [value], [0], [value_type]

        if value_type == GGUFValueType.ARRAY:
            inner_type = self._get(offset, np.uint32)
            inner_count = self._get(offset + int(inner_type.nbytes), np.uint64)
            count = int(inner_count[0])
            self._array_items += count
            if self._array_items > 4_000_000 or inner_type[0] == GGUFValueType.ARRAY:
                raise UnsafeModelArtifactError("Unsafe GGUF: excessive or nested metadata array")
            parts: list[npt.NDArray[Any]] = [inner_type, inner_count]
            data_indices: list[int] = []
            types = [value_type]
            cursor = offset + int(inner_type.nbytes + inner_count.nbytes)

            if self._inspect_only:
                element = GGUFValueType(int(inner_type[0]))
                if element == GGUFValueType.STRING:
                    length_format = ">Q" if self.endianess == GGUFEndian.BIG else "<Q"
                    for _ in range(count):
                        if cursor + 8 > len(self.data):
                            raise UnsafeModelArtifactError("Unsafe GGUF: truncated string array")
                        length, = struct.unpack_from(length_format, self.data, cursor)
                        cursor += 8 + length
                else:
                    cursor += count * np.dtype(_GGUF_SCALAR_TO_NP[element]).itemsize
                if cursor > len(self.data):
                    raise UnsafeModelArtifactError("Unsafe GGUF: truncated metadata array")
                return cursor - offset, parts, [], [value_type, element]

            for index in range(count):
                size, child_parts, child_data_indices, child_types = self._parse_value(cursor, int(inner_type[0]))
                if index == 0:
                    types.extend(child_types)
                base_index = len(parts)
                parts.extend(child_parts)
                data_indices.extend(base_index + child_index for child_index in child_data_indices)
                cursor += size

            return cursor - offset, parts, data_indices, types

        raise ValueError(f"Unsupported GGUF field type {value_type}")

    def _read_metadata_fields(self, offset: int, count: int) -> int:
        for _ in range(count):
            field_offset = offset
            key_length, key_data = self._read_string(offset)
            offset += int(key_length.nbytes + key_data.nbytes)
            raw_type = self._get(offset, np.uint32)
            offset += int(raw_type.nbytes)
            if key_data.nbytes > 65535:
                raise UnsafeModelArtifactError("Unsafe GGUF: oversized metadata key")
            key = key_data.tobytes().decode("utf-8")
            is_template = key == "tokenizer.chat_template" or key.startswith("tokenizer.chat_template.")
            if is_template and raw_type[0] != GGUFValueType.STRING:
                raise UnsafeModelArtifactError("Unsafe GGUF: expected a string chat template")
            size, parts, data_indices, types = self._parse_value(offset, int(raw_type[0]))
            if offset + size > 256 * 1024 * 1024:
                raise UnsafeModelArtifactError("Unsafe GGUF: metadata exceeds the inspection limit")
            if is_template:
                if parts[-1].nbytes > MAX_TEMPLATE_BYTES:
                    raise UnsafeModelArtifactError("Unsafe GGUF: oversized chat template")
                validate_chat_template(parts[-1].tobytes().decode("utf-8"), key)
            field_parts = [key_length, key_data, raw_type, *parts]
            shifted_indices = [3 + index for index in data_indices]
            self._push_field(
                ReaderField(
                    field_offset,
                    key,
                    field_parts,
                    shifted_indices,
                    types,
                ),
                include_size=False,
            )
            offset += size
        return offset

    def _read_tensor_field(self, offset: int) -> ReaderField:
        field_offset = offset
        name_length, name_data = self._read_string(offset)
        offset += int(name_length.nbytes + name_data.nbytes)
        n_dims = self._get(offset, np.uint32)
        offset += int(n_dims.nbytes)
        if not 1 <= n_dims[0] <= 4 or name_data.nbytes > 65535:
            raise UnsafeModelArtifactError("Unsafe GGUF: invalid tensor rank or name length")
        dims = self._get(offset, np.uint64, n_dims[0])
        offset += int(dims.nbytes)
        raw_dtype = self._get(offset, np.uint32)
        offset += int(raw_dtype.nbytes)
        tensor_offset = self._get(offset, np.uint64)
        return ReaderField(
            field_offset,
            name_data.tobytes().decode("utf-8"),
            [name_length, name_data, n_dims, dims, raw_dtype, tensor_offset],
            [1, 3, 4, 5],
            [],
        )

    def _read_tensor_fields(self, offset: int, count: int) -> tuple[int, list[ReaderField]]:
        fields: list[ReaderField] = []
        for _ in range(count):
            field = self._read_tensor_field(offset)
            offset += sum(int(part.nbytes) for part in field.parts)
            fields.append(field)
        return offset, fields

    def _read_tensors(self, data_start: int, fields: list[ReaderField]) -> None:
        tensors: list[ReaderTensor] = []
        seen_names: set[str] = set()

        for field in fields:
            _name_length, name_data, _n_dims, dims, raw_dtype, tensor_offset = field.parts
            tensor_name = name_data.tobytes().decode("utf-8")
            if tensor_name in seen_names:
                raise ValueError(f"Duplicate GGUF tensor `{tensor_name}`")
            seen_names.add(tensor_name)

            tensor_type = GGMLQuantizationType(int(raw_dtype[0]))
            logical_shape = tuple(reversed(dims.tolist()))
            n_elements = math.prod(logical_shape)
            block_size, type_size = GGML_QUANT_SIZES[tensor_type]
            n_bytes = n_elements * type_size // block_size
            absolute_offset = data_start + int(tensor_offset[0])

            if tensor_type in {
                GGMLQuantizationType.F16,
                GGMLQuantizationType.F32,
                GGMLQuantizationType.F64,
                GGMLQuantizationType.I8,
                GGMLQuantizationType.I16,
                GGMLQuantizationType.I32,
                GGMLQuantizationType.I64,
            }:
                dtype_by_type = {
                    GGMLQuantizationType.F16: np.float16,
                    GGMLQuantizationType.F32: np.float32,
                    GGMLQuantizationType.F64: np.float64,
                    GGMLQuantizationType.I8: np.int8,
                    GGMLQuantizationType.I16: np.int16,
                    GGMLQuantizationType.I32: np.int32,
                    GGMLQuantizationType.I64: np.int64,
                }
                item_dtype = dtype_by_type[tensor_type]
                item_count = n_elements
                storage_shape = logical_shape
            else:
                item_dtype = np.uint8
                item_count = n_bytes
                storage_shape = quant_shape_to_byte_shape(logical_shape, tensor_type)

            tensor_data = self._get(absolute_offset, item_dtype, item_count).reshape(storage_shape)
            tensors.append(
                ReaderTensor(
                    name=tensor_name,
                    tensor_type=tensor_type,
                    shape=dims,
                    n_elements=n_elements,
                    n_bytes=n_bytes,
                    data_offset=absolute_offset,
                    data=tensor_data,
                    field=field,
                )
            )

        self.tensors = tensors


def validate_gguf_file(path):
    """Memoize successful preflights of the same file across config/weight probes."""
    identity = os.stat(path)
    _validate_gguf_file(os.fspath(path), identity.st_dev, identity.st_ino, identity.st_size,
                        identity.st_mtime_ns, identity.st_ctime_ns)


@lru_cache(maxsize=32)
def _validate_gguf_file(path, *identity):
    try:
        GGUFReader(path, _inspect_only=True)
    except (ValueError, KeyError, IndexError, OverflowError) as exc:
        if isinstance(exc, UnsafeModelArtifactError):
            raise UnsafeModelArtifactError(f"{exc} in {path!r}") from None
        raise UnsafeModelArtifactError(f"Unsafe GGUF in {path!r}: invalid or unsupported metadata or tensor layout") from None


__all__ = [
    "GGML_QUANT_SIZES",
    "GGMLQuantizationType",
    "GGUFQuantizedCheckpointSpec",
    "GGUF_DEFAULT_ALIGNMENT",
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "GGUFEndian",
    "GGUFReader",
    "GGUFValueType",
    "MODEL_ARCH_NAMES",
    "ReaderField",
    "ReaderTensor",
    "dequantize",
    "dequantize_to_torch",
    "get_tensor_name_map",
    "inspect_quantized_checkpoint",
    "native_quantized_loader_enabled",
    "quant_shape_to_byte_shape",
    "quantize",
]
