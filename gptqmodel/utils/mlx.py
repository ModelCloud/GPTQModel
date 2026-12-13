# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq
# Marlin format: IST-DASLab contributors, MIT, https://github.com/IST-DASLab/marlin
# BitBLAS format: Microsoft Research contributors, Apache-2.0, https://github.com/microsoft/BitBLAS
# Quantization format references: Paro, QQQ, GGUF, bitsandbytes, and EXL3;
# format-specific credit and licenses are recorded in their converter modules.

from copy import copy
from pathlib import Path
from typing import Union

import torch
from huggingface_hub import snapshot_download
from transformers import PreTrainedModel

from gptqmodel_nfx._mlx_bridge import to_mx

from ..models import BaseQModel
from ..nn_modules.exllamav3_torch import ExllamaV3TorchLinear
from ..nn_modules.qlinear.bitsandbytes import BitsAndBytesLinear
from ..nn_modules.qlinear.cptc import CPTCLinear
from ..nn_modules.qlinear.fitq import FITQLinear
from ..nn_modules.qlinear.gemv_awq import AwqGEMVLinear
from ..nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear, LLMAwqLinear
from ..nn_modules.qlinear.gguf import GGUFTorchLinear
from ..nn_modules.qlinear.llvq_torch import LLVQLinear
from ..nn_modules.qlinear.macaq import MacaqLinear
from ..nn_modules.qlinear.mlx import (
    AWQBitBLASMlxQuantLinear,
    AwqGemvFastMlxQuantLinear,
    AwqGemvMlxQuantLinear,
    AWQMarlinMlxQuantLinear,
    AwqMlxQuantLinear,
    BitsAndBytesMlxQuantLinear,
    CPTCMlxQuantLinear,
    FITQMlxQuantLinear,
    GGUFMlxQuantLinear,
    GPTQBitBLASMlxQuantLinear,
    GPTQMarlinMlxQuantLinear,
    LLMAwqMlxQuantLinear,
    LLVQMlxQuantLinear,
    MacaqMlxQuantLinear,
    MlxQuantLinear,
    NF12MlxQuantLinear,
    NVFP4MlxQuantLinear,
    ParoMlxQuantLinear,
    QQQMlxQuantLinear,
    SINQMlxQuantLinear,
    TetraMlxQuantLinear,
    TTBlockfloatMlxQuantLinear,
    TWLAMlxQuantLinear,
    VPTQMlxQuantLinear,
)
from ..nn_modules.qlinear.nf12 import NF12Linear
from ..nn_modules.qlinear.nvfp4 import NVFP4Linear
from ..nn_modules.qlinear.paro import ParoLinear
from ..nn_modules.qlinear.qqq import QQQTorchLinear
from ..nn_modules.qlinear.sinq import SinqLinear
from ..nn_modules.qlinear.tetra_torch import TetraLinear
from ..nn_modules.qlinear.torch import TorchLinear
from ..nn_modules.qlinear.torch_awq import AwqTorchLinear
from ..nn_modules.qlinear.tt_blockfloat import (
    TTBlockfloatEmbedding,
    TTBlockfloatLinear,
)
from ..nn_modules.qlinear.twla import TwlaTorchLinear
from ..nn_modules.qlinear.vptq_torch import VPTQLinear
from ..quantization import FORMAT
from ..quantization.config import dynamic_get, resolve_quant_format
from .logger import setup_logger
from .mlx_rope import _mlx_model_config
from .torch import torch_empty_cache


try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map_with_path
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from mlx_lm.utils import _get_classes, load_config, quantize_model

    from ..nn_modules.qlinear.mlx_awq import MlxAWQGroup16Linear, MlxAWQLinear
    from ..nn_modules.qlinear.mlx_bitsandbytes import MlxBitsAndBytesLinear
    from ..nn_modules.qlinear.mlx_cptc import MlxCPTCLinear
    from ..nn_modules.qlinear.mlx_exl3 import MlxEXL3Linear
    from ..nn_modules.qlinear.mlx_fitq import MlxFITQLinear
    from ..nn_modules.qlinear.mlx_gguf import MlxGGUFLinear, MlxGGUFQ6KLinear
    from ..nn_modules.qlinear.mlx_gptq import MlxGPTQGroup16Linear, MlxGPTQLinear
    from ..nn_modules.qlinear.mlx_group16 import MlxGroup16Linear
    from ..nn_modules.qlinear.mlx_llvq import MlxLLVQLinear
    from ..nn_modules.qlinear.mlx_macaq import MlxMACaQLinear
    from ..nn_modules.qlinear.mlx_nf12 import MlxNF12Linear
    from ..nn_modules.qlinear.mlx_nvfp4 import MlxNVFP4Linear
    from ..nn_modules.qlinear.mlx_paro import MlxParoLinear
    from ..nn_modules.qlinear.mlx_qqq import MlxQQQLinear
    from ..nn_modules.qlinear.mlx_sinq import MlxSINQLinear
    from ..nn_modules.qlinear.mlx_tetra import MlxTetraLinear
    from ..nn_modules.qlinear.mlx_tt_blockfloat import (
        MlxTTBlockfloatEmbedding,
        MlxTTBlockfloatLinear,
    )
    from ..nn_modules.qlinear.mlx_twla import MlxTWLALinear
    from ..nn_modules.qlinear.mlx_vptq import MlxVPTQLinear
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False

log = setup_logger()

# Torch storage dtypes that reach the MLX kernels through a payload. Keep the
# module importable without the optional runtime so the pure conversion helpers
# (and their tests) do not need MLX installed.
_MLX_DTYPES = (
    {
        torch.float16: mx.float16,
        torch.bfloat16: mx.bfloat16,
        torch.float32: mx.float32,
    }
    if MLX_AVAILABLE
    else {}
)


def _mlx_dtype(dtype):
    return _MLX_DTYPES[dtype]


def _exl3_signs(module, unpacked_name, packed_name, size):
    """Return EXL3 signs, including the legacy packed-bit representation."""
    unpacked = getattr(module, unpacked_name, None)
    if unpacked is not None:
        return unpacked.detach().to("cpu", torch.float16).reshape(-1)[:size].numpy()
    packed = getattr(module, packed_name, None)
    if packed is None:
        raise ValueError(f"EXL3 layer {module.name} is missing {unpacked_name}/{packed_name}")
    words = packed.detach().to("cpu").view(torch.uint16).to(torch.int32).reshape(-1)
    masks = 1 << torch.arange(16, dtype=torch.int32)
    negative = (words.unsqueeze(-1) & masks) != 0
    return torch.where(negative, -1.0, 1.0).reshape(-1)[:size].to(torch.float16).numpy()


def _mlx_holder_class(module):
    if isinstance(module, AWQBitBLASMlxQuantLinear):
        return AWQBitBLASMlxQuantLinear
    if isinstance(module, AWQMarlinMlxQuantLinear):
        return AWQMarlinMlxQuantLinear
    if isinstance(module, GPTQBitBLASMlxQuantLinear):
        return GPTQBitBLASMlxQuantLinear
    if isinstance(module, GPTQMarlinMlxQuantLinear):
        return GPTQMarlinMlxQuantLinear
    if isinstance(module, MacaqLinear):
        return MacaqMlxQuantLinear
    if isinstance(module, NF12Linear):
        return NF12MlxQuantLinear
    if isinstance(module, FITQLinear):
        return FITQMlxQuantLinear
    if isinstance(module, LLVQLinear):
        return LLVQMlxQuantLinear
    if isinstance(module, TetraLinear):
        return TetraMlxQuantLinear
    if isinstance(module, CPTCLinear):
        return CPTCMlxQuantLinear
    if isinstance(module, NVFP4Linear):
        return NVFP4MlxQuantLinear
    if isinstance(module, SinqLinear):
        return SINQMlxQuantLinear
    if isinstance(module, TwlaTorchLinear):
        return TWLAMlxQuantLinear
    if isinstance(module, VPTQLinear):
        return VPTQMlxQuantLinear
    if isinstance(module, TTBlockfloatLinear):
        return TTBlockfloatMlxQuantLinear
    if isinstance(module, ParoLinear):
        return ParoMlxQuantLinear
    if isinstance(module, QQQTorchLinear):
        return QQQMlxQuantLinear
    if isinstance(module, GGUFTorchLinear):
        return GGUFMlxQuantLinear
    if isinstance(module, BitsAndBytesLinear):
        return BitsAndBytesMlxQuantLinear
    if isinstance(module, LLMAwqLinear):
        return LLMAwqMlxQuantLinear
    if isinstance(module, AwqGEMVFastLinear):
        return AwqGemvFastMlxQuantLinear
    if isinstance(module, AwqGEMVLinear):
        return AwqGemvMlxQuantLinear
    if isinstance(module, TorchLinear):
        return MlxQuantLinear
    return AwqMlxQuantLinear


def _sanitize_mlx_weights(mlx_model, weights):
    """Run the target model's weight sanitizer before ``load_weights``.

    ``mlx_lm.load`` calls ``Model.sanitize(weights)`` first. Families such as
    ``gemma3_text`` always build ``lm_head`` and only drop it in ``sanitize``
    when the tied head is absent, instead of reading ``tie_word_embeddings``.
    Building the model and loading directly skipped that step, so the strict
    load still expected ``lm_head.weight`` and every tied Gemma-3 text export
    failed (#4808). Families whose ``sanitize`` rewrites the key set (llama and
    qwen2 drop ``lm_head.weight`` when tied) need the returned mapping, so use
    it as-is.
    """

    sanitize = getattr(mlx_model, "sanitize", None)
    if not callable(sanitize):
        return weights
    sanitized = sanitize(dict(weights))
    if isinstance(sanitized, dict):
        return sanitized
    return weights


def _packed_mlx_weights(model, config, lm_head_name, *, stock_compatible: bool = False):
    """Transfer exact packed layers or decoded weight-only layers to MLX.

    ``stock_compatible`` keeps only layers that map onto stock
    ``mlx.nn.QuantizedLinear`` and returns ``None`` when a layer needs
    GPT-QModel's custom MLX runtime. The export path uses it so the written
    checkpoint loads with stock ``mlx_lm.load`` on any OS (#4091 item 10).
    """
    quantized = [(name, module) for name, module in model.named_modules()
                 if isinstance(module, (TorchLinear, GPTQBitBLASMlxQuantLinear,
                                        AWQBitBLASMlxQuantLinear,
                                        AwqTorchLinear, QQQTorchLinear,
                                        GGUFTorchLinear, BitsAndBytesLinear,
                                        ExllamaV3TorchLinear, AwqGEMVLinear,
                                        AwqGEMVFastLinear, MacaqLinear, NF12Linear,
                                        FITQLinear, LLVQLinear, TetraLinear,
                                        CPTCLinear, NVFP4Linear, SinqLinear,
                                        TwlaTorchLinear, VPTQLinear,
                                        TTBlockfloatLinear))]
    tt_blockfloat_embedding = {
        name: TTBlockfloatMlxQuantLinear.embedding_payload(module)
        for name, module in model.named_modules()
        if isinstance(module, TTBlockfloatEmbedding)
    }
    if not quantized and not tt_blockfloat_embedding:
        return None

    layer_params = {}
    group16 = set()
    gptq_group16 = set()
    awq_group16 = set()
    gguf_dtype = set()
    gguf_q6_k = set()
    bitsandbytes_native = {}
    exl3_native = {}
    gptq_dtype = set()
    awq_dtype = set()
    paro = {}
    qqq = {}
    macaq_native = {}
    nf12_native = {}
    fitq_native = {}
    llvq_native = {}
    tetra_native = {}
    cptc_native = {}
    nvfp4_native = {}
    sinq_native = {}
    twla_native = {}
    vptq_native = {}
    tt_blockfloat_native = {}
    for name, module in quantized:
        if isinstance(module, ExllamaV3TorchLinear):
            if module.in_features <= 0 or module.out_features <= 0 or getattr(module, "trellis", None) is None:
                raise ValueError(f"EXL3 layer {name} cannot be transferred to MLX")
            exl3_native[name] = module
            continue
        if isinstance(module, FITQLinear):
            fitq_native[name] = FITQMlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, LLVQLinear):
            llvq_native[name] = LLVQMlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, TetraLinear):
            tetra_native[name] = TetraMlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, CPTCLinear):
            cptc_native[name] = CPTCMlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, NVFP4Linear):
            nvfp4_native[name] = NVFP4MlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, TwlaTorchLinear):
            twla_native[name] = TWLAMlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, VPTQLinear):
            vptq_native[name] = VPTQMlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, TTBlockfloatLinear):
            tt_blockfloat_native[name] = TTBlockfloatMlxQuantLinear.native_payload(module)
            continue
        mlx_linear = _mlx_holder_class(module)
        if not mlx_linear.source_compatible(module):
            if isinstance(module, (ParoLinear, QQQTorchLinear, GGUFTorchLinear,
                                   BitsAndBytesLinear, AwqGEMVLinear,
                                   AwqGEMVFastLinear, MacaqLinear, NF12Linear,
                                   LLVQLinear, TetraLinear, CPTCLinear,
                                   NVFP4Linear, SinqLinear, TwlaTorchLinear,
                                   TTBlockfloatLinear)):
                raise ValueError(f"{type(module).__name__} layer {name} cannot be transferred to MLX")
            return None
        elif isinstance(module, BitsAndBytesLinear):
            bitsandbytes_native[name] = BitsAndBytesMlxQuantLinear.native_payload(module)
            continue
        elif isinstance(module, MacaqLinear) and not MacaqMlxQuantLinear.stock_compatible(module):
            macaq_native[name] = MacaqMlxQuantLinear.native_payload(module)
            continue
        elif isinstance(module, NF12Linear):
            nf12_native[name] = NF12MlxQuantLinear.native_payload(module)
            continue
        if isinstance(module, SinqLinear):
            sinq_native[name] = {
                "scale": module.sinq_scale.detach().to(
                    "cpu", torch.float32
                ).numpy(),
            }
        layer_params[name] = mlx_linear.mlx_params(module)
        if isinstance(module, ParoLinear):
            paro[name] = module
        if isinstance(module, QQQTorchLinear):
            qqq[name] = module
        if (isinstance(module, GGUFTorchLinear) and module.gguf_tensor_qtype == "Q6_K") or (
                not isinstance(module, (QQQTorchLinear, GGUFTorchLinear, MacaqLinear))
                and module.group_size == 16):
            group16.add(name)
            if isinstance(module, GGUFTorchLinear) and module.gguf_tensor_qtype == "Q6_K":
                gguf_q6_k.add(name)
            elif mlx_linear in (MlxQuantLinear, GPTQMarlinMlxQuantLinear):
                gptq_group16.add(name)
            elif mlx_linear in (AwqMlxQuantLinear, AWQMarlinMlxQuantLinear):
                awq_group16.add(name)
        elif isinstance(module, (GPTQBitBLASMlxQuantLinear, TorchLinear)):
            if not stock_compatible:
                gptq_dtype.add(name)
        elif (isinstance(module, (AwqTorchLinear, AWQBitBLASMlxQuantLinear,
                                  AwqGEMVLinear, AwqGEMVFastLinear, LLMAwqLinear))
              and not isinstance(module, ParoLinear)):
            if not stock_compatible:
                awq_dtype.add(name)
        elif isinstance(module, GGUFTorchLinear):
            gguf_dtype.add(name)

    if stock_compatible:
        custom_layers = (
            set(group16) | set(paro) | set(qqq)
            | set(bitsandbytes_native) | set(exl3_native)
            | set(gguf_dtype) | set(macaq_native) | set(nf12_native)
            | set(fitq_native) | set(llvq_native) | set(tetra_native)
            | set(cptc_native) | set(nvfp4_native) | set(sinq_native)
            | set(twla_native) | set(vptq_native)
            | set(tt_blockfloat_native) | set(tt_blockfloat_embedding)
        )
        if custom_layers:
            log.info(
                "MLX: %d layer(s) need GPT-QModel's custom MLX runtime; using "
                "the stock-compatible requantization path instead.",
                len(custom_layers),
            )
            return None

    weights = {}
    tied_embeddings = config.get("tie_word_embeddings", False)
    # VPTQ keeps its codebooks in nn.Embedding children; those transfer through
    # the parent payload and must not be emitted as separate MLX layers.
    vptq_children = tuple(f"{parent}." for parent in vptq_native)
    for name, module in model.named_modules():
        if vptq_children and name.startswith(vptq_children):
            continue
        if name in exl3_native:
            weights[f"{name}.trellis"] = to_mx(module.trellis.detach())
            weights[f"{name}.suh"] = mx.array(
                _exl3_signs(module, "suh", "su", module.in_features)
            )
            weights[f"{name}.svh"] = mx.array(
                _exl3_signs(module, "svh", "sv", module.out_features)
            )
        elif name in bitsandbytes_native:
            payload = bitsandbytes_native[name]
            affine = payload.get("affine_biases") is not None
            weights[f"{name}.weight"] = mx.array(payload["weight"]) if affine else mx.array(payload["weight"]).reshape(-1)
            weights[f"{name}.scales"] = (mx.array(payload["scales"]).astype(mx.float32)
                                               if affine else mx.array(payload["scales"]).astype(mx.float32).reshape(-1))
            weights[f"{name}.bias"] = mx.zeros((module.out_features,), dtype=mx.float32) if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            if payload["codebook"] is not None:
                weights[f"{name}.codebook"] = mx.array(payload["codebook"]).astype(mx.float32).reshape(-1)
            if payload.get("affine_biases") is not None:
                weights[f"{name}.affine_biases"] = mx.array(payload["affine_biases"]).astype(mx.float32)
        elif name in macaq_native:
            payload = macaq_native[name]
            compute_dtype = _mlx_dtype(payload["compute_dtype"])
            weights[f"{name}.weight"] = mx.array(payload["weight"])
            weights[f"{name}.scales"] = mx.array(payload["scales"])
            weights[f"{name}.pre_scale"] = mx.array(payload["pre_scale"]).astype(compute_dtype)
            weights[f"{name}.BH"] = mx.array(payload["BH"]).astype(compute_dtype)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in nf12_native:
            payload = nf12_native[name]
            weights[f"{name}.packed"] = mx.array(payload["packed"]).astype(mx.uint8)
            weights[f"{name}.escapes"] = mx.array(payload["escapes"]).astype(mx.int16)
            weights[f"{name}.exp_base"] = mx.array([payload["exp_base"]], dtype=mx.uint8)
            bias_dtype = mx.bfloat16 if module.bias is None else _MLX_DTYPES.get(module.bias.dtype, mx.float32)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=bias_dtype)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(bias_dtype)
            )
        elif name in fitq_native:
            payload = fitq_native[name]
            weights[f"{name}.streams"] = mx.array(payload["streams"]).astype(mx.int32)
            weights[f"{name}.s_row"] = mx.array(payload["s_row"]).astype(mx.float16)
            weights[f"{name}.sign_in"] = mx.array(payload["sign_in"]).astype(mx.int32)
            weights[f"{name}.sign_out"] = mx.array(payload["sign_out"]).astype(mx.int32)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in llvq_native:
            payload = llvq_native[name]
            weights[f"{name}.codes"] = mx.array(payload["codes"]).astype(mx.uint8)
            weights[f"{name}.row_scales"] = mx.array(payload["row_scales"]).astype(mx.float32)
            weights[f"{name}.gain_centroids"] = mx.array(payload["gain_centroids"]).astype(mx.float32)
            weights[f"{name}.rotation_signs"] = mx.array(payload["rotation_signs"]).astype(mx.float32)
            weights[f"{name}.rotation_small"] = mx.array(payload["rotation_small"]).astype(mx.float32)
            if payload["tail"] is not None:
                weights[f"{name}.tail"] = mx.array(payload["tail"]).astype(mx.float32)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in tetra_native:
            payload = tetra_native[name]
            weights[f"{name}.codes"] = mx.array(payload["codes"]).astype(mx.uint8)
            weights[f"{name}.row_scales"] = mx.array(payload["row_scales"]).astype(mx.float32)
            weights[f"{name}.gain_centroids"] = mx.array(payload["gain_centroids"]).astype(mx.float32)
            weights[f"{name}.rotation_signs"] = mx.array(payload["rotation_signs"]).astype(mx.float32)
            weights[f"{name}.rotation_small"] = mx.array(payload["rotation_small"]).astype(mx.float32)
            if payload["tail"] is not None:
                weights[f"{name}.tail"] = mx.array(payload["tail"]).astype(mx.float32)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in cptc_native:
            payload = cptc_native[name]
            weights[f"{name}.packed"] = mx.array(payload["packed"]).astype(mx.uint8)
            weights[f"{name}.table"] = mx.array(payload["table"]).astype(mx.uint8)
            weights[f"{name}.coefficients"] = mx.array(payload["coefficients"]).astype(mx.int32)
            weights[f"{name}.scales"] = mx.array(payload["scales"]).astype(mx.float32)
            if payload["yaqa"]:
                weights[f"{name}.input_signs"] = mx.array(
                    payload["input_signs"]
                ).astype(mx.float32)
                weights[f"{name}.output_signs"] = mx.array(
                    payload["output_signs"]
                ).astype(mx.float32)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in nvfp4_native:
            payload = nvfp4_native[name]
            weights[f"{name}.weight"] = mx.array(payload["weight"]).astype(mx.uint8)
            weights[f"{name}.weight_scale"] = mx.array(
                payload["weight_scale"]
            ).astype(mx.uint8)
            weights[f"{name}.weight_scale_2"] = mx.array(
                [payload["weight_scale_2"]], dtype=mx.float32
            )
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in twla_native:
            payload = twla_native[name]
            weights[f"{name}.qweight"] = mx.array(
                payload["qweight"]
            ).astype(mx.int32)
            weights[f"{name}.scales"] = mx.array(
                payload["scales"]
            ).astype(mx.float32)
            weights[f"{name}.shifts"] = mx.array(
                payload["shifts"]
            ).astype(mx.float32)
            weights[f"{name}.twla_l"] = mx.array(
                payload["twla_l"]
            ).astype(mx.float32)
            weights[f"{name}.twla_r"] = mx.array(
                payload["twla_r"]
            ).astype(mx.float32)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in tt_blockfloat_native:
            payload = tt_blockfloat_native[name]
            weights[f"{name}.codes"] = mx.array(payload["codes"]).astype(mx.uint8)
            weights[f"{name}.exponents"] = mx.array(payload["exponents"]).astype(mx.int8)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in tt_blockfloat_embedding:
            payload = tt_blockfloat_embedding[name]
            weights[f"{name}.codes"] = mx.array(payload["codes"]).astype(mx.uint8)
            weights[f"{name}.exponents"] = mx.array(payload["exponents"]).astype(mx.int8)
        elif name in vptq_native:
            payload = vptq_native[name]
            weights[f"{name}.indices"] = mx.array(payload["indices"]).astype(mx.int32)
            weights[f"{name}.centroids"] = mx.array(payload["centroids"])
            if payload["res_centroids"] is not None:
                weights[f"{name}.res_centroids"] = mx.array(payload["res_centroids"])
            if payload["outlier_centroids"] is not None:
                weights[f"{name}.outlier_centroids"] = mx.array(
                    payload["outlier_centroids"]
                )
                weights[f"{name}.outlier_indices"] = mx.array(
                    payload["outlier_indices"]
                ).astype(mx.int32)
            if payload["inverse_perm"] is not None:
                weights[f"{name}.inverse_perm"] = mx.array(
                    payload["inverse_perm"]
                ).astype(mx.int32)
            if payload["weight_scale"] is not None:
                weights[f"{name}.weight_scale"] = mx.array(
                    payload["weight_scale"]
                ).astype(mx.float32)
                weights[f"{name}.weight_bias"] = mx.array(
                    payload["weight_bias"]
                ).astype(mx.float32)
            weights[f"{name}.bias"] = (
                mx.zeros((module.out_features,), dtype=mx.float32)
                if payload["bias"] is None else mx.array(payload["bias"]).astype(mx.float32)
            )
        elif name in layer_params:
            mlx_linear = _mlx_holder_class(module)
            weight, scale, biases, _ = mlx_linear.pack_source(module)
            prefix = f"{name}.linear" if name in paro or name in qqq or name in gptq_dtype or name in awq_dtype or name in gguf_dtype else name
            weights[f"{prefix}.weight"] = mx.array(weight)
            if name in paro:
                weights[f"{name}.channel_scales"] = to_mx(
                    module.channel_scales.detach().to(torch.float16)
                )
            if name in qqq:
                _, channel_scale = module._dequantize_weight_for_torch()
                weights[f"{name}.channel_scale"] = to_mx(
                    channel_scale.detach().to(torch.float32)
                )
            if name in group16:
                weights[f"{prefix}.scales_even"] = mx.array(scale[:, ::2]).astype(mx.float32)
                weights[f"{prefix}.scales_odd"] = mx.array(scale[:, 1::2]).astype(mx.float32)
                weights[f"{prefix}.biases_even"] = mx.array(biases[:, ::2])
                weights[f"{prefix}.biases_odd"] = mx.array(biases[:, 1::2])
            else:
                weights[f"{prefix}.scales"] = mx.array(scale)
                if biases is not None:
                    weights[f"{prefix}.biases"] = mx.array(biases)
            if name in sinq_native:
                weights[f"{name}.scale"] = mx.array(
                    sinq_native[name]["scale"]
                ).astype(mx.float32)
        elif hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
            # Tied embedding weights are supplied by the embedding module.
            if tied_embeddings and name == lm_head_name:
                continue
            weights[f"{name}.weight"] = to_mx(module.weight.detach().to(torch.float16))
        if (getattr(module, "bias", None) is not None
                and name not in bitsandbytes_native
                and name not in macaq_native and name not in nf12_native
                and name not in fitq_native and name not in llvq_native
                and name not in tetra_native and name not in cptc_native
                and name not in nvfp4_native and name not in twla_native
                and name not in vptq_native and name not in tt_blockfloat_native
                and name not in tt_blockfloat_embedding):
            prefix = f"{name}.linear" if name in paro or name in gptq_dtype or name in awq_dtype or name in gguf_dtype else name
            weights[f"{prefix}.bias"] = to_mx(module.bias.detach().to(torch.float16))
            if name in qqq:
                weights[f"{name}.linear.bias"] = mx.zeros((module.out_features,), dtype=mx.float16)

    mlx_config = _mlx_model_config(config)
    mlx_config.pop("quantization", None)
    mlx_config.pop("quantization_config", None)
    if layer_params:
        default = next(iter(layer_params.values()))
        mlx_config["quantization"] = dict(default)
        for name, params in layer_params.items():
            if params != default:
                mlx_config["quantization"][name] = params
        mlx_config["quantization_config"] = mlx_config["quantization"]

    model_class, model_args_class = _get_classes(config=mlx_config)
    mlx_model = model_class(model_args_class.from_dict(mlx_config))
    found = set()

    def predicate(path, module):
        if path in layer_params and hasattr(module, "to_quantized"):
            found.add(path)
            return False if path in group16 else layer_params[path]
        return False

    if layer_params:
        nn.quantize(mlx_model, group_size=default["group_size"], bits=default["bits"],
                    class_predicate=predicate)
    if found != set(layer_params):
        log.warn("MLX packed layer names do not match the model; using float conversion.")
        return None
    if group16:
        def replace_group16(path, module):
            if path not in group16:
                return module
            if not isinstance(module, nn.Linear):
                raise ValueError(f"MLX group-16 layer {path} is not a linear module")
            output_dims, input_dims = module.weight.shape
            if path in gptq_group16:
                return MlxGPTQGroup16Linear(
                    input_dims, output_dims, layer_params[path]["bits"],
                    bias=module.get("bias") is not None,
                )
            if path in awq_group16:
                return MlxAWQGroup16Linear(
                    input_dims, output_dims, layer_params[path]["bits"],
                    bias=module.get("bias") is not None,
                )
            if path in gguf_q6_k:
                return MlxGGUFQ6KLinear(
                    input_dims, output_dims, bias=module.get("bias") is not None,
                )
            return MlxGroup16Linear(input_dims, output_dims, layer_params[path]["bits"],
                                    bias=module.get("bias") is not None)

        mlx_model.update_modules(tree_map_with_path(
            replace_group16, mlx_model.leaf_modules(), is_leaf=nn.Module.is_module,
        ))
    if (paro or qqq or gptq_dtype or awq_dtype or gguf_dtype
            or bitsandbytes_native or exl3_native or macaq_native or nf12_native
            or fitq_native or llvq_native or tetra_native or cptc_native
            or nvfp4_native or sinq_native or twla_native or vptq_native
            or tt_blockfloat_native or tt_blockfloat_embedding):
        def replace_custom(path, module):
            if path in paro:
                source = paro[path]
                return MlxParoLinear(
                    module,
                    source.pairs.detach().cpu().numpy(),
                    source.theta.detach().cpu().numpy(),
                    source.channel_scales.detach().cpu().numpy(),
                    source.group_size,
                )
            if path in macaq_native:
                payload = macaq_native[path]
                compute_dtype = _mlx_dtype(payload["compute_dtype"])
                return MlxMACaQLinear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    had_block=payload["had_block"],
                    activation_precision=payload["activation_precision"],
                    compute_dtype=compute_dtype,
                    apply_rotation=payload.get("apply_rotation", True),
                    apply_pre_scale=payload.get("apply_pre_scale", True),
                )
            if path in nf12_native:
                payload = nf12_native[path]
                return MlxNF12Linear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    num_escapes=payload["escapes"].shape[0],
                )
            if path in fitq_native:
                payload = fitq_native[path]
                return MlxFITQLinear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    code=payload["code"],
                    rot_in=payload["rot_in"],
                    rot_out=payload["rot_out"],
                    unit=payload["unit"],
                )
            if path in llvq_native:
                payload = llvq_native[path]
                return MlxLLVQLinear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    codes=payload["codes"],
                    row_scales=payload["row_scales"],
                    gain_centroids=payload["gain_centroids"],
                    rotation_signs=payload["rotation_signs"],
                    rotation_small=payload["rotation_small"],
                    tail=payload["tail"],
                    bias=payload["bias"],
                )
            if path in tetra_native:
                payload = tetra_native[path]
                return MlxTetraLinear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    codes=payload["codes"],
                    row_scales=payload["row_scales"],
                    gain_centroids=payload["gain_centroids"],
                    rotation_signs=payload["rotation_signs"],
                    rotation_small=payload["rotation_small"],
                    tail=payload["tail"],
                    bias=payload["bias"],
                )
            if path in cptc_native:
                payload = cptc_native[path]
                return MlxCPTCLinear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    packed=payload["packed"],
                    table=payload["table"],
                    coefficients=payload["coefficients"],
                    scales=payload["scales"],
                    bits=payload["bits"],
                    trellis_depth=payload["trellis_depth"],
                    table_q=payload["table_q"],
                    block_size=payload["block_size"],
                    bias=payload["bias"],
                    yaqa=payload["yaqa"],
                    input_signs=payload["input_signs"],
                    output_signs=payload["output_signs"],
                    tile_rows=payload["tile_rows"],
                    tile_columns=payload["tile_columns"],
                )
            if path in nvfp4_native:
                payload = nvfp4_native[path]
                return MlxNVFP4Linear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    weight=payload["weight"],
                    weight_scale=payload["weight_scale"],
                    weight_scale_2=payload["weight_scale_2"],
                    bias=payload["bias"],
                )
            if path in sinq_native:
                return MlxSINQLinear(module, sinq_native[path]["scale"])
            if path in twla_native:
                payload = twla_native[path]
                return MlxTWLALinear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    qweight=payload["qweight"],
                    scales=payload["scales"],
                    shifts=payload["shifts"],
                    twla_l=payload["twla_l"],
                    twla_r=payload["twla_r"],
                    group_size=payload["group_size"],
                    twla_enabled=payload["twla_enabled"],
                    act_bits=payload["act_bits"],
                    act_clip=payload["act_clip"],
                    bias=payload["bias"],
                )
            if path in tt_blockfloat_native:
                payload = tt_blockfloat_native[path]
                return MlxTTBlockfloatLinear(
                    payload["in_features"],
                    payload["out_features"],
                    payload["codes"],
                    payload["exponents"],
                    payload["code_shape"],
                    bits=payload["bits"],
                    block=payload["block"],
                    block_axis=payload["block_axis"],
                    bias=payload["bias"],
                )
            if path in tt_blockfloat_embedding:
                payload = tt_blockfloat_embedding[path]
                return MlxTTBlockfloatEmbedding(
                    payload["num_embeddings"],
                    payload["embedding_dim"],
                    payload["codes"],
                    payload["exponents"],
                    payload["code_shape"],
                    bits=payload["bits"],
                    block=payload["block"],
                    block_axis=payload["block_axis"],
                    dtype=_MLX_DTYPES.get(payload["dtype"], mx.float32),
                )
            if path in vptq_native:
                payload = vptq_native[path]
                return MlxVPTQLinear(
                    in_features=payload["in_features"],
                    out_features=payload["out_features"],
                    indices=payload["indices"],
                    centroids=payload["centroids"],
                    group_num=payload["group_num"],
                    num_centroids=payload["num_centroids"],
                    num_indices=payload["num_indices"],
                    group_size=payload["group_size"],
                    vector_len=payload["vector_len"],
                    index_bits=payload["index_bits"],
                    row_padding=payload["row_padding"],
                    res_centroids=payload["res_centroids"],
                    num_res_centroids=payload["num_res_centroids"],
                    res_index_bits=payload["res_index_bits"],
                    outlier_centroids=payload["outlier_centroids"],
                    outlier_indices=payload["outlier_indices"],
                    outlier_num_centroids=payload["outlier_num_centroids"],
                    outlier_num_indices=payload["outlier_num_indices"],
                    outlier_size=payload["outlier_size"],
                    outlier_vector_len=payload["outlier_vector_len"],
                    outlier_row_padding=payload["outlier_row_padding"],
                    inverse_perm=payload["inverse_perm"],
                    weight_scale=payload["weight_scale"],
                    weight_bias=payload["weight_bias"],
                    norm_dim=payload["norm_dim"],
                    bias=payload["bias"],
                )
            if path in gptq_dtype:
                return MlxGPTQLinear(module)
            if path in awq_dtype:
                return MlxAWQLinear(module)
            if path in gguf_dtype:
                return MlxGGUFLinear(module)
            if path in bitsandbytes_native:
                return MlxBitsAndBytesLinear(**bitsandbytes_native[path])
            if path in exl3_native:
                source = exl3_native[path]
                return MlxEXL3Linear(
                    source.in_features, source.out_features,
                    source._bits_per_weight(), source._codebook_name(),
                    bias=source.bias is not None,
                )
            if path in qqq:
                _, channel_scale = qqq[path]._dequantize_weight_for_torch()
                bias = qqq[path].bias
                return MlxQQQLinear(
                    module, channel_scale.detach().cpu().numpy(),
                    None if bias is None else bias.detach().cpu().numpy(),
                )
            return module

        mlx_model.update_modules(tree_map_with_path(
            replace_custom, mlx_model.leaf_modules(), is_leaf=nn.Module.is_module,
        ))
    weights = _sanitize_mlx_weights(mlx_model, weights)
    mlx_model.load_weights(list(weights.items()))
    if (group16 or paro or qqq or gptq_dtype or awq_dtype
            or gguf_dtype or bitsandbytes_native or exl3_native or macaq_native or nf12_native
            or fitq_native or llvq_native or tetra_native or cptc_native
            or nvfp4_native or sinq_native or twla_native or vptq_native
            or tt_blockfloat_native or tt_blockfloat_embedding):
        # MLX-LM's standard loader reconstructs only native QuantizedLinear.
        # Keep this runtime model instead of round-tripping through that loader.
        mlx_config["_gptqmodel_group16_runtime" if group16 and not paro and not qqq
                   else "_gptqmodel_custom_mlx_runtime"] = True
    return mlx_model, mlx_config


def _convert_gptq_to_mlx_weights(
    model_id_or_path: str,
    model: Union[PreTrainedModel, BaseQModel],
    gptq_config: dict,
    lm_head_name: str,
    *,
    stock_compatible: bool = False,
):
    """Convert a GPT-QModel checkpoint into an MLX model. Internal only.

    MLX support is reached through ``GPTQModel.load(..., backend=BACKEND.MLX)``;
    the conversion is a step of that backend, not a public API. The former
    public ``convert_gptq_to_mlx_weights()`` entry point was removed together
    with ``GPTQModel.export()``, so there is no supported direct-call surface
    and no compatibility shim.
    """

    if not MLX_AVAILABLE:
        raise ValueError("MLX not installed. Please install via `pip install gptqmodel[mlx] --no-build-isolation`.")

    # Keep conversion on CPU while restoring MLX's GPU default for inference.
    with mx.stream(mx.cpu):
        return _build_mlx_model_from_checkpoint(
            model_id_or_path,
            model,
            gptq_config,
            lm_head_name,
            stock_compatible=stock_compatible,
        )


def _mlx_quant_predicate(dynamic, default_bits, default_group_size):
    """Map GPT-QModel `dynamic` rules onto MLX-LM's quant predicate."""

    def quant_predicate(path, module):
        # The exact packed transfer honors `dynamic` through the source
        # layer's own bits/group; this predicate keeps the requantization
        # fallback on the same contract: `-:` exclusions stay float, `+:`
        # overrides keep their bits/group.
        override = dynamic_get(dynamic, path)
        if override is False:
            return False
        if override is None:
            return True
        group_size = override.get("group_size", default_group_size)
        if group_size in (-1, 16):
            group_size = 64
        return {
            "group_size": group_size,
            "bits": override.get("bits", default_bits),
            "mode": "affine",
        }

    return quant_predicate


def _build_mlx_model_from_checkpoint(
    model_id_or_path, model, gptq_config, lm_head_name, *, stock_compatible: bool = False
):

    quant_format = resolve_quant_format(gptq_config.get("format"), gptq_config.get("method", gptq_config.get("quant_method")))
    if quant_format == FORMAT.FP8:
        raise ValueError("FP8 checkpoints are not supported by the MLX backend: the FP8 Metal kernels and their loader were removed. Load FP8 with the Torch backend.")

    if quant_format not in (FORMAT.EXL3, FORMAT.NF12, FORMAT.FITQ) and gptq_config["bits"] not in [1, 2, 3, 4, 5, 6, 7, 8]:
        raise ValueError("MLX conversion supports 1 through 8 integer bits for these formats")
    if quant_format not in [FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P, FORMAT.GEMM,
                            FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ,
                            FORMAT.MARLIN, FORMAT.BITBLAS,
                            FORMAT.PARO, FORMAT.QQQ, FORMAT.GGUF,
                            FORMAT.BITSANDBYTES, FORMAT.EXL3,
                            FORMAT.MXFP4_MACAQ, FORMAT.MXFP4, FORMAT.NF12,
                            FORMAT.FITQ]:
        raise ValueError("MLX conversion requires a supported GPT-QModel quantization format")

    dynamic = gptq_config.get("dynamic") or {}
    if dynamic:
        for _, config in dynamic.items():
            if config != {}:
                dynamic_bits = config.get("bits", gptq_config["bits"])
                if dynamic_bits not in [2, 3, 4, 5, 6, 7, 8]:
                    raise ValueError(f'MLX GPTQ conversion does not support {dynamic_bits} bits in dynamic config')

    model_path = Path(model_id_or_path)
    if not model_path.exists():
        model_path = Path(snapshot_download(
            model_id_or_path, allow_patterns=["config.json", "generation_config.json"]
        ))
    config = load_config(model_path)

    if isinstance(model, BaseQModel):
        model = model.model

    packed = _packed_mlx_weights(
        model, config, lm_head_name, stock_compatible=stock_compatible
    )
    if packed is not None:
        log.info("MLX: transferred source weights without requantization")
        return packed
    if quant_format in (FORMAT.PARO, FORMAT.QQQ, FORMAT.GGUF,
                        FORMAT.BITSANDBYTES, FORMAT.EXL3, FORMAT.GEMV,
                        FORMAT.GEMV_FAST, FORMAT.LLM_AWQ, FORMAT.MARLIN,
                        FORMAT.BITBLAS, FORMAT.MXFP4_MACAQ, FORMAT.MXFP4, FORMAT.NF12,
                        FORMAT.FITQ):
        raise ValueError(f"{quant_format} MLX inference requires transferable packed weights and runtime state")

    # Requantization needs an MLX-supported group size.
    if gptq_config["group_size"] in [-1, 16]:
        gptq_config["group_size"] = 64

    default_bits = gptq_config["bits"]
    default_group_size = gptq_config["group_size"]
    quant_predicate = _mlx_quant_predicate(dynamic, default_bits, default_group_size)

    # Convert weights
    weights = {}
    n = 1
    pb = log.pb(list(model.named_modules())).title("Format: Converting to mlx ->").manual()
    for name, module in pb:
        pb.subtitle(f"{name}").draw()
        if isinstance(module, (TorchLinear, AwqTorchLinear)):
            if isinstance(module, AwqTorchLinear):
                from ..quantization.awq.utils.packing_utils import dequantize_gemm
                dequantized = dequantize_gemm(
                    module.qweight, module.qzeros, module.scales,
                    module.bits, module.group_size,
                )
            else:
                dequantized = module.dequantize_weight()
            weights[f"{name}.weight"] = mx.array(
                dequantized.T.detach().to("cpu", torch.float16).numpy()
            )

            if isinstance(module, TorchLinear):
                module._empty_gptq_only_weights()

            if n % 10 == 0:
                # Below saves memory but also make each iter slower: test call every N loop
                torch_empty_cache()

            n += 1
        # Handle normal layers with weight (exclude lm_head if embeddings tied)
        elif hasattr(module, "weight") and not (config["tie_word_embeddings"] and name == lm_head_name):
            weights[f"{name}.weight"] = to_mx(module.weight.detach().to(torch.float16))

            n += 1

        if hasattr(module, "bias"):
            if module.bias is not None:
                weights[f"{name}.bias"] = mx.array(
                    module.bias.detach().to("cpu", torch.float16).numpy()
                )

    del model.model
    torch_empty_cache()

    # Initialize MLX model
    mlx_config = _mlx_model_config(config)
    model_class, model_args_class = _get_classes(config=mlx_config)
    mlx_model = model_class(model_args_class.from_dict(mlx_config))

    # Load and quantize weights
    log.info("Starting MLX quantization...")
    weights = _sanitize_mlx_weights(mlx_model, weights)
    mlx_model.load_weights(list(weights.items()))
    weights, mlx_config = quantize_model(mlx_model, mlx_config, group_size=gptq_config["group_size"],
                                     bits=gptq_config["bits"], quant_predicate=quant_predicate)
    log.info("MLX quantization completed")

    return weights, mlx_config


def _mlx_prompt_list(prompt):
    """Normalize ``generate()`` inputs to the prompt list mlx_lm accepts."""
    if isinstance(prompt, str):
        return [prompt]
    if torch.is_tensor(prompt):
        prompt = prompt.detach().to("cpu").tolist()
    elif hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    if isinstance(prompt, (list, tuple)):
        if not prompt:
            raise ValueError("MLX requires a non-empty prompt")
        if all(isinstance(token, int) for token in prompt):
            return [list(prompt)]
        return [list(tokens) if not isinstance(tokens, str) else tokens for tokens in prompt]
    raise TypeError(f"MLX prompt must be a string, token list, or tensor: {type(prompt).__name__}")


def _mlx_attention_mask_rows(attention_mask):
    if attention_mask is None:
        return None
    if torch.is_tensor(attention_mask):
        return attention_mask.detach().to("cpu").tolist()
    if hasattr(attention_mask, "tolist"):
        return attention_mask.tolist()
    return attention_mask


def _mlx_strip_padding(prompts, attention_mask, pad_token_id):
    """Remove padded positions from token prompts before ``mlx_lm`` sees them.

    ``mlx_lm.generate`` treats every id in a prompt as content, so a batched,
    left-padded ``input_ids`` makes the pad tokens part of each prompt (#4091
    item 8). ``attention_mask`` is exact; ``pad_token_id`` is a fallback that
    trims leading and trailing pad ids.
    """

    rows = _mlx_attention_mask_rows(attention_mask)
    if rows is not None:
        if rows and not isinstance(rows[0], (list, tuple)):
            rows = [rows]
        if len(rows) != len(prompts):
            raise ValueError(
                f"MLX attention_mask has {len(rows)} rows but {len(prompts)} "
                "prompts were given"
            )
        stripped = []
        for item, mask_row in zip(prompts, rows):
            if isinstance(item, str):
                log.warn(
                    "MLX generate: attention_mask cannot be applied to string "
                    "prompts; tokenize them or pass input_ids"
                )
                return prompts
            if len(mask_row) != len(item):
                raise ValueError(
                    "MLX attention_mask row length does not match the prompt "
                    "token count"
                )
            stripped.append([token for token, keep in zip(item, mask_row) if keep])
        return stripped

    if pad_token_id is None:
        return prompts
    pad = int(pad_token_id)
    stripped = []
    for item in prompts:
        if isinstance(item, str):
            stripped.append(item)
            continue
        start, end = 0, len(item)
        while start < end and item[start] == pad:
            start += 1
        while end > start and item[end - 1] == pad:
            end -= 1
        stripped.append(item[start:end])
    return stripped


def _mlx_stop_strings(stop):
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return [item for item in stop if isinstance(item, str)]


def _mlx_strip_stop(text, stop_strings):
    """Trim a generated string at the earliest stop sequence."""
    if not isinstance(text, str):
        return text
    earliest = None
    for stop in stop_strings:
        index = text.find(stop)
        if index != -1 and (earliest is None or index < earliest):
            earliest = index
    return text if earliest is None else text[:earliest]


def _mlx_tokenizer_with_eos(tokenizer, eos_token_ids):
    """Return a per-call tokenizer whose EOS set includes the caller's ids.

    The runtime binds one tokenizer into ``functools.partial`` for every call,
    so mutating it here would let an ``eos_token_id`` from one call truncate
    all later calls (#4091 item 9). Return a shallow copy instead.
    """
    ids = {int(token) for token in eos_token_ids}
    current = getattr(tokenizer, "eos_token_ids", None)
    if current is not None:
        scoped = copy(tokenizer)
        scoped.eos_token_ids = set(current) | ids
        return scoped
    if isinstance(tokenizer, TokenizerWrapper):
        # Older mlx_lm wrappers expose only the private EOS set.
        scoped = copy(tokenizer)
        scoped._eos_token_ids = set(tokenizer._eos_token_ids) | ids
        return scoped
    return TokenizerWrapper(tokenizer, eos_token_ids=ids)


@torch.inference_mode()
def mlx_generate(model, tokenizer, **kwargs,):
    if not MLX_AVAILABLE:
        raise ValueError("MLX not installed. Please install via `pip install gptqmodel[mlx] --no-build-isolation`.")

    prompt = kwargs.pop("prompt", None)
    if prompt is None:
        prompt = kwargs.pop("prompts", None)
    else:
        kwargs.pop("prompts", None)
    if prompt is None:
        prompt = kwargs.pop("input_ids", None)
    else:
        kwargs.pop("input_ids", None)
    if prompt is None:
        raise ValueError("MLX requires prompts or input_ids to be provided")
    kv = kwargs.pop("kv", None)
    prompts = _mlx_prompt_list(prompt)
    attention_mask = kwargs.pop("attention_mask", None)
    pad_token_id = kwargs.pop("pad_token_id", None)
    prompts = _mlx_strip_padding(prompts, attention_mask, pad_token_id)

    verbose = kwargs.pop("verbose", False)
    kwargs.pop("formatter", None)

    sampling_params = {}
    max_new_tokens = kwargs.pop("max_new_tokens", None)
    max_tokens = kwargs.pop("max_tokens", None)
    sampling_params["max_tokens"] = (
        max_new_tokens if max_new_tokens is not None else (256 if max_tokens is None else max_tokens)
    )

    seed = kwargs.pop("seed", None)
    if seed is not None:
        mx.random.seed(int(seed))

    eos_token_id = kwargs.pop("eos_token_id", None)
    if eos_token_id is not None:
        eos_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
        tokenizer = _mlx_tokenizer_with_eos(tokenizer, eos_ids)

    stop_strings = _mlx_stop_strings(kwargs.pop("stop", None))

    sampler = kwargs.pop("sampler", None)
    temperature = kwargs.pop("temp", None)
    if temperature is None:
        temperature = kwargs.pop("temperature", None)
    do_sample = kwargs.pop("do_sample", None)
    if temperature is None:
        # HF's `do_sample` selects greedy or temperature sampling. MLX's
        # sampler is greedy at temp 0.0, so translate the flag instead of
        # dropping it.
        if do_sample is False:
            temperature = 0.0
        elif do_sample is True:
            temperature = 1.0
    top_p = kwargs.pop("top_p", None)
    min_p = kwargs.pop("min_p", None)
    min_tokens_to_keep = kwargs.pop("min_tokens_to_keep", None)
    if sampler is None and any(value is not None for value in (temperature, top_p, min_p, min_tokens_to_keep)):
        sampler = make_sampler(
            temp=0.0 if temperature is None else temperature,
            top_p=0.0 if top_p is None else top_p,
            min_p=0.0 if min_p is None else min_p,
            min_tokens_to_keep=1 if min_tokens_to_keep is None else min_tokens_to_keep,
        )
    if sampler is not None:
        sampling_params["sampler"] = sampler

    logits_processors = kwargs.pop("logits_processors", None)
    repetition_penalty = kwargs.pop("repetition_penalty", None)
    repetition_context_size = kwargs.pop("repetition_context_size", 20)
    if repetition_penalty is not None and repetition_penalty != 1.0:
        logits_processors = list(logits_processors or []) + make_logits_processors(
            repetition_penalty=repetition_penalty,
            repetition_context_size=repetition_context_size,
        )
    if logits_processors is not None:
        sampling_params["logits_processors"] = logits_processors

    if "max_kv_size" in kwargs:
        sampling_params["max_kv_size"] = kwargs.pop("max_kv_size", None)

    if "prompt_cache" in kwargs:
        sampling_params["prompt_cache"] = kwargs.pop("prompt_cache", None)

    if kv is not None:
        from .sealkv import SealKVConfig
        from .sealkv_mlx_cache import make_sealkv_mlx_cache
        from .turboquant import TurboQuantConfig
        from .turboquant_mlx import make_turboquant_mlx_cache

        if sampling_params.get("prompt_cache") is not None:
            raise ValueError("Pass either kv= or prompt_cache=, not both")
        if sampling_params.get("max_kv_size") is not None:
            raise ValueError(
                "MLX KV-cache quantization does not support max_kv_size"
            )
        if isinstance(kv, SealKVConfig):
            from ..models.ports.qwen3.mlx_attention import with_sealkv_attention

            model = with_sealkv_attention(model, kv)
            if kv.balance_first_layer:
                from dataclasses import replace

                # The generation view has folded the scales into the norm weights.
                kv = replace(kv, balance_first_layer=False)
            sampling_params["prompt_cache"] = make_sealkv_mlx_cache(model, kv)
        elif isinstance(kv, TurboQuantConfig):
            sampling_params["prompt_cache"] = make_turboquant_mlx_cache(model, kv)
        else:
            raise ValueError(
                "MLX KV-cache quantization requires SealKVConfig or "
                f"TurboQuantConfig, got {type(kv).__name__}"
            )

    sampling_params["prefill_step_size"] = kwargs.pop("prefill_step_size", 512)

    if "kv_bits" in kwargs:
        sampling_params["kv_bits"] = kwargs.pop("kv_bits", None)

    sampling_params["kv_group_size"] = kwargs.pop("kv_group_size", 64)
    sampling_params["quantized_kv_start"] = kwargs.pop("quantized_kv_start", 0)

    if "prompt_progress_callback" in kwargs:
        sampling_params["prompt_progress_callback"] = kwargs.pop("prompt_progress_callback", None)

    if kwargs:
        log.warn(
            "MLX generate: ignoring unsupported arguments: "
            + ", ".join(sorted(kwargs))
        )

    results = [
        _mlx_strip_stop(
            generate(model=model, tokenizer=tokenizer, prompt=item, verbose=verbose, **sampling_params),
            stop_strings,
        )
        for item in prompts
    ]
    return results[0] if len(results) == 1 else results
