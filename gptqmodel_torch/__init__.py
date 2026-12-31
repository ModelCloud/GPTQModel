# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Torch primitives shared by GPT-QModel quantizers and inference backends."""


from .kv_codec import KVBitsConfig as KVBitsConfig
from .kv_policy import KVCacheConfig as KVCacheConfig
from .kv_policy import RadixConfig as RadixConfig
from .kv_policy import SealKVConfig as SealKVConfig
from .kv_policy import TurboQuantConfig as TurboQuantConfig
from .paged_kv import CacheStats as CacheStats


def load_llama_checkpoint(src, *, device="cpu", dtype=None):
    """Load a local 4-bit AWQ GEMM Llama checkpoint for token-ID inference.

    Packed words and scales retain their checkpoint dtypes. Other floating-point
    tensors default to the embedding dtype. Supports single-file and indexed
    safetensors checkpoints.
    """
    from .llama_loader import load_checkpoint

    return load_checkpoint(src, device=device, dtype=dtype, required_family="llama")


def load_checkpoint(src, *, device="cpu", dtype=None):
    """Load a supported local 4-bit AWQ GEMM or GPTQ safetensors checkpoint."""
    from .llama_loader import load_checkpoint as load

    return load(src, device=device, dtype=dtype)



def load_tokenizer(src, *, format="serialized", **options):
    """Load a local tokenizer asset using GPT-QModel's tokenizer runtime.

    Use ``serialized`` for tokenizer.json, ``sentencepiece`` for a binary model,
    ``tiktoken`` for a rank file, or ``qwen_bpe`` for Qwen vocabulary and merges.
    Options go directly to the selected factory.
    """
    if format not in ("serialized", "sentencepiece", "tiktoken", "qwen_bpe"):
        raise ValueError(f"Unsupported tokenizer asset format {format!r}")
    from . import tokenization

    factory = getattr(tokenization, f"load_{format}")
    return factory(src=src, **options)


def supported_model_types():
    """Return the registered standalone decoder model types."""
    from .llama import supported_model_types as model_types

    return model_types()
