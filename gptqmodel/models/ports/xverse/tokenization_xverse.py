# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qualify the released XVERSE Metaspace and ByteFallback decoder."""

from tokenicer.runtime import owned_byte_fallback_decode
from tokenizers import models

from gptqmodel_torch.tokenization.owned_bytelevel import _EXPLICIT_PIPELINE
from gptqmodel_torch.tokenization.owned_serialized import TokenizersBackend
from gptqmodel_torch.tokenization.saved_graph_encode import saved_graph_supported

from ..runtime import TokenizersBackend as RustTokenizersBackend


_MAX_XVERSE_NATIVE_VOCAB_SIZE = 131_072


def enable_xverse_decode(tokenizer, load_kwargs):
    if (
        type(tokenizer) is not RustTokenizersBackend
        or _EXPLICIT_PIPELINE.intersection(load_kwargs)
        or load_kwargs.get("gguf_file") is not None
        or load_kwargs.get("vocab_file") is not None
        or load_kwargs.get("merges_file") is not None
        or load_kwargs.get("use_fast") is False
    ):
        return tokenizer

    backend = tokenizer._tokenizer
    if type(backend.model) is not models.BPE or backend.get_vocab_size() > _MAX_XVERSE_NATIVE_VOCAB_SIZE:
        return tokenizer
    state = owned_byte_fallback_decode(
        backend,
        max_amortized_bpe_vocab_size=_MAX_XVERSE_NATIVE_VOCAB_SIZE,
    )
    if state is not None:
        object.__setattr__(tokenizer, "__class__", TokenizersBackend)
        tokenizer._owned_decode = state
    elif saved_graph_supported():
        # The saved-graph encoder does not depend on the native decoder, so
        # the owned class still wins on interpreters without one.
        object.__setattr__(tokenizer, "__class__", TokenizersBackend)
    return tokenizer
