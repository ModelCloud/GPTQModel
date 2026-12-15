# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned native decode for the standard Qwen2 tokenizer provider."""

from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.owned_bytelevel import (
    _EXPLICIT_PIPELINE,
    _native_decoder_builder,
)
from gptqmodel_torch.tokenization.qwen_calibration import OwnedQwenTokenizer
from gptqmodel_torch.tokenization.saved_graph_encode import saved_graph_supported

from ..native.qwen2.tokenization_qwen2 import Qwen2Tokenizer as _VendoredQwen2Tokenizer


class Qwen2Tokenizer(OwnedQwenTokenizer, _VendoredQwen2Tokenizer):
    # Transformers uses a class-local constructor to select JSON reconstruction.
    __init__ = _VendoredQwen2Tokenizer.__init__

register_transformers_equivalent(Qwen2Tokenizer, "Qwen2Tokenizer")


def select_owned_provider(provider, options):
    if provider is _VendoredQwen2Tokenizer and not _EXPLICIT_PIPELINE.intersection(options):
        if (builder := _native_decoder_builder()) is not None:
            return Qwen2Tokenizer, builder
        # The saved-graph encoder does not depend on the native decoder, so
        # the owned class still wins on interpreters without one.
        if saved_graph_supported():
            return Qwen2Tokenizer, None
    return provider, None


def load_owned_qwen2_provider(provider, model_id_or_path, **kwargs):
    from gptqmodel_torch.tokenization import Tokenicer

    provider, builder = select_owned_provider(provider, kwargs)
    tokenizer = Tokenicer.load_provider(provider, model_id_or_path, **kwargs)
    if builder is not None and type(tokenizer) is provider:
        tokenizer._enable_owned_decode(builder)
    return tokenizer
