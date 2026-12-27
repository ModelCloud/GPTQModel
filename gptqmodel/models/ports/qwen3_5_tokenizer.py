# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Owned ByteLevel decode for the released Qwen3.5 tokenizer provider."""

from gptqmodel_torch.tokenization import Tokenicer, owned_bytelevel
from gptqmodel_torch.tokenization.equivalence import register_transformers_equivalent
from gptqmodel_torch.tokenization.qwen_calibration import OwnedQwenTokenizer
from gptqmodel_torch.tokenization.saved_graph_encode import saved_graph_supported

from .native.auto import NativeTokenizer
from .native.qwen3_5.tokenization_qwen3_5 import Qwen3_5Tokenizer as _VendoredQwen3_5Tokenizer


class Qwen3_5Tokenizer(OwnedQwenTokenizer, _VendoredQwen3_5Tokenizer):
    # Transformers uses a class-local constructor when preparing its backend.
    __init__ = _VendoredQwen3_5Tokenizer.__init__


register_transformers_equivalent(Qwen3_5Tokenizer, "Qwen3_5Tokenizer")


def select_owned_provider(provider, options):
    if (
        provider is _VendoredQwen3_5Tokenizer
        and not owned_bytelevel._EXPLICIT_PIPELINE.intersection(options)
        and options.get("gguf_file") is None
        and options.get("use_fast") is not False
    ):
        builder = owned_bytelevel._native_decoder_builder()
        # The saved-graph encoder does not depend on the native decoder, so the
        # owned class still wins on interpreters without one.
        if builder is not None or saved_graph_supported():
            return Qwen3_5Tokenizer, builder
    return provider, None


class Qwen3_5TokenizerLoader:
    @classmethod
    def load(cls, model_id_or_path, *, model_type=None, config=None, **kwargs):
        kwargs.pop("trust_remote_code", None)
        provider = NativeTokenizer.tokenizer_class(
            model_id_or_path, model_type=model_type, config=config, **kwargs
        )
        provider, builder = select_owned_provider(provider, kwargs)
        tokenizer = Tokenicer.load_provider(provider, model_id_or_path, **kwargs)
        if builder is not None and type(tokenizer) is provider:
            tokenizer._enable_owned_decode(builder)
        return tokenizer
