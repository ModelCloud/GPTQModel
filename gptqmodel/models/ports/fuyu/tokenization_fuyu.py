# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native ByteFallback decoding for the package-owned Fuyu tokenizer."""

from gptqmodel_torch.tokenization.owned_byte_fallback import _native_decoder_builders, _OwnedByteFallbackDecode
from gptqmodel_torch.tokenization.owned_bytelevel import (
    _EXPLICIT_PIPELINE,
    OwnedByteLevelDecode,
)
from gptqmodel_torch.tokenization.saved_graph_encode import (
    SavedGraphEncodeMixin,
    saved_graph_supported,
)

from ..native.auto import NativeTokenizer, _select_owned_tokenizer_provider
from ..runtime import TokenizersBackend as _RustTokenizersBackend


class TokenizersBackend(SavedGraphEncodeMixin, OwnedByteLevelDecode, _RustTokenizersBackend):
    """Owned decode plus a native ID-only encode for plain strings."""


class FuyuTokenizer(NativeTokenizer):
    @classmethod
    def from_pretrained(cls, model_id_or_path, *, model_type=None, **kwargs):
        from gptqmodel_torch.tokenization import Tokenicer

        kwargs.pop("trust_remote_code", None)
        config = kwargs.pop("config", None)
        provider = cls.tokenizer_class(model_id_or_path, model_type=model_type, config=config, **kwargs)
        builders = _native_decoder_builders()
        if (
            provider is _RustTokenizersBackend
            and kwargs.get("use_fast") is not False
            and not _EXPLICIT_PIPELINE.intersection(kwargs)
            and (builders is not None or saved_graph_supported())
        ):
            tokenizer = Tokenicer.load_provider(TokenizersBackend, model_id_or_path, **kwargs)
            if type(tokenizer) is TokenizersBackend and builders is not None:
                tokenizer._owned_decode = _OwnedByteFallbackDecode(tokenizer._tokenizer, *builders)
            return tokenizer
        provider, native_decoder = _select_owned_tokenizer_provider(provider, kwargs, model_type)
        tokenizer = Tokenicer.load_provider(provider, model_id_or_path, **kwargs)
        if native_decoder is not None and type(tokenizer) is provider:
            tokenizer._enable_owned_decode(native_decoder)
        return tokenizer
