# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Fuse decoding for the package-owned OmniASR LLM tokenizer."""

from tokenicer.runtime import owned_fuse_decode

from gptqmodel_torch.tokenization.owned_bytelevel import _EXPLICIT_PIPELINE, OwnedByteLevelDecode
from gptqmodel_torch.tokenization.saved_graph_encode import SavedGraphEncodeMixin, saved_graph_supported

from ..runtime import TokenizersBackend as _RustTokenizersBackend


class TokenizersBackend(SavedGraphEncodeMixin, OwnedByteLevelDecode, _RustTokenizersBackend):
    def _enable_owned_decode(self, factory):
        state = factory(self._tokenizer)
        if state is not None:
            self._owned_decode = state


def select_owned_provider(provider, load_kwargs):
    if (
        provider is _RustTokenizersBackend
        and load_kwargs.get("use_fast") is not False
        and not _EXPLICIT_PIPELINE.intersection(load_kwargs)
        and saved_graph_supported()
    ):
        return TokenizersBackend, owned_fuse_decode
    return provider, None


def load_owned_provider(model_id_or_path, **kwargs):
    """Load the owned OmniASR backend and enable native Fuse decoding when available."""
    from gptqmodel_torch.tokenization import Tokenicer

    provider, factory = select_owned_provider(_RustTokenizersBackend, kwargs)
    tokenizer = Tokenicer.load_provider(provider, model_id_or_path, **kwargs)
    if factory is not None and type(tokenizer) is provider:
        tokenizer._enable_owned_decode(factory)
    return tokenizer
