# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Select the serialized tokenizer distributed with released Qwen4 checkpoints."""

import sys
from posixpath import join
from threading import Lock

from tokenizers import decoders, models
from transformers.tokenization_utils_tokenizers import TokenizersBackend as _RustTokenizersBackend

from ..native.auto import get_tokenizer_config


_EXPLICIT_PIPELINE = frozenset({
    "tokenizer_object", "tokenizer_file", "decoder", "normalizer", "pre_tokenizer", "post_processor", "vocab", "merges",
})


def _native_decoder_builder():
    if sys.implementation.name != "cpython" or sys.byteorder != "little" or sys.version_info[:2] not in {(3, 13), (3, 14)}:
        return None
    try:
        from tokenicer.engines._saved_graph import _native_bytelevel_decoder
    except ImportError:
        return None
    return _native_bytelevel_decoder


class _DecodeVocabulary:
    """Stream effective ID spellings without copying the Rust vocabulary."""

    def __init__(self, backend, skip_special_tokens):
        self.backend = backend
        self.size = backend.get_vocab_size()
        # Rust retains special spellings even after a descriptor's flag changes.
        self.skipped = (
            {
                backend.id_to_token(token_id)
                for token_id in backend.get_added_tokens_decoder()
                if backend.decode([token_id], skip_special_tokens=True) == ""
            }
            if skip_special_tokens else ()
        )

    def __bool__(self):
        return self.size != 0

    def items(self):
        for token_id in range(self.size):
            token = self.backend.id_to_token(token_id)
            if token is not None:
                yield token_id, "" if token in self.skipped else token


class _OwnedDecode:
    def __init__(self, backend, build_decoder):
        self.backend = backend
        self.build_decoder = build_decoder
        self.decoders = {}
        self.lock = Lock()

    def decoder(self, skip_special_tokens, *, allow_build):
        if skip_special_tokens not in self.decoders:
            if not allow_build:
                return None
            decode = None
            if type(self.backend.decoder) is decoders.ByteLevel and type(self.backend.model) is models.BPE:
                pieces = _DecodeVocabulary(self.backend, skip_special_tokens)
                decode = getattr(self.build_decoder(pieces), "_try_decode_compact", None)
            self.decoders[skip_special_tokens] = decode
        return self.decoders[skip_special_tokens]


class TokenizersBackend(_RustTokenizersBackend):
    """Own a decode snapshot until the live Rust backend can be mutated."""

    _owned_decode = None

    def _release_decode_snapshot(self):
        state = self._owned_decode
        if state is not None:
            with state.lock:
                self._owned_decode = None

    @property
    def backend_tokenizer(self):
        self._release_decode_snapshot()
        return super().backend_tokenizer

    @property
    def decoder(self):
        self._release_decode_snapshot()
        return super().decoder

    def _add_tokens(self, new_tokens, special_tokens=False):
        self._release_decode_snapshot()
        return super()._add_tokens(new_tokens, special_tokens=special_tokens)

    def __getstate__(self):
        # Shallow copies and direct state callers receive the same Rust object.
        self._release_decode_snapshot()
        state = super().__getstate__().copy()
        state.pop("_owned_decode", None)
        return state

    def _decode(self, token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=None, **kwargs):
        state = self._owned_decode
        cleanup = self.clean_up_tokenization_spaces if clean_up_tokenization_spaces is None else clean_up_tokenization_spaces
        if state is not None and cleanup is False and type(skip_special_tokens) is bool and not kwargs:
            ids = [token_ids] if type(token_ids) is int else token_ids
            if type(ids) in (list, tuple):
                with state.lock:
                    decode = None
                    if self._owned_decode is state:
                        if self._tokenizer is state.backend:
                            # GPT-QModel probes single special IDs during load.
                            decode = state.decoder(skip_special_tokens, allow_build=len(ids) > 1)
                        else:
                            self._owned_decode = None
                if decode is not None and (text := decode(ids)) is not None:
                    return text
        return super()._decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )


class Qwen4Tokenizer:
    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        config = get_tokenizer_config(model_id_or_path, **kwargs)
        if config.get("tokenizer_class") == "Qwen4Tokenizer":
            # Qwen publishes the serialized equivalent beside the Python tokenizer.
            kwargs["subfolder"] = join(kwargs.get("subfolder") or "", "tokenizer-compat")
            if not _EXPLICIT_PIPELINE.intersection(kwargs) and (builder := _native_decoder_builder()) is not None:
                tokenizer = TokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
                tokenizer._owned_decode = _OwnedDecode(tokenizer._tokenizer, builder)
                return tokenizer
        return _RustTokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
