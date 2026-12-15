# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Transformers adapter for Tokenicer's Qwen calibration encoder."""

from tokenicer.runtime import _CALIBRATION_BUILD_AFTER_BYTES as _BUILD_AFTER_BYTES
from tokenicer.runtime import _MIN_CALIBRATION_ROW_BYTES as _MIN_ROW_BYTES
from tokenicer.runtime import (
    OwnedQwenDecode,
    _build_calibration_encoder,
)
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from .owned_bytelevel import OwnedByteLevelDecode
from .saved_graph_encode import SavedGraphEncodeMixin


class OwnedQwenTokenizer(SavedGraphEncodeMixin, OwnedByteLevelDecode):
    _calibration_build_after_bytes = None

    def _enable_owned_decode(self, builder):
        build_after_bytes = self._calibration_build_after_bytes or _BUILD_AFTER_BYTES
        self._owned_decode = OwnedQwenDecode(
            self._tokenizer,
            builder,
            build_after_bytes,
            # Resolve the module global at use time so callers can replace the
            # calibration encoder on the adapter module.
            calibration_builder=lambda snapshot: _build_calibration_encoder(snapshot),
        )

    def _encode_calibration_ids(self, text, add_special_tokens):
        state = self._owned_decode
        if (
            state is None or type(add_special_tokens) is not bool
            or type(text) is not str or len(text) < _MIN_ROW_BYTES or not text.isascii()
            or type(self).__call__ is not TokenizersBackend.__call__
            or type(self)._encode_plus is not TokenizersBackend._encode_plus
            or "_encode_plus" in self.__dict__
        ):
            return None
        return state.encode_calibration(self, text)


__all__ = [
    "OwnedQwenDecode",
    "OwnedQwenTokenizer",
    "_BUILD_AFTER_BYTES",
    "_MIN_ROW_BYTES",
    "_build_calibration_encoder",
]
