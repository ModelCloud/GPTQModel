# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""C BPE for scalar calibration text on privately owned Qwen tokenizer graphs."""

import json
from threading import Lock

from transformers.tokenization_utils_tokenizers import TokenizersBackend

from .owned_bytelevel import _UNSET, OwnedByteLevelDecode, _OwnedDecode
from .saved_graph_encode import SavedGraphEncodeMixin


_MIN_ROW_BYTES = 1024
_BUILD_AFTER_BYTES = 2 * 1024 * 1024


def _build_calibration_encoder(snapshot):
    try:
        from tokenicer.engines._saved_graph import _native_bytelevel_bpe
        from tokenicer.lean import _pre_tokenizer_stages
        from tokenicer.local_asset import _qwen_bytelevel_split
    except ImportError:
        return None

    serialized = snapshot()
    if serialized is None:
        return None
    graph = json.loads(serialized)
    post_processor = graph.get("post_processor")
    if (
        graph.get("normalizer") not in (None, {"type": "NFC"})
        or (post_processor is not None and post_processor.get("type") != "ByteLevel")
        or _qwen_bytelevel_split(_pre_tokenizer_stages(graph.get("pre_tokenizer"))) is None
    ):
        return None
    model = graph["model"]
    if model["type"] != "BPE":
        return None
    markers = []
    for entry in graph.get("added_tokens", ()):
        content = entry["content"]
        if content.isascii():
            markers.append(content)
        elif entry.get("normalized"):
            # A non-ASCII spelling can normalize to ASCII, for example K.
            return None
    encoder, scanner = _native_bytelevel_bpe(graph, model, model["vocab"])
    if scanner not in {"unicode", "ascii", "qwen-system", "qwen-system-marks"}:
        return None
    # ASCII input is unchanged by NFC. Any possible added-token match is
    # left to the provider, which implements the full descriptor semantics.
    return encoder.encode_ordinary, tuple(markers)


class OwnedQwenDecode(_OwnedDecode):
    def __init__(self, backend, build_decoder, build_after_bytes):
        super().__init__(backend, build_decoder)
        self._calibration_lock = Lock()
        self._calibration_encoder = _UNSET
        self._calibration_bytes = 0
        self._build_after_bytes = build_after_bytes

    def _calibration_snapshot(self, owner):
        with self.publish_lock:
            if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                return None
            return self.backend.to_str()

    def encode_calibration(self, owner, text):
        if self.released or owner._tokenizer is not self.backend or owner._owned_decode is not self:
            return None
        if owner.split_special_tokens or self.backend.encode_special_tokens or self.backend.padding or self.backend.truncation:
            return None

        prepared = self._calibration_encoder
        if prepared is _UNSET:
            with self._calibration_lock:
                prepared = self._calibration_encoder
                if prepared is _UNSET:
                    self._calibration_bytes += len(text)
                    if self._calibration_bytes < self._build_after_bytes:
                        return None
                    prepared = _build_calibration_encoder(lambda: self._calibration_snapshot(owner))
                    with self.publish_lock:
                        if self.released or owner._owned_decode is not self or owner._tokenizer is not self.backend:
                            return None
                        self._calibration_encoder = prepared
        if prepared is None or self.released:
            return None
        encode, markers = prepared
        if any(marker in text for marker in markers):
            return None
        return encode(text)


class OwnedQwenTokenizer(SavedGraphEncodeMixin, OwnedByteLevelDecode):
    _calibration_build_after_bytes = None

    def _enable_owned_decode(self, builder):
        build_after_bytes = self._calibration_build_after_bytes or _BUILD_AFTER_BYTES
        self._owned_decode = OwnedQwenDecode(self._tokenizer, builder, build_after_bytes)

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
