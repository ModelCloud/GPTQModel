# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native ID encoding through a saved tokenizer graph.

The graph qualification, verification, timing and retirement lifecycle lives
in ``tokenicer.runtime.SavedGraphEncoder``.  This module keeps GPT-QModel's
Transformers mixin and the historical module-level knobs used by callers and
tests.
"""

import json
from time import perf_counter

from tokenicer.engines._saved_graph import SavedGraph
from tokenicer.runtime import (
    SavedGraphEncoder,
    saved_graph_supported,
)


_MIN_ROW_CHARS = 256
_BUILD_AFTER_ROW_SECONDS = 0.050
_BUILD_AFTER_TOTAL_SECONDS = 0.500
_GRAPH_SPEED_ROWS = 3

_encoder = SavedGraphEncoder()
_cache = _encoder.cache


def _saved_graph(serialized):
    try:
        return SavedGraph(json.loads(serialized), apply_batch_defaults=False)
    except (TypeError, ValueError):
        return None


def _sync():
    _encoder.min_row_chars = _MIN_ROW_CHARS
    _encoder.build_after_row_seconds = _BUILD_AFTER_ROW_SECONDS
    _encoder.build_after_total_seconds = _BUILD_AFTER_TOTAL_SECONDS
    _encoder.graph_speed_rows = _GRAPH_SPEED_ROWS
    _encoder.clock = perf_counter
    _encoder.graph_factory = _saved_graph


def _retire_tokenizer(tokenizer):
    _encoder.retire(tokenizer)


def calibration_encode_ids(tokenizer, text, add_special_tokens):
    """Return ids for one plain calibration row, or None when ineligible."""

    _sync()
    return _encoder.calibration_encode_ids(tokenizer, text, add_special_tokens)


def plain_encode_ids(tokenizer, text, add_special_tokens=True):
    """Return ids for the ID-only ``encode()`` contract."""

    _sync()
    return _encoder.plain_encode_ids(tokenizer, text, add_special_tokens)


class SavedGraphEncodeMixin:
    """Route plain single-string ``encode()`` calls through the saved graph.

    The native encoder produces the same ID list without building a framework
    ``Encoding``, which is the expensive part of ``encode_plus``. Paired text,
    padding, truncation, tensor output, extra encode options and any tokenizer
    state that alters the graph keep the provider's full path.
    """

    _retire_saved_graph_on_token_mutation = True

    def _add_tokens(self, new_tokens, special_tokens=False):
        # Adding or re-flagging a token changes the serialized graph even when
        # the vocabulary size stays the same (for example, marking an existing
        # model token as special). Retire before the provider mutates.
        _retire_tokenizer(self)
        return super()._add_tokens(new_tokens, special_tokens=special_tokens)

    def encode(
        self,
        text,
        text_pair=None,
        add_special_tokens=True,
        padding=False,
        truncation=None,
        max_length=None,
        stride=0,
        padding_side=None,
        return_tensors=None,
        **kwargs,
    ):
        if (
            text_pair is None
            and type(text) is str
            and padding is False
            and truncation is None
            and max_length is None
            and stride == 0
            and padding_side is None
            and return_tensors is None
            and not kwargs
        ):
            ids = plain_encode_ids(self, text, add_special_tokens)
            if ids is not None:
                return ids
        return super().encode(
            text,
            text_pair=text_pair,
            add_special_tokens=add_special_tokens,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            stride=stride,
            padding_side=padding_side,
            return_tensors=return_tensors,
            **kwargs,
        )


__all__ = [
    "SavedGraphEncodeMixin",
    "calibration_encode_ids",
    "plain_encode_ids",
    "saved_graph_supported",
]
