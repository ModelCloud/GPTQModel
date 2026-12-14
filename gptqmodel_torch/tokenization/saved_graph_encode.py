# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native ID encoding through a saved tokenizer graph.

The Rust provider serializes every row through its own pre-tokenizer and BPE
implementation. For graphs with large literal ``Split`` tables that costs
hundreds of milliseconds per row, while TokeNicer's saved-graph encoder runs
the same descriptor in native code. This module builds that encoder lazily for
one tokenizer, verifies it against the Rust provider before trusting it, and
falls back to the provider whenever the row or the tokenizer state is not
qualified.

``calibration_encode_ids`` serves calibration rows. ``plain_encode_ids``
serves the ID-only ``encode()`` contract, where no framework ``Encoding`` is
needed and the native encoder replaces the provider's full ``encode_plus``
pipeline. ``SavedGraphEncodeMixin`` narrows that path to plain single-string
requests; every other call keeps the provider.
"""

import json
from threading import Lock
from time import perf_counter
from weakref import WeakKeyDictionary


_MIN_ROW_CHARS = 256
# A provider row this slow is worth the one-time graph build and retained
# memory. Faster providers keep their own path until their measured cost adds
# up to the same budget across rows, which is also how a dataset of short rows
# earns a graph. A built graph is adopted only when it measures faster than the
# provider on the row that triggered the build.
_BUILD_AFTER_ROW_SECONDS = 0.050
_BUILD_AFTER_TOTAL_SECONDS = 0.500
_PROBES = (
    "Hello, world!",
    "  spaced 中文 café ⚡ 1234",
    "<|endoftext|>",
)

_cache = WeakKeyDictionary()
_cache_lock = Lock()


class _State:
    __slots__ = ("lock", "graph", "vocab_size", "disabled", "provider_seconds")

    def __init__(self):
        self.lock = Lock()
        self.graph = None
        self.vocab_size = None
        self.disabled = False
        self.provider_seconds = 0.0


def _retire(state):
    """Drop the snapshot and stop rebuilding this tokenizer's graph."""

    state.graph = None
    state.vocab_size = None
    state.disabled = True


def saved_graph_supported():
    """Whether this installation exposes TokeNicer's saved-graph encoder."""

    try:
        from tokenicer.engines._saved_graph import SavedGraph  # noqa: F401
    except ImportError:
        return False
    return True


def _saved_graph(serialized):
    try:
        from tokenicer.engines._saved_graph import SavedGraph
    except ImportError:
        return None
    try:
        return SavedGraph(json.loads(serialized), apply_batch_defaults=False)
    except (TypeError, ValueError):
        return None


def _backend(tokenizer):
    """Return the Rust tokenizer when its graph can be rebuilt and reused."""

    backend = getattr(tokenizer, "_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str") or not hasattr(backend, "encode"):
        return None
    if getattr(tokenizer, "is_fast", False) is not True:
        return None
    if getattr(tokenizer, "split_special_tokens", False):
        return None
    if getattr(backend, "padding", None) or getattr(backend, "truncation", None):
        return None
    if getattr(backend, "encode_special_tokens", False):
        return None
    return backend


def _state(tokenizer):
    state = _cache.get(tokenizer)
    if state is None:
        with _cache_lock:
            state = _cache.get(tokenizer)
            if state is None:
                state = _State()
                _cache[tokenizer] = state
    return state


def _verify(graph, backend, text, text_ids, add_special_tokens):
    """Confirm the native graph reproduces the provider on probes and this row."""

    for probe in _PROBES:
        for specials in (False, True):
            reference = backend.encode(probe, add_special_tokens=specials).ids
            native = list(graph.encode(probe, add_special_tokens=specials).ids)
            if native != reference:
                return False
    native = list(graph.encode(text, add_special_tokens=add_special_tokens).ids)
    return native == text_ids


def _time_per_call(call, minimum=0.002, cap=256):
    """Average one call over at least ``minimum`` seconds, up to ``cap`` calls."""

    started = perf_counter()
    runs = 0
    while runs < cap:
        call()
        runs += 1
        if perf_counter() - started >= minimum:
            break
    return (perf_counter() - started) / runs


def _is_faster(graph, backend, text, add_special_tokens):
    """Whether the graph beats the provider on this row, not just matches it."""

    # The first native encode may compile or populate caches; it is not part of
    # the steady-state comparison the caller will pay.
    graph.encode(text, add_special_tokens=add_special_tokens)
    provider = _time_per_call(
        lambda: backend.encode(text, add_special_tokens=add_special_tokens)
    )
    native = _time_per_call(
        lambda: graph.encode(text, add_special_tokens=add_special_tokens)
    )
    return native < provider


def _build(state, backend, text, text_ids, add_special_tokens):
    serialized = backend.to_str()
    graph = _saved_graph(serialized)
    if graph is None:
        state.disabled = True
        return None
    try:
        if not _verify(graph, backend, text, text_ids, add_special_tokens):
            state.disabled = True
            return None
        # Correctness is not enough: a slower graph would tax every later row,
        # so the row that paid for the build also decides whether to keep it.
        if not _is_faster(graph, backend, text, add_special_tokens):
            state.disabled = True
            return None
    except Exception:
        state.disabled = True
        return None
    state.graph = graph
    state.vocab_size = backend.get_vocab_size(with_added_tokens=True)
    return graph


def _graph_for(state, backend, text, text_ids, add_special_tokens, elapsed, min_chars):
    with state.lock:
        if state.disabled:
            return None
        if state.graph is not None:
            if state.vocab_size != backend.get_vocab_size(with_added_tokens=True):
                # The provider vocabulary changed after the snapshot was taken.
                _retire(state)
            return state.graph
        state.provider_seconds += elapsed
        # A single long, slow row can justify the build at once. A row below
        # the length floor only contributes to the accumulated budget.
        row_is_slow = len(text) >= min_chars and elapsed >= _BUILD_AFTER_ROW_SECONDS
        if not row_is_slow and state.provider_seconds < _BUILD_AFTER_TOTAL_SECONDS:
            return None
        return _build(state, backend, text, text_ids, add_special_tokens)


def _encode_ids(tokenizer, text, add_special_tokens, min_chars):
    """Return provider or native ids for one plain string, or None if ineligible."""

    if type(text) is not str or type(add_special_tokens) is not bool:
        return None
    backend = _backend(tokenizer)
    if backend is None:
        return None

    state = _state(tokenizer)
    with state.lock:
        if state.disabled:
            return None
        graph = state.graph
        if graph is not None and state.vocab_size != backend.get_vocab_size(
            with_added_tokens=True
        ):
            _retire(state)
            graph = None

    if graph is not None:
        with state.lock:
            try:
                return list(
                    graph.encode(text, add_special_tokens=add_special_tokens).ids
                )
            except Exception:
                _retire(state)
                return None

    started = perf_counter()
    reference = list(
        backend.encode(text, add_special_tokens=add_special_tokens).ids
    )
    elapsed = perf_counter() - started

    # The provider result is already correct; return it even when no graph was
    # built, so the caller never repeats the same encode just to fall back.
    _graph_for(state, backend, text, reference, add_special_tokens, elapsed, min_chars)
    return reference


def calibration_encode_ids(tokenizer, text, add_special_tokens):
    """Return ids for one plain calibration row, or None when ineligible.

    A long, slow row can trigger the one-time build immediately. Shorter rows
    add their provider time to the same budget, so a dataset that never has a
    long row still earns a graph once its measured provider cost pays for one.
    The build is verified against the provider and kept only when it measures
    faster, so a tokenizer that would not benefit keeps the provider path. A
    row that does not trigger a build returns the ids already computed.
    """

    return _encode_ids(tokenizer, text, add_special_tokens, _MIN_ROW_CHARS)


def plain_encode_ids(tokenizer, text, add_special_tokens=True):
    """Return ids for the ID-only ``encode()`` contract.

    Returns None only when the request is not a plain string or the tokenizer
    state is not qualified. The returned list is either the verified native
    graph result or the provider result, never a second provider encode.
    """

    return _encode_ids(tokenizer, text, add_special_tokens, 1)


class SavedGraphEncodeMixin:
    """Route plain single-string ``encode()`` calls through the saved graph.

    The native encoder produces the same ID list without building a framework
    ``Encoding``, which is the expensive part of ``encode_plus``. Paired text,
    padding, truncation, tensor output, extra encode options and any tokenizer
    state that alters the graph keep the provider's full path.
    """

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
