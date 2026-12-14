# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native encoding of plain calibration rows through a saved tokenizer graph.

The Rust provider serializes every row through its own pre-tokenizer and BPE
implementation. For graphs with large literal ``Split`` tables that costs
hundreds of milliseconds per row, while TokeNicer's saved-graph encoder runs
the same descriptor in native code. This module builds that encoder lazily for
one tokenizer, verifies it against the Rust provider before trusting it, and
falls back to the provider whenever the row or the tokenizer state is not
qualified.
"""

import json
from threading import Lock
from weakref import WeakKeyDictionary


_MIN_ROW_CHARS = 256
# A provider row this slow is worth the one-time graph build and retained
# memory. Faster providers keep their own path until their measured cost adds
# up to the same budget across rows.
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
    except Exception:
        state.disabled = True
        return None
    state.graph = graph
    state.vocab_size = backend.get_vocab_size(with_added_tokens=True)
    return graph


def _graph_for(state, backend, text, text_ids, add_special_tokens, elapsed):
    with state.lock:
        if state.disabled:
            return None
        if state.graph is not None:
            if state.vocab_size != backend.get_vocab_size(with_added_tokens=True):
                # The provider vocabulary changed after the snapshot was taken.
                _retire(state)
            return state.graph
        state.provider_seconds += elapsed
        if (
            elapsed < _BUILD_AFTER_ROW_SECONDS
            and state.provider_seconds < _BUILD_AFTER_TOTAL_SECONDS
        ):
            return None
        return _build(state, backend, text, text_ids, add_special_tokens)


def calibration_encode_ids(tokenizer, text, add_special_tokens):
    """Return native ids for one plain calibration row, or None to use the provider.

    The first qualifying row is timed; a provider that is already fast keeps its
    path so no large graph is retained. A slow provider pays a one-time graph
    build, verified against the provider on probes and the row itself.
    """

    if type(text) is not str or len(text) < _MIN_ROW_CHARS:
        return None
    if type(add_special_tokens) is not bool:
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
            return None

    if graph is not None:
        with state.lock:
            try:
                return list(
                    graph.encode(text, add_special_tokens=add_special_tokens).ids
                )
            except Exception:
                _retire(state)
                return None

    from time import perf_counter

    started = perf_counter()
    reference = backend.encode(text, add_special_tokens=bool(add_special_tokens)).ids
    elapsed = perf_counter() - started

    graph = _graph_for(state, backend, text, reference, add_special_tokens, elapsed)
    if graph is None:
        return None
    return list(reference)


__all__ = ["calibration_encode_ids"]
