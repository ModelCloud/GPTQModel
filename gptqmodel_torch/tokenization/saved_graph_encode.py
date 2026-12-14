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
# up to the same budget across rows.
_BUILD_AFTER_ROW_SECONDS = 0.050
_BUILD_AFTER_TOTAL_SECONDS = 0.500
# A short row may trigger the build only after this many timed graph rows show
# that the native encoder is actually faster than the provider.
_GRAPH_SPEED_ROWS = 3
_PROBES = (
    "Hello, world!",
    "  spaced 中文 café ⚡ 1234",
    "<|endoftext|>",
)

_cache = WeakKeyDictionary()
_cache_lock = Lock()


class _State:
    __slots__ = (
        "lock",
        "graph",
        "backend",
        "vocab_size",
        "added_tokens",
        "disabled",
        "provider_seconds",
        "provider_rows",
        "short_rows",
        "graph_seconds",
        "graph_rows",
        "monitor_graph",
    )

    def __init__(self):
        self.lock = Lock()
        self.graph = None
        self.backend = None
        self.vocab_size = None
        self.added_tokens = None
        self.disabled = False
        self.provider_seconds = 0.0
        self.provider_rows = 0
        self.short_rows = 0
        self.graph_seconds = 0.0
        self.graph_rows = 0
        self.monitor_graph = False


def _retire(state):
    """Drop the snapshot and stop rebuilding this tokenizer's graph."""

    state.graph = None
    state.backend = None
    state.vocab_size = None
    state.added_tokens = None
    state.disabled = True


def _added_token_count(backend):
    """Return the number of registered added tokens, or ``None`` if unavailable."""

    try:
        return len(backend.get_added_tokens_decoder())
    except (AttributeError, TypeError):
        return None


def _snapshot_stale(state, backend, tokenizer):
    """Whether a provider mutation made the retained graph unsafe to use."""

    if state.backend is not backend:
        return True
    if state.vocab_size != backend.get_vocab_size(with_added_tokens=True):
        return True
    if isinstance(tokenizer, SavedGraphEncodeMixin):
        # The mixin retires the snapshot from ``_add_tokens`` before a public
        # vocabulary mutation. Avoid rebuilding the added-token table on every
        # row for tokenizers that carry that hook.
        return False
    # A token that already exists in the model vocabulary can be registered as
    # an added/special token without changing the vocabulary size. The added
    # token table still gains (or changes) an entry, and the graph's matching
    # rules no longer describe the provider.
    return state.added_tokens != _added_token_count(backend)


def _retire_tokenizer(tokenizer):
    """Drop a built graph after the caller mutates the tokenizer vocabulary."""

    state = _cache.get(tokenizer)
    if state is None:
        return
    with state.lock:
        if state.graph is not None:
            _retire(state)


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
    state.backend = backend
    state.vocab_size = backend.get_vocab_size(with_added_tokens=True)
    state.added_tokens = _added_token_count(backend)
    state.monitor_graph = True
    return graph


def _graph_for(state, backend, tokenizer, text, text_ids, add_special_tokens, elapsed, short):
    with state.lock:
        if state.disabled:
            return None
        if state.graph is not None:
            if _snapshot_stale(state, backend, tokenizer):
                # The provider vocabulary changed after the snapshot was taken.
                _retire(state)
            return state.graph
        state.provider_seconds += elapsed
        state.provider_rows += 1
        if short:
            state.short_rows += 1
            # One short row must never pay for a graph build. Let its measured
            # provider time accumulate so a later row can amortize the build.
            if state.short_rows < 2:
                return None
        if (
            elapsed < _BUILD_AFTER_ROW_SECONDS
            and state.provider_seconds < _BUILD_AFTER_TOTAL_SECONDS
        ):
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
        if graph is not None and _snapshot_stale(state, backend, tokenizer):
            _retire(state)
            graph = None

    if graph is not None:
        with state.lock:
            started = perf_counter()
            try:
                ids = list(
                    graph.encode(text, add_special_tokens=add_special_tokens).ids
                )
            except Exception:
                _retire(state)
                return None
            if state.monitor_graph:
                state.graph_seconds += perf_counter() - started
                state.graph_rows += 1
                if state.graph_rows >= _GRAPH_SPEED_ROWS:
                    state.monitor_graph = False
                    provider_seconds = state.provider_seconds / max(
                        1, state.provider_rows
                    )
                    graph_seconds = state.graph_seconds / state.graph_rows
                    if graph_seconds >= provider_seconds:
                        # The graph is not paying for itself on this row shape.
                        _retire(state)
                        return None
            return ids

    # A short row cannot trigger a build on its own, but its measured provider
    # time counts toward the accumulated budget that decides the build.
    short = len(text) < min_chars

    started = perf_counter()
    reference = list(
        backend.encode(text, add_special_tokens=add_special_tokens).ids
    )
    elapsed = perf_counter() - started

    # The provider result is already correct; return it even when no graph was
    # built, so the caller never repeats the same encode just to fall back.
    _graph_for(
        state, backend, tokenizer, text, reference, add_special_tokens, elapsed, short
    )
    return reference


def calibration_encode_ids(tokenizer, text, add_special_tokens):
    """Return ids for one plain calibration row, or None when ineligible.

    Every row is timed, including rows shorter than the build floor, so a
    dataset made only of short rows can amortize the graph. A single short row
    never triggers a build; later rows use the accumulated budget. A slow
    provider pays a one-time graph build, verified against the provider on
    probes and the row itself. A row that does not trigger a build returns the
    provider ids already computed. Once a graph exists, short rows use it too,
    and it is retired if it is not faster than the provider over the first few
    rows.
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
