# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from gptqmodel.utils.calibration import tokenize_calibration_text
from gptqmodel_torch.tokenization import saved_graph_encode


pytest.importorskip("tokenicer.engines._saved_graph")


class _Row:
    def __init__(self, ids):
        self.ids = ids


class _Provider:
    """Minimal fast-tokenizer surface used by the saved-graph encoder."""

    is_fast = True
    split_special_tokens = False

    def __init__(self, backend):
        self._tokenizer = backend
        self.warned = []

    def _eventual_warn_about_too_long_sequence(self, ids, max_length=None, verbose=True):
        self.warned.append(len(ids))


class _CorruptBackend:
    """Provider whose long rows disagree with its own serialized graph."""

    padding = None
    truncation = None
    encode_special_tokens = False

    def __init__(self, backend):
        self._backend = backend

    def to_str(self):
        return self._backend.to_str()

    def get_vocab_size(self, with_added_tokens=True):
        return self._backend.get_vocab_size(with_added_tokens=with_added_tokens)

    def encode(self, text, add_special_tokens=True):
        ids = self._backend.encode(text, add_special_tokens=add_special_tokens).ids
        return _Row([(ids[0] + 1) % self.get_vocab_size(), *ids[1:]])


class _Clock:
    """Deterministic stand-in for ``perf_counter``."""

    def __init__(self):
        self.value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


class _TimedBackend:
    """Provider backend whose encodes consume a fixed amount of clock time."""

    def __init__(self, backend, clock, seconds):
        self._backend = backend
        self._clock = clock
        self._seconds = seconds

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def encode(self, *args, **kwargs):
        self._clock.advance(self._seconds)
        return self._backend.encode(*args, **kwargs)


def _patch_clock(monkeypatch, clock):
    """Patch the module clock, or the time module on a pre-fix checkout."""

    if hasattr(saved_graph_encode, "perf_counter"):
        monkeypatch.setattr(saved_graph_encode, "perf_counter", clock)
    else:
        monkeypatch.setattr("time.perf_counter", clock)


def _build_backend():
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [
        "Two cats drink café in the rain. 世界🌍 1234 text_color=LIGHT_GRAY </TABPANEL>",
        "The quick brown fox jumps over the lazy dog.",
        "Ordinary calibration prose with punctuation, numbers 0123456789 and spaces.",
    ]
    backend.train_from_iterator(corpus, trainer)
    return backend


_ROW = ("Two cats drink café. 世界🌍 text_color=LIGHT_GRAY </TABPANEL> " * 40)[:2048]


@pytest.fixture()
def build_immediately(monkeypatch):
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)


def test_slow_provider_gets_a_verified_native_graph(build_immediately):
    provider = _Provider(_build_backend())

    ids = saved_graph_encode.calibration_encode_ids(provider, _ROW, True)

    assert ids == provider._tokenizer.encode(_ROW, add_special_tokens=True).ids
    assert saved_graph_encode._cache[provider].graph is not None
    # The retained graph answers the next row without the provider.
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) == ids


def test_fast_provider_keeps_its_own_path(monkeypatch):
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 3600.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 3600.0)
    provider = _Provider(_build_backend())

    ids = saved_graph_encode.calibration_encode_ids(provider, _ROW, True)

    assert ids == provider._tokenizer.encode(_ROW, add_special_tokens=True).ids
    assert saved_graph_encode._cache[provider].graph is None


def test_accumulated_provider_time_triggers_the_build(monkeypatch):
    # A provider that is fast per row but expensive across a dataset still
    # reaches the graph once the accumulated cost passes the budget.
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 3600.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 1e-9)
    provider = _Provider(_build_backend())

    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is not None
    assert saved_graph_encode._cache[provider].graph is not None


def test_verification_failure_disables_the_native_path(build_immediately):
    provider = _Provider(_CorruptBackend(_build_backend()))

    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) == (
        provider._tokenizer.encode(_ROW, add_special_tokens=True).ids
    )
    assert saved_graph_encode._cache[provider].disabled is True
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None


def test_vocabulary_growth_retires_the_snapshot(build_immediately):
    provider = _Provider(_build_backend())
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is not None
    state = saved_graph_encode._cache[provider]
    assert state.graph is not None

    provider._tokenizer.add_tokens(["brand-new-token"])

    # The retired snapshot still returns the provider result for this row, so
    # the caller does not encode it a second time.
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) == (
        provider._tokenizer.encode(_ROW, add_special_tokens=True).ids
    )
    assert state.disabled is True
    assert state.graph is None
    assert state.vocab_size is None


def test_encode_failure_retires_the_snapshot(build_immediately):
    provider = _Provider(_build_backend())
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is not None
    state = saved_graph_encode._cache[provider]

    class _FailingGraph:
        def encode(self, *args, **kwargs):
            raise RuntimeError("invalid graph state")

    state.graph = _FailingGraph()

    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None
    assert state.disabled is True
    assert state.graph is None
    assert state.vocab_size is None


def test_short_rows_and_ineligible_state_use_the_provider(build_immediately):
    provider = _Provider(_build_backend())
    short = "short row"

    assert saved_graph_encode.calibration_encode_ids(provider, short, True) == (
        provider._tokenizer.encode(short, add_special_tokens=True).ids
    )

    provider._tokenizer.enable_padding(pad_id=0, pad_token="<pad>")
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None

    provider = _Provider(_build_backend())
    provider.split_special_tokens = True
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None


def test_short_rows_use_an_existing_verified_graph(build_immediately):
    provider = _Provider(_build_backend())
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is not None
    state = saved_graph_encode._cache[provider]
    assert state.graph is not None

    calls = []
    original = state.graph.encode

    class _CountingGraph:
        def encode(self, *args, **kwargs):
            calls.append(args[0])
            return original(*args, **kwargs)

    state.graph = _CountingGraph()
    short = "Two cats drink café."
    assert saved_graph_encode.calibration_encode_ids(provider, short, True) == (
        provider._tokenizer.encode(short, add_special_tokens=True).ids
    )
    assert calls == [short]


def test_short_rows_do_not_build_a_graph(monkeypatch):
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 0.0)
    provider = _Provider(_build_backend())
    short = "Two cats."

    assert saved_graph_encode.calibration_encode_ids(provider, short, True) == (
        provider._tokenizer.encode(short, add_special_tokens=True).ids
    )
    assert saved_graph_encode._cache[provider].graph is None


def test_short_rows_accumulate_provider_time_into_a_build(monkeypatch):
    clock = _Clock()
    _patch_clock(monkeypatch, clock)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 3600.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.5)
    provider = _Provider(_TimedBackend(_build_backend(), clock, 0.1))
    short = "Two cats drink café."
    expected = provider._tokenizer.encode(short, add_special_tokens=True).ids

    # The first short row never pays for a build, but its provider time is
    # retained for the accumulated budget.
    assert saved_graph_encode.calibration_encode_ids(provider, short, True) == expected
    state = saved_graph_encode._cache[provider]
    assert state.graph is None
    assert state.provider_seconds == pytest.approx(0.1)

    for _ in range(3):
        assert saved_graph_encode.calibration_encode_ids(provider, short, True) == expected
    assert state.graph is None
    assert state.provider_seconds == pytest.approx(0.4)

    # The fifth short row reaches the 0.5 s budget and builds the graph.
    assert saved_graph_encode.calibration_encode_ids(provider, short, True) == expected
    assert state.graph is not None
    assert state.monitor_graph is True

    # The next rows use the verified graph and keep it because it is faster.
    for _ in range(saved_graph_encode._GRAPH_SPEED_ROWS):
        assert saved_graph_encode.calibration_encode_ids(provider, short, True) == expected
    assert state.graph is not None
    assert state.monitor_graph is False
    assert state.graph_rows == saved_graph_encode._GRAPH_SPEED_ROWS


def test_single_short_row_never_pays_for_a_build(monkeypatch):
    clock = _Clock()
    _patch_clock(monkeypatch, clock)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.5)
    provider = _Provider(_TimedBackend(_build_backend(), clock, 10.0))
    short = "Two cats."

    assert saved_graph_encode.calibration_encode_ids(provider, short, True) == (
        provider._tokenizer.encode(short, add_special_tokens=True).ids
    )
    state = saved_graph_encode._cache[provider]
    assert state.provider_seconds == pytest.approx(10.0)
    assert state.short_rows == 1
    assert state.graph is None


def test_slow_graph_falls_back_to_the_provider(monkeypatch):
    clock = _Clock()
    _patch_clock(monkeypatch, clock)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 3600.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 0.5)

    real_saved_graph = saved_graph_encode._saved_graph

    def slow_saved_graph(serialized):
        graph = real_saved_graph(serialized)

        class _SlowGraph:
            def encode(self, *args, **kwargs):
                clock.advance(1.0)
                return graph.encode(*args, **kwargs)

        return _SlowGraph()

    monkeypatch.setattr(saved_graph_encode, "_saved_graph", slow_saved_graph)
    provider = _Provider(_TimedBackend(_build_backend(), clock, 0.1))
    short = "Two cats drink café."
    expected = provider._tokenizer.encode(short, add_special_tokens=True).ids

    # Five short rows reach the budget and build the graph.
    for _ in range(5):
        assert saved_graph_encode.calibration_encode_ids(provider, short, True) == expected
    state = saved_graph_encode._cache[provider]
    assert state.graph is not None
    assert state.monitor_graph is True

    # The graph is slower than the provider, so it is retired after the first
    # few timed rows and the provider takes over again.
    for _ in range(saved_graph_encode._GRAPH_SPEED_ROWS - 1):
        assert saved_graph_encode.calibration_encode_ids(provider, short, True) == expected
    assert saved_graph_encode.calibration_encode_ids(provider, short, True) is None
    assert state.graph is None
    assert state.disabled is True
    assert saved_graph_encode.calibration_encode_ids(provider, short, True) is None


def test_calibration_dispatch_matches_the_provider(build_immediately):
    provider = _Provider(_build_backend())

    batch = tokenize_calibration_text(provider, _ROW)

    expected = provider._tokenizer.encode(_ROW, add_special_tokens=True).ids
    assert batch["input_ids"].tolist() == [expected]
    assert batch["attention_mask"].tolist() == [[1] * len(expected)]
    assert provider.warned == [len(expected)]


def test_calibration_dispatch_honours_add_special_tokens(build_immediately):
    provider = _Provider(_build_backend())

    batch = tokenize_calibration_text(provider, _ROW, add_special_tokens=False)

    expected = provider._tokenizer.encode(_ROW, add_special_tokens=False).ids
    assert batch["input_ids"].tolist() == [expected]

def test_plain_encode_builds_on_accumulated_cost_and_skips_the_encoding(monkeypatch):
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 3600.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 1e-9)
    provider = _Provider(_build_backend())

    first = saved_graph_encode.plain_encode_ids(provider, "plain row", True)
    second = saved_graph_encode.plain_encode_ids(provider, "another row", True)

    assert first == provider._tokenizer.encode("plain row", add_special_tokens=True).ids
    assert second == provider._tokenizer.encode("another row", add_special_tokens=True).ids
    assert saved_graph_encode._cache[provider].graph is not None


def test_plain_encode_returns_the_single_provider_result_before_a_build(monkeypatch):
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_ROW_SECONDS", 3600.0)
    monkeypatch.setattr(saved_graph_encode, "_BUILD_AFTER_TOTAL_SECONDS", 3600.0)
    provider = _Provider(_build_backend())

    assert saved_graph_encode.plain_encode_ids(provider, "plain row", True) == (
        provider._tokenizer.encode("plain row", add_special_tokens=True).ids
    )
    assert saved_graph_encode._cache[provider].graph is None


class _ProviderBase:
    """Stand-in for the provider ``encode`` kept for non-plain requests."""

    def __init__(self, provider):
        self.provider = provider
        self.calls = []

    def _add_tokens(self, new_tokens, special_tokens=False):
        self.calls.append(("_add_tokens", new_tokens, special_tokens))
        return len(new_tokens)

    def encode(self, text, **kwargs):
        self.calls.append((text, kwargs))
        return "provider"


class _MixinTokenizer(saved_graph_encode.SavedGraphEncodeMixin, _ProviderBase):
    is_fast = True
    split_special_tokens = False

    def __init__(self, backend, provider):
        _ProviderBase.__init__(self, provider)
        self._tokenizer = backend
        self.padding = None
        self.truncation = None


def test_encode_mixin_serves_plain_strings_and_defers_every_other_request(build_immediately):
    backend = _build_backend()
    provider = _Provider(backend)
    tokenizer = _MixinTokenizer(backend, provider)

    assert tokenizer.encode("plain row", add_special_tokens=False) == (
        backend.encode("plain row", add_special_tokens=False).ids
    )
    assert tokenizer.calls == []

    for kwargs in (
        {"text_pair": "pair"},
        {"padding": True},
        {"truncation": True},
        {"max_length": 8},
        {"stride": 1},
        {"padding_side": "left"},
        {"return_tensors": "pt"},
        {"return_offsets_mapping": True},
    ):
        assert tokenizer.encode("plain row", **kwargs) == "provider"

    assert len(tokenizer.calls) == 8
    assert {call[0] for call in tokenizer.calls} == {"plain row"}


def test_special_registration_of_an_existing_token_retires_the_snapshot(build_immediately):
    backend = Tokenizer(models.BPE({"<unk>": 0, "a": 1, "b": 2, "ab": 3}, [("a", "b")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    provider = _Provider(backend)
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is not None
    state = saved_graph_encode._cache[provider]
    assert state.graph is not None
    before = list(state.graph.encode("ab", add_special_tokens=False).ids)

    # "a" is a model token, so the vocabulary size does not change when it is
    # also registered as an added special token. The provider starts matching
    # it before the BPE merge, while the retained graph still merges "ab".
    provider._tokenizer.add_tokens([AddedToken("a", special=True)])
    expected = provider._tokenizer.encode("ab", add_special_tokens=False).ids
    assert expected != before

    assert saved_graph_encode.calibration_encode_ids(provider, "ab", True) == expected
    assert state.disabled is True
    assert state.graph is None


def test_backend_replacement_retires_the_snapshot(build_immediately):
    provider = _Provider(_build_backend())
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is not None
    state = saved_graph_encode._cache[provider]
    assert state.graph is not None

    replacement = _build_backend()
    provider._tokenizer = replacement

    assert saved_graph_encode.calibration_encode_ids(provider, "ab a", True) == (
        replacement.encode("ab a", add_special_tokens=True).ids
    )
    assert state.disabled is True
    assert state.graph is None


def test_mixin_token_registration_retires_the_snapshot(build_immediately):
    backend = _build_backend()
    provider = _Provider(backend)
    tokenizer = _MixinTokenizer(backend, provider)
    assert tokenizer.encode("ab a", add_special_tokens=False) == (
        backend.encode("ab a", add_special_tokens=False).ids
    )
    state = saved_graph_encode._cache[tokenizer]
    assert state.graph is not None

    tokenizer._add_tokens(["a"], special_tokens=True)

    assert state.disabled is True
    assert state.graph is None
