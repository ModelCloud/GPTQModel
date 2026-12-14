# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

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

    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None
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

    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None
    assert saved_graph_encode._cache[provider].disabled is True
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None


def test_vocabulary_growth_retires_the_snapshot(build_immediately):
    provider = _Provider(_build_backend())
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is not None
    state = saved_graph_encode._cache[provider]
    assert state.graph is not None

    provider._tokenizer.add_tokens(["brand-new-token"])

    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None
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

    assert saved_graph_encode.calibration_encode_ids(provider, "short row", True) is None

    provider._tokenizer.enable_padding(pad_id=0, pad_token="<pad>")
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None

    provider = _Provider(_build_backend())
    provider.split_special_tokens = True
    assert saved_graph_encode.calibration_encode_ids(provider, _ROW, True) is None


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
