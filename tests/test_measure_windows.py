# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Sliding-window coverage: every transition is scored exactly once.

PPL must weight each next-token transition in a row once. Overlapping windows
exist to give the model context, not to score the shared tokens again, and an
adjacent window must keep one token of context so the transition at the seam is
not lost. A position-local model makes that a sharp regression: its logits do
not depend on the window, so changing window or stride cannot change PPL.
"""

import math
from unittest.mock import patch

import pytest
import torch

from gptqmodel.measure import (
    MeasureConfig,
    PPLConfig,
    TokenWindow,
    build_token_rows,
    capture_reference,
)
from gptqmodel.measure.runner import measure_models


ROW = [0, 0, 1, 1, 0, 0, 1, 0]
CASES = [
    (8, 8),
    (4, 2),
    (4, 0),
    (4, 4),
    (4, 1),
    (4, 100),
    (2, 1),
]


class _PositionLocal(torch.nn.Module):
    """Logits depend only on the token at each position, never on the window."""

    def forward(self, input_ids, attention_mask):
        return torch.stack([torch.zeros_like(input_ids), input_ids * -2.0], dim=-1)


def _oracle_ppl(row):
    nll = [
        math.log1p(math.exp(-2 * previous)) + 2 * previous * target
        for previous, target in zip(row, row[1:])
    ]
    return math.exp(sum(nll) / len(nll))


def _windows(row, window, stride):
    return build_token_rows(None, [row], window=window, stride=stride, max_rows=1024)


@pytest.mark.parametrize("window,stride", CASES)
def test_window_and_stride_do_not_change_ppl(window, stride):
    model = _PositionLocal()
    report = measure_models(
        model,
        model,
        _windows(ROW, window, stride),
        MeasureConfig(
            metrics=PPLConfig(window=window, stride=stride),
            dataset=[ROW],
            reference=model,
            max_batches=64,
        ),
    )

    assert report.values["PPL"] == pytest.approx(_oracle_ppl(ROW), rel=1e-5)


def test_plain_token_rows_still_score_every_transition():
    model = _PositionLocal()
    report = measure_models(
        model,
        model,
        [torch.tensor(ROW).unsqueeze(0)],
        MeasureConfig(metrics=PPLConfig(window=4, stride=2), dataset=[ROW], reference=model),
    )

    assert report.values["PPL"] == pytest.approx(_oracle_ppl(ROW), rel=1e-5)


def test_model_measure_matches_the_oracle_for_every_window():
    from gptqmodel.models.base import BaseQModel

    class _Wrapper:
        measure = BaseQModel.measure
        _measurement_reference = BaseQModel._measurement_reference

    model = _Wrapper()
    model.model = _PositionLocal()

    for window, stride in CASES:
        report = model.measure(
            MeasureConfig(
                metrics=PPLConfig(window=window, stride=stride),
                dataset=[ROW],
                reference=model.model,
                max_batches=64,
            )
        )
        assert report.values["PPL"] == pytest.approx(_oracle_ppl(ROW), rel=1e-5), (window, stride)


@pytest.mark.parametrize("length", [2, 3, 5, 8, 17])
@pytest.mark.parametrize("window", [2, 3, 4, 8, 16])
@pytest.mark.parametrize("stride", [0, 1, 2, 3, 4, 8, 16, 100])
def test_masks_partition_the_row_exactly_once(length, window, stride):
    row = list(range(100, 100 + length))
    windows = _windows(row, window, stride)

    covered = []
    for window_row in windows:
        assert isinstance(window_row, TokenWindow)
        tokens = window_row.input_ids.reshape(-1).tolist()
        mask = window_row.score_mask.reshape(-1)
        assert len(tokens) <= window
        assert len(tokens) >= 2
        # The window is a contiguous slice of the row, and only targets are marked.
        assert tokens == row[tokens[0] - 100:tokens[0] - 100 + len(tokens)]
        assert not bool(mask[0])
        # Newly scored targets form a contiguous suffix: context may lead, but a
        # scored target is never followed by an unscored one.
        assert bool((mask[1:].int().diff() >= 0).all())
        for position in torch.nonzero(mask, as_tuple=False).reshape(-1).tolist():
            covered.append(tokens[position])

    # A target token at index t means the transition (t - 1) -> t.
    assert sorted(covered) == list(range(101, 100 + length))


def test_token_window_rejects_a_mismatched_mask():
    ids = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="score_mask"):
        TokenWindow(input_ids=ids, score_mask=torch.ones(1, 3, dtype=torch.bool))
    with pytest.raises(ValueError, match="input_ids"):
        TokenWindow(input_ids=torch.zeros(4), score_mask=torch.zeros(4, dtype=torch.bool))
    with pytest.raises(ValueError, match="input_ids"):
        TokenWindow(input_ids=torch.zeros(2, 4), score_mask=torch.zeros(2, 4, dtype=torch.bool))


def test_build_token_rows_rejects_a_degenerate_window():
    with pytest.raises(ValueError, match="window"):
        build_token_rows(None, [ROW], window=1)


class _WordTokenizer:
    """A tiny tokenizer that maps whitespace-separated words to ids."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.texts = []

    def __call__(self, text, return_tensors="pt"):
        assert return_tensors == "pt"
        self.texts.append(text)
        ids = [self.vocabulary[word] for word in text.split()]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _row_ids(windows):
    return [window.input_ids.reshape(-1).tolist() for window in windows]


def test_build_token_rows_accepts_text_strings():
    tokenizer = _WordTokenizer({"hello": 11, "world": 12})

    windows = build_token_rows(tokenizer, ["hello world"], window=8)

    assert _row_ids(windows) == [[11, 12]]
    assert tokenizer.texts == ["hello world"]


def test_build_token_rows_accepts_mapping_text_rows():
    tokenizer = _WordTokenizer({"hello": 11, "world": 12, "foo": 13, "bar": 14})

    windows = build_token_rows(tokenizer, [{"text": "hello world foo bar"}], window=8)

    assert _row_ids(windows) == [[11, 12, 13, 14]]
    assert tokenizer.texts == ["hello world foo bar"]


def test_build_token_rows_accepts_mapping_id_rows():
    class _NoTokenizer:
        def __call__(self, *args, **kwargs):
            raise AssertionError("mapping `input_ids` rows must not be tokenized")

    windows = build_token_rows(
        _NoTokenizer(),
        [{"input_ids": [1, 2, 3, 4], "attention_mask": [1, 1, 1, 1]}],
        window=8,
    )

    assert _row_ids(windows) == [[1, 2, 3, 4]]


def test_mapping_attention_mask_excludes_padding_from_scoring():
    class _ZeroLogits(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return torch.zeros(*input_ids.shape, 8)

    padded = build_token_rows(
        None,
        [{"input_ids": [1, 2, 0, 0], "attention_mask": [1, 1, 0, 0]}],
        window=8,
    )
    plain = build_token_rows(
        None,
        [{"input_ids": [1, 2], "attention_mask": [1, 1]}],
        window=8,
    )

    assert _row_ids(padded) == [[1, 2]]
    for rows in (padded, plain):
        capture = capture_reference(
            _ZeroLogits(), rows, MeasureConfig(metrics=[PPLConfig()])
        )
        assert capture.tokens == 1
        assert capture.batches[0].attention_mask.tolist() == [[1, 1]]


def test_mapping_attention_mask_fractional_values_match_tensor_rows():
    class _ZeroLogits(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return torch.zeros(*input_ids.shape, 8)

    expected_ids = [[1, 2, 3]]
    expected_score_mask = [[False, True, True]]
    for attention_mask in (
        [1.0, 0.5, 1.0, 0.0],
        (1.0, 0.5, 1.0, 0.0),
        torch.tensor([1.0, 0.5, 1.0, 0.0]),
        [1, 1, 1, 0],
    ):
        rows = build_token_rows(
            None,
            [{"input_ids": [1, 2, 3, 0], "attention_mask": attention_mask}],
            window=8,
        )

        assert len(rows) == 1
        assert rows[0].input_ids.tolist() == expected_ids
        assert rows[0].score_mask.tolist() == expected_score_mask
        assert int(rows[0].score_mask.sum()) == 2
        capture = capture_reference(
            _ZeroLogits(), rows, MeasureConfig(metrics=[PPLConfig()])
        )
        assert capture.tokens == 2


def test_build_token_rows_stops_at_max_rows_without_building_extra_windows():
    tokens = torch.arange(1024)
    with patch("torch.arange", wraps=torch.arange) as arange:
        rows = build_token_rows(None, [tokens], window=32, stride=1, max_rows=1)

    assert len(rows) == 1
    # One window built, not all 993 windows of the row.
    assert arange.call_count == 1


def test_capture_reference_pads_only_rows_within_max_batches():
    class _ZeroLogits(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return torch.zeros(*input_ids.shape, 8)

    with patch("torch.full", wraps=torch.full) as full:
        capture = capture_reference(
            _ZeroLogits(),
            [torch.tensor([1, 2])] * 64,
            MeasureConfig(metrics=[PPLConfig()], batch=1, max_batches=1),
        )

    assert len(capture.batches) == 1
    # One padded input batch allocated, not one per supplied row.
    assert full.call_count == 1


def test_build_token_rows_accepts_hf_dataset_rows():
    from datashoal import hf_compat as datasets
    tokenizer = _WordTokenizer({"hello": 11, "world": 12, "foo": 13, "bar": 14, "baz": 15})
    dataset = datasets.Dataset.from_dict({"text": ["hello world", "foo bar baz"]})

    windows = build_token_rows(tokenizer, dataset, window=8, max_rows=8)

    assert _row_ids(windows) == [[11, 12], [13, 14, 15]]
    assert tokenizer.texts == ["hello world", "foo bar baz"]


def test_build_token_rows_rejects_unknown_mapping_rows():
    with pytest.raises(ValueError, match="`input_ids`.*`text`"):
        build_token_rows(None, [{"foo": "bar"}], window=8)
