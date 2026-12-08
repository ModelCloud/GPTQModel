# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tie-aware greedy comparison used by the standalone parity tests."""

import pytest
import torch

from tests.test_standalone_llama import assert_greedy_tokens


def _logits(rows):
    return {"first": torch.tensor(rows, dtype=torch.float32)}


def test_greedy_tokens_allow_near_tie_divergence():
    # The standalone token (4) is within the logit tolerance of the reference
    # maximum (3), so the swap is numerical noise rather than a real mismatch.
    assert_greedy_tokens(
        {"first": [3, 4]},
        {"first": [3, 7]},
        _logits([[0.0, 0.0, 0.0, 5.0, 4.9995], [0.0, 0.0, 0.0, 5.0, 4.9995]]),
    )


def test_greedy_tokens_reject_real_divergence():
    with pytest.raises(AssertionError):
        assert_greedy_tokens(
            {"first": [3, 4]},
            {"first": [3, 7]},
            _logits([[0.0, 0.0, 0.0, 5.0, 0.0], [0.0, 0.0, 0.0, 5.0, 0.0]]),
        )


def test_greedy_tokens_stop_after_first_divergence():
    # Later tokens decode from a different prefix, so only the first divergence
    # is checked.
    assert_greedy_tokens(
        {"first": [3, 4, 0]},
        {"first": [3, 7, 7]},
        _logits([[0.0, 0.0, 0.0, 5.0, 4.999], [0.0, 0.0, 0.0, 5.0, 4.999], [0.0, 0.0, 0.0, 5.0, 0.0]]),
    )


def test_greedy_tokens_require_prefix_match():
    with pytest.raises(AssertionError):
        assert_greedy_tokens(
            {"first": [1, 7]},
            {"first": [3, 7]},
            _logits([[0.0, 0.0, 0.0, 5.0, 4.999], [0.0, 0.0, 0.0, 5.0, 4.999]]),
        )
