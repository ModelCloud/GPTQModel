# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from itertools import groupby
from pathlib import Path

import pytest

from gptqmodel.models.ports.deepseek_v3.tokenization_kimi import TikTokenTokenizer as KimiK2Tokenizer
from gptqmodel.models.ports.kimi_k3.tokenization_kimi import TikTokenTokenizer as KimiK3Tokenizer
from gptqmodel.models.ports.kimi_k25.tokenization_kimi import TikTokenTokenizer as KimiK25Tokenizer


PROVIDERS = (KimiK2Tokenizer, KimiK25Tokenizer, KimiK3Tokenizer)
LIMIT = 25_000
ASSETS = Path(__file__).resolve().parent / "fixtures/kimi_k25"


class _ShortText(str):
    def __getitem__(self, key):
        if isinstance(key, int):
            raise AssertionError("a short chunk cannot contain an oversized run")
        return super().__getitem__(key)

    def __iter__(self):
        raise AssertionError("a short chunk cannot contain an oversized run")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_short_chunk_needs_no_character_scan(provider):
    text = _ShortText("世界 🌍\n" * 2_000)
    (chunk,) = provider._split_whitespaces_or_nonwhitespaces(text, LIMIT)
    assert chunk is text


def _reference_chunks(text, limit):
    cuts = [0]
    start = 0
    for _, run in groupby(text, key=str.isspace):
        length = sum(1 for _ in run)
        cuts.extend(range(start + limit, start + length, limit))
        start += length
    cuts.append(len(text))
    return [text[lo:hi] for lo, hi in zip(cuts, cuts[1:])]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_kimi_providers_keep_exact_boundary_tokens(provider):
    tokenizer = provider.from_pretrained(ASSETS, local_files_only=True)
    for text in (
        "", "世界" * 12_499 + "🌍", "x" * LIMIT, "界" * (LIMIT + 1),
        " " * (LIMIT + 1) + "[BOS]世界\n" + "x" * (LIMIT + 1),
    ):
        expected_chunks = _reference_chunks(text, LIMIT)
        assert list(provider._split_whitespaces_or_nonwhitespaces(text, LIMIT)) == expected_chunks
        for allow in (False, True):
            special = {"allowed_special": "all"} if allow else {"disallowed_special": ()}
            expected = [
                token for chunk in expected_chunks for token in tokenizer.model.encode(chunk, **special)
            ]
            assert tokenizer.encode(text, allow_special_tokens=allow) == expected
        assert tokenizer.encode("Hello, 世界!", add_special_tokens=False) == [19180, 11, 220, 2243, 0]
