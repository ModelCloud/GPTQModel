# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

import pytest

from gptqmodel.models.ports.deepseek_v3.tokenization_kimi import TikTokenTokenizer as KimiK2Tokenizer
from gptqmodel.models.ports.kimi_k3.tokenization_kimi import TikTokenTokenizer as KimiK3Tokenizer
from gptqmodel.models.ports.kimi_k25.tokenization_kimi import TikTokenTokenizer as KimiK25Tokenizer


ASSETS = Path(__file__).resolve().parent / "fixtures/kimi_k25"
PROVIDERS = (
    pytest.param(KimiK2Tokenizer, id="k2"),
    pytest.param(KimiK25Tokenizer, id="k25"),
    pytest.param(KimiK3Tokenizer, id="k3"),
)


@pytest.fixture(params=PROVIDERS)
def tokenizer(request):
    return request.param.from_pretrained(ASSETS, local_files_only=True)


@pytest.mark.parametrize("allow_special", [False, True])
def test_keyword_encode_keeps_the_explicit_special_token_policy(tokenizer, allow_special):
    text = "[BOS]Hello [EOS]"
    ids = [163584, 19180, 220, 163585] if allow_special else [72706, 4110, 60, 19180, 793, 85521, 60]
    assert tokenizer.encode(text, allow_special_tokens=allow_special) == ids
    assert tokenizer.encode(text, allow_special_tokens=allow_special, add_special_tokens=False) == ids
    assert tokenizer.encode(
        text, allow_special_tokens=allow_special, add_special_tokens=False,
        padding="max_length", max_length=12, truncation=True,
    ) == ids + [tokenizer.pad_token_id] * (12 - len(ids))
    assert tokenizer.encode(
        text, allow_special_tokens=allow_special, add_special_tokens=False,
        max_length=4, truncation=True,
    ) == ids[:4]

    other = "[BOS]world[EOS]"
    expected_pair = tokenizer.encode(other, allow_special_tokens=allow_special)
    assert tokenizer.encode(
        text, text_pair=other, allow_special_tokens=allow_special, add_special_tokens=False,
    ) == ids + expected_pair


def test_keyword_encode_with_ordinary_options_does_not_warn(tokenizer, caplog):
    with caplog.at_level(logging.WARNING):
        assert tokenizer.encode("Hello, 世界!", add_special_tokens=False) == [19180, 11, 220, 2243, 0]
    assert not [record for record in caplog.records if record.name.endswith(".tokenization_kimi")]
