# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from tokenizers import normalizers

from gptqmodel_torch.tokenization.legacy_bert import _CleanCharacters, _ExtraSpaces


def test_legacy_bert_normalizers_use_tokenicer_helpers():
    clean = normalizers.Normalizer.custom(_CleanCharacters())
    assert clean.normalize_str("a\x00b\u200bc\t\r\n") == "abc\t\r\n"

    spaces = normalizers.Normalizer.custom(_ExtraSpaces())
    assert spaces.normalize_str("  a   b  ") == " a b"
    assert spaces.normalize_str("a b") == "a b"
