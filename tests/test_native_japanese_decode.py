# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import random
from copy import copy

import pytest
from tokenizers import AddedToken
from transformers.tokenization_python import PythonBackend

from gptqmodel_torch.tokenization.legacy import load_legacy_tokenizer
from gptqmodel_torch.tokenization.legacy_japanese import GPTNeoXJapaneseTokenizer


def _require_native_encoder():
    module = pytest.importorskip("tokenicer.engines._jit", exc_type=ImportError)
    from tokenicer import EngineConfig

    native = getattr(module, "native", None)
    if native is None or getattr(native(EngineConfig()), "Encoder", None) is None:
        pytest.skip("TokeNicer native encoder is unavailable")


@pytest.fixture
def assets(tmp_path):
    vocab_lines = [
        "<|endoftext|>",
        "<|startoftext|>",
        "<SP>",
        "<BR>",
        "<TAB>",
        "<BLOCK>",
        "<KIGOU>",
        "<U2000U2BFF>",
        "<EMOJI_CAT>",
        "<EMOJI_SPARK>",
        "東京,トウキョウ",
        "天気",
        "は",
        "晴れ",
        "hello",
        "world",
        "?",
        ".",
        "!",
        *(f"<|byte{b}|>" for b in range(256)),
    ]
    emoji_payload = {
        "emoji": {"🐱": "<EMOJI_CAT>", "✨": "<EMOJI_SPARK>"},
        "emoji_inv": {"<EMOJI_CAT>": "🐱", "<EMOJI_SPARK>": "✨"},
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "gpt_neox_japanese"}), encoding="utf-8"
    )
    (tmp_path / "vocab.txt").write_text(
        "\n".join(vocab_lines) + "\n", encoding="utf-8"
    )
    (tmp_path / "emoji.json").write_text(
        json.dumps(emoji_payload, ensure_ascii=False), encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def provider(assets):
    tokenizer = load_legacy_tokenizer(str(assets))
    assert type(tokenizer) is GPTNeoXJapaneseTokenizer
    return tokenizer


def test_japanese_native_decode_uses_tokenicer_and_matches_reference(
    provider, monkeypatch
):
    _require_native_encoder()
    reference = PythonBackend._decode

    # Pre-compute reference outputs for all singleton IDs and 512 random sequences.
    n_vocab = provider.vocab_size
    singleton_expected = {
        skip: [
            reference(provider, [token_id], skip_special_tokens=skip)
            for token_id in range(n_vocab)
        ]
        for skip in (False, True)
    }

    rng = random.Random(8744)
    sequences = [
        [rng.randrange(n_vocab) for _ in range(rng.randint(0, 24))] for _ in range(512)
    ]
    seq_expected = {
        (skip, cleanup): [
            reference(
                provider,
                seq,
                skip_special_tokens=skip,
                clean_up_tokenization_spaces=cleanup,
            )
            for seq in sequences
        ]
        for skip in (False, True)
        for cleanup in (False, True)
    }

    prompts = [
        "東京 の 天気 は 晴れ ! 🐱✨",
        "hello , world .\n\t東京",
        "Two cats drink café. 世界🌍\n",
    ]
    prompt_ids = [
        [provider.bos_token_id, *provider.encode(prompt), provider.eos_token_id]
        for prompt in prompts
    ]
    prompt_expected = {
        skip: [
            reference(provider, ids, skip_special_tokens=skip) for ids in prompt_ids
        ]
        for skip in (False, True)
    }

    # Now fail if Python's per-token convert_ids_to_tokens runs on any eligible list/tuple decode.
    def reference_called(_ids, **_kwargs):
        pytest.fail("The Python ID lookup ran for an eligible decode")

    monkeypatch.setattr(provider, "convert_ids_to_tokens", reference_called)

    for skip in (False, True):
        for token_id in range(n_vocab):
            assert (
                provider.decode([token_id], skip_special_tokens=skip)
                == singleton_expected[skip][token_id]
            )

    for (skip, cleanup), expected_rows in seq_expected.items():
        actual_rows = [
            provider.decode(
                seq,
                skip_special_tokens=skip,
                clean_up_tokenization_spaces=cleanup,
            )
            for seq in sequences
        ]
        assert actual_rows == expected_rows

    for skip in (False, True):
        assert (
            provider.batch_decode(prompt_ids, skip_special_tokens=skip)
            == prompt_expected[skip]
        )

    # Verify byte replacement preserves per-piece UTF-8 replacement semantics.
    byte_a = provider.convert_tokens_to_ids("<|byte65|>")
    utf8_bytes = [provider.convert_tokens_to_ids(f"<|byte{b}|>") for b in "あ".encode("utf-8")]
    assert provider.decode([byte_a, *utf8_bytes]) == "A\ufffd\ufffd\ufffd"


def test_japanese_decode_preserves_added_special_invalid_and_cleanup(provider):
    reference = PythonBackend._decode

    # Whitespace cleanup toggle.
    punct_ids = [
        provider.convert_tokens_to_ids(tok)
        for tok in ("<SP>", "hello", "<SP>", "?", "<SP>", "world", "<SP>", ".", "<SP>")
    ]
    assert provider.decode(punct_ids, clean_up_tokenization_spaces=True) == reference(
        provider, punct_ids, clean_up_tokenization_spaces=True
    )
    assert provider.decode(punct_ids, clean_up_tokenization_spaces=False) == reference(
        provider, punct_ids, clean_up_tokenization_spaces=False
    )
    assert provider.decode(punct_ids, clean_up_tokenization_spaces=True) == "hello? world."
    assert provider.decode(punct_ids, clean_up_tokenization_spaces=False) == "hello ? world ."

    # Bare singleton int follows PythonBackend semantics (ignores skip_special_tokens).
    assert provider.decode(provider.eos_token_id, skip_special_tokens=True) == "<|endoftext|>"

    # Invalid ID handling matches PythonBackend.
    with pytest.raises(IndexError):
        provider.decode([provider.vocab_size + 5])
    with pytest.raises(IndexError):
        provider.decode([2**40])
    with pytest.raises(ValueError):
        provider.decode(["not-an-id"])
    assert provider.decode([-1]) == reference(provider, [-1])

    # Out-of-vocab added token falls back when present, while ordinary rows stay native.
    assert provider.add_tokens(["<EXTRA>"]) == 1
    extra_id = provider.convert_tokens_to_ids("<EXTRA>")
    base_row = [provider.convert_tokens_to_ids("東京"), provider.convert_tokens_to_ids("晴れ")]
    assert provider.decode([*base_row, extra_id]) == "東京晴れ<EXTRA>"
    assert provider.decode(base_row) == "東京晴れ"

    # In-vocab added token overriding a vocab ID with a differing spelling falls back.
    sp_id = provider.convert_tokens_to_ids("<SP>")
    provider._added_tokens_decoder[sp_id] = AddedToken("<SP>", special=False)
    assert provider.decode([base_row[0], sp_id, base_row[1]]) == "東京<SP>晴れ"


def test_japanese_decode_observes_mutable_tables_and_save_reload(provider, tmp_path, monkeypatch):
    _require_native_encoder()
    tok_id = provider.convert_tokens_to_ids("東京")
    emoji_id = provider.convert_tokens_to_ids("<EMOJI_CAT>")

    # Save and reload preserves native decoding.
    saved = tmp_path / "saved"
    provider.save_pretrained(str(saved))
    reloaded = GPTNeoXJapaneseTokenizer.from_pretrained(str(saved))
    assert reloaded._native_decoder is not None

    def reference_called(_ids, **_kwargs):
        pytest.fail("Reloaded tokenizer fell back to Python ID lookup")

    monkeypatch.setattr(reloaded, "convert_ids_to_tokens", reference_called)
    assert reloaded.decode([tok_id, emoji_id]) == "東京🐱"

    # Mutating canonical or emoji_inv invalidates the native table immediately.
    assert provider.decode([tok_id, emoji_id]) == "東京🐱"
    provider.canonical[tok_id] = "大阪"
    assert provider.decode([tok_id, emoji_id]) == "大阪🐱"
    provider.emoji_inv["<EMOJI_CAT>"] = "🐶"
    assert provider.decode([tok_id, emoji_id]) == "大阪🐶"


def test_japanese_decode_preserves_pickle_and_copy_contract(provider):
    _require_native_encoder()
    token_id = provider.convert_tokens_to_ids("東京")
    assert provider._native_decoder is not None
    restored = pickle.loads(pickle.dumps(provider))
    assert provider._native_decoder is None
    assert restored.decode([token_id]) == "東京"
    assert restored.__getstate__()["canonical"][token_id] == "東京"
    assert "_native_decoder" not in restored.__getstate__()

    shallow = copy(provider)
    shallow.canonical[token_id] = "大阪"
    assert provider.decode([token_id]) == shallow.decode([token_id]) == "大阪"
    assert restored.decode([token_id]) == "東京"
