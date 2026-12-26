# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Black-box tokenizer checks for the independent Phi-3-small port."""

import base64
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from gptqmodel.models.ports.phi3small import (
    SPECIAL_TOKEN_IDS,
    SUPPRESSED_TOKEN_IDS,
    Phi3SmallTokenizer,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "cleanroom" / "phi3small"


@pytest.fixture
def work_dir():
    root = Path(__file__).resolve().parents[1]
    path = Path(tempfile.mkdtemp(prefix=".phi3small-tokenizer-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _write_vocab(path, entries=None):
    if entries is None:
        entries = [(bytes([value]), value) for value in range(256)]
    lines = [
        base64.b64encode(token) + b" " + str(rank).encode() + b"\n"
        for token, rank in entries
    ]
    path.write_bytes(b"".join(lines))
    return path


def _tokenizer(work_dir, entries=None, **kwargs):
    path = _write_vocab(work_dir / "cl100k_base.tiktoken", entries)
    return Phi3SmallTokenizer(vocab_file=str(path), **kwargs)


def test_processor_fixture_and_special_ids(work_dir):
    if not FIXTURE_DIR.is_dir():
        pytest.skip("cleanroom Phi-3-small fixtures are not present")
    processor = json.loads((FIXTURE_DIR / "processor.json").read_text())
    tokenizer = _tokenizer(work_dir)
    ids = tokenizer.encode(processor["text"], allowed_special="all")
    assert ids == processor["ids"]
    assert tokenizer.decode(ids) == processor["decoded"]
    assert tokenizer.decode(ids, skip_special_tokens=True) == processor["plain"]
    assert list(tokenizer.dummy_token_ids) == processor["dummy"]
    assert tokenizer.dummy_token_indices == processor["dummy"]
    assert list(tokenizer.suppressed_token_ids) == processor["dummy"]
    assert list(tokenizer.dummy_token_ids) == sorted(SUPPRESSED_TOKEN_IDS)
    assert len(SUPPRESSED_TOKEN_IDS) == 91
    assert len(SPECIAL_TOKEN_IDS) == 96
    assert len(tokenizer.dummy_tokens) == 87

    expected = {
        0: 100264,
        1: 100265,
        2: 100256,
        3: 100267,
        11: 100275,
        12: 100277,
        86: 100351,
    }
    for index, token_id in expected.items():
        assert SPECIAL_TOKEN_IDS[f"<|dummy_id_{index}|>"] == token_id
    for token, token_id in {
        "<|endoftext|>": 100257,
        "<|fim_prefix|>": 100258,
        "<|fim_middle|>": 100259,
        "<|fim_suffix|>": 100260,
        "<|system|>": 100261,
        "<|user|>": 100262,
        "<|assistant|>": 100263,
        "<|end|>": 100266,
        "<|endofprompt|>": 100276,
    }.items():
        assert SPECIAL_TOKEN_IDS[token] == token_id
    assert tokenizer.vocab_size == 100352
    assert len(tokenizer.get_vocab()) == 352


def test_special_tokens_and_byte_roundtrips(work_dir):
    tokenizer = _tokenizer(work_dir)
    for token, token_id in SPECIAL_TOKEN_IDS.items():
        assert tokenizer.convert_tokens_to_ids([token]) == [token_id]
        assert tokenizer.convert_ids_to_tokens([token_id]) == [token]
        encoded = tokenizer.encode(token, allowed_special="all")
        assert encoded == [token_id]
        assert tokenizer.decode(encoded) == token
    all_specials = "".join(SPECIAL_TOKEN_IDS)
    all_special_ids = tokenizer.encode(all_specials, allowed_special="all")
    assert len(all_special_ids) == len(SPECIAL_TOKEN_IDS)
    assert tokenizer.decode(all_special_ids, skip_special_tokens=True) == ""
    assert tokenizer.decode([255]) == "\ufffd"
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode([255], errors="strict")

    text = "hello \u4e16\u754c \u00e9"
    encoded = tokenizer.encode(text, allowed_special="all")
    assert tokenizer.decode(encoded) == text

    mixed = "<|user|>hello<|end|>"
    mixed_ids = tokenizer.encode(mixed, allowed_special="all")
    assert tokenizer.decode(mixed_ids) == mixed
    assert tokenizer.decode(mixed_ids, skip_special_tokens=True) == "hello"


def test_unknown_tokens_ids_and_vocabulary_additions_are_rejected(work_dir):
    tokenizer = _tokenizer(work_dir)
    with pytest.raises(ValueError, match="Unknown Phi3Small token ID"):
        tokenizer._convert_id_to_token(12345)
    with pytest.raises(ValueError, match="Unknown Phi3Small token ID"):
        tokenizer.convert_ids_to_tokens([12345])
    with pytest.raises(ValueError, match="Unknown Phi3Small token"):
        tokenizer._convert_token_to_id("not-in-the-vocabulary")
    with pytest.raises(ValueError, match="does not support adding vocabulary token"):
        tokenizer.add_tokens(["brand-new-token"])
    with pytest.raises(ValueError):
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|new|>"]})
    with pytest.raises(ValueError):
        Phi3SmallTokenizer(
            vocab_file=str(work_dir / "cl100k_base.tiktoken"),
            model_specific_special_tokens={"custom": "<|unknown|>"},
        )


def test_vocabulary_validation(work_dir):
    missing = [
        (bytes([value]), value)
        for value in range(256)
        if value != 10
    ]
    with pytest.raises(ValueError, match="missing a single-byte rank"):
        _tokenizer(work_dir, missing)

    duplicate_token = [(bytes([value]), value) for value in range(256)]
    duplicate_token[-1] = (b"x", 255)
    with pytest.raises(ValueError, match="Duplicate Phi3Small BPE token"):
        _tokenizer(work_dir, duplicate_token)

    duplicate_token_same_token = [(bytes([value]), value) for value in range(256)]
    duplicate_token_same_token.append((bytes([255]), 0))
    with pytest.raises(ValueError, match="Duplicate Phi3Small BPE token"):
        _tokenizer(work_dir, duplicate_token_same_token)

    duplicate_rank_value = [(bytes([value]), value) for value in range(256)]
    duplicate_rank_value[-1] = (bytes([255]), 254)
    with pytest.raises(ValueError, match="Duplicate Phi3Small BPE rank"):
        _tokenizer(work_dir, duplicate_rank_value)

    out_of_range = [(bytes([value]), value) for value in range(256)]
    out_of_range[-1] = (bytes([255]), 100256)
    with pytest.raises(ValueError, match="rank out of cl100k range"):
        _tokenizer(work_dir, out_of_range)

    malformed = work_dir / "malformed.tiktoken"
    malformed.write_bytes(b"AAAA 1 extra\n")
    with pytest.raises(ValueError, match="Invalid Phi3Small vocabulary line"):
        Phi3SmallTokenizer(vocab_file=str(malformed))

    bad_path = work_dir / "bad.tiktoken"
    bad_path.write_bytes(b"not-base64 1\n")
    with pytest.raises(ValueError, match="Invalid Phi3Small vocabulary line"):
        Phi3SmallTokenizer(vocab_file=str(bad_path))

    missing_path = work_dir / "missing.tiktoken"
    with pytest.raises(ValueError, match="does not exist"):
        Phi3SmallTokenizer(vocab_file=str(missing_path))
    with pytest.raises(ValueError):
        Phi3SmallTokenizer(vocab_file=None)


def test_save_vocabulary_and_reload(work_dir):
    tokenizer = _tokenizer(work_dir)
    directory = work_dir / "saved"
    directory.mkdir()
    saved = tokenizer.save_vocabulary(str(directory))
    assert len(saved) == 1
    saved_path = Path(saved[0])
    assert saved_path.name == "cl100k_base.tiktoken"
    lines = saved_path.read_bytes().splitlines()
    assert len(lines) == 256
    for line in lines:
        token_b64, rank = line.split()
        token = base64.b64decode(token_b64, validate=True)
        assert len(token) == 1
        assert int(rank) == token[0]

    prefixed = tokenizer.save_vocabulary(str(directory), filename_prefix="custom")
    assert Path(prefixed[0]).name == "custom-cl100k_base.tiktoken"
    assert Path(prefixed[0]).read_bytes() == saved_path.read_bytes()

    with pytest.raises(ValueError, match="should be a directory"):
        tokenizer.save_vocabulary(str(work_dir / "not-a-directory"))

    saved_dir = work_dir / "saved-tokenizer"
    tokenizer.save_pretrained(saved_dir)
    reloaded = Phi3SmallTokenizer.from_pretrained(saved_dir)
    text = "<|user|>hello \u4e16\u754c<|end|>"
    encoded = reloaded.encode(text, allowed_special="all")
    assert encoded == tokenizer.encode(text, allowed_special="all")
    assert reloaded.decode(encoded) == text
    assert reloaded.chat_template == tokenizer.chat_template
    assert reloaded.pad_token_id == 100257


def test_chat_template_and_padding(work_dir):
    tokenizer = _tokenizer(work_dir)
    assert tokenizer.pad_token == "<|endoftext|>"
    assert tokenizer.pad_token_id == 100257
    assert tokenizer.bos_token_id == tokenizer.eos_token_id == 100257

    generation = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert generation == "<|endoftext|><|user|>\nhi<|end|>\n<|assistant|>\n"
    without_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert without_prompt == "<|endoftext|><|user|>\nhi<|end|>\n<|endoftext|>"

    conversation = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "question"},
    ]
    rendered = tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    assert rendered == (
        "<|endoftext|><|system|>\nrules<|end|>\n"
        "<|user|>\nquestion<|end|>\n<|assistant|>\n"
    )
    tokenized = tokenizer.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=True
    )
    tokenized_ids = (
        tokenized["input_ids"]
        if isinstance(tokenized, dict) or hasattr(tokenized, "__getitem__")
        else tokenized
    )
    assert list(tokenized_ids) == tokenizer.encode(rendered, allowed_special="all")

    encoded = tokenizer("hi", padding="max_length", max_length=4, return_tensors="pt")
    assert encoded["input_ids"][0].tolist() == [100257, 100257, 104, 105]
    assert encoded["attention_mask"][0].tolist() == [0, 0, 1, 1]
    right_padded = tokenizer("hi", padding="max_length", max_length=4, padding_side="right")
    assert right_padded["input_ids"] == [104, 105, 100257, 100257]
    assert right_padded["attention_mask"] == [1, 1, 0, 0]
