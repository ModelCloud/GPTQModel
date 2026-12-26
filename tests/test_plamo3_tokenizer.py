# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone PLaMo 3 tokenizer contract tests."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization.plamo3 import Plamo3Tokenizer


FIXTURE = Path(__file__).parent / "fixtures" / "cleanroom" / "plamo3"


@pytest.fixture
def work_dir():
    override = os.environ.get("PLAMO3_TEST_OUTPUT_DIR")
    root = (
        Path(override)
        if override
        else Path(__file__).resolve().parents[1] / ".plamo3-test-output"
    )
    path = root / f"{Path(__file__).stem}-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _byte_rows():
    return [[f"<0x{value:02X}>", 0.0, "BYTE"] for value in range(256)]


def _minimal_rows(extra=None):
    rows = _byte_rows()
    if extra:
        rows.extend(extra)
    return rows


def _load_fixture():
    payload = json.loads((FIXTURE / "tokenizer.json").read_text(encoding="utf-8"))
    return payload, Plamo3Tokenizer.from_pretrained(FIXTURE)


def test_fixture_tokenizer_cases_direct_and_roundtrip(work_dir):
    payload, tokenizer = _load_fixture()
    assert tokenizer.get_vocab()["<|plamo:bos|>"] == 1
    assert tokenizer.vocab_size == len(payload["vocab"])
    assert tokenizer.token_to_score("hello") == -0.1
    assert tokenizer.token_to_score("missing") is None
    assert tokenizer._convert_token_to_id("missing") == 0
    assert tokenizer._convert_id_to_token(1) == "<|plamo:bos|>"
    assert tokenizer.padding_side == "left"
    assert tokenizer.model_max_length == 4096
    assert tokenizer.clean_up_tokenization_spaces is False
    assert tokenizer.add_bos_token is True
    assert tokenizer.add_eos_token is False
    assert tokenizer.break_around_repeated_chars_threshold == 4
    assert tokenizer.break_around_consecutive_spaces_threshold == 2
    assert tokenizer.extra_special_tokens == ["<|plamo:tag|>"]

    def check(tok):
        for text, add_special, ids, decoded in payload["cases"]:
            result = tok(text, add_special_tokens=add_special)
            assert result["input_ids"] == ids
            assert tok.decode(ids, skip_special_tokens=False) == decoded
            assert tok.decode(ids, skip_special_tokens=True) == text
        assert tok("<|plamo:bos|>hello", add_special_tokens=True)["input_ids"] == [1, 273]
        assert tok.build_inputs_with_special_tokens([1, 273]) == [1, 273]
        assert tok.build_inputs_with_special_tokens([273]) == [1, 273]

    check(tokenizer)
    saved = work_dir / "saved"
    tokenizer.save_pretrained(saved)
    assert (saved / "tokenizer.jsonl").is_file()
    assert (saved / "tokenizer_config.json").is_file()
    assert (saved / "special_tokens_map.json").is_file()
    config = json.loads((saved / "tokenizer_config.json").read_text())
    assert config["add_bos_token"] is True
    assert config["add_eos_token"] is False
    assert config["break_around_repeated_chars_threshold"] == 4
    assert config["break_around_consecutive_spaces_threshold"] == 2
    assert config["padding_side"] == "left"
    assert config["model_max_length"] == 4096
    special = json.loads((saved / "special_tokens_map.json").read_text())
    assert special["bos_token"] == "<|plamo:bos|>"
    assert special["eos_token"] == "<|plamo:bos|>"
    assert special["additional_special_tokens"] == ["<|plamo:tag|>"]
    reloaded = Plamo3Tokenizer.from_pretrained(saved)
    check(reloaded)
    assert reloaded.extra_special_tokens == ["<|plamo:tag|>"]
    rows = [json.loads(line) for line in (saved / "tokenizer.jsonl").read_text().splitlines()]
    assert rows == payload["vocab"]


def test_tokenizer_defaults_unknown_lookup_and_controls():
    tokenizer = Plamo3Tokenizer(
        vocab=_minimal_rows(
            [
                ["x", -1.0, "NORMAL"],
                ["<|plamo:tag|>", 0.0, "CONTROL"],
            ]
        )
    )
    assert tokenizer.unk_token == "<|plamo:unk|>"
    assert tokenizer.bos_token == "<|plamo:bos|>"
    assert tokenizer.eos_token == "<|plamo:eos|>"
    assert tokenizer.pad_token == "<|plamo:pad|>"
    assert tokenizer.add_bos_token is False
    assert tokenizer.add_eos_token is False
    assert tokenizer.break_around_repeated_chars_threshold is None
    assert tokenizer.break_around_consecutive_spaces_threshold is None
    assert tokenizer.padding_side == "right"
    assert tokenizer.clean_up_tokenization_spaces is False
    assert tokenizer.extra_special_tokens == []
    assert tokenizer._convert_token_to_id("unknown") == 0
    assert tokenizer.token_to_score("x") == -1.0
    assert tokenizer.token_to_score("absent") is None
    assert tokenizer.build_inputs_with_special_tokens([261]) == [261]
    assert tokenizer._split_control_spans("<|plamo:abc|>x") == [
        (True, "<|plamo:abc|>"),
        (False, "x"),
    ]
    assert tokenizer._split_control_spans("<|plamo:a b|>") == [
        (False, "<|plamo:a b|>")
    ]
    too_long = "<|plamo:" + "a" * 65 + "|>"
    assert tokenizer._split_control_spans(too_long) == [(False, too_long)]
    # Defaults disable run splitting.
    assert tokenizer._split_runs("aaaaaa") == ["aaaaaa"]
    assert tokenizer._split_runs("a   b") == ["a   b"]


def test_byte_vocabulary_validation():
    rows = _byte_rows()
    with pytest.raises(ValueError):
        Plamo3Tokenizer(vocab=rows[:-1])
    malformed = _byte_rows()[:-1] + [["<0xGG>", 0.0, "BYTE"]]
    with pytest.raises(ValueError):
        Plamo3Tokenizer(vocab=malformed)
    duplicate = _byte_rows()[:-1] + [["<0xFF>", 0.0, "BYTE"], ["<0xff>", 0.0, "NORMAL"]]
    with pytest.raises(ValueError):
        Plamo3Tokenizer(vocab=duplicate)
    with pytest.raises(ValueError):
        Plamo3Tokenizer(vocab=[["<0x00>", 0.0, "BYTE"]])
    with pytest.raises(ValueError):
        Plamo3Tokenizer(vocab=_byte_rows() + [["x", "bad", "NORMAL"]])
    with pytest.raises(ValueError):
        Plamo3Tokenizer(vocab=_byte_rows() + [["x", None, 5]])


def test_dp_scoring_ties_fallback_and_rounding():
    rows = _minimal_rows(
        [
            ["a", -2.0, "NORMAL"],
            ["b", -2.0, "NORMAL"],
            ["ab", -4.0, "NORMAL"],
            ["abcd", -8.0, "NORMAL"],
            ["bc", -1.0, "NORMAL"],
            ["hello", -0.1, "NORMAL"],
            ["<|plamo:aaaa|>", -0.5, "NORMAL"],
            ["<|plamo:foo|>", -0.5, "NORMAL"],
            ["r", 0.00004, "NORMAL"],
            ["p", 0.00004, "NORMAL"],
            ["rp", 0.00004, "NORMAL"],
            ["x", -1001.0, "NORMAL"],
        ]
    )
    tokenizer = Plamo3Tokenizer(
        vocab=rows,
        break_around_repeated_chars_threshold=4,
        break_around_consecutive_spaces_threshold=2,
    )
    # Equal total score prefers the longer first piece.
    assert tokenizer._tokenize("ab") == ["ab"]
    assert tokenizer._tokenize("abcd") == ["abcd"]
    # Global DP beats greedy choice: a + bc beats ab + fallback.
    assert tokenizer._tokenize("abc") == ["a", "bc"]
    # 0.00004 rounds to zero integer units per piece, so both decompositions
    # tie and the longer first piece wins.
    assert tokenizer._tokenize("rp") == ["rp"]
    # Control spans are not split by the repeated-character threshold.
    assert tokenizer._tokenize("<|plamo:aaaa|>") == ["<|plamo:aaaa|>"]
    assert tokenizer._tokenize("<|plamo:foo|>") == ["<|plamo:foo|>"]
    # Fallback emits the UTF-8 bytes of the Unicode character.
    fallback = tokenizer._tokenize("🙂")
    assert fallback == ["<0xF0>", "<0x9F>", "<0x99>", "<0x82>"]
    assert tokenizer.convert_tokens_to_string(fallback) == "🙂"
    # A one-character piece worse than the 10,000,000-unit fallback is not chosen.
    assert tokenizer._tokenize("x") == ["<0x78>"]
    # Malformed UTF-8 bytes decode with replacement.
    assert tokenizer.convert_tokens_to_string(["<0xF0>", "<0x28>"]) == "\ufffd("
    # Repeated-character and space runs are isolated at their thresholds.
    assert tokenizer._split_runs("aaaaaa") == ["aaaaaa"]
    assert tokenizer._split_runs("a   b") == ["a", "   ", "b"]
    assert tokenizer._split_runs("a  b") == ["a", "  ", "b"]
    assert tokenizer._split_runs("a b") == ["a b"]


def test_added_special_tokens_chat_template_and_subfolder(work_dir):
    _payload, tokenizer = _load_fixture()
    assert tokenizer.add_tokens(["<extra>"]) == 1
    assert tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<|plamo:extra|>"]}
    ) == 1
    text = "<extra><|plamo:extra|>hello"
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    assert tokenizer.get_vocab()["<extra>"] == tokenizer._convert_token_to_id("<extra>")

    tokenizer.chat_template = "{{ messages }}"
    root = work_dir / "root"
    tokenizer.save_pretrained(root / "nested")
    reloaded = Plamo3Tokenizer.from_pretrained(root, subfolder="nested")
    assert reloaded.chat_template == "{{ messages }}"
    assert reloaded.decode(
        reloaded(text, add_special_tokens=False)["input_ids"],
        skip_special_tokens=False,
    ) == text
    assert reloaded.extra_special_tokens == ["<|plamo:extra|>"]

    # Legacy inline chat_template in tokenizer_config.json is also honored.
    config_path = root / "nested" / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config["chat_template"] = "{{ legacy }}"
    config_path.write_text(json.dumps(config))
    (root / "nested" / "chat_template.jinja").unlink()
    assert Plamo3Tokenizer.from_pretrained(root, subfolder="nested").chat_template == "{{ legacy }}"


def test_special_tokens_mask_tracks_inserted_tokens():
    _, tokenizer = _load_fixture()
    tokenizer.add_eos_token = True
    for text, ids, expected_mask in (
        ("hello", [1, 273, 1], [1, 0, 1]),
        ("<|plamo:bos|>hello", [1, 273, 1], [0, 0, 1]),
        ("<|plamo:bos|>hello<|plamo:bos|>", [1, 273, 1], [0, 0, 0]),
    ):
        result = tokenizer(text, return_special_tokens_mask=True)
        assert result["input_ids"] == ids
        assert result["special_tokens_mask"] == expected_mask

    result = tokenizer("hello", "world", return_special_tokens_mask=True, return_token_type_ids=True)
    assert result["input_ids"] == [1, 273, 274, 1]
    assert result["special_tokens_mask"] == [1, 0, 0, 1]
    assert result["token_type_ids"] == [0, 0, 1, 1]


def test_named_chat_templates_round_trip(work_dir):
    _, tokenizer = _load_fixture()
    tokenizer.chat_template = {"default": "{{ messages }}", "translation": "{{ messages[0].content }}"}
    tokenizer.save_pretrained(work_dir)
    restored = Plamo3Tokenizer.from_pretrained(work_dir)
    assert restored.chat_template == tokenizer.chat_template


def test_hub_tokenizer_uses_the_requested_snapshot(work_dir, monkeypatch):
    from gptqmodel_torch.tokenization import plamo3

    _, tokenizer = _load_fixture()
    tokenizer.save_pretrained(work_dir / "assets")
    requested = {}

    def resolve(repo_id, **kwargs):
        requested.update(repo_id=repo_id, **kwargs)
        return str(work_dir)

    monkeypatch.setattr(plamo3, "snapshot_download", resolve)
    loaded = Plamo3Tokenizer.from_pretrained(
        "example/translate", subfolder="assets", revision="test-rev", local_files_only=True,
        add_bos_token=False,
    )
    assert requested["repo_id"] == "example/translate"
    assert requested["revision"] == "test-rev"
    assert requested["local_files_only"] is True
    assert "assets/tokenizer.jsonl" in requested["allow_patterns"]
    assert all(pattern.startswith("assets/") for pattern in requested["allow_patterns"])
    assert loaded("hello")["input_ids"] == [273]


def test_bundle_added_token_survives_public_loading_and_reload(work_dir):
    payload, _ = _load_fixture()
    index = len(payload["vocab"])
    payload["added_tokens_decoder"] = {str(index): {"content": "<custom>", "normalized": False}}
    bundle = work_dir / "tokenizer.json"
    bundle.write_text(json.dumps(payload), encoding="utf-8")
    for tokenizer in (
        Plamo3Tokenizer(vocab_file=bundle),
        Plamo3Tokenizer.from_pretrained(work_dir),
        Plamo3Tokenizer.from_pretrained(bundle),
        Plamo3Tokenizer.from_pretrained(work_dir, vocab_file=bundle),
    ):
        assert tokenizer.encode("<custom>", add_special_tokens=False) == [index]
        assert tokenizer.decode([index]) == "<custom>"
    tokenizer.save_pretrained(work_dir / "saved")
    restored = Plamo3Tokenizer.from_pretrained(work_dir / "saved")
    assert restored.encode("<custom>", add_special_tokens=False) == [index]
