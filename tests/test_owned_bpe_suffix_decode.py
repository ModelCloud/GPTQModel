# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from copy import copy

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models
from transformers import OpenAIGPTConfig, XGLMConfig
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization import owned_delimiter_decode


def _write_checkpoint(path, extra):
    path.mkdir()
    vocab = {"<unk>": 0, "a</w>": 1, "b</w>": 2, "</w>": 3, "<special>": 4, extra: 5}
    backend = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    backend.decoder = decoders.BPEDecoder(suffix="</w>")
    backend.add_tokens([AddedToken("</w>", normalized=False)])
    backend.add_special_tokens([AddedToken("<special>", special=True)])
    backend.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend",
        "unk_token": "<unk>",
        "pad_token": "<unk>",
        "clean_up_tokenization_spaces": False,
    }))
    return backend


@pytest.fixture
def native_rows(monkeypatch):
    monkeypatch.setattr(owned_delimiter_decode, "_supports_compact_decode", lambda: True)
    calls = []

    class Table:
        def __init__(self, pieces):
            self.pieces = pieces

        def decode_small_batch(self, rows):
            ids = rows[0]
            calls.append(tuple(ids))
            if all(type(token_id) is int and token_id in self.pieces for token_id in ids):
                return [b"".join(self.pieces[token_id] for token_id in ids).decode()]
            return None

    def build(pieces, piece_bytes):
        try:
            return Table({token_id: piece_bytes(piece) for token_id, piece in pieces.items()})
        except ValueError:
            return None

    monkeypatch.setattr(owned_delimiter_decode, "_build_released_decode_table", build)
    return calls


@pytest.mark.parametrize("extra", ["z", "", "one</w>two", "a\0b"])
def test_owned_bpe_suffix_preserves_word_ends_and_skips(tmp_path, native_rows, extra):
    path = tmp_path / "checkpoint"
    original = _write_checkpoint(path, extra)
    config = OpenAIGPTConfig(vocab_size=6, pad_token_id=0)
    tokenizer = load_hf_tokenizer(path, model_config=config, return_tokenicer=True)
    for skip in (False, True):
        for row in ([1, 3, 2, 4] * 36, [1, 3, 4], [4, 4], [1, 999, 3], [1, 5]):
            assert tokenizer.decode(row, skip_special_tokens=skip) == original.decode(row, skip_special_tokens=skip)
    if extra != "z":
        assert native_rows == []
        return
    assert native_rows
    assert tokenizer.decode([1, 3, 4], skip_special_tokens=True) == "a "
    assert tokenizer.decode([1, 4], skip_special_tokens=True) == "a"
    assert tokenizer.decode([1, 4], skip_special_tokens=False) == "a <special>"

    explicit = load_hf_tokenizer(path, model_config=config, tokenizer_file=str(path / "tokenizer.json"))
    assert type(explicit) is TokenizersBackend
    assert explicit.decode([1, 3, 4], skip_special_tokens=True) == "a "

    saved = tmp_path / "saved"
    tokenizer.save_pretrained(saved)
    assert json.loads((saved / "tokenizer_config.json").read_text())["tokenizer_class"] == "TokenizersBackend"
    assert TokenizersBackend.from_pretrained(saved).decode([1, 3, 4], skip_special_tokens=True) == "a "

    fresh = load_hf_tokenizer(path, model_config=config)
    assert fresh.decode([1] * 128) == original.decode([1] * 128, skip_special_tokens=False)
    backend = copy(fresh).backend_tokenizer
    backend.decoder = decoders.Fuse()
    assert fresh.decode([1, 2]) == "a</w>b</w>"


@pytest.mark.parametrize("extra", ["z", "", "a▁b", "▁▁b"])
def test_owned_xglm_metaspace_preserves_first_retained_piece(tmp_path, native_rows, extra):
    spellings = ["<unk>", "a", "▁b", "▁", " raw", "<special>", extra]
    backend = Tokenizer(models.Unigram([(piece, -index) for index, piece in enumerate(spellings)], unk_id=0))
    backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    backend.add_tokens([AddedToken("▁", normalized=False)])
    backend.add_special_tokens([AddedToken("<special>", special=True)])
    explicit_path = tmp_path / "explicit.json"
    backend.save(str(explicit_path))
    serialized = json.loads(explicit_path.read_text())
    serialized["decoder"] = {
        "type": "Metaspace", "replacement": "▁", "str_rep": "▁", "add_prefix_space": True,
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(serialized))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "unk_token": "<unk>", "pad_token": "<unk>",
    }))

    config = XGLMConfig(vocab_size=len(spellings), pad_token_id=0)
    tokenizer = load_hf_tokenizer(tmp_path, model_config=config, cache_dir=tmp_path / "cache")
    for skip in (False, True):
        for row in ((5, 2, 3, 1, 4) * 48, (5, 2), (3, 2), (4, 2), (1, 3), (6, 2), (100, 2)):
            assert tokenizer.decode(row, skip_special_tokens=skip) == backend.decode(row, skip_special_tokens=skip)
    if extra == "z":
        assert native_rows
        assert tokenizer.decode([5, 2], skip_special_tokens=True) == "b"
        assert tokenizer.decode([3, 2], skip_special_tokens=True) == " b"
        assert tokenizer.decode([4, 2], skip_special_tokens=True) == " raw b"
        explicit = load_hf_tokenizer(tmp_path, model_config=config, tokenizer_file=str(explicit_path))
        assert type(explicit) is TokenizersBackend
        assert explicit.decode([5, 2], skip_special_tokens=True) == "b"
    else:
        assert native_rows == []
