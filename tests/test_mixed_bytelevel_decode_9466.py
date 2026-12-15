# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""One mixed ByteLevel decode contract across Dream and the Kimi mixin ports."""

from __future__ import annotations

import base64
import json

import pytest
from tokenizers import AddedToken

from gptqmodel.models.definitions.dream import DreamQModel
from gptqmodel_torch.tokenization.mixed_bytelevel import decode_mixed_bytelevel_tokens


def _write_dream_tokenizer(path):
    path.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "Dream",
        "vocab_size": 7,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "pad_token_id": 0,
        "mask_token_id": 0,
        "max_position_embeddings": 32,
    }
    (path / "config.json").write_text(json.dumps(payload))
    vocab = {"<|endoftext|>": 0, "a": 1, "b": 2, "Ã": 3, "©": 4, "Ġ": 5, "ab": 6}
    (path / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    (path / "merges.txt").write_text("#version: 0.2\na b\n")
    (path / "tokenization_dream.py").write_text("raise RuntimeError('checkpoint Python must not run')\n")
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "DreamTokenizer",
        "auto_map": {"AutoTokenizer": ["tokenization_dream.DreamTokenizer", None]},
        "pad_token": "<|endoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": None,
    }))


def _build_kimi_tokenizer(port, tmp_path):
    from importlib import import_module

    cls = import_module(f"gptqmodel.models.ports.{port}.tokenization_kimi").TikTokenTokenizer
    vocab = tmp_path / f"{port}-tiktoken.model"
    vocab.write_text(
        "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    )
    specials = {
        256 + i: AddedToken(name, special=True)
        for i, name in enumerate(("[BOS]", "[EOS]", "[UNK]", "[PAD]"))
    }
    return cls(
        str(vocab),
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=[],
        added_tokens_decoder=specials,
    )


def _build_adapter(kind, tmp_path):
    if kind == "dream":
        _write_dream_tokenizer(tmp_path)
        return DreamQModel.loader.load_tokenizer(tmp_path)
    return _build_kimi_tokenizer(kind, tmp_path)


@pytest.fixture(params=["dream", "deepseek_v3", "kimi_k25", "kimi_k3"])
def adapter(request, tmp_path):
    tokenizer = _build_adapter(request.param, tmp_path)
    return request.param, tokenizer


def _token_ids(tokenizer, tokens):
    return [tokenizer.convert_tokens_to_ids(token) for token in tokens]


def test_mixed_bytelevel_decode_contract(adapter):
    kind, tokenizer = adapter
    if kind == "dream":
        byte_tokens = ["Ã", "©"]
    else:
        byte_tokens = [tokenizer.convert_ids_to_tokens(0xC3), tokenizer.convert_ids_to_tokens(0xA9)]

    base = _token_ids(tokenizer, byte_tokens)
    assert tokenizer.decode(base, skip_special_tokens=False) == "é"

    size = len(tokenizer)
    assert tokenizer.add_tokens(["a new token"]) == 1
    first_id = tokenizer.convert_tokens_to_ids("a new token")
    assert tokenizer.add_tokens(["new-é-token"]) == 1
    second_id = tokenizer.convert_tokens_to_ids("new-é-token")
    assert len(tokenizer) == size + 2
    assert tokenizer.add_tokens(["a new token"]) == 0
    assert tokenizer.convert_tokens_to_ids("a new token") == first_id
    assert tokenizer.convert_tokens_to_ids("new-é-token") == second_id

    # A literal is emitted verbatim between two split UTF-8 model pieces.
    mixed = [*byte_tokens, "a new token", *byte_tokens]
    assert tokenizer.convert_tokens_to_string(mixed) == "éa new tokené"
    assert tokenizer.decode([*base, first_id, *base], skip_special_tokens=False) == "éa new tokené"

    # A spelling whose characters all map to bytes is still literal.
    assert tokenizer.convert_tokens_to_string(
        [*byte_tokens, "new-é-token", *byte_tokens]
    ) == "énew-é-tokené"
    assert tokenizer.decode([*base, second_id, *base], skip_special_tokens=False) == "énew-é-tokené"

    # Consecutive literals and a trailing byte run.
    assert tokenizer.convert_tokens_to_string(
        ["a new token", "new-é-token", *byte_tokens]
    ) == "a new tokennew-é-tokené"
    assert tokenizer.decode(
        [first_id, second_id, *base], skip_special_tokens=False
    ) == "a new tokennew-é-tokené"


def test_mixed_bytelevel_decode_uses_the_configured_error_policy(tmp_path):
    # Kimi's Python fallback always decodes malformed bytes with "replace".
    tokenizer = _build_kimi_tokenizer("kimi_k3", tmp_path)
    assert tokenizer.convert_tokens_to_string(["Ã"]) == "\ufffd"

    # Dream forwards its configurable errors policy.
    _write_dream_tokenizer(tmp_path / "dream")
    from gptqmodel.models.ports.dream.tokenization_dream import DreamBPETokenizer

    lenient = DreamBPETokenizer.from_pretrained(str(tmp_path / "dream"), errors="ignore")
    assert lenient.convert_tokens_to_string(["Ã"]) == ""
    strict = DreamBPETokenizer.from_pretrained(str(tmp_path / "dream"), errors="strict")
    with pytest.raises(UnicodeDecodeError):
        strict.convert_tokens_to_string(["Ã"])


def test_plain_ids_keep_the_native_path(adapter):
    kind, tokenizer = adapter
    if kind == "dream":
        calls = []
        tokenizer._native_bpe = type(
            "NativeBPE",
            (),
            {"decode_str": lambda self, ids: calls.append(tuple(ids)) or "native"},
        )()
        assert tokenizer.decode([1, 2], skip_special_tokens=False) == "native"
        assert calls == [(1, 2)]
    else:
        calls = []
        original = tokenizer.model.decode

        def decode(ids):
            calls.append(list(ids))
            return original(ids)

        tokenizer.model.decode = decode
        assert tokenizer.decode([0xC3, 0xA9], skip_special_tokens=False) == "é"
        assert calls == [[0xC3, 0xA9]]


def test_shared_decoder_accepts_mapping_and_set_membership():
    byte_decoder = {"Ã": 0xC3, "©": 0xA9, "a": 0x61}
    assert decode_mixed_bytelevel_tokens(
        ["Ã", "©", "lit", "a"], byte_decoder=byte_decoder, added_tokens={"lit"}
    ) == "élita"
    assert decode_mixed_bytelevel_tokens(
        ["Ã"], byte_decoder=byte_decoder, added_tokens=()
    ) == "\ufffd"
