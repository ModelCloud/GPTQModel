# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import base64
from importlib import import_module

import pytest
from tokenizers import AddedToken
from transformers.tokenization_python import PythonBackend


@pytest.mark.parametrize("port", ["deepseek_v3", "kimi_k25", "kimi_k3"])
def test_rank_file_framework_decode_uses_tokenicer(port, tmp_path, monkeypatch):
    cls = import_module(f"gptqmodel.models.ports.{port}.tokenization_kimi").TikTokenTokenizer
    vocab = tmp_path / "tiktoken.model"
    vocab.write_text(
        "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    )
    specials = {
        256 + i: AddedToken(name, special=True)
        for i, name in enumerate(("[BOS]", "[EOS]", "[UNK]", "[PAD]"))
    }
    tokenizer = cls(
        str(vocab),
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=[],
        added_tokens_decoder=specials,
    )
    plain = list("Café 中 😀".encode())
    mixed = [256, *plain, 257]
    invalid = [0xF0, 0xFF, 65]
    reference = PythonBackend._decode
    calls = []
    decode = tokenizer.model.decode

    def track(ids):
        calls.append(ids)
        return decode(ids)

    monkeypatch.setattr(tokenizer.model, "decode", track)
    assert tokenizer.decode(plain, skip_special_tokens=False) == reference(tokenizer, plain)
    assert tokenizer.decode(invalid, skip_special_tokens=False) == reference(tokenizer, invalid)
    assert tokenizer.batch_decode([mixed, plain], skip_special_tokens=True) == [
        reference(tokenizer, row, skip_special_tokens=True) for row in (mixed, plain)
    ]
    assert tokenizer.decode(mixed, skip_special_tokens=False) == reference(tokenizer, mixed)
    assert tokenizer.decode(256, skip_special_tokens=True) == "[BOS]"
    assert tokenizer.add_tokens(["new-token"]) == 1
    added_id = tokenizer.convert_tokens_to_ids("new-token")
    assert tokenizer.decode([*plain, added_id], skip_special_tokens=False) == (
        "Café 中 😀new-token"
    )
    assert calls == [plain, invalid, plain, plain]


def _build_kimi_tokenizer(port: str, tmp_path):
    cls = import_module(f"gptqmodel.models.ports.{port}.tokenization_kimi").TikTokenTokenizer
    vocab = tmp_path / "tiktoken.model"
    if not vocab.exists():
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


@pytest.mark.parametrize("port", ["deepseek_v3", "kimi_k25", "kimi_k3"])
def test_rank_file_add_tokens_assigns_distinct_ids_across_calls(port, tmp_path):
    tokenizer = _build_kimi_tokenizer(port, tmp_path)
    base_len = len(tokenizer)

    assert tokenizer.add_tokens(["new-first"]) == 1
    assert tokenizer.add_tokens(["new-second"]) == 1
    assert tokenizer.add_tokens(["new-first"]) == 0

    ids = tokenizer.convert_tokens_to_ids(["new-first", "new-second"])
    assert ids == [base_len, base_len + 1]
    assert len(tokenizer) == base_len + 2
    vocab = tokenizer.get_vocab()
    assert vocab["new-first"] == base_len
    assert vocab["new-second"] == base_len + 1
    assert tokenizer.decode([ids[0]], skip_special_tokens=False) == "new-first"
    assert tokenizer.decode([ids[1]], skip_special_tokens=False) == "new-second"


@pytest.mark.parametrize("port", ["deepseek_v3", "kimi_k25", "kimi_k3"])
@pytest.mark.parametrize("added_text", ["a new token", "new-é-token", "new-中-token", "new-😀-token"])
def test_rank_file_framework_decode_preserves_literal_added_tokens(port, added_text, tmp_path):
    tokenizer = _build_kimi_tokenizer(port, tmp_path)
    assert tokenizer.add_tokens([added_text]) == 1

    ids = tokenizer.encode(added_text, add_special_tokens=False)
    added_id = tokenizer.convert_tokens_to_ids(added_text)
    assert ids == [added_id]
    assert tokenizer.decode(ids, skip_special_tokens=False) == added_text

    plain = list("Café 中 😀".encode())
    assert tokenizer.decode([*plain, added_id, *plain], skip_special_tokens=False) == (
        f"Café 中 😀{added_text}Café 中 😀"
    )
