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
