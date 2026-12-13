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
    assert calls == [plain, invalid, plain, plain, mixed]


@pytest.mark.parametrize("port", ["deepseek_v3", "kimi_k25", "kimi_k3"])
def test_retained_added_token_spelling_guard(port, tmp_path, monkeypatch):
    cls = import_module(f"gptqmodel.models.ports.{port}.tokenization_kimi").TikTokenTokenizer
    vocab = tmp_path / "tiktoken.model"
    vocab.write_text(
        "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    )
    control_tokens = (
        "[BOS]",
        "[EOS]",
        "[UNK]",
        "[PAD]",
        "<|im_end|>",
        "<|im_user|>",
        "<|im_assistant|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "[EOT]",
        "<|im_system|>",
        "<|im_middle|>",
        "<|tool_calls_section_begin|>",
        "<|tool_calls_section_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
    )
    specials = {
        256 + i: AddedToken(name, special=True)
        for i, name in enumerate(control_tokens)
    }
    tokenizer = cls(
        str(vocab),
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=list(control_tokens[4:]),
        added_tokens_decoder=specials,
    )
    plain = list("Two cats drink café. 世界🌍\n".encode())
    all_controls = list(specials)
    mixed = [256, *plain, *all_controls[4:], 257]
    invalid_mixed = [0xF0, 256, 0xFF, 65]
    reference = PythonBackend._decode

    calls = []
    decode = tokenizer.model.decode

    def track(ids):
        calls.append(ids)
        return decode(ids)

    monkeypatch.setattr(tokenizer.model, "decode", track)

    # All checkpoint added tokens whose spelling matches self.decoder stay on native decode.
    assert tokenizer.decode(mixed, skip_special_tokens=False) == reference(
        tokenizer, mixed, skip_special_tokens=False
    )
    assert tokenizer.batch_decode([mixed, invalid_mixed], skip_special_tokens=False) == [
        reference(tokenizer, row, skip_special_tokens=False)
        for row in (mixed, invalid_mixed)
    ]
    assert tokenizer.decode(mixed, skip_special_tokens=True) == reference(
        tokenizer, mixed, skip_special_tokens=True
    )
    assert calls == [mixed, mixed, invalid_mixed, plain]

    # A retained model ID whose configured spelling differs from self.decoder falls back.
    calls.clear()
    tokenizer._added_tokens_decoder[256] = AddedToken("[ALT_BOS]", special=True)
    assert tokenizer.decode([256, *plain], skip_special_tokens=False) == reference(
        tokenizer, [256, *plain], skip_special_tokens=False
    )
    assert tokenizer.decode([256, *plain], skip_special_tokens=False).startswith("[ALT_BOS]")
    assert calls == []

    # Space-containing added token differs from ByteLevel decoder spelling ("Ġ") and falls back.
    spaced_id = 256 + len(control_tokens)
    tokenizer._added_tokens_decoder[spaced_id] = AddedToken(" [SPACED] ", special=True)
    with pytest.raises(KeyError):
        tokenizer.decode([spaced_id], skip_special_tokens=False)
    assert calls == []

    # Runtime-added token outside [0, n_words) still falls back.
    assert tokenizer.add_tokens(["runtime-extra"]) == 1
    runtime_id = tokenizer.convert_tokens_to_ids("runtime-extra")
    assert tokenizer.decode([*plain, runtime_id], skip_special_tokens=False) == reference(
        tokenizer, [*plain, runtime_id], skip_special_tokens=False
    )
    assert calls == []
