# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the package-owned Mistral and GGUF tokenizer integrations."""

import ast
import base64
import json
import struct
from pathlib import Path

import pytest

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import tokenization_integrations as integrations


def _write_tekken(path, *, special_tokens=None, vocab_bytes=(b"a", b"b", b"ab")):
    raw = {
        "config": {
            "pattern": r"\w+|[^\w\s]+|\s+",
            "default_vocab_size": len(vocab_bytes) + len(special_tokens or ()),
            "default_num_special_tokens": len(special_tokens or ()),
        },
        "special_tokens": [
            {"rank": rank, "token_str": token} for rank, token in enumerate(special_tokens or ())
        ],
        "vocab": [{"token_bytes": base64.b64encode(token).decode()} for token in vocab_bytes],
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    return raw


def _gguf_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _gguf_value(value_type, value):
    if value_type == 4:
        return struct.pack("<I", value)
    if value_type == 5:
        return struct.pack("<i", value)
    if value_type == 6:
        return struct.pack("<f", value)
    if value_type == 7:
        return struct.pack("<?", value)
    if value_type == 8:
        return _gguf_string(value)
    if value_type == 9:
        element_type, items = value
        return struct.pack("<IQ", element_type, len(items)) + b"".join(
            _gguf_value(element_type, item) for item in items
        )
    raise AssertionError(f"unsupported GGUF value type {value_type}")


def _write_gguf(path, fields):
    payload = bytearray(b"GGUF")
    payload.extend(struct.pack("<IQQ", 3, 0, len(fields)))
    for key, (value_type, value) in fields.items():
        payload.extend(_gguf_string(key))
        payload.extend(struct.pack("<I", value_type))
        payload.extend(_gguf_value(value_type, value))
    path.write_bytes(bytes(payload))


def test_mistral_converter_matches_framework(tmp_path):
    from transformers.integrations.mistral.tokenizer import MistralConverter as FrameworkConverter

    tekken_path = tmp_path / "tekken.json"
    _write_tekken(tekken_path, special_tokens=("<s>", "</s>"))

    ours = integrations.MistralConverter(str(tekken_path))
    theirs = FrameworkConverter(str(tekken_path))

    assert ours._precomputed_vocab == theirs._precomputed_vocab
    assert ours._precomputed_merges == theirs._precomputed_merges
    assert [(token.content, token.special) for token in ours.additional_special_tokens] == [
        (token.content, token.special) for token in theirs.additional_special_tokens
    ]

    ours_backend = ours.converted()
    theirs_backend = theirs.converted()
    assert json.loads(ours_backend.to_str()) == json.loads(theirs_backend.to_str())
    for text in ("ab a", "ba", "a  b"):
        assert ours_backend.encode(text).ids == theirs_backend.encode(text).ids


def test_convert_tekken_tokenizer_matches_framework(tmp_path):
    from transformers.integrations.mistral.tokenizer import (
        convert_tekken_tokenizer as framework_convert,
    )

    tekken_path = tmp_path / "tekken.json"
    _write_tekken(tekken_path, special_tokens=("<s>", "</s>"))
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    ours = integrations.convert_tekken_tokenizer(str(tekken_path))
    theirs = framework_convert(str(tekken_path))

    assert isinstance(ours, runtime.TokenizersBackend)
    assert ours.chat_template == theirs.chat_template == "{{ messages }}"
    assert (ours.bos_token, ours.eos_token, ours.pad_token, ours.unk_token) == (
        theirs.bos_token,
        theirs.eos_token,
        theirs.pad_token,
        theirs.unk_token,
    )
    for text in ("ab a", "<s>a</s>", "b"):
        assert ours(text) == theirs(text)

    explicit = integrations.convert_tekken_tokenizer(str(tekken_path), chat_template="explicit")
    assert explicit.chat_template == "explicit"


def test_save_tekken_format_matches_framework(tmp_path):
    from transformers import TokenizersBackend as FrameworkTokenizersBackend
    from transformers.integrations.mistral.tokenizer import (
        MistralConverter as FrameworkConverter,
    )
    from transformers.integrations.mistral.tokenizer import (
        save_tekken_format as framework_save,
    )

    tekken_path = tmp_path / "tekken.json"
    _write_tekken(tekken_path, special_tokens=("<s>", "</s>"))

    ours = runtime.TokenizersBackend(
        tokenizer_object=integrations.MistralConverter(str(tekken_path)).converted(),
        vocab_file=str(tekken_path),
        bos_token="<s>",
        eos_token="</s>",
    )
    theirs = FrameworkTokenizersBackend(
        tokenizer_object=FrameworkConverter(str(tekken_path)).converted(),
        vocab_file=str(tekken_path),
        bos_token="<s>",
        eos_token="</s>",
    )

    ours_dir = tmp_path / "ours"
    theirs_dir = tmp_path / "theirs"
    ours_files = integrations.save_tekken_format(ours, str(ours_dir))
    theirs_files = framework_save(theirs, str(theirs_dir))
    assert [Path(path).name for path in ours_files] == [Path(path).name for path in theirs_files] == [
        "tekken.json"
    ]
    assert (ours_dir / "tekken.json").read_bytes() == (theirs_dir / "tekken.json").read_bytes()
    assert (ours_dir / "tekken.json").read_bytes() == tekken_path.read_bytes()

    # Resaving into the source directory is a no-op copy.
    assert integrations.save_tekken_format(ours, tmp_path) == (str(tekken_path),)

    # A mutated tokenizer cannot be written back to tekken format.
    ours.add_tokens(["added"])
    with pytest.raises(ValueError, match="diverged from its source"):
        integrations.save_tekken_format(ours, str(tmp_path / "mutated"))


def _gguf_fields(*, tokenizer_type="llama", architecture="llama"):
    return {
        "general.architecture": (8, architecture),
        "tokenizer.ggml.model": (8, tokenizer_type),
        "tokenizer.ggml.pre": (8, "llama3"),
        "tokenizer.ggml.tokens": (9, (8, ["<unk>", "<s>", "</s>", "▁hello", "▁world"])),
        "tokenizer.ggml.scores": (9, (6, [-10.0, 0.0, 0.0, -1.0, -2.0])),
        "tokenizer.ggml.token_type": (9, (5, [2, 3, 3, 1, 1])),
        "tokenizer.ggml.merges": (9, (8, ["▁hello ▁world"])),
        "tokenizer.ggml.bos_token_id": (4, 1),
        "tokenizer.ggml.eos_token_id": (4, 2),
        "tokenizer.unknown": (4, 99),
        "tokenizer.unknown_array": (9, (8, ["ignored"])),
        "tokenizer.chat_template": (8, "{{ messages }}"),
    }


@pytest.mark.parametrize("tokenizer_type", ["llama", "gemma4"])
def test_get_gguf_tokenizer_matches_framework(tmp_path, tokenizer_type):
    from transformers.integrations.gguf import get_gguf_tokenizer as framework_get

    gguf_path = tmp_path / f"{tokenizer_type}.gguf"
    _write_gguf(gguf_path, _gguf_fields(tokenizer_type=tokenizer_type))

    ours = integrations.get_gguf_tokenizer(str(gguf_path))
    theirs = framework_get(str(gguf_path))
    assert ours == theirs
    assert ours[0] == "llama"
    assert ours[2]["add_bos_token"] is (tokenizer_type == "llama")


def test_get_gguf_tokenizer_requires_architecture(tmp_path):
    gguf_path = tmp_path / "missing.gguf"
    _write_gguf(gguf_path, {"tokenizer.ggml.model": (8, "llama")})

    with pytest.raises(ValueError, match="general.architecture"):
        integrations.get_gguf_tokenizer(str(gguf_path))


@pytest.mark.parametrize(
    "architecture,tokenizer_type,tokens,scores,token_type,merges",
    [
        (
            "gpt2",
            "gpt2",
            ["a", "b", "ab", "<|endoftext|>"],
            [-1.0, -2.0, -3.0, 0.0],
            [1, 1, 1, 3],
            ["a b"],
        ),
        (
            "llama",
            "llama",
            ["<unk>", "<s>", "</s>", "▁hello", "▁world", "▁hello▁world"],
            [-10.0, 0.0, 0.0, -1.0, -2.0, -3.0],
            [2, 3, 3, 1, 1, 1],
            ["▁hello ▁world"],
        ),
        (
            "gemma",
            "llama",
            ["<unk>", "<s>", "</s>", "▁hello", "  ", "▁hello  "],
            [-10.0, 0.0, 0.0, -1.0, -2.0, -3.0],
            [2, 3, 3, 1, 1, 1],
            None,
        ),
        (
            "t5",
            "t5",
            ["<pad>", "</s>", "<unk>", "▁hello", "[PAD32000]", "[PAD32001]"],
            [0.0, 0.0, 0.0, -1.0, -2.0, -3.0],
            [1, 1, 1, 1, 1, 1],
            None,
        ),
    ],
)
def test_convert_gguf_tokenizer_matches_framework(
    architecture, tokenizer_type, tokens, scores, token_type, merges
):
    from transformers.integrations.gguf import convert_gguf_tokenizer as framework_convert

    tokenizer_dict = {
        "tokenizer_type": tokenizer_type,
        "tokens": tokens,
        "scores": scores,
        "token_type": token_type,
        "pre_tokenizer_type": "llama3",
    }
    if merges is not None:
        tokenizer_dict["merges"] = merges

    ours, ours_extra = integrations.convert_gguf_tokenizer(architecture, tokenizer_dict)
    theirs, theirs_extra = framework_convert(architecture, tokenizer_dict)

    assert ours_extra == theirs_extra == {}
    assert json.loads(ours.to_str()) == json.loads(theirs.to_str())
    assert ours.encode("hello world").ids == theirs.encode("hello world").ids


def test_gguf_mapping_and_splits_match_framework():
    from transformers.integrations.gguf import gguf_tokenizer_mapping as framework

    from gptqmodel.models.ports.native.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX as qwen2_split
    from gptqmodel.models.ports.native.qwen3_5.tokenization_qwen3_5 import (
        PRETOKENIZE_REGEX as qwen35_split,
    )

    assert integrations.GGUF_TOKENIZER_MAPPING == framework.GGUF_TOKENIZER_MAPPING
    assert integrations.GGUF_PRE_TOKENIZER_SPLITS == framework.GGUF_PRE_TOKENIZER_SPLITS
    assert set(integrations.GGUF_SENTENCEPIECE_BUILDERS) == set(framework.GGUF_SENTENCEPIECE_BUILDERS)
    assert set(integrations.GGUF_TOKENIZER_TYPES) == set(framework.GGUF_TOKENIZER_TYPES)
    assert integrations.GGUF_PRE_TOKENIZER_SPLITS["qwen2"] == qwen2_split
    assert integrations.GGUF_PRE_TOKENIZER_SPLITS["qwen35"] == qwen35_split


def test_tokenization_integrations_do_not_statically_import_framework_or_re():
    path = Path(integrations.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "re" or alias.name.startswith("transformers"):
                    offenders.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "re" or node.module.startswith("transformers"):
                offenders.append(node.module)
    assert offenders == []


def test_framework_seam_no_longer_exports_conversion_integrations():
    from gptqmodel_torch.tokenization import _framework

    for name in (
        "MistralConverter",
        "save_tekken_format",
        "get_gguf_tokenizer",
        "convert_gguf_tokenizer",
    ):
        assert name not in _framework._EXPORTS
        assert not hasattr(_framework, name)
