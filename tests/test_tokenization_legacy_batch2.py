# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import _tokenizer_classes, legacy_cpmant
from gptqmodel_torch.tokenization._tokenizer_classes import (
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)
from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class


_LEGACY_CLASSES = (
    "BertTokenizer",
    "BertGenerationTokenizer",
    "BigBirdTokenizer",
    "BioGptTokenizer",
    "BlenderbotSmallTokenizer",
    "CTRLTokenizer",
    "GPTNeoXJapaneseTokenizer",
    "MarianTokenizer",
    "PLBartTokenizer",
    "ProphetNetTokenizer",
    "RoCBertTokenizer",
    "RoFormerTokenizer",
    "XLMTokenizer",
    "GPTSw3Tokenizer",
    "CpmAntTokenizer",
)


@pytest.mark.parametrize("name", _LEGACY_CLASSES)
def test_legacy_tokenizer_class_resolution_prefers_package(name, monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name

    expected = legacy_tokenizer_class(name)
    assert expected is not None
    assert expected.__module__.startswith("gptqmodel_torch.tokenization.legacy_")
    assert package_tokenizer_class_from_name(name) is expected
    assert _tokenizer_by_name(name) is expected

    def fail(_name):
        raise AssertionError(f"framework lookup used for package-owned class {name}")

    monkeypatch.setattr(_tokenizer_classes, "_framework_tokenizer_class", fail)
    assert tokenizer_class_from_name(name) is expected


@pytest.mark.parametrize(
    ("name", "base"),
    (
        ("BertTokenizerFast", "BertTokenizer"),
        ("RoFormerTokenizerFast", "RoFormerTokenizer"),
        ("MvpTokenizerFast", "MvpTokenizer"),
    ),
)
def test_legacy_tokenizer_class_resolution_handles_fast_names(name, base):
    assert package_tokenizer_class_from_name(name) is package_tokenizer_class_from_name(
        base
    )
    assert tokenizer_class_from_name(name) is tokenizer_class_from_name(base)


def test_unported_tokenizer_class_keeps_framework_fallback(monkeypatch):
    class FrameworkTokenizer:
        pass

    calls = []

    def lookup(name):
        calls.append(name)
        return FrameworkTokenizer if name == "UnportedTokenizer" else None

    monkeypatch.setattr(_tokenizer_classes, "_framework_tokenizer_class", lookup)
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert tokenizer_class_from_name("UnportedTokenizer") is FrameworkTokenizer
    assert calls == ["UnportedTokenizer"]


def _mvp_checkpoint(path):
    path.mkdir()
    vocab = {
        "<s>": 0,
        "<pad>": 1,
        "</s>": 2,
        "<unk>": 3,
        "<mask>": 4,
        "a": 5,
        "b": 6,
        "c": 7,
        "d": 8,
        "Ġ": 9,
        "ab": 10,
        "Ġa": 11,
        "Ġb": 12,
        "cd": 13,
        "Ġc": 14,
        "Ġd": 15,
        "Ġcd": 16,
    }
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text(
        "#version: 0.2\na b\nĠ a\nĠ b\nc d\nĠ c\nĠ d\nĠc d\n",
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "mvp"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "MvpTokenizer"}), encoding="utf-8"
    )
    return path


def test_mvp_is_package_roberta_alias(tmp_path):
    from transformers import MvpTokenizer as FrameworkMvpTokenizer

    from gptqmodel.models.ports.native.roberta.tokenization_roberta import (
        RobertaTokenizer,
    )
    from gptqmodel.utils.hf import load_hf_tokenizer

    assert legacy_tokenizer_class("MvpTokenizer") is RobertaTokenizer
    assert package_tokenizer_class_from_name("MvpTokenizer") is RobertaTokenizer

    path = _mvp_checkpoint(tmp_path / "mvp")
    package_tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(package_tokenizer) is RobertaTokenizer

    framework_tokenizer = FrameworkMvpTokenizer.from_pretrained(str(path))
    for text in ("ab cd", "abcd", "ab"):
        assert package_tokenizer.tokenize(text) == framework_tokenizer.tokenize(text)
        assert package_tokenizer(text)["input_ids"] == framework_tokenizer(text)[
            "input_ids"
        ]
        assert package_tokenizer.decode(
            package_tokenizer(text)["input_ids"]
        ) == framework_tokenizer.decode(framework_tokenizer(text)["input_ids"])


def _sentencepiece(path):
    proto = ModelProto()
    proto.trainer_spec.unk_id = 0
    for piece, kind in (
        ("<unk>", UNKNOWN),
        ("<s>", CONTROL),
        ("</s>", CONTROL),
        ("<pad>", CONTROL),
        ("<|endoftext|>", CONTROL),
        ("▁hello", NORMAL),
        ("▁world", NORMAL),
        ("▁!", NORMAL),
        ("h", NORMAL),
        ("e", NORMAL),
        ("l", NORMAL),
        ("o", NORMAL),
    ):
        proto.pieces.add(piece=piece, score=0.0, type=kind)
    path.write_bytes(proto.SerializeToString())


def test_gpt_sw3_matches_framework(tmp_path):
    from transformers import GPTSw3Tokenizer as FrameworkGPTSw3Tokenizer

    from gptqmodel_torch.tokenization.legacy_gpt_sw3 import GPTSw3Tokenizer

    model = tmp_path / "spiece.model"
    _sentencepiece(model)
    package_tokenizer = GPTSw3Tokenizer(str(model))
    framework_tokenizer = FrameworkGPTSw3Tokenizer(str(model))

    text = "hello\u2003world!\x00"
    assert package_tokenizer.preprocess_text(text) == framework_tokenizer.preprocess_text(
        text
    )
    assert package_tokenizer.tokenize(text) == framework_tokenizer.tokenize(text)
    assert package_tokenizer(text)["input_ids"] == framework_tokenizer(text)[
        "input_ids"
    ]
    assert package_tokenizer.encode_fast(text) == framework_tokenizer.encode_fast(text)
    assert package_tokenizer.decode_fast([5, 6, 7]) == framework_tokenizer.decode_fast(
        [5, 6, 7]
    )
    assert package_tokenizer.decode([5, 6, 7]) == framework_tokenizer.decode(
        [5, 6, 7]
    )


def test_gpt_sw3_loads_through_legacy_provider(tmp_path):
    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_gpt_sw3 import GPTSw3Tokenizer

    _sentencepiece(tmp_path / "spiece.model")
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "gpt-sw3"}), encoding="utf-8"
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "GPTSw3Tokenizer"}), encoding="utf-8"
    )

    tokenizer = load_hf_tokenizer(
        str(tmp_path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is GPTSw3Tokenizer
    assert tokenizer("hello world!")["input_ids"] == [5, 6, 0]


def _cpmant_vocab(path):
    path.write_text(
        "\n".join(
            [
                "<pad>",
                "<s>",
                "</s>",
                "<unk>",
                "<d>",
                "</d>",
                "</n>",
                "</_>",
                "hello",
                "world",
                "he",
                "llo",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def test_cpmant_requires_rjieba(tmp_path, monkeypatch):
    vocab = _cpmant_vocab(tmp_path / "vocab.txt")
    monkeypatch.setattr(legacy_cpmant, "is_rjieba_available", lambda: False)
    with pytest.raises(ImportError, match="rjieba"):
        legacy_cpmant.CpmAntTokenizer(str(vocab))


def test_cpmant_segmentation_and_decode(tmp_path, monkeypatch):
    class FakeRjieba:
        @staticmethod
        def cut(text, HMM=True):
            return text.split()

    vocab = _cpmant_vocab(tmp_path / "vocab.txt")
    monkeypatch.setattr(legacy_cpmant, "is_rjieba_available", lambda: True)
    monkeypatch.setattr(
        legacy_cpmant, "rjieba", FakeRjieba, raising=False
    )
    tokenizer = legacy_cpmant.CpmAntTokenizer(str(vocab))

    encoded = tokenizer("hello world")
    assert encoded["input_ids"] == [
        tokenizer.bos_token_id,
        tokenizer.convert_tokens_to_ids("hello"),
        tokenizer.convert_tokens_to_ids("world"),
    ]
    assert tokenizer.decode(
        [
            tokenizer.pad_token_id,
            tokenizer.bos_token_id,
            tokenizer.convert_tokens_to_ids("hello"),
            tokenizer.convert_tokens_to_ids("world"),
            tokenizer.eos_token_id,
        ]
    ) == "helloworld"
    assert tokenizer.bod_token_id == tokenizer.encoder["<d>"]
    assert tokenizer.eod_token_id == tokenizer.encoder["</d>"]
    assert tokenizer.newline_id == tokenizer.encoder["\n"]

    saved_dir = tmp_path / "saved"
    saved_dir.mkdir()
    (saved_file,) = tokenizer.save_vocabulary(str(saved_dir))
    assert Path(saved_file).read_text(encoding="utf-8").splitlines()[-1] == "llo"
