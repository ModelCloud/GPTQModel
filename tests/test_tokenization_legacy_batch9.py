# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned legacy tokenizers for BERTweet, BERT Japanese, BARThez and BARTpho."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import legacy
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
)


def _write_sentencepiece(
    path,
    pieces,
    *,
    unk_id=0,
    bos_id=-1,
    eos_id=-1,
    pad_id=-1,
):
    proto = ModelProto()
    proto.trainer_spec.model_type = 1
    proto.trainer_spec.unk_id = unk_id
    proto.trainer_spec.bos_id = bos_id
    proto.trainer_spec.eos_id = eos_id
    proto.trainer_spec.pad_id = pad_id
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in pieces:
        proto.pieces.add(piece=piece, score=score, type=kind)
    path.write_bytes(proto.SerializeToString())


def _write_bertweet(path):
    path.mkdir()
    (path / "vocab.txt").write_text(
        "a 4\nb 5\nab 6\nhello 7\nworld 8\n@USER 9\nHTTPURL 10\n",
        encoding="utf-8",
    )
    (path / "bpe.codes").write_text(
        "a b</w> 0\nh e</w> 1\nl l</w> 2\nlo l</w> 3\n", encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "bertweet"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BertweetTokenizer"}), encoding="utf-8"
    )
    return path


def _write_bert_japanese(path, mode):
    path.mkdir()
    (path / "vocab.txt").write_text(
        "\n".join(
            [
                "[PAD]",
                "[UNK]",
                "[CLS]",
                "[SEP]",
                "[MASK]",
                "hello",
                "world",
                "日",
                "本",
                "語",
                "##本",
                "##語",
                "h",
                "e",
                "l",
                "o",
                "w",
                "r",
                "d",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config = {"tokenizer_class": "BertJapaneseTokenizer"}
    if mode == "character":
        config["subword_tokenizer_type"] = "character"
    elif mode == "sentencepiece":
        _write_sentencepiece(
            path / "spiece.model",
            [
                ("<unk>", 0.0, UNKNOWN),
                ("<s>", 0.0, CONTROL),
                ("</s>", 0.0, CONTROL),
                ("<pad>", 0.0, CONTROL),
                ("▁hello", -1.0, NORMAL),
                ("▁world", -2.0, NORMAL),
                ("▁日", -3.0, NORMAL),
                ("本", -4.0, NORMAL),
                ("▁!", -5.0, NORMAL),
            ],
        )
        config["subword_tokenizer_type"] = "sentencepiece"
    (path / "config.json").write_text(
        json.dumps({"model_type": "bert-japanese"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def _write_barthez(path):
    path.mkdir()
    _write_sentencepiece(
        path / "sentencepiece.bpe.model",
        [
            ("<pad>", 0.0, CONTROL),
            ("<unk>", 0.0, UNKNOWN),
            ("<s>", 0.0, CONTROL),
            ("</s>", 0.0, CONTROL),
            ("<mask>", 0.0, CONTROL),
            ("▁hello", -1.0, NORMAL),
            ("▁world", -2.0, NORMAL),
            ("▁!", -3.0, NORMAL),
        ],
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_id=0,
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "barthez"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BarthezTokenizer"}), encoding="utf-8"
    )
    return path


def _write_bartpho(path):
    path.mkdir()
    _write_sentencepiece(
        path / "sentencepiece.bpe.model",
        [
            ("<unk>", 0.0, UNKNOWN),
            ("<s>", 0.0, CONTROL),
            ("</s>", 0.0, CONTROL),
            ("<pad>", 0.0, CONTROL),
            ("<mask>", 0.0, CONTROL),
            ("▁hello", -1.0, NORMAL),
            ("▁world", -2.0, NORMAL),
            ("▁!", -3.0, NORMAL),
        ],
    )
    (path / "dict.txt").write_text("hello\nworld\n!\n", encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps({"model_type": "bartpho"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "BartphoTokenizer"}), encoding="utf-8"
    )
    return path


_TOKENIZERS = (
    (
        "BertweetTokenizer",
        "legacy_bertweet",
        _write_bertweet,
        "Hello @user http://example.com 😀",
    ),
    (
        "BertJapaneseTokenizer",
        "legacy_bert_japanese",
        lambda path: _write_bert_japanese(path, "wordpiece"),
        "hello 日本語 world!",
    ),
    (
        "BarthezTokenizer",
        "legacy_barthez",
        _write_barthez,
        "hello world!",
    ),
    (
        "BartphoTokenizer",
        "legacy_bartpho",
        _write_bartpho,
        "hello world!",
    ),
)


@pytest.mark.parametrize(
    ("class_name", "module_name", "_writer", "_text"),
    _TOKENIZERS,
)
def test_legacy_tokenizer_class_resolution(
    class_name, module_name, _writer, _text
):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )

    expected = legacy.legacy_tokenizer_class(class_name)
    assert expected is not None
    assert expected.__module__ == f"gptqmodel_torch.tokenization.{module_name}"
    assert package_tokenizer_class_from_name(class_name) is expected
    assert _tokenizer_by_name(class_name) is expected
    assert tokenizer_class_from_name(class_name) is expected
    assert tokenizer_class_from_name(class_name + "Fast") is expected


@pytest.mark.parametrize(
    ("class_name", "module_name", "writer", "text"),
    _TOKENIZERS,
)
def test_legacy_tokenizer_matches_framework(
    tmp_path, class_name, module_name, writer, text
):
    import transformers

    path = writer(tmp_path / class_name)
    framework = getattr(transformers, class_name).from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == f"gptqmodel_torch.tokenization.{module_name}"
    assert package.tokenize(text) == framework.tokenize(text)
    assert package(text) == framework(text)
    assert package(text, text_pair="world") == framework(text, text_pair="world")
    assert package.all_special_tokens == framework.all_special_tokens
    assert package.convert_tokens_to_ids(package.unk_token) == framework.convert_tokens_to_ids(
        framework.unk_token
    )
    ids = package(text)["input_ids"]
    assert package.decode(ids) == framework.decode(ids)
    assert package.decode(ids, skip_special_tokens=True) == framework.decode(
        ids, skip_special_tokens=True
    )


def test_bertweet_normalization_matches_framework(tmp_path):
    from transformers import BertweetTokenizer as FrameworkBertweetTokenizer

    from gptqmodel_torch.tokenization.legacy_bertweet import BertweetTokenizer

    path = _write_bertweet(tmp_path / "bertweet")
    package = BertweetTokenizer.from_pretrained(
        str(path), normalization=True
    )
    framework = FrameworkBertweetTokenizer.from_pretrained(
        str(path), normalization=True
    )
    for text in (
        "RT @user: Check http://t.co/abc and www.example.com 😀",
        "I can't believe it's 2 p . m . already!!!",
        "Héllo “world” … it’s a test #tag @user_123",
        "This is a cooool #dummysmiley: :-) :-P <3 and some arrows < > -> <--",
        "Price: &pound;100 &amp; &unknown; &#39; &#x27;",
    ):
        assert package.tokenize(text) == framework.tokenize(text)
        assert package(text) == framework(text)


def test_bertweet_save_reload_matches_framework(tmp_path):
    from transformers import BertweetTokenizer as FrameworkBertweetTokenizer

    from gptqmodel_torch.tokenization.legacy_bertweet import BertweetTokenizer

    path = _write_bertweet(tmp_path / "bertweet")
    package = BertweetTokenizer.from_pretrained(str(path))
    framework = FrameworkBertweetTokenizer.from_pretrained(str(path))

    package_saved = tmp_path / "package-saved"
    framework_saved = tmp_path / "framework-saved"
    package_saved.mkdir()
    framework_saved.mkdir()
    package_vocab, package_merges = package.save_vocabulary(str(package_saved))
    framework.save_vocabulary(str(framework_saved))
    assert Path(package_vocab).read_text(encoding="utf-8") == (
        framework_saved / "vocab.txt"
    ).read_text(encoding="utf-8")
    assert Path(package_merges).read_text(encoding="utf-8") == (
        framework_saved / "bpe.codes"
    ).read_text(encoding="utf-8")

    reloaded = BertweetTokenizer(
        vocab_file=package_vocab, merges_file=package_merges
    )
    framework_reloaded = FrameworkBertweetTokenizer(
        vocab_file=str(framework_saved / "vocab.txt"),
        merges_file=str(framework_saved / "bpe.codes"),
    )
    for text in ("ab", "hello world", "@user http://example.com"):
        assert reloaded.tokenize(text) == framework_reloaded.tokenize(text)
        assert reloaded(text) == framework_reloaded(text)


@pytest.mark.parametrize("mode", ("wordpiece", "character", "sentencepiece"))
def test_bert_japanese_modes_match_framework(tmp_path, mode):
    from transformers import BertJapaneseTokenizer as FrameworkBertJapaneseTokenizer

    path = _write_bert_japanese(tmp_path / mode, mode)
    package = legacy.load_legacy_tokenizer(str(path))
    framework = FrameworkBertJapaneseTokenizer.from_pretrained(str(path), subword_tokenizer_type=mode)
    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_bert_japanese"
    for text in ("hello world", "日本語", "hello 日本語 world!"):
        assert package.tokenize(text) == framework.tokenize(text)
        assert package(text) == framework(text)
        ids = package(text)["input_ids"]
        assert package.decode(ids) == framework.decode(ids)
    assert package("hello", "world") == framework("hello", "world")


def test_bert_japanese_rejects_unknown_tokenizer_types(tmp_path):
    from gptqmodel_torch.tokenization.legacy_bert_japanese import (
        BertJapaneseTokenizer,
    )

    path = _write_bert_japanese(tmp_path / "unknown", "wordpiece")
    with pytest.raises(ValueError, match="word_tokenizer_type"):
        BertJapaneseTokenizer.from_pretrained(
            str(path), word_tokenizer_type="unknown"
        )
    with pytest.raises(ValueError, match="subword_tokenizer_type"):
        BertJapaneseTokenizer.from_pretrained(
            str(path), subword_tokenizer_type="unknown"
        )
    with pytest.raises(ValueError, match="vocabulary file"):
        BertJapaneseTokenizer.from_pretrained(
            str(path), subword_tokenizer_type="sentencepiece", spm_file=None
        )


def test_barthez_serialized_round_trip_matches_framework(tmp_path):
    from transformers import BarthezTokenizer as FrameworkBarthezTokenizer

    from gptqmodel_torch.tokenization.legacy_barthez import BarthezTokenizer

    path = _write_barthez(tmp_path / "barthez")
    package = BarthezTokenizer.from_pretrained(
        str(path), add_bos_token=True, add_eos_token=True
    )
    framework = FrameworkBarthezTokenizer.from_pretrained(
        str(path), add_bos_token=True, add_eos_token=True
    )
    package_saved = tmp_path / "package-saved"
    framework_saved = tmp_path / "framework-saved"
    package_saved.mkdir()
    framework_saved.mkdir()
    package.save_pretrained(str(package_saved))
    framework.save_pretrained(str(framework_saved))
    assert (package_saved / "tokenizer.json").exists()
    assert (framework_saved / "tokenizer.json").exists()
    reloaded = BarthezTokenizer.from_pretrained(str(package_saved))
    framework_reloaded = FrameworkBarthezTokenizer.from_pretrained(
        str(framework_saved)
    )
    for text in ("hello world!", "hello", "world!"):
        assert reloaded(text) == framework_reloaded(text)
        assert reloaded(text, text_pair="hello") == framework_reloaded(
            text, text_pair="hello"
        )


def test_bartpho_save_reload_matches_framework(tmp_path):
    from transformers import BartphoTokenizer as FrameworkBartphoTokenizer

    from gptqmodel_torch.tokenization.legacy_bartpho import BartphoTokenizer

    path = _write_bartpho(tmp_path / "bartpho")
    package = BartphoTokenizer.from_pretrained(str(path))
    framework = FrameworkBartphoTokenizer.from_pretrained(str(path))
    package_saved = tmp_path / "package-saved"
    framework_saved = tmp_path / "framework-saved"
    package.save_pretrained(str(package_saved))
    framework.save_pretrained(str(framework_saved))
    assert (package_saved / "dict.txt").read_text(encoding="utf-8") == (
        framework_saved / "dict.txt"
    ).read_text(encoding="utf-8")
    assert (package_saved / "sentencepiece.bpe.model").read_bytes() == (
        framework_saved / "sentencepiece.bpe.model"
    ).read_bytes()

    reloaded = BartphoTokenizer.from_pretrained(str(package_saved))
    framework_reloaded = FrameworkBartphoTokenizer.from_pretrained(
        str(framework_saved)
    )
    for text in ("hello world!", "hello", "world!"):
        assert reloaded(text) == framework_reloaded(text)
        assert reloaded(text, text_pair="hello") == framework_reloaded(
            text, text_pair="hello"
        )


def test_legacy_tokenizers_load_without_transformers(tmp_path):
    fixtures = {
        "BertweetTokenizer": (_write_bertweet(tmp_path / "bertweet"), "bertweet"),
        "BertJapaneseTokenizer": (
            _write_bert_japanese(tmp_path / "bert-japanese", "wordpiece"),
            "bert-japanese",
        ),
        "BarthezTokenizer": (_write_barthez(tmp_path / "barthez"), "barthez"),
        "BartphoTokenizer": (_write_bartpho(tmp_path / "bartpho"), "bartpho"),
    }
    script = """
import importlib.abc
import sys
from pathlib import Path
from types import SimpleNamespace

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

from gptqmodel.models.ports.native.auto import _tokenizer_by_name
from gptqmodel_torch.tokenization import legacy
from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

fixtures = %r
for class_name, (path, model_type) in fixtures.items():
    tokenizer = legacy.load_legacy_tokenizer(path, local_files_only=True)
    assert type(tokenizer).__name__ == class_name, (class_name, type(tokenizer))
    assert tokenizer_class_from_name(class_name) is type(tokenizer)
    assert _tokenizer_by_name(class_name) is type(tokenizer)
    assert tokenizer.tokenize("hello world")

    config_path = Path(path) / "tokenizer_config.json"
    config_path.unlink()
    tokenizer = legacy.load_legacy_tokenizer(
        path,
        model_config=SimpleNamespace(model_type=model_type),
        local_files_only=True,
    )
    assert type(tokenizer).__name__ == class_name, (class_name, type(tokenizer))

assert not any(
    name == "transformers" or name.startswith("transformers.")
    for name in sys.modules
)
print("LEGACY_BATCH9_WITHOUT_TRANSFORMERS_OK")
""" % {
        class_name: (str(path), model_type)
        for class_name, (path, model_type) in fixtures.items()
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0 and (
        "LEGACY_BATCH9_WITHOUT_TRANSFORMERS_OK" in result.stdout
    ), f"exit={result.returncode}\\nstdout:\\n{result.stdout[-4000:]}\\nstderr:\\n{result.stderr[-4000:]}"

