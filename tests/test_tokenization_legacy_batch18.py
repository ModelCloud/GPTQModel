# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Wav2Vec2 CTC and phoneme tokenizers match the framework."""

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import legacy, legacy_wav2vec2


_CLASSES = (
    ("Wav2Vec2CTCTokenizer", "legacy_wav2vec2"),
    ("Wav2Vec2PhonemeCTCTokenizer", "legacy_wav2vec2"),
)

_PROVIDERS = (
    ("data2vec-audio", "Wav2Vec2CTCTokenizer"),
    ("hubert", "Wav2Vec2CTCTokenizer"),
    ("unispeech", "Wav2Vec2CTCTokenizer"),
    ("unispeech-sat", "Wav2Vec2CTCTokenizer"),
    ("wav2vec2", "Wav2Vec2CTCTokenizer"),
    ("wav2vec2-bert", "Wav2Vec2CTCTokenizer"),
    ("wav2vec2-conformer", "Wav2Vec2CTCTokenizer"),
    ("wav2vec2_phoneme", "Wav2Vec2PhonemeCTCTokenizer"),
)

_VOCAB = {
    "<pad>": 0,
    "<s>": 1,
    "</s>": 2,
    "<unk>": 3,
    "|": 4,
    "a": 5,
    "b": 6,
    "ab": 7,
    "A": 8,
    "B": 9,
    "AB": 10,
    "'": 11,
}

_PHONEME_VOCAB = {
    "<pad>": 0,
    "<s>": 1,
    "</s>": 2,
    "<unk>": 3,
    "ə": 4,
    "b": 5,
    "n": 6,
    "ˈ": 7,
    "|": 8,
}


def _write_checkpoint(
    path: Path,
    *,
    model_type: str,
    tokenizer_class: str,
    vocab: dict,
    tokenizer_config: dict | None = None,
) -> Path:
    path.mkdir(parents=True)
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    config = {"tokenizer_class": tokenizer_class}
    if tokenizer_config:
        config.update(tokenizer_config)
    (path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    return path


def _wav2vec2_checkpoint(path: Path, **kwargs) -> Path:
    return _write_checkpoint(
        path,
        model_type="wav2vec2",
        tokenizer_class="Wav2Vec2CTCTokenizer",
        vocab=_VOCAB,
        **kwargs,
    )


def _phoneme_checkpoint(path: Path, **kwargs) -> Path:
    return _write_checkpoint(
        path,
        model_type="wav2vec2_phoneme",
        tokenizer_class="Wav2Vec2PhonemeCTCTokenizer",
        vocab=_PHONEME_VOCAB,
        tokenizer_config={"do_phonemize": False},
        **kwargs,
    )


def _assert_output_equal(package, framework):
    assert package.text == framework.text
    assert package.char_offsets == framework.char_offsets
    assert getattr(package, "word_offsets", None) == getattr(
        framework, "word_offsets", None
    )


@pytest.mark.parametrize(("class_name", "module_name"), _CLASSES)
def test_batch18_class_resolution_prefers_package(class_name, module_name):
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


def test_unported_tokenizer_returns_none():
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )

    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert tokenizer_class_from_name("UnportedTokenizer") is None
    assert legacy.legacy_tokenizer_class("UnportedTokenizer") is None


@pytest.mark.parametrize(("model_type", "class_name"), _PROVIDERS)
def test_batch18_provider_registry(model_type, class_name):
    expected = ("legacy_wav2vec2", class_name, "vocab.json")
    assert legacy._PROVIDERS[model_type] == expected
    assert legacy._BY_CLASS[class_name] == expected

def test_wav2vec2_ctc_matches_framework(tmp_path):
    import transformers

    path = _wav2vec2_checkpoint(tmp_path / "wav2vec2")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.Wav2Vec2CTCTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_wav2vec2"
    for text in ("ab", "a b", "AB", "hello", "a'b"):
        assert package.tokenize(text) == framework.tokenize(text), text
        assert package.encode(text) == framework.encode(text), text
        assert package(text) == framework(text), text
        ids = package.encode(text)
        assert package.decode(ids) == framework.decode(ids), text
        assert package.decode(
            ids, skip_special_tokens=True
        ) == framework.decode(ids, skip_special_tokens=True), text

    for token_id in (0, 4, 7, 999):
        assert package.convert_ids_to_tokens(
            token_id
        ) == framework.convert_ids_to_tokens(token_id)
    for skip in (False, True):
        assert package.convert_ids_to_tokens(
            [0, 1, 2, 4, 5, 7], skip_special_tokens=skip
        ) == framework.convert_ids_to_tokens(
            [0, 1, 2, 4, 5, 7], skip_special_tokens=skip
        )

    tokens = ["a", "a", "|", "b", "b", "<pad>", "ab"]
    for group_tokens in (True, False):
        for spaces in (True, False):
            assert package.convert_tokens_to_string(
                tokens,
                group_tokens=group_tokens,
                spaces_between_special_tokens=spaces,
            ) == framework.convert_tokens_to_string(
                tokens,
                group_tokens=group_tokens,
                spaces_between_special_tokens=spaces,
            )
    assert package.convert_tokens_to_string(
        tokens, output_char_offsets=True, output_word_offsets=True
    ) == framework.convert_tokens_to_string(
        tokens, output_char_offsets=True, output_word_offsets=True
    )

    ids = package.encode("ab a")
    framework_ids = framework.encode("ab a")
    for options in (
        {"output_char_offsets": True},
        {"output_word_offsets": True},
        {"output_char_offsets": True, "output_word_offsets": True},
    ):
        _assert_output_equal(
            package.decode(ids, **options),
            framework.decode(framework_ids, **options),
        )
        _assert_output_equal(
            package.batch_decode([ids, package.encode("a b")], **options),
            framework.batch_decode(
                [framework_ids, framework.encode("a b")], **options
            ),
        )

    assert package.get_vocab() == framework.get_vocab()
    assert package.vocab_size == framework.vocab_size
    assert package.all_special_tokens == framework.all_special_tokens
    assert package.word_delimiter_token == framework.word_delimiter_token
    assert package.word_delimiter_token_id == framework.word_delimiter_token_id

    package_lower = legacy_wav2vec2.Wav2Vec2CTCTokenizer(
        str(path / "vocab.json"), do_lower_case=True
    )
    framework_lower = transformers.Wav2Vec2CTCTokenizer(
        str(path / "vocab.json"), do_lower_case=True
    )
    for text in ("ab", "AB", "a b", "a'b"):
        assert package_lower.tokenize(text) == framework_lower.tokenize(text)
        assert package_lower.encode(text) == framework_lower.encode(text)
        assert package_lower.decode(
            package_lower.encode(text)
        ) == framework_lower.decode(framework_lower.encode(text))


def test_wav2vec2_ctc_nested_vocab_and_target_lang(tmp_path):
    import transformers

    nested = {
        "en": {
            "<pad>": 0,
            "<s>": 1,
            "</s>": 2,
            "<unk>": 3,
            "|": 4,
            "a": 5,
            "b": 6,
            "ab": 7,
        },
        "fr": {
            "<pad>": 0,
            "<s>": 1,
            "</s>": 2,
            "<unk>": 3,
            "|": 4,
            "a": 5,
            "c": 6,
            "ac": 7,
        },
    }
    path = _write_checkpoint(
        tmp_path / "nested",
        model_type="wav2vec2",
        tokenizer_class="Wav2Vec2CTCTokenizer",
        vocab=nested,
        tokenizer_config={"target_lang": "en"},
    )
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.Wav2Vec2CTCTokenizer.from_pretrained(str(path))

    assert package.target_lang == framework.target_lang == "en"
    assert package.tokenize("ab") == framework.tokenize("ab")
    package.set_target_lang("fr")
    framework.set_target_lang("fr")
    assert package.target_lang == framework.target_lang == "fr"
    assert package.get_vocab() == framework.get_vocab()
    assert package.encode("ac") == framework.encode("ac")
    assert (
        package.init_kwargs["target_lang"] == framework.init_kwargs["target_lang"]
    )

    flat_path = _wav2vec2_checkpoint(tmp_path / "flat")
    flat = legacy.load_legacy_tokenizer(str(flat_path))
    with pytest.raises(ValueError, match="not a multi-lingual"):
        flat.set_target_lang("en")
    with pytest.raises(ValueError, match="does not exist"):
        package.set_target_lang("de")


def test_wav2vec2_ctc_save_vocabulary_and_round_trip(tmp_path):
    import transformers

    path = _wav2vec2_checkpoint(tmp_path / "wav2vec2")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.Wav2Vec2CTCTokenizer.from_pretrained(str(path))

    package_dir = tmp_path / "package_vocab"
    framework_dir = tmp_path / "framework_vocab"
    package_dir.mkdir()
    framework_dir.mkdir()
    package_file, = package.save_vocabulary(str(package_dir))
    framework_file, = framework.save_vocabulary(str(framework_dir), None)
    assert Path(package_file).read_text(encoding="utf-8") == Path(
        framework_file
    ).read_text(encoding="utf-8")

    saved = tmp_path / "saved"
    saved.mkdir()
    package.save_pretrained(str(saved))
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    assert type(reloaded) is type(package)
    assert reloaded.encode("ab a") == package.encode("ab a")


def test_wav2vec2_phoneme_matches_framework(tmp_path):
    import transformers

    path = _phoneme_checkpoint(tmp_path / "phoneme")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.Wav2Vec2PhonemeCTCTokenizer.from_pretrained(
        str(path)
    )

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_wav2vec2"
    for text in ("ə b n", "ə b", "əb", " ə  b "):
        assert package.tokenize(text) == framework.tokenize(text), text
        assert package.encode(text) == framework.encode(text), text
        assert package(text) == framework(text), text
        ids = package.encode(text)
        assert package.decode(ids) == framework.decode(ids), text
        if any(token_id not in package.all_special_ids for token_id in ids):
            assert package.decode(
                ids, skip_special_tokens=True
            ) == framework.decode(ids, skip_special_tokens=True), text

    ids = package.encode("ə b n")
    framework_ids = framework.encode("ə b n")
    for skip in (False, True):
        output = package.decode(
            ids, skip_special_tokens=skip, output_char_offsets=True
        )
        expected = framework.decode(
            framework_ids, skip_special_tokens=skip, output_char_offsets=True
        )
        _assert_output_equal(output, expected)

    _assert_output_equal(
        package.batch_decode(
            [ids, package.encode("ə b")], output_char_offsets=True
        ),
        framework.batch_decode(
            [framework_ids, framework.encode("ə b")],
            output_char_offsets=True,
        ),
    )
    assert package.convert_tokens_to_string(
        ["ə", "ə", "|", "b"], filter_word_delimiter_token=False
    ) == framework.convert_tokens_to_string(
        ["ə", "ə", "|", "b"], filter_word_delimiter_token=False
    )
    assert package.convert_tokens_to_string(
        ["ə", "|", "b"],
        filter_word_delimiter_token=True,
        output_char_offsets=True,
    ) == framework.convert_tokens_to_string(
        ["ə", "|", "b"],
        filter_word_delimiter_token=True,
        output_char_offsets=True,
    )
    assert package.get_vocab() == framework.get_vocab()
    assert package.vocab_size == framework.vocab_size
    assert package.all_special_tokens == framework.all_special_tokens
    assert package.word_delimiter_token == framework.word_delimiter_token
    assert package.word_delimiter_token_id == framework.word_delimiter_token_id
    assert package.phone_delimiter_token == framework.phone_delimiter_token
    assert package.phone_delimiter_token_id == framework.phone_delimiter_token_id


def test_wav2vec2_phoneme_requires_phonemizer(tmp_path, monkeypatch):
    path = _phoneme_checkpoint(tmp_path / "phoneme")
    tokenizer = legacy_wav2vec2.Wav2Vec2PhonemeCTCTokenizer(
        str(path / "vocab.json")
    )
    monkeypatch.setattr(
        legacy_wav2vec2, "_is_phonemizer_available", lambda: False
    )
    with pytest.raises(ImportError, match="phonemizer"):
        tokenizer.tokenize("hello")


def test_wav2vec2_phoneme_uses_phonemizer_backend(tmp_path, monkeypatch):
    calls = {}

    class FakeSeparator:
        def __init__(self, phone="", word="", syllable=""):
            self.phone = phone
            self.word = word
            self.syllable = syllable

    class FakeBackend:
        def __init__(self, lang, language_switch=None):
            calls["lang"] = lang
            calls["language_switch"] = language_switch

        def phonemize(self, texts, separator=None):
            calls["separator"] = separator
            return ["ə b" for _ in texts]

    fake_backend = types.ModuleType("phonemizer.backend")
    fake_backend.BACKENDS = {"espeak": FakeBackend}
    fake_separator = types.ModuleType("phonemizer.separator")
    fake_separator.Separator = FakeSeparator
    fake_package = types.ModuleType("phonemizer")
    fake_package.__path__ = []
    fake_package.backend = fake_backend
    fake_package.separator = fake_separator
    monkeypatch.setitem(sys.modules, "phonemizer", fake_package)
    monkeypatch.setitem(sys.modules, "phonemizer.backend", fake_backend)
    monkeypatch.setitem(sys.modules, "phonemizer.separator", fake_separator)
    monkeypatch.setattr(
        legacy_wav2vec2, "_is_phonemizer_available", lambda: True
    )

    path = _phoneme_checkpoint(tmp_path / "phoneme")
    tokenizer = legacy_wav2vec2.Wav2Vec2PhonemeCTCTokenizer(
        str(path / "vocab.json"),
        do_phonemize=True,
        phonemizer_lang="en-us",
        word_delimiter_token="|",
        phone_delimiter_token=" ",
    )
    assert tokenizer.tokenize("Hello") == ["ə", "b"]
    assert calls["lang"] == "en-us"
    assert calls["language_switch"] == "remove-flags"
    assert calls["separator"].phone == " "
    assert calls["separator"].word == "| "

    text, unused = tokenizer.prepare_for_tokenization(
        "hello", phonemizer_lang="fr", do_phonemize=False
    )
    assert text == "hello"
    assert unused == {}
    assert tokenizer.phonemizer_lang == "fr"
    assert tokenizer._phonemizer_backend is None
    assert tokenizer.do_phonemize is False


@pytest.mark.parametrize(
    ("model_type", "expected_class", "text"),
    (
        ("wav2vec2", "Wav2Vec2CTCTokenizer", "ab"),
        ("wav2vec2_phoneme", "Wav2Vec2PhonemeCTCTokenizer", "ə b"),
    ),
)
def test_batch18_load_hf_tokenizer_routes_to_package(
    tmp_path, model_type, expected_class, text
):
    from gptqmodel.utils.hf import load_hf_tokenizer

    if model_type == "wav2vec2":
        path = _wav2vec2_checkpoint(tmp_path / model_type)
    else:
        path = _phoneme_checkpoint(tmp_path / model_type)
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer).__name__ == expected_class
    assert tokenizer.encode(text)


def test_batch18_tokenizers_load_without_transformers(tmp_path):
    wav2vec2 = _wav2vec2_checkpoint(tmp_path / "wav2vec2")
    phoneme = _phoneme_checkpoint(tmp_path / "phoneme")
    script = """
import importlib.abc
import sys


class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None


sys.meta_path.insert(0, BlockTransformers())

from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization import legacy
from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

for name in ("Wav2Vec2CTCTokenizer", "Wav2Vec2PhonemeCTCTokenizer"):
    resolved = tokenizer_class_from_name(name)
    assert resolved is not None
    assert resolved.__module__ == "gptqmodel_torch.tokenization.legacy_wav2vec2"

w2v = legacy.load_legacy_tokenizer(sys.argv[1])
phoneme = legacy.load_legacy_tokenizer(sys.argv[2])
assert type(w2v).__name__ == "Wav2Vec2CTCTokenizer"
assert type(phoneme).__name__ == "Wav2Vec2PhonemeCTCTokenizer"
assert w2v.encode("ab") == [7]
assert phoneme.encode("ə b") == [4, 5]
assert w2v.decode(w2v.encode("ab")) == "ab"
assert phoneme.decode(phoneme.encode("ə b")) == "ə b"
for path, name in (
    (sys.argv[1], "Wav2Vec2CTCTokenizer"),
    (sys.argv[2], "Wav2Vec2PhonemeCTCTokenizer"),
):
    tokenizer = load_hf_tokenizer(
        path, local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer).__name__ == name
assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(wav2vec2), str(phoneme)],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
