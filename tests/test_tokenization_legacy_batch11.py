# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PhoBERT, MyT5, SpeechT5, and VITS legacy tokenizers match framework behavior."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import transformers

from gptqmodel.models.ports.native.auto import _tokenizer_by_name
from gptqmodel_torch.tokenization import legacy, legacy_vits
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


REPO = Path(__file__).resolve().parents[1]


def _write_sentencepiece(path):
    proto = ModelProto()
    proto.trainer_spec.model_type = 1
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    pieces = [
        ("<unk>", 0.0, UNKNOWN),
        ("<s>", 0.0, CONTROL),
        ("</s>", 0.0, CONTROL),
        ("<pad>", 0.0, CONTROL),
        ("▁", -1.0, NORMAL),
    ]
    for index, char in enumerate("helowrd0123456789.$%"):
        pieces.append((char, -2.0 - index * 0.1, NORMAL))
    pieces.append(("▁hello", -10.0, NORMAL))
    for piece, score, kind in pieces:
        entry = proto.pieces.add()
        entry.piece = piece
        entry.score = score
        entry.type = kind
    proto.trainer_spec.unk_id = 0
    proto.trainer_spec.bos_id = 1
    proto.trainer_spec.eos_id = 2
    proto.trainer_spec.pad_id = 3
    path.write_bytes(proto.SerializeToString())


def _write_phobert(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "vocab.txt").write_text(
        "a 10\nb 10\nab 5\na</w> 3\nb</w> 3\nab</w> 1\n", encoding="utf-8"
    )
    (path / "bpe.codes").write_text("a b 10\na b</w> 5\n", encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps({"model_type": "phobert"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PhobertTokenizer"}), encoding="utf-8"
    )
    return path


def _write_myt5(path):
    path.mkdir(parents=True, exist_ok=True)
    byte_maps = {
        "decompose_map": {"c3 a9": "65"},
        "merge_map": {"61 62": "63"},
    }
    (path / "byte_maps.json").write_text(json.dumps(byte_maps), encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps({"model_type": "myt5"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "MyT5Tokenizer"}), encoding="utf-8"
    )
    return path


def _write_speecht5(path):
    path.mkdir(parents=True, exist_ok=True)
    _write_sentencepiece(path / "spm_char.model")
    (path / "config.json").write_text(
        json.dumps({"model_type": "speecht5"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "SpeechT5Tokenizer"}), encoding="utf-8"
    )
    return path


def _write_vits(path):
    path.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "a": 2,
        "b": 3,
        " ": 4,
        "!": 5,
        "ț": 6,
        "ţ": 7,
    }
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps({"model_type": "vits"}), encoding="utf-8"
    )
    return path


def _assert_slow_parity(package, framework, texts):
    assert type(package).__name__ == type(framework).__name__
    for text in texts:
        assert package.tokenize(text) == framework.tokenize(text)
        assert package.encode(text) == framework.encode(text)
        assert package(text)["input_ids"] == framework(text)["input_ids"]
        assert package.decode(package.encode(text)) == framework.decode(
            framework.encode(text)
        )
    assert package.all_special_tokens == framework.all_special_tokens


@pytest.mark.parametrize(
    ("name", "model_type", "module"),
    (
        ("PhobertTokenizer", "phobert", "legacy_phobert"),
        ("MyT5Tokenizer", "myt5", "legacy_myt5"),
        ("SpeechT5Tokenizer", "speecht5", "legacy_speecht5"),
        ("VitsTokenizer", "vits", "legacy_vits"),
    ),
)
def test_legacy_tokenizer_class_resolution(name, model_type, module):
    expected = legacy_tokenizer_class(name)
    assert expected is not None
    assert expected.__module__ == f"gptqmodel_torch.tokenization.{module}"
    assert legacy._PROVIDERS[model_type][:2] == (module, name)
    assert package_tokenizer_class_from_name(name) is expected
    assert tokenizer_class_from_name(name) is expected
    assert _tokenizer_by_name(name) is expected
    assert package_tokenizer_class_from_name(name + "Fast") is expected


def test_phobert_matches_framework_and_round_trips(tmp_path):
    path = _write_phobert(tmp_path / "phobert")
    framework = transformers.PhobertTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_phobert"
    _assert_slow_parity(package, framework, ("ab a", "a b", "ab", "a", "  ab\na  "))
    assert package("ab", "a")["input_ids"] == framework("ab", "a")["input_ids"]
    assert package.get_vocab() == framework.get_vocab()
    assert package.build_inputs_with_special_tokens([4, 5]) == (
        framework.build_inputs_with_special_tokens([4, 5])
    )

    saved = tmp_path / "phobert_saved"
    package.save_pretrained(str(saved))
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    assert type(reloaded) is type(package)
    assert reloaded.encode("ab a") == framework.encode("ab a")


def test_myt5_matches_framework_and_round_trips(tmp_path):
    path = _write_myt5(tmp_path / "myt5")
    framework = transformers.MyT5Tokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_myt5"
    _assert_slow_parity(package, framework, ("éab", "hello", "a b", ""))
    assert package("éab", "ab")["input_ids"] == framework("éab", "ab")["input_ids"]
    assert package.get_vocab() == framework.get_vocab()
    assert package.build_inputs_with_special_tokens([4, 5]) == (
        framework.build_inputs_with_special_tokens([4, 5])
    )

    saved = tmp_path / "myt5_saved"
    package.save_pretrained(str(saved))
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    assert type(reloaded) is type(package)
    assert reloaded.encode("éab") == framework.encode("éab")


def test_speecht5_matches_framework_and_round_trips(tmp_path):
    path = _write_speecht5(tmp_path / "speecht5")
    framework = transformers.SpeechT5Tokenizer.from_pretrained(
        str(path), normalize=True
    )
    package = legacy.load_legacy_tokenizer(str(path), normalize=True)

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_speecht5"
    _assert_slow_parity(
        package,
        framework,
        ("hello world", "hello 123", "It costs $1,234.56", ""),
    )
    assert package("hello", "world")["input_ids"] == framework("hello", "world")[
        "input_ids"
    ]

    saved = tmp_path / "speecht5_saved"
    package.save_pretrained(str(saved))
    reloaded = legacy.load_legacy_tokenizer(str(saved), normalize=True)
    assert type(reloaded) is type(package)
    assert reloaded.encode("hello 123") == framework.encode("hello 123")


def test_speecht5_number_normalizer_matches_framework():
    from transformers.models.speecht5.number_normalizer import (
        EnglishNumberNormalizer as FrameworkNumberNormalizer,
    )

    from gptqmodel_torch.tokenization.legacy_speecht5 import EnglishNumberNormalizer

    framework = FrameworkNumberNormalizer()
    package = EnglishNumberNormalizer()
    for text in (
        "I have 123 apples",
        "It costs $1,234.56",
        "Negative -42",
        "100% done",
        "€3.5",
        "0",
        "1,000,000",
        "minus 7",
        "abc 15,000 def",
        "£-20",
        "3.14",
        "No numbers here",
    ):
        assert package(text) == framework(text)


def test_vits_matches_framework_and_round_trips(tmp_path):
    path = _write_vits(tmp_path / "vits")
    for normalize in (True, False):
        framework = transformers.VitsTokenizer.from_pretrained(
            str(path), phonemize=False, normalize=normalize
        )
        package = legacy.load_legacy_tokenizer(
            str(path), phonemize=False, normalize=normalize
        )

        assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_vits"
        _assert_slow_parity(package, framework, ("AB! ab", "a b", "ț ț", ""))
        assert package("a b", "ab")["input_ids"] == framework("a b", "ab")[
            "input_ids"
        ]

    framework = transformers.VitsTokenizer.from_pretrained(
        str(path), phonemize=False, normalize=False, add_blank=False
    )
    package = legacy.load_legacy_tokenizer(
        str(path), phonemize=False, normalize=False, add_blank=False
    )
    _assert_slow_parity(package, framework, ("ab!", "a b"))

    saved = tmp_path / "vits_saved"
    package.save_pretrained(str(saved))
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    assert type(reloaded) is type(package)
    assert reloaded.encode("ab!") == framework.encode("ab!")


def test_vits_optional_backends(tmp_path, monkeypatch):
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(
        json.dumps({"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, " ": 4}),
        encoding="utf-8",
    )
    tokenizer = legacy_vits.VitsTokenizer(
        str(vocab_path), phonemize=False, normalize=False
    )

    class FakePhonemizer:
        @staticmethod
        def phonemize(text, **kwargs):
            return f"  {text}  {text}  "

    tokenizer.phonemize = True
    monkeypatch.setattr(legacy_vits, "phonemizer", FakePhonemizer)
    prepared, _ = tokenizer.prepare_for_tokenization("ab")
    assert prepared == " ab ab "

    monkeypatch.setattr(legacy_vits, "phonemizer", None)
    with pytest.raises(ImportError, match="phonemizer"):
        tokenizer.prepare_for_tokenization("ab")

    tokenizer.phonemize = False
    tokenizer.is_uroman = True
    monkeypatch.setattr(legacy_vits, "ur", None)
    prepared, _ = tokenizer.prepare_for_tokenization("café")
    assert prepared == "café"

    class FakeUroman:
        @staticmethod
        def romanize_string(text):
            return text.replace("é", "e")

    class FakeUromanModule:
        Uroman = FakeUroman

    monkeypatch.setattr(legacy_vits, "ur", FakeUromanModule)
    prepared, _ = tokenizer.prepare_for_tokenization("café")
    assert prepared == "cafe"


def test_legacy_tokenizers_load_without_transformers(tmp_path):
    paths = {
        "phobert": _write_phobert(tmp_path / "phobert"),
        "myt5": _write_myt5(tmp_path / "myt5"),
        "speecht5": _write_speecht5(tmp_path / "speecht5"),
        "vits": _write_vits(tmp_path / "vits"),
    }
    (paths["vits"] / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "VitsTokenizer",
                "phonemize": False,
                "normalize": False,
            }
        ),
        encoding="utf-8",
    )
    program = textwrap.dedent(
        """
        import importlib.abc
        import json
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.ports.native.auto import _tokenizer_by_name
        from gptqmodel_torch.tokenization import legacy
        from gptqmodel_torch.tokenization._framework import AutoTokenizer
        from gptqmodel_torch.tokenization._tokenizer_classes import (
            package_tokenizer_class_from_name,
        )

        paths = json.loads(sys.argv[1])
        expected = {
            "phobert": "PhobertTokenizer",
            "myt5": "MyT5Tokenizer",
            "speecht5": "SpeechT5Tokenizer",
            "vits": "VitsTokenizer",
        }
        for key, path in paths.items():
            name = expected[key]
            cls = _tokenizer_by_name(name)
            assert cls is package_tokenizer_class_from_name(name)
            tokenizer = legacy.load_legacy_tokenizer(path)
            assert type(tokenizer) is cls
            assert tokenizer.encode("ab") or tokenizer.encode("hello")
            auto = AutoTokenizer.from_pretrained(path)
            assert type(auto) is cls
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_BATCH11_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            json.dumps({key: str(value) for key, value in paths.items()}),
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_BATCH11_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
