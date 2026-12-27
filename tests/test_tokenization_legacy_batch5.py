# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""M2M100, NLLB, and mBART-50 legacy tokenizers match their framework classes."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from gptqmodel.models.ports.native.auto import _tokenizer_by_name
from gptqmodel_torch.tokenization import legacy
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

_SPM_PIECES = (
    ("<unk>", 0.0, UNKNOWN),
    ("<s>", 0.0, CONTROL),
    ("</s>", 0.0, CONTROL),
    ("<pad>", 0.0, CONTROL),
    ("<mask>", 0.0, NORMAL),
    ("▁", -0.5, NORMAL),
    ("h", -1.0, NORMAL),
    ("e", -1.5, NORMAL),
    ("l", -2.0, NORMAL),
    ("o", -2.5, NORMAL),
    ("w", -3.0, NORMAL),
    ("r", -3.5, NORMAL),
    ("d", -4.0, NORMAL),
    ("!", -4.5, NORMAL),
    ("▁h", -5.0, NORMAL),
    ("▁he", -5.5, NORMAL),
    ("▁hel", -6.0, NORMAL),
    ("▁hell", -6.5, NORMAL),
    ("▁hello", -7.0, NORMAL),
    # Keep a few pieces missing so the tests cover unknown/split pieces too.
    ("▁w", -7.5, NORMAL),
    # NLLB uses a byte-level BPE tokenizer; these scores are ignored by BPE.
    ("▁wor", -8.0, NORMAL),
    # A character absent from the vocabulary exercises unknown pieces.
    ("x", -8.5, NORMAL),
)

_M2M100_VOCAB = {
    "<s>": 0,
    "<pad>": 1,
    "</s>": 2,
    "<unk>": 3,
    "▁": 4,
    "h": 5,
    "e": 6,
    "l": 7,
    "o": 8,
    "w": 9,
    "r": 10,
    "d": 11,
    "!": 12,
    "▁h": 13,
    "▁he": 14,
    "▁hel": 15,
    "▁hell": 16,
    "▁hello": 17,
    "▁w": 18,
    "▁wor": 19,
}


def _write_sentencepiece(path, *, model_type=1):
    proto = ModelProto()
    proto.trainer_spec.model_type = model_type
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in _SPM_PIECES:
        entry = proto.pieces.add()
        entry.piece = piece
        entry.score = score
        entry.type = kind
    proto.trainer_spec.unk_id = 0
    proto.trainer_spec.bos_id = 1
    proto.trainer_spec.eos_id = 2
    proto.trainer_spec.pad_id = 3
    path.write_bytes(proto.SerializeToString())


def _write_checkpoint(path, *, model_type, tokenizer_class, spm_type=1):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tokenizer_class}), encoding="utf-8"
    )
    _write_sentencepiece(
        path / "sentencepiece.bpe.model", model_type=spm_type
    )
    if model_type == "m2m_100":
        (path / "vocab.json").write_text(
            json.dumps(_M2M100_VOCAB), encoding="utf-8"
        )
    return path


def _assert_translation_matches(package, framework, text="hello world"):
    assert type(package).__name__ == type(framework).__name__
    assert package.encode(text) == framework.encode(text)
    assert package.tokenize(text) == framework.tokenize(text)
    ids = framework.encode(text)
    assert package.decode(ids) == framework.decode(ids)
    assert package.decode(ids, skip_special_tokens=True) == framework.decode(
        ids, skip_special_tokens=True
    )
    assert package(text)["input_ids"] == framework(text)["input_ids"]
    assert (
        package(text, text_pair="hello world")["input_ids"]
        == framework(text, text_pair="hello world")["input_ids"]
    )
    assert package.all_special_tokens == framework.all_special_tokens


@pytest.mark.parametrize(
    ("name", "model_type", "module"),
    (
        ("M2M100Tokenizer", "m2m_100", "legacy_translation"),
        ("MBart50Tokenizer", "mbart50", "legacy_mbart50"),
        ("NllbTokenizer", "nllb", "legacy_nllb"),
    ),
)
def test_multilingual_tokenizer_class_resolution(name, model_type, module):
    expected = legacy_tokenizer_class(name)
    assert expected is not None
    assert expected.__module__ == f"tokenicer.compat.tokenization.{module}"
    assert legacy._PROVIDERS[model_type] == (module, name, "sentencepiece.bpe.model")
    assert package_tokenizer_class_from_name(name) is expected
    assert tokenizer_class_from_name(name) is expected
    assert _tokenizer_by_name(name) is expected
    assert package_tokenizer_class_from_name(name + "Fast") is expected


def test_m2m100_matches_framework_and_round_trips(tmp_path):
    transformers = pytest.importorskip("transformers")
    path = _write_checkpoint(
        tmp_path / "m2m_100",
        model_type="m2m_100",
        tokenizer_class="M2M100Tokenizer",
    )
    framework = transformers.M2M100Tokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == (
        "tokenicer.compat.tokenization.legacy_translation"
    )
    _assert_translation_matches(package, framework)
    for tokenizer in (package, framework):
        tokenizer.src_lang = "fr"
        tokenizer.tgt_lang = "de"
    assert package.encode("hello") == framework.encode("hello")
    for tokenizer in (package, framework):
        tokenizer._switch_to_target_mode()
    assert package.encode("hello") == framework.encode("hello")
    for tokenizer in (package, framework):
        tokenizer._switch_to_input_mode()
    assert package.encode("hello") == framework.encode("hello")

    package_inputs = dict(
        package._build_translation_inputs("hello", src_lang="en", tgt_lang="de")
    )
    framework_inputs = dict(
        framework._build_translation_inputs("hello", src_lang="en", tgt_lang="de")
    )
    assert package_inputs == framework_inputs

    saved = tmp_path / "m2m_saved"
    package.save(str(saved))
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    assert type(reloaded) is type(package)
    assert reloaded.encode("hello world") == framework.encode("hello world")
    framework_reloaded = transformers.M2M100Tokenizer.from_pretrained(str(saved))
    assert framework_reloaded.encode("hello world") == framework.encode(
        "hello world"
    )


def test_mbart50_matches_framework_and_serialized_round_trip(tmp_path):
    transformers = pytest.importorskip("transformers")
    path = _write_checkpoint(
        tmp_path / "mbart50",
        model_type="mbart50",
        tokenizer_class="MBart50Tokenizer",
    )
    framework = transformers.MBart50Tokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == "tokenicer.compat.tokenization.legacy_mbart50"
    _assert_translation_matches(package, framework)
    for tokenizer in (package, framework):
        tokenizer.src_lang = "de_DE"
        tokenizer.tgt_lang = "fr_XX"
    assert package.encode("hello") == framework.encode("hello")
    for tokenizer in (package, framework):
        tokenizer._switch_to_target_mode()
    assert package.encode("hello") == framework.encode("hello")
    for tokenizer in (package, framework):
        tokenizer._switch_to_input_mode()
    assert package.encode("hello") == framework.encode("hello")

    package_inputs = dict(
        package._build_translation_inputs("hello", None, "en_XX", "ro_RO")
    )
    framework_inputs = dict(
        framework._build_translation_inputs("hello", None, "en_XX", "ro_RO")
    )
    assert package_inputs == framework_inputs

    saved = tmp_path / "mbart50_saved"
    framework.save_pretrained(str(saved))
    assert (saved / "tokenizer.json").exists()
    package_reloaded = legacy.load_legacy_tokenizer(str(saved))
    framework_reloaded = transformers.MBart50Tokenizer.from_pretrained(str(saved))
    assert type(package_reloaded).__module__ == (
        "tokenicer.compat.tokenization.legacy_mbart50"
    )
    _assert_translation_matches(package_reloaded, framework_reloaded)


def test_nllb_matches_framework_and_serialized_round_trip(tmp_path):
    transformers = pytest.importorskip("transformers")
    path = _write_checkpoint(
        tmp_path / "nllb",
        model_type="nllb",
        tokenizer_class="NllbTokenizer",
        spm_type=2,
    )
    framework = transformers.NllbTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == "tokenicer.compat.tokenization.legacy_nllb"
    _assert_translation_matches(package, framework)
    for tokenizer in (package, framework):
        tokenizer.src_lang = "deu_Latn"
        tokenizer.tgt_lang = "fra_Latn"
    assert package.encode("hello") == framework.encode("hello")
    for tokenizer in (package, framework):
        tokenizer._switch_to_target_mode()
    assert package.encode("hello") == framework.encode("hello")
    for tokenizer in (package, framework):
        tokenizer._switch_to_input_mode()
    assert package.encode("hello") == framework.encode("hello")

    package_inputs = dict(
        package._build_translation_inputs("hello", None, "eng_Latn", "fra_Latn")
    )
    framework_inputs = dict(
        framework._build_translation_inputs("hello", None, "eng_Latn", "fra_Latn")
    )
    assert package_inputs == framework_inputs

    saved = tmp_path / "nllb_saved"
    framework.save_pretrained(str(saved))
    assert (saved / "tokenizer.json").exists()
    package_reloaded = legacy.load_legacy_tokenizer(str(saved))
    framework_reloaded = transformers.NllbTokenizer.from_pretrained(str(saved))
    assert type(package_reloaded).__module__ == (
        "tokenicer.compat.tokenization.legacy_nllb"
    )
    _assert_translation_matches(package_reloaded, framework_reloaded)

    vocab = {
        "<s>": 0,
        "<pad>": 1,
        "</s>": 2,
        "<unk>": 3,
        "▁": 4,
        "h": 5,
        "e": 6,
        "l": 7,
        "o": 8,
        "▁hello": 9,
    }
    from gptqmodel_torch.tokenization.legacy_nllb import NllbTokenizer

    package_legacy = NllbTokenizer(
        vocab=vocab,
        merges=[],
        src_lang="eng_Latn",
        tgt_lang="fra_Latn",
        legacy_behaviour=True,
    )
    framework_legacy = transformers.NllbTokenizer(
        vocab=vocab,
        merges=[],
        src_lang="eng_Latn",
        tgt_lang="fra_Latn",
        legacy_behaviour=True,
    )
    assert package_legacy.encode("hello") == framework_legacy.encode("hello")


def test_multilingual_tokenizers_load_without_transformers(tmp_path):
    paths = {
        "m2m_100": _write_checkpoint(
            tmp_path / "m2m_100",
            model_type="m2m_100",
            tokenizer_class="M2M100Tokenizer",
        ),
        "mbart50": _write_checkpoint(
            tmp_path / "mbart50",
            model_type="mbart50",
            tokenizer_class="MBart50Tokenizer",
        ),
        "nllb": _write_checkpoint(
            tmp_path / "nllb",
            model_type="nllb",
            tokenizer_class="NllbTokenizer",
            spm_type=2,
        ),
    }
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
        from gptqmodel_torch.tokenization._framework import load_tokenizer
        from gptqmodel_torch.tokenization._tokenizer_classes import (
            package_tokenizer_class_from_name,
        )

        paths = json.loads(sys.argv[1])
        expected = {
            "m2m_100": "M2M100Tokenizer",
            "mbart50": "MBart50Tokenizer",
            "nllb": "NllbTokenizer",
        }
        for model_type, path in paths.items():
            name = expected[model_type]
            cls = _tokenizer_by_name(name)
            assert cls is package_tokenizer_class_from_name(name)
            tokenizer = legacy.load_legacy_tokenizer(path)
            assert type(tokenizer) is cls
            assert tokenizer.encode("hello world")
            auto = load_tokenizer(path)
            assert type(auto) is cls
            assert auto.encode("hello world") == tokenizer.encode("hello world")
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_MULTILINGUAL_OK")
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
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_MULTILINGUAL_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
