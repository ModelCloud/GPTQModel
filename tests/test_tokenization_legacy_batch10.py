# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MobileBERT, MarkupLM, Splinter and Tipsv2 tokenizers resolve package-owned."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import _tokenizer_classes, legacy
from gptqmodel_torch.tokenization._tokenizer_classes import (
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)
from gptqmodel_torch.tokenization.engines.sentencepiece_model_pb2 import (
    CONTROL,
    NORMAL,
    UNKNOWN,
    ModelProto,
    SentencePiece,
)
from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class


REPO = Path(__file__).resolve().parents[1]

_LEGACY_CLASSES = (
    "MobileBertTokenizer",
    "MarkupLMTokenizer",
    "SplinterTokenizer",
    "Tipsv2Tokenizer",
)

_PROVIDERS = (
    ("mobilebert", "MobileBertTokenizer", "legacy_mobilebert", "vocab.txt"),
    ("markuplm", "MarkupLMTokenizer", "legacy_markuplm", "vocab.json"),
    ("splinter", "SplinterTokenizer", "legacy_splinter", "vocab.txt"),
    ("tipsv2", "Tipsv2Tokenizer", "legacy_tipsv2", "tokenizer.model"),
)

_BERT_VOCAB = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n"
_SPLINTER_VOCAB = _BERT_VOCAB + "[QUESTION]\n.\n"

_MARKUP_TAGS = {"html": 0, "body": 1, "div": 2, "span": 3}
_MARKUP_VOCAB = {
    "<pad>": 0,
    "<unk>": 1,
    "<s>": 2,
    "</s>": 3,
    "<mask>": 4,
    "hello": 5,
    "world": 6,
    "Ġhello": 7,
    "Ġworld": 8,
    "Ġ": 9,
    "h": 10,
    "e": 11,
    "l": 12,
    "o": 13,
    "w": 14,
    "r": 15,
    "d": 16,
    "he": 17,
    "hel": 18,
    "hell": 19,
    "Ġh": 20,
    "Ġhe": 21,
    "Ġhel": 22,
    "Ġhell": 23,
}
_MARKUP_MERGES = (
    "#version: 0.2\n"
    "h e\n"
    "he l\n"
    "hel l\n"
    "hell o\n"
    "Ġ h\n"
    "Ġh e\n"
    "Ġhe l\n"
    "Ġhel l\n"
    "Ġhell o\n"
)

_TIPSV2_PIECES = (
    ("<pad>", 0.0, CONTROL),
    ("<unk>", 0.0, UNKNOWN),
    ("▁hello", -1.0, NORMAL),
    ("▁world", -2.0, NORMAL),
    ("▁h", -3.0, NORMAL),
    ("▁he", -4.0, NORMAL),
    ("▁hel", -5.0, NORMAL),
    ("▁hell", -6.0, NORMAL),
    ("▁w", -7.0, NORMAL),
    ("h", -8.0, NORMAL),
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
        ("MobileBertTokenizerFast", "MobileBertTokenizer"),
        ("MarkupLMTokenizerFast", "MarkupLMTokenizer"),
        ("SplinterTokenizerFast", "SplinterTokenizer"),
        ("Tipsv2TokenizerFast", "Tipsv2Tokenizer"),
    ),
)
def test_legacy_tokenizer_class_resolution_handles_fast_names(name, base):
    assert package_tokenizer_class_from_name(name) is package_tokenizer_class_from_name(
        base
    )
    assert tokenizer_class_from_name(name) is tokenizer_class_from_name(base)


@pytest.mark.parametrize(
    ("model_type", "class_name", "module_name", "asset"),
    _PROVIDERS,
)
def test_legacy_provider_registry_maps_model_types(model_type, class_name, module_name, asset):
    assert legacy._PROVIDERS[model_type] == (module_name, class_name, asset)
    assert legacy._BY_CLASS[class_name] == (module_name, class_name, asset)
    assert module_name in legacy._SERIALIZED_TOKENIZER_MODULES


def test_unported_tokenizer_keeps_framework_fallback(monkeypatch):
    class FrameworkTokenizer:
        pass

    monkeypatch.setattr(
        _tokenizer_classes,
        "_framework_tokenizer_class",
        lambda name: FrameworkTokenizer if name == "UnportedTokenizer" else None,
    )
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert tokenizer_class_from_name("UnportedTokenizer") is FrameworkTokenizer


def _write_checkpoint_base(path, *, model_type, class_name):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": class_name}), encoding="utf-8"
    )


def _write_mobilebert_checkpoint(path):
    _write_checkpoint_base(
        path, model_type="mobilebert", class_name="MobileBertTokenizer"
    )
    (path / "vocab.txt").write_text(_BERT_VOCAB, encoding="utf-8")


def _write_splinter_checkpoint(path):
    _write_checkpoint_base(
        path, model_type="splinter", class_name="SplinterTokenizer"
    )
    (path / "vocab.txt").write_text(_SPLINTER_VOCAB, encoding="utf-8")


def _write_markuplm_checkpoint(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "markuplm"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "MarkupLMTokenizer",
                "tags_dict": _MARKUP_TAGS,
            }
        ),
        encoding="utf-8",
    )
    (path / "vocab.json").write_text(json.dumps(_MARKUP_VOCAB), encoding="utf-8")
    (path / "merges.txt").write_text(_MARKUP_MERGES, encoding="utf-8")


def _write_tipsv2_checkpoint(path):
    _write_checkpoint_base(
        path, model_type="tipsv2", class_name="Tipsv2Tokenizer"
    )
    proto = ModelProto()
    proto.trainer_spec.model_type = 2
    proto.normalizer_spec.add_dummy_prefix = True
    proto.normalizer_spec.escape_whitespaces = True
    proto.normalizer_spec.remove_extra_whitespaces = True
    for piece, score, kind in _TIPSV2_PIECES:
        entry = SentencePiece()
        entry.piece = piece
        entry.score = score
        entry.type = kind
        proto.pieces.append(entry)
    proto.trainer_spec.unk_id = 1
    (path / "tokenizer.model").write_bytes(proto.SerializeToString())


_SIMPLE_CHECKPOINTS = (
    ("mobilebert", "MobileBertTokenizer", "hello world", _write_mobilebert_checkpoint),
    ("splinter", "SplinterTokenizer", "hello world", _write_splinter_checkpoint),
    ("tipsv2", "Tipsv2Tokenizer", "hello world", _write_tipsv2_checkpoint),
)

_ALL_CHECKPOINTS = _SIMPLE_CHECKPOINTS + (
    ("markuplm", "MarkupLMTokenizer", "hello world", _write_markuplm_checkpoint),
)


def _assert_tokenizers_match(package, framework, text):
    assert type(package).__name__ == type(framework).__name__
    ids = package.encode(text)
    assert ids == framework.encode(text)
    assert package.tokenize(text) == framework.tokenize(text)
    assert package.decode(ids) == framework.decode(ids)
    assert package.decode(ids, skip_special_tokens=True) == framework.decode(
        ids, skip_special_tokens=True
    )
    assert package(text)["input_ids"] == framework(text)["input_ids"]
    assert (
        package(text, text_pair="hello")["input_ids"]
        == framework(text, text_pair="hello")["input_ids"]
    )
    assert package.all_special_tokens == framework.all_special_tokens


@pytest.mark.parametrize(
    ("model_type", "class_name", "text", "writer"),
    _SIMPLE_CHECKPOINTS,
    ids=[case[0] for case in _SIMPLE_CHECKPOINTS],
)
def test_legacy_tokenizer_matches_framework(tmp_path, model_type, class_name, text, writer):
    import transformers

    path = tmp_path / model_type
    writer(path)

    framework_class = getattr(transformers, class_name)
    framework = framework_class.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__.startswith(
        "gptqmodel_torch.tokenization.legacy_"
    )
    _assert_tokenizers_match(package, framework, text)

    (path / "tokenizer_config.json").unlink()
    assert type(legacy.load_legacy_tokenizer(str(path))) is type(package)


def test_markuplm_tokenizer_matches_framework(tmp_path):
    import transformers

    path = tmp_path / "markuplm"
    _write_markuplm_checkpoint(path)
    framework = transformers.MarkupLMTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert package.tags_dict == framework.tags_dict == _MARKUP_TAGS
    _assert_tokenizers_match(package, framework, "hello world")

    xpath = "/html/body/div[1]/span[2]"
    assert package.get_xpath_seq(xpath) == framework.get_xpath_seq(xpath)

    nodes = ["hello", "world"]
    xpaths = ["/html/body/div[1]", "/html/body/span[2]"]
    for labels in (None, [1, 2]):
        package_out = package(nodes, xpaths=xpaths, node_labels=labels)
        framework_out = framework(nodes, xpaths=xpaths, node_labels=labels)
        assert set(package_out.keys()) == set(framework_out.keys())
        for key in framework_out:
            assert package_out[key] == framework_out[key], key

    package_out = package("question", text_pair=nodes, xpaths=xpaths)
    framework_out = framework("question", text_pair=nodes, xpaths=xpaths)
    for key in framework_out:
        assert package_out[key] == framework_out[key], key

    batch = package(
        [["hello"], ["hello", "world"]],
        xpaths=[["/html/body/div[1]"], xpaths],
        padding=True,
    )
    batch_framework = framework(
        [["hello"], ["hello", "world"]],
        xpaths=[["/html/body/div[1]"], xpaths],
        padding=True,
    )
    assert batch["input_ids"] == batch_framework["input_ids"]
    assert batch["attention_mask"] == batch_framework["attention_mask"]
    assert batch["xpath_tags_seq"] == batch_framework["xpath_tags_seq"]
    assert batch["xpath_subs_seq"] == batch_framework["xpath_subs_seq"]

    config_path = path / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("tokenizer_class")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert type(legacy.load_legacy_tokenizer(str(path))) is type(package)


@pytest.mark.parametrize(
    ("model_type", "class_name", "text", "writer"),
    _ALL_CHECKPOINTS,
    ids=[case[0] for case in _ALL_CHECKPOINTS],
)
def test_serialized_legacy_tokenizer_keeps_package_class(
    tmp_path, model_type, class_name, text, writer
):
    import transformers

    path = tmp_path / model_type
    writer(path)
    framework_class = getattr(transformers, class_name)
    framework_class.from_pretrained(str(path)).save_pretrained(str(path))
    assert (path / "tokenizer.json").exists()

    package = legacy.load_legacy_tokenizer(str(path))
    framework = framework_class.from_pretrained(str(path))

    assert type(package).__module__.startswith(
        "gptqmodel_torch.tokenization.legacy_"
    )
    if class_name == "MarkupLMTokenizer":
        assert package.encode(text) == framework.encode(text)
        nodes = ["hello", "world"]
        xpaths = ["/html/body/div[1]", "/html/body/span[2]"]
        assert (
            package(nodes, xpaths=xpaths)["input_ids"]
            == framework(nodes, xpaths=xpaths)["input_ids"]
        )
    else:
        _assert_tokenizers_match(package, framework, text)


def _run_without_transformers(program, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(REPO), env.get("PYTHONPATH")])
    )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program), *args],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_batch10_tokenizers_load_without_transformers(tmp_path):
    checkpoints = []
    for model_type, class_name, _text, writer in _ALL_CHECKPOINTS:
        path = tmp_path / model_type
        writer(path)
        expected = "BertTokenizer" if model_type == "mobilebert" else class_name
        checkpoints.append((str(path), expected))

    result = _run_without_transformers(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.ports.native.auto import NativeTokenizer
        from gptqmodel.utils.hf import load_hf_tokenizer
        from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name
        from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class

        for name in (
            "MobileBertTokenizer",
            "MarkupLMTokenizer",
            "SplinterTokenizer",
            "Tipsv2Tokenizer",
        ):
            assert legacy_tokenizer_class(name) is not None
            assert tokenizer_class_from_name(name) is legacy_tokenizer_class(name)
        assert tokenizer_class_from_name("UnportedTokenizer") is None

        for path, expected in zip(sys.argv[1::2], sys.argv[2::2]):
            for tokenizer in (
                NativeTokenizer.from_pretrained(path),
                load_hf_tokenizer(path, local_files_only=True),
            ):
                assert type(tokenizer).__name__ == expected, (type(tokenizer), expected)
                if expected == "MarkupLMTokenizer":
                    assert tokenizer(["hello"], xpaths=["/html/body"])["input_ids"]
                else:
                    assert tokenizer("hello world")["input_ids"]

        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("BATCH10_WITHOUT_TRANSFORMERS_OK")
        """,
        *[item for pair in checkpoints for item in pair],
    )
    assert result.returncode == 0 and "BATCH10_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
