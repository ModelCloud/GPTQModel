# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Legacy tokenizer batch 13 parity and no-Transformers tests."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import _tokenizer_classes, legacy
from gptqmodel_torch.tokenization._tokenizer_classes import (
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)
from gptqmodel_torch.tokenization.legacy import legacy_tokenizer_class


_CLASSES = (
    ("LasrTokenizer", "legacy_lasr"),
    ("LayoutXLMTokenizer", "legacy_layoutxlm"),
    ("LxmertTokenizer", "legacy_lxmert"),
)

_PROVIDERS = (
    ("lasr_ctc", "LasrTokenizer", "legacy_lasr"),
    ("lasr_encoder", "LasrTokenizer", "legacy_lasr"),
    ("layoutxlm", "LayoutXLMTokenizer", "legacy_layoutxlm"),
    ("lxmert", "LxmertTokenizer", "legacy_lxmert"),
)

_LASR_VOCAB = [
    ("<pad>", 0.0),
    ("</s>", 0.0),
    ("<unk>", 0.0),
    ("▁", -2.0),
    ("a", 0.0),
    ("b", 0.0),
]

_LAYOUT_VOCAB = [
    ("<s>", 0.0),
    ("<pad>", 0.0),
    ("</s>", 0.0),
    ("<unk>", 0.0),
    ("<mask>", 0.0),
    ("▁hello", -1.0),
    ("▁world", -2.0),
]

_LXMERT_VOCAB = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nhello\nworld\n##s\n"


def _write_lasr(path: Path) -> Path:
    from transformers import LasrTokenizer as FrameworkLasrTokenizer

    path.mkdir(parents=True)
    FrameworkLasrTokenizer(vocab=_LASR_VOCAB, extra_ids=2).save_pretrained(str(path))
    (path / "config.json").write_text(json.dumps({"model_type": "lasr_ctc"}))
    return path


def _write_layoutxlm(path: Path) -> Path:
    from transformers import LayoutXLMTokenizer as FrameworkLayoutXLMTokenizer

    path.mkdir(parents=True)
    FrameworkLayoutXLMTokenizer(vocab=_LAYOUT_VOCAB).save_pretrained(str(path))
    (path / "config.json").write_text(json.dumps({"model_type": "layoutxlm"}))
    return path


def _write_lxmert(path: Path, model_type: str = "lxmert") -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LxmertTokenizer"}))
    (path / "vocab.txt").write_text(_LXMERT_VOCAB)
    return path


@pytest.mark.parametrize(("name", "module"), _CLASSES)
def test_legacy_tokenizer_class_resolution_prefers_package(name, module, monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name

    expected = legacy_tokenizer_class(name)
    assert expected is not None
    assert expected.__module__ == f"gptqmodel_torch.tokenization.{module}"
    assert package_tokenizer_class_from_name(name) is expected
    assert _tokenizer_by_name(name) is expected

    def fail(_name):
        raise AssertionError(f"framework lookup used for package-owned class {name}")

    monkeypatch.setattr(_tokenizer_classes, "_framework_tokenizer_class", fail)
    assert tokenizer_class_from_name(name) is expected


@pytest.mark.parametrize(("model_type", "class_name", "module"), _PROVIDERS)
def test_legacy_provider_registry_maps_model_types(model_type, class_name, module):
    registered_module, registered_class, _ = legacy._PROVIDERS[model_type]
    assert registered_module == module
    assert registered_class == class_name
    assert legacy._BY_CLASS[class_name][:2] == (module, class_name)
    assert module in legacy._SERIALIZED_TOKENIZER_MODULES


def test_unported_tokenizer_stays_unported():
    assert legacy_tokenizer_class("UnportedTokenizer") is None
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None


def _assert_lasr_parity(package, framework):
    for text in ("ab", "a b", "hello world!"):
        assert package.tokenize(text) == framework.tokenize(text)
        assert package(text) == framework(text)
        assert package(text, text_pair="ab") == framework(text, text_pair="ab")
        ids = package(text)["input_ids"]
        assert package.decode(ids) == framework.decode(ids)
        assert package.decode(ids, skip_special_tokens=True) == framework.decode(ids, skip_special_tokens=True)
    assert package.decode([4, 4, 5, 5, 0, 4]) == framework.decode([4, 4, 5, 5, 0, 4])


def test_lasr_tokenizer_matches_framework(tmp_path):
    from transformers import LasrTokenizer as FrameworkLasrTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_lasr import LasrTokenizer

    path = _write_lasr(tmp_path / "lasr")
    package = load_hf_tokenizer(str(path), local_files_only=True, return_tokenicer=True).tokenizer
    assert type(package) is LasrTokenizer

    framework = FrameworkLasrTokenizer.from_pretrained(str(path))
    _assert_lasr_parity(package, framework)

    direct_package = LasrTokenizer(vocab=_LASR_VOCAB, extra_ids=2)
    direct_framework = FrameworkLasrTokenizer(vocab=_LASR_VOCAB, extra_ids=2)
    _assert_lasr_parity(direct_package, direct_framework)

    with pytest.raises(AttributeError):
        package.get_sentinel_tokens()
    with pytest.raises(AttributeError):
        framework.get_sentinel_tokens()
    package.additional_special_tokens = ["<extra_id_0>", "<extra_id_1>", "other"]
    framework.additional_special_tokens = ["<extra_id_0>", "<extra_id_1>", "other"]
    assert sorted(package.get_sentinel_tokens()) == sorted(framework.get_sentinel_tokens())
    assert sorted(package.get_sentinel_token_ids()) == sorted(framework.get_sentinel_token_ids())


def _assert_layoutxlm_parity(package, framework):
    def normalize(encoded):
        return {key: value.tolist() if hasattr(value, "tolist") else value for key, value in encoded.items()}

    words = ["hello", "world"]
    boxes = [[0, 0, 1, 1], [2, 2, 3, 3]]
    assert package.tokenize("hello world") == framework.tokenize("hello world")
    assert normalize(package(words, boxes=boxes)) == normalize(framework(words, boxes=boxes))
    assert normalize(
        package(
            words,
            boxes=boxes,
            word_labels=[1, 2],
            padding="max_length",
            max_length=8,
        )
    ) == normalize(
        framework(
            words,
            boxes=boxes,
            word_labels=[1, 2],
            padding="max_length",
            max_length=8,
        )
    )
    assert normalize(
        package(
            words,
            boxes=boxes,
            truncation=True,
            max_length=4,
            return_overflowing_tokens=True,
        )
    ) == normalize(
        framework(
            words,
            boxes=boxes,
            truncation=True,
            max_length=4,
            return_overflowing_tokens=True,
        )
    )
    assert normalize(package("hello", text_pair=["world"], boxes=[[2, 2, 3, 3]])) == normalize(
        framework("hello", text_pair=["world"], boxes=[[2, 2, 3, 3]])
    )
    assert normalize(
        package(
            [words, words],
            boxes=[boxes, boxes],
            padding=True,
            return_tensors="pt",
        )
    ) == normalize(
        framework(
            [words, words],
            boxes=[boxes, boxes],
            padding=True,
            return_tensors="pt",
        )
    )
    assert package.build_inputs_with_special_tokens([5, 6]) == framework.build_inputs_with_special_tokens([5, 6])
    assert package.build_inputs_with_special_tokens([5], [6]) == framework.build_inputs_with_special_tokens([5], [6])
    assert package.create_token_type_ids_from_sequences([5, 6]) == framework.create_token_type_ids_from_sequences(
        [5, 6]
    )
    assert package.create_token_type_ids_from_sequences([5], [6]) == framework.create_token_type_ids_from_sequences(
        [5], [6]
    )


def test_layoutxlm_tokenizer_matches_framework(tmp_path):
    from transformers import LayoutXLMTokenizer as FrameworkLayoutXLMTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_layoutxlm import LayoutXLMTokenizer

    path = _write_layoutxlm(tmp_path / "layoutxlm")
    package = load_hf_tokenizer(str(path), local_files_only=True, return_tokenicer=True).tokenizer
    assert type(package) is LayoutXLMTokenizer

    framework = FrameworkLayoutXLMTokenizer.from_pretrained(str(path))
    _assert_layoutxlm_parity(package, framework)

    _assert_layoutxlm_parity(
        LayoutXLMTokenizer(vocab=_LAYOUT_VOCAB),
        FrameworkLayoutXLMTokenizer(vocab=_LAYOUT_VOCAB),
    )


def test_lxmert_tokenizer_matches_framework(tmp_path):
    from transformers import LxmertTokenizer as FrameworkLxmertTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_bert import BertTokenizer
    from gptqmodel_torch.tokenization.legacy_lxmert import LxmertTokenizer

    path = _write_lxmert(tmp_path / "lxmert")
    package = load_hf_tokenizer(str(path), local_files_only=True, return_tokenicer=True).tokenizer
    assert type(package) is LxmertTokenizer
    assert issubclass(LxmertTokenizer, BertTokenizer)

    framework = FrameworkLxmertTokenizer.from_pretrained(str(path))
    for text in ("hello", "worlds", "hello worlds"):
        assert package.tokenize(text) == framework.tokenize(text)
        assert package(text) == framework(text)
        assert package(text, text_pair="worlds") == framework(text, text_pair="worlds")
        ids = package(text)["input_ids"]
        assert package.decode(ids) == framework.decode(ids)


@pytest.mark.parametrize(
    ("model_type", "class_name"),
    (
        ("lasr_ctc", "LasrTokenizer"),
        ("layoutxlm", "LayoutXLMTokenizer"),
        ("lxmert", "LxmertTokenizer"),
    ),
)
def test_legacy_provider_loads_from_model_type(tmp_path, model_type, class_name):
    from gptqmodel.utils.hf import load_hf_tokenizer

    if model_type == "lasr_ctc":
        path = _write_lasr(tmp_path / model_type)
    elif model_type == "layoutxlm":
        path = _write_layoutxlm(tmp_path / model_type)
    else:
        path = _write_lxmert(tmp_path / model_type, model_type=model_type)
    (path / "tokenizer_config.json").unlink()
    tokenizer = load_hf_tokenizer(str(path), local_files_only=True, return_tokenicer=True).tokenizer
    assert type(tokenizer).__name__ == class_name


def test_legacy_batch13_loads_without_transformers(tmp_path):
    paths = {
        "lasr": str(_write_lasr(tmp_path / "lasr")),
        "layoutxlm": str(_write_layoutxlm(tmp_path / "layoutxlm")),
        "lxmert": str(_write_lxmert(tmp_path / "lxmert")),
    }
    script = """
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name
from gptqmodel_torch.tokenization.legacy import (
    legacy_tokenizer_class,
    load_legacy_tokenizer,
)

expected = {
    sys.argv[1]: ("LasrTokenizer", [3, 4, 5, 1]),
    sys.argv[2]: ("LayoutXLMTokenizer", [0, 5, 6, 2]),
    sys.argv[3]: ("LxmertTokenizer", [2, 5, 6, 7, 3]),
}
for path, (name, ids) in expected.items():
    cls = legacy_tokenizer_class(name)
    assert cls is not None
    assert tokenizer_class_from_name(name) is cls
    tokenizer = load_legacy_tokenizer(path)
    assert type(tokenizer).__name__ == name
    if name == "LasrTokenizer":
        out = tokenizer("ab")["input_ids"]
    elif name == "LayoutXLMTokenizer":
        out = tokenizer(["hello", "world"], boxes=[[0, 0, 1, 1], [2, 2, 3, 3]])["input_ids"]
    else:
        out = tokenizer("hello worlds")["input_ids"]
    assert out == ids

assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *paths.values()],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
