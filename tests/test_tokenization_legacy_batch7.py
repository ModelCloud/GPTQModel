# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Legacy tokenizer batch 7 parity and no-Transformers tests."""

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
from gptqmodel_torch.tokenization.legacy import (
    legacy_tokenizer_class,
    load_legacy_tokenizer,
)


_CLASSES = (
    ("ByT5Tokenizer", "legacy_byt5"),
    ("DiaTokenizer", "legacy_dia"),
    ("HerbertTokenizer", "legacy_herbert"),
    ("NougatTokenizer", "legacy_nougat"),
)

_PROVIDERS = (
    ("byt5", "ByT5Tokenizer", "legacy_byt5"),
    ("dia", "DiaTokenizer", "legacy_dia"),
    ("herbert", "HerbertTokenizer", "legacy_herbert"),
    ("nougat", "NougatTokenizer", "legacy_nougat"),
    ("pp_formulanet", "NougatTokenizer", "legacy_nougat"),
)

_HERBERT_VOCAB = {
    "<unk>": 0,
    "<s>": 1,
    "</s>": 2,
    "<pad>": 3,
    "<mask>": 4,
    "a": 5,
    "b": 6,
    "ab": 7,
}
_HERBERT_MERGES = "#version: 0.2\na b\n"

_NOUGAT_VOCAB = {
    "<s>": 0,
    "<pad>": 1,
    "</s>": 2,
    "<unk>": 3,
    "[START_REF]": 4,
    "a": 5,
    "b": 6,
    "ab": 7,
    "Ġ": 8,
    "Ġa": 9,
}
_NOUGAT_MERGES = "#version: 0.2\na b\nĠ a\n"


def _write_byt5(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": "byt5"}))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "ByT5Tokenizer"})
    )
    return path


def _write_dia(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": "dia"}))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "DiaTokenizer"})
    )
    return path


def _write_herbert(path: Path, model_type: str = "herbert") -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "HerbertTokenizer"})
    )
    (path / "vocab.json").write_text(json.dumps(_HERBERT_VOCAB))
    (path / "merges.txt").write_text(_HERBERT_MERGES)
    return path


def _write_nougat(path: Path, model_type: str = "nougat") -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "NougatTokenizer"})
    )
    (path / "vocab.json").write_text(json.dumps(_NOUGAT_VOCAB))
    (path / "merges.txt").write_text(_NOUGAT_MERGES)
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


def test_unported_tokenizer_stays_unported():
    assert legacy_tokenizer_class("UnportedTokenizer") is None
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None


def _assert_parity(package, framework, texts=("ab", "a b", "hello world!")):
    for text in texts:
        assert package.tokenize(text) == framework.tokenize(text)
        assert package(text) == framework(text)
        assert package(text, text_pair="ab") == framework(text, text_pair="ab")
        ids = package(text)["input_ids"]
        assert package.decode(ids) == framework.decode(ids)
        assert package.decode(ids, skip_special_tokens=True) == framework.decode(
            ids, skip_special_tokens=True
        )
    assert package.get_vocab() == framework.get_vocab()
    assert package.all_special_tokens == framework.all_special_tokens
    assert package.all_special_ids == framework.all_special_ids


def test_byt5_tokenizer_matches_framework(tmp_path):
    from transformers import ByT5Tokenizer as FrameworkByT5Tokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_byt5 import ByT5Tokenizer

    path = _write_byt5(tmp_path / "byt5")
    package = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(package) is ByT5Tokenizer

    framework = FrameworkByT5Tokenizer.from_pretrained(str(path))
    _assert_parity(package, framework)
    assert package.get_special_tokens_mask([1, 2]) == framework.get_special_tokens_mask(
        [1, 2]
    )
    assert package.create_token_type_ids_from_sequences(
        [1, 2]
    ) == framework.create_token_type_ids_from_sequences([1, 2])
    ids = package("ab")["input_ids"][:-1]
    assert package.build_inputs_with_special_tokens(
        ids
    ) == framework.build_inputs_with_special_tokens(ids)

    with pytest.raises(ValueError):
        ByT5Tokenizer(extra_ids=125, additional_special_tokens=["<extra_id_0>"])


def test_dia_tokenizer_matches_framework(tmp_path):
    from transformers import DiaTokenizer as FrameworkDiaTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_dia import DiaTokenizer

    path = _write_dia(tmp_path / "dia")
    package = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(package) is DiaTokenizer

    framework = FrameworkDiaTokenizer.from_pretrained(str(path))
    _assert_parity(package, framework, texts=("ab", "[S1]a[S2]", "hello world!"))
    assert package("[S1]a[S2]")["input_ids"] == [1, 97, 2]
    assert package.get_added_vocab() == framework.get_added_vocab()
    assert package.token_type_ids_pattern == "all_zeros"
    assert package.token_type_ids_include_special_tokens is True


def test_herbert_tokenizer_matches_framework(tmp_path):
    from transformers import HerbertTokenizer as FrameworkHerbertTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_herbert import HerbertTokenizer

    path = _write_herbert(tmp_path / "herbert")
    package = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(package) is HerbertTokenizer

    framework = FrameworkHerbertTokenizer.from_pretrained(str(path))
    _assert_parity(package, framework)

    serialized = tmp_path / "herbert-serialized"
    serialized.mkdir()
    framework.save_pretrained(str(serialized))
    (serialized / "config.json").write_text(json.dumps({"model_type": "herbert"}))
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is HerbertTokenizer
    _assert_parity(reloaded, framework)


def test_nougat_tokenizer_matches_framework(tmp_path):
    from transformers import NougatTokenizer as FrameworkNougatTokenizer

    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization.legacy_nougat import NougatTokenizer

    path = _write_nougat(tmp_path / "nougat")
    package = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(package) is NougatTokenizer

    framework = FrameworkNougatTokenizer.from_pretrained(str(path))
    _assert_parity(package, framework)

    serialized = tmp_path / "nougat-serialized"
    serialized.mkdir()
    framework.save_pretrained(str(serialized))
    (serialized / "config.json").write_text(json.dumps({"model_type": "nougat"}))
    reloaded = load_hf_tokenizer(
        str(serialized), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(reloaded) is NougatTokenizer
    _assert_parity(reloaded, framework)


def test_nougat_postprocessing_matches_framework(tmp_path):
    from transformers import NougatTokenizer as FrameworkNougatTokenizer
    from transformers.models.nougat.tokenization_nougat import (
        markdown_compatible as framework_markdown,
    )
    from transformers.models.nougat.tokenization_nougat import (
        normalize_list_like_lines as framework_normalize_lists,
    )
    from transformers.models.nougat.tokenization_nougat import (
        remove_numbers as framework_remove_numbers,
    )
    from transformers.models.nougat.tokenization_nougat import (
        truncate_repetitions as framework_truncate,
    )

    from gptqmodel_torch.tokenization import legacy_nougat

    assert legacy_nougat.markdown_compatible("(1.2) \\[x+y\\]") == framework_markdown(
        "(1.2) \\[x+y\\]"
    )
    assert legacy_nougat.markdown_compatible("```code```") == framework_markdown(
        "```code```"
    )
    lines = "- 1. first\n- 2. second\n* 3. third\n"
    assert legacy_nougat.normalize_list_like_lines(
        lines
    ) == framework_normalize_lists(lines)
    assert legacy_nougat.remove_numbers(["a1_b", "**c**"]) == framework_remove_numbers(
        ["a1_b", "**c**"]
    )
    repeated = "hello world " * 10
    assert legacy_nougat.truncate_repetitions(
        repeated
    ) == framework_truncate(repeated)

    path = _write_nougat(tmp_path / "nougat-post")
    package = load_legacy_tokenizer(str(path))
    framework = FrameworkNougatTokenizer.from_pretrained(str(path))
    for text in (
        "**Bold**",
        "Figure 1: caption",
        "\\begin{table} body \\end{table}",
    ):
        assert package.post_process_single(text) == framework.post_process_single(text)

    if legacy_nougat._is_nltk_available() and legacy_nougat._is_levenshtein_available():
        assert package.post_process_generation(
            "hello."
        ) == framework.post_process_generation("hello.")
    else:
        with pytest.raises(ImportError):
            package.post_process_generation("hello.")


@pytest.mark.parametrize(
    ("model_type", "class_name"),
    (
        ("byt5", "ByT5Tokenizer"),
        ("dia", "DiaTokenizer"),
        ("herbert", "HerbertTokenizer"),
        ("nougat", "NougatTokenizer"),
        ("pp_formulanet", "NougatTokenizer"),
    ),
)
def test_legacy_provider_loads_from_model_type(tmp_path, model_type, class_name):
    from gptqmodel.utils.hf import load_hf_tokenizer

    if model_type == "byt5":
        path = _write_byt5(tmp_path / model_type)
    elif model_type == "dia":
        path = _write_dia(tmp_path / model_type)
    elif model_type == "herbert":
        path = _write_herbert(tmp_path / model_type, model_type=model_type)
    else:
        path = _write_nougat(tmp_path / model_type, model_type=model_type)
    (path / "tokenizer_config.json").unlink()

    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer).__name__ == class_name
    assert tokenizer("ab")["input_ids"]


def test_legacy_batch7_loads_without_transformers(tmp_path):
    paths = {
        "byt5": str(_write_byt5(tmp_path / "byt5")),
        "dia": str(_write_dia(tmp_path / "dia")),
        "herbert": str(_write_herbert(tmp_path / "herbert")),
        "nougat": str(_write_nougat(tmp_path / "nougat")),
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
    sys.argv[1]: ("ByT5Tokenizer", [100, 101, 1]),
    sys.argv[2]: ("DiaTokenizer", [97, 98]),
    sys.argv[3]: ("HerbertTokenizer", [0, 5, 0, 2]),
    sys.argv[4]: ("NougatTokenizer", [0, 7, 2]),
}
for path, (name, ids) in expected.items():
    cls = legacy_tokenizer_class(name)
    assert cls is not None
    assert tokenizer_class_from_name(name) is cls
    tokenizer = load_legacy_tokenizer(path)
    assert type(tokenizer).__name__ == name
    assert tokenizer("ab")["input_ids"] == ids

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
