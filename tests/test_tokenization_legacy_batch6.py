# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned Canine, CLVP, ESM and ESMC tokenizers match the framework."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import legacy
from gptqmodel_torch.tokenization.bpe import bytes_to_unicode


_CLASSES = (
    ("CanineTokenizer", "legacy_canine"),
    ("ClvpTokenizer", "legacy_clvp"),
    ("EsmTokenizer", "legacy_esm"),
    ("EsmcTokenizer", "legacy_esmc"),
)

_PROVIDERS = (
    ("canine", "CanineTokenizer", "legacy_canine", None),
    ("clvp", "ClvpTokenizer", "legacy_clvp", "vocab.json"),
    ("esm", "EsmTokenizer", "legacy_esm", "vocab.txt"),
    ("esmc", "EsmcTokenizer", "legacy_esmc", None),
    ("esmfold2", "EsmcTokenizer", "legacy_esmc", None),
)

_ESM_VOCAB = (
    "<unk>",
    "<cls>",
    "<pad>",
    "<mask>",
    "<eos>",
    "A",
    "C",
    "D",
    "E",
    "F",
    "G",
    "AC",
    "ACD",
    "CD",
    "DE",
    "EF",
)


def _write_canine_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "canine"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "CanineTokenizer"}), encoding="utf-8"
    )
    return path


def _write_clvp_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True)
    byte_encoder = bytes_to_unicode()
    vocab = {char: index for index, char in enumerate(byte_encoder.values())}
    for token in ("<|endoftext|>", "[STOP]", "[UNK]", "[SPACE]"):
        vocab[token] = len(vocab)
    merges = []
    for first, second in (
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("w", "o"),
        ("r", "l"),
        ("d", "!"),
    ):
        merged = first + second
        if merged not in vocab:
            vocab[merged] = len(vocab)
        merges.append(f"{first} {second}")
    (path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (path / "merges.txt").write_text(
        "#version: 0.2\n" + "\n".join(merges) + "\n", encoding="utf-8"
    )
    (path / "config.json").write_text(
        json.dumps({"model_type": "clvp"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "ClvpTokenizer"}), encoding="utf-8"
    )
    return path


def _write_esm_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / "vocab.txt").write_text("\n".join(_ESM_VOCAB) + "\n", encoding="utf-8")
    (path / "config.json").write_text(
        json.dumps({"model_type": "esm"}), encoding="utf-8"
    )
    (path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "EsmTokenizer"}), encoding="utf-8"
    )
    return path


def _write_esmc_checkpoint(path: Path, *, model_type: str = "esmc") -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    return path


def _assert_tokenizers_match(package, framework, texts):
    assert type(package).__name__ == type(framework).__name__
    for text in texts:
        assert package.tokenize(text) == framework.tokenize(text), text
        assert package.encode(text) == framework.encode(text), text
        assert package(text) == framework(text), text
        ids = package.encode(text)
        assert package.decode(ids) == framework.decode(ids), text
        assert package.decode(ids, skip_special_tokens=True) == framework.decode(
            ids, skip_special_tokens=True
        ), text
    assert package.all_special_tokens == framework.all_special_tokens
    assert package.vocab_size == framework.vocab_size
    if package.vocab_size <= 100_000:
        assert package.get_vocab() == framework.get_vocab()


@pytest.mark.parametrize(("class_name", "module_name"), _CLASSES)
def test_batch6_class_resolution_prefers_package(class_name, module_name):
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

    fast_name = class_name + "Fast"
    assert package_tokenizer_class_from_name(fast_name) is expected
    assert _tokenizer_by_name(fast_name) is expected
    assert tokenizer_class_from_name(fast_name) is expected


def test_unported_tokenizer_returns_none():
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )

    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert tokenizer_class_from_name("UnportedTokenizer") is None
    assert legacy.legacy_tokenizer_class("UnportedTokenizer") is None


@pytest.mark.parametrize(
    ("model_type", "class_name", "module_name", "asset"), _PROVIDERS
)
def test_batch6_provider_registry(model_type, class_name, module_name, asset):
    assert legacy._PROVIDERS[model_type] == (module_name, class_name, asset)
    assert legacy._BY_CLASS[class_name] == (module_name, class_name, asset)


def test_canine_matches_framework(tmp_path):
    import transformers

    path = _write_canine_checkpoint(tmp_path / "canine")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.CanineTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_canine"
    _assert_tokenizers_match(package, framework, ("Hello world!", "A b C", "日本語"))
    assert package("Hello", "world") == framework("Hello", "world")
    assert package.get_special_tokens_mask([65, 66]) == framework.get_special_tokens_mask(
        [65, 66]
    )
    assert package.decode([0, 57344, 65, 57345]) == framework.decode(
        [0, 57344, 65, 57345]
    )

    (path / "tokenizer_config.json").unlink()
    assert type(legacy.load_legacy_tokenizer(str(path))) is type(package)


def test_clvp_matches_framework(tmp_path):
    import transformers

    path = _write_clvp_checkpoint(tmp_path / "clvp")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.ClvpTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_clvp"
    texts = (
        "Hello world!",
        " Mr. Smith paid $12.50 on the 21st of May, 1,234 times.",
        "It's 1999 and 2001, not 2010.",
        'He said "hi"   there',
        "Hello world",
    )
    _assert_tokenizers_match(package, framework, texts)
    assert package("Hello", "world") == framework("Hello", "world")
    ids = package.encode("Hello world!")
    assert package.decode(
        ids, clean_up_tokenization_spaces=True
    ) == framework.decode(ids, clean_up_tokenization_spaces=True)
    assert package.clean_up_tokenization(
        "hello[SPACE]world[STOP][UNK]"
    ) == framework.clean_up_tokenization("hello[SPACE]world[STOP][UNK]")


def test_clvp_english_normalizer_matches_framework():
    from transformers.models.clvp.number_normalizer import (
        EnglishNormalizer as FrameworkEnglishNormalizer,
    )

    from gptqmodel_torch.tokenization.legacy_clvp import EnglishNormalizer

    package = EnglishNormalizer()
    framework = FrameworkEnglishNormalizer()
    samples = (
        "Hello, Mr. Smith! I have $12.50 and 1,234 cats.",
        "It's 21st century, 1999 and 2001, 42.5 dollars, £10.",
        "Dr. Jones went to St. Mary's at 3:00pm.",
        'He said "hi"   there',
        "1000 2000 2001 2010 999999999999999999 1000000000000000000",
        "negative -12 and 0.5",
    )
    for sample in samples:
        assert package(sample) == framework(sample), sample
    for number in (
        0,
        1,
        9,
        10,
        19,
        20,
        99,
        100,
        101,
        1000,
        2000,
        2001,
        2009,
        2020,
        999_999,
        1_000_000,
        1_234_567,
        10**9,
        10**12,
        10**15,
        10**18,
        10**19,
    ):
        assert package.number_to_words(number) == framework.number_to_words(number)


def test_esm_matches_framework(tmp_path):
    import transformers

    path = _write_esm_checkpoint(tmp_path / "esm")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.EsmTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_esm"
    texts = ("ACD A C", "AC", "A C D", "ACDEFG", "unknown Z")
    _assert_tokenizers_match(package, framework, texts)
    assert package("AC", "DE") == framework("AC", "DE")
    assert package.build_inputs_with_special_tokens(
        [5, 6]
    ) == framework.build_inputs_with_special_tokens([5, 6])
    assert package.build_inputs_with_special_tokens(
        [5], [6]
    ) == framework.build_inputs_with_special_tokens([5], [6])
    assert package.get_special_tokens_mask(
        [5, 6]
    ) == framework.get_special_tokens_mask([5, 6])
    assert package.get_special_tokens_mask(
        [5], [6]
    ) == framework.get_special_tokens_mask([5], [6])
    for token in ("AC", "A", "unknown", "<mask>"):
        assert package.token_to_id(token) == framework.token_to_id(token)
        assert package.id_to_token(package.token_to_id(token)) == framework.id_to_token(
            framework.token_to_id(token)
        )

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
    assert reloaded("ACD A")["input_ids"] == package("ACD A")["input_ids"]


def test_esm_pair_requires_eos(tmp_path):
    from gptqmodel_torch.tokenization.legacy_esm import EsmTokenizer

    path = _write_esm_checkpoint(tmp_path / "esm")
    tokenizer = EsmTokenizer(str(path / "vocab.txt"), eos_token=None)
    assert tokenizer.build_inputs_with_special_tokens([5]) == [
        tokenizer.cls_token_id,
        5,
    ]
    with pytest.raises(ValueError, match="EOS"):
        tokenizer.build_inputs_with_special_tokens([5], [6])


def test_esmc_matches_framework(tmp_path):
    import transformers

    path = _write_esmc_checkpoint(tmp_path / "esmc")
    package = legacy.load_legacy_tokenizer(str(path))
    framework = transformers.EsmcTokenizer.from_pretrained(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_esmc"
    texts = (
        "ACDEFGHIKLMNPQRSTVWY",
        "ACD|EFG",
        "<mask>",
        "BOUZ.-",
        "ACD",
    )
    _assert_tokenizers_match(package, framework, texts)
    assert package("ACD", "EFG") == framework("ACD", "EFG")
    assert package.chain_break_token == framework.chain_break_token == "|"
    assert package.chain_break_token_id == framework.chain_break_token_id
    assert package("<mask>")["input_ids"] == [0, 32, 2]


def test_esmc_extra_special_tokens_match_framework():
    from transformers import EsmcTokenizer as FrameworkEsmcTokenizer

    from gptqmodel_torch.tokenization import legacy_esmc

    package = legacy_esmc.EsmcTokenizer(extra_special_tokens=["<sep>"])
    framework = FrameworkEsmcTokenizer(extra_special_tokens=["<sep>"])
    assert package.all_special_tokens == framework.all_special_tokens
    assert package.encode("AC<sep>D") == framework.encode("AC<sep>D")
    assert package.decode(package.encode("AC<sep>D")) == framework.decode(
        framework.encode("AC<sep>D")
    )


def test_esmc_serialized_tokenizer_round_trip(tmp_path):
    import transformers

    path = _write_esmc_checkpoint(tmp_path / "esmc")
    framework = transformers.EsmcTokenizer.from_pretrained(str(path))
    saved = tmp_path / "saved"
    saved.mkdir()
    framework.save_pretrained(str(saved))
    assert (saved / "tokenizer.json").exists()

    package = legacy.load_legacy_tokenizer(str(saved))
    reloaded = transformers.EsmcTokenizer.from_pretrained(str(saved))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_esmc"
    assert package.encode("ACD|EFG") == reloaded.encode("ACD|EFG")
    assert package("ACD", "EFG") == reloaded("ACD", "EFG")


def test_esmfold2_model_type_uses_esmc_tokenizer(tmp_path):
    from gptqmodel.utils.hf import load_hf_tokenizer
    from gptqmodel_torch.tokenization import legacy_esmc

    path = _write_esmc_checkpoint(tmp_path / "esmfold2", model_type="esmfold2")
    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer) is legacy_esmc.EsmcTokenizer
    assert tokenizer("ACD")["input_ids"] == [0, 5, 23, 13, 2]


@pytest.mark.parametrize(
    ("model_type", "expected_module"),
    (
        ("canine", "legacy_canine"),
        ("clvp", "legacy_clvp"),
        ("esm", "legacy_esm"),
        ("esmc", "legacy_esmc"),
    ),
)
def test_load_hf_tokenizer_routes_batch6_to_package(
    tmp_path, model_type, expected_module
):
    from gptqmodel.utils.hf import load_hf_tokenizer

    if model_type == "canine":
        path = _write_canine_checkpoint(tmp_path / model_type)
    elif model_type == "clvp":
        path = _write_clvp_checkpoint(tmp_path / model_type)
    elif model_type == "esm":
        path = _write_esm_checkpoint(tmp_path / model_type)
    else:
        path = _write_esmc_checkpoint(tmp_path / model_type)

    tokenizer = load_hf_tokenizer(
        str(path), local_files_only=True, return_tokenicer=True
    ).tokenizer
    assert type(tokenizer).__module__ == (
        f"gptqmodel_torch.tokenization.{expected_module}"
    )


def test_batch6_tokenizers_load_without_transformers(tmp_path):
    paths = {
        "canine": _write_canine_checkpoint(tmp_path / "canine"),
        "clvp": _write_clvp_checkpoint(tmp_path / "clvp"),
        "esm": _write_esm_checkpoint(tmp_path / "esm"),
        "esmc": _write_esmc_checkpoint(tmp_path / "esmc"),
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

from gptqmodel.utils.hf import load_hf_tokenizer
from gptqmodel_torch.tokenization import _tokenizer_classes

expected = {
    "CanineTokenizer": "legacy_canine",
    "ClvpTokenizer": "legacy_clvp",
    "EsmTokenizer": "legacy_esm",
    "EsmcTokenizer": "legacy_esmc",
}
for name, module in expected.items():
    resolved = _tokenizer_classes.tokenizer_class_from_name(name)
    assert resolved is not None
    assert resolved.__module__ == f"gptqmodel_torch.tokenization.{module}"
    assert _tokenizer_classes.tokenizer_class_from_name(name + "Fast") is resolved

paths = dict(zip(("canine", "clvp", "esm", "esmc"), sys.argv[1:]))
tokenizers = {
    name: load_hf_tokenizer(
        path, local_files_only=True, return_tokenicer=True
    ).tokenizer
    for name, path in paths.items()
}
assert tokenizers["canine"]("Hi")["input_ids"] == [57344, 72, 105, 57345]
assert tokenizers["clvp"].tokenize("Hello") == ["hello"]
assert tokenizers["esm"].tokenize("ACD A") == ["ACD", "A"]
assert tokenizers["esmc"]("ACD")["input_ids"] == [0, 5, 23, 13, 2]
assert "transformers" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *(str(path) for path in paths.values())],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

