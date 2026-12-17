# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DPR, FSMT, and LED legacy tokenizers match framework behavior."""

import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import legacy
from gptqmodel_torch.tokenization._tokenizer_classes import (
    package_tokenizer_class_from_name,
    tokenizer_class_from_name,
)


REPO = Path(__file__).resolve().parents[1]

_LEGACY_CLASSES = (
    "DPRQuestionEncoderTokenizer",
    "FSMTTokenizer",
    "LEDTokenizer",
)

_PROVIDERS = (
    ("dpr", "DPRQuestionEncoderTokenizer", "legacy_dpr", "vocab.txt"),
    ("fsmt", "FSMTTokenizer", "legacy_fsmt", "vocab-src.json"),
    ("led", "LEDTokenizer", "legacy_led", "vocab.json"),
)

_DPR_VOCAB = (
    "[PAD]\n"
    "[UNK]\n"
    "[CLS]\n"
    "[SEP]\n"
    "[MASK]\n"
    "hello\n"
    "world\n"
    "the\n"
    "quick\n"
    "brown\n"
    "fox\n"
)

_LED_VOCAB = {
    "<s>": 0,
    "<pad>": 1,
    "</s>": 2,
    "<unk>": 3,
    "<mask>": 4,
    "a": 5,
    "b": 6,
    "ab": 7,
    "Ġ": 8,
    "Ġa": 9,
    "Ġb": 10,
    "Ġab": 11,
}
_LED_MERGES = "#version: 0.2\na b\nĠ a\nĠ b\nĠa b\n"

_FSMT_VOCAB = {
    "<unk>": 0,
    "<s>": 1,
    "</s>": 2,
    "<pad>": 3,
    "a</w>": 4,
    "b</w>": 5,
    "ab</w>": 6,
    "hello</w>": 7,
    "h</w>": 8,
    "e</w>": 9,
    "l</w>": 10,
    "o</w>": 11,
    "world</w>": 12,
}
_FSMT_MERGES = "a b</w>\nl l</w>\n"


def _write_base(path, *, model_type, tokenizer_class, extra_config=None):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": model_type}), encoding="utf-8"
    )
    config = {"tokenizer_class": tokenizer_class}
    if extra_config:
        config.update(extra_config)
    (path / "tokenizer_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )


def _write_dpr(path):
    _write_base(
        path, model_type="dpr", tokenizer_class="DPRQuestionEncoderTokenizer"
    )
    (path / "vocab.txt").write_text(_DPR_VOCAB, encoding="utf-8")
    return path


def _write_led(path):
    _write_base(path, model_type="led", tokenizer_class="LEDTokenizer")
    (path / "vocab.json").write_text(
        json.dumps(_LED_VOCAB), encoding="utf-8"
    )
    (path / "merges.txt").write_text(_LED_MERGES, encoding="utf-8")
    return path


def _write_fsmt(path):
    _write_base(
        path,
        model_type="fsmt",
        tokenizer_class="FSMTTokenizer",
        extra_config={"langs": ["en", "de"]},
    )
    (path / "vocab-src.json").write_text(
        json.dumps(_FSMT_VOCAB), encoding="utf-8"
    )
    (path / "vocab-tgt.json").write_text(
        json.dumps(_FSMT_VOCAB), encoding="utf-8"
    )
    (path / "merges.txt").write_text(_FSMT_MERGES, encoding="utf-8")
    return path


def _fake_sacremoses(monkeypatch):
    fake = types.ModuleType("sacremoses")

    class MosesPunctNormalizer:
        def __init__(self, lang=None, **kwargs):
            self.lang = lang

        def normalize(self, text):
            return text

    class MosesTokenizer:
        def __init__(self, lang=None, **kwargs):
            self.lang = lang

        def tokenize(self, text, return_str=False, escape=False, **kwargs):
            return text.split()

    class MosesDetokenizer:
        def __init__(self, lang=None, **kwargs):
            self.lang = lang

        def detokenize(self, tokens):
            return " ".join(tokens)

    fake.MosesPunctNormalizer = MosesPunctNormalizer
    fake.MosesTokenizer = MosesTokenizer
    fake.MosesDetokenizer = MosesDetokenizer
    monkeypatch.setitem(sys.modules, "sacremoses", fake)
    return fake


def _assert_parity(package, framework, texts, *, type_name=True):
    if type_name:
        assert type(package).__name__ == type(framework).__name__
    for text in texts:
        assert package.tokenize(text) == framework.tokenize(text)
        assert package.encode(text) == framework.encode(text)
        assert package(text)["input_ids"] == framework(text)["input_ids"]
        assert package.decode(package.encode(text)) == framework.decode(
            framework.encode(text)
        )
        assert package(text, text_pair="hello")["input_ids"] == framework(
            text, text_pair="hello"
        )["input_ids"]
    assert package.get_vocab() == framework.get_vocab()
    assert package.all_special_tokens == framework.all_special_tokens


@pytest.mark.parametrize("name", _LEGACY_CLASSES)
def test_legacy_tokenizer_class_resolution_prefers_package(name, monkeypatch):
    from gptqmodel.models.ports.native.auto import _tokenizer_by_name
    from gptqmodel_torch.tokenization import _tokenizer_classes

    expected = legacy.legacy_tokenizer_class(name)
    assert expected is not None
    assert expected.__module__.startswith("gptqmodel_torch.tokenization.legacy_")
    assert package_tokenizer_class_from_name(name) is expected
    assert tokenizer_class_from_name(name) is expected
    assert _tokenizer_by_name(name) is expected

    def fail(_name):
        raise AssertionError(f"framework lookup used for package-owned class {name}")

    monkeypatch.setattr(_tokenizer_classes, "_framework_tokenizer_class", fail)
    assert tokenizer_class_from_name(name) is expected


@pytest.mark.parametrize(
    ("name", "base"),
    (
        ("DPRQuestionEncoderTokenizerFast", "DPRQuestionEncoderTokenizer"),
        ("LEDTokenizerFast", "LEDTokenizer"),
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
def test_legacy_provider_registry_maps_model_types(
    model_type, class_name, module_name, asset
):
    assert legacy._PROVIDERS[model_type] == (module_name, class_name, asset)
    assert legacy._BY_CLASS[class_name] == (module_name, class_name, asset)


def test_serialized_tokenizer_support():
    assert "legacy_dpr" in legacy._SERIALIZED_TOKENIZER_MODULES
    assert "legacy_led" in legacy._SERIALIZED_TOKENIZER_MODULES
    assert "legacy_fsmt" not in legacy._SERIALIZED_TOKENIZER_MODULES


def test_unported_tokenizer_keeps_framework_fallback(monkeypatch):
    from gptqmodel_torch.tokenization import _tokenizer_classes

    class FrameworkTokenizer:
        pass

    monkeypatch.setattr(
        _tokenizer_classes,
        "_framework_tokenizer_class",
        lambda name: FrameworkTokenizer if name == "UnportedTokenizer" else None,
    )
    assert package_tokenizer_class_from_name("UnportedTokenizer") is None
    assert tokenizer_class_from_name("UnportedTokenizer") is FrameworkTokenizer


def test_dpr_question_encoder_matches_framework_and_round_trips(tmp_path):
    import transformers

    path = _write_dpr(tmp_path / "dpr")
    framework = transformers.DPRQuestionEncoderTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_dpr"
    _assert_parity(
        package,
        framework,
        ("hello world", "HELLO WORLD", "the quick brown fox", "unaffordable"),
    )
    assert package.do_lower_case is False
    assert framework.do_lower_case is False
    assert package("hello", "world")["input_ids"] == framework(
        "hello", "world"
    )["input_ids"]
    assert package.get_special_tokens_mask(
        [2, 5, 3], already_has_special_tokens=True
    ) == (
        framework.get_special_tokens_mask(
            [2, 5, 3], already_has_special_tokens=True
        )
    )

    (path / "tokenizer_config.json").unlink()
    assert type(legacy.load_legacy_tokenizer(str(path))) is type(package)

    saved = tmp_path / "dpr_saved"
    framework.save_pretrained(str(saved))
    assert (saved / "tokenizer.json").exists()
    serialized = legacy.load_legacy_tokenizer(str(saved))
    assert type(serialized) is type(package)
    _assert_parity(
        serialized,
        transformers.DPRQuestionEncoderTokenizer.from_pretrained(str(saved)),
        ("hello world", "HELLO WORLD"),
    )


def test_led_matches_framework_and_round_trips(tmp_path):
    import transformers

    from gptqmodel.models.ports.native.roberta.tokenization_roberta import (
        RobertaTokenizer,
    )

    path = _write_led(tmp_path / "led")
    framework = transformers.LEDTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package).__module__ == "gptqmodel_torch.tokenization.legacy_led"
    assert type(package).__name__ == "LEDTokenizer"
    assert issubclass(type(package), RobertaTokenizer)
    _assert_parity(
        package,
        framework,
        ("ab a", "a b", "hello", ""),
        type_name=False,
    )
    assert package("a", "b")["input_ids"] == framework("a", "b")["input_ids"]

    saved = tmp_path / "led_saved"
    framework.save_pretrained(str(saved))
    config_path = saved / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["tokenizer_class"] = "LEDTokenizer"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    serialized = legacy.load_legacy_tokenizer(str(saved))
    assert type(serialized) is type(package)
    _assert_parity(
        serialized,
        transformers.LEDTokenizer.from_pretrained(str(saved)),
        ("ab a", "a b"),
        type_name=False,
    )


def test_fsmt_matches_framework_and_round_trips(tmp_path, monkeypatch):
    import transformers

    from gptqmodel_torch.tokenization.legacy_fsmt import FSMTTokenizer

    _fake_sacremoses(monkeypatch)
    path = _write_fsmt(tmp_path / "fsmt")
    framework = transformers.FSMTTokenizer.from_pretrained(str(path))
    package = legacy.load_legacy_tokenizer(str(path))

    assert type(package) is FSMTTokenizer
    _assert_parity(
        package,
        framework,
        ("ab a", "hello world", "AB", ""),
    )
    assert package.get_special_tokens_mask([1, 2]) == (
        framework.get_special_tokens_mask([1, 2])
    )
    assert package.get_special_tokens_mask([4], [5]) == (
        framework.get_special_tokens_mask([4], [5])
    )
    assert package.build_inputs_with_special_tokens([4, 5]) == (
        framework.build_inputs_with_special_tokens([4, 5])
    )
    assert package.build_inputs_with_special_tokens([4], [5]) == (
        framework.build_inputs_with_special_tokens([4], [5])
    )
    assert package("ab", "a")["input_ids"] == framework("ab", "a")["input_ids"]

    saved = tmp_path / "fsmt_saved"
    package.save_pretrained(str(saved))
    assert not (saved / "tokenizer.json").exists()
    reloaded = legacy.load_legacy_tokenizer(str(saved))
    assert type(reloaded) is FSMTTokenizer
    _assert_parity(reloaded, framework, ("ab a", "hello world"))


def test_fsmt_helpers_match_framework():
    from transformers.models.fsmt.tokenization_fsmt import (
        remove_non_printing_char as framework_remove,
    )
    from transformers.models.fsmt.tokenization_fsmt import (
        replace_unicode_punct as framework_replace,
    )

    from gptqmodel_torch.tokenization import legacy_fsmt

    text = "。  ，、”：“∶：？《》）！ （；１」「０３２５６９７８４． ～’…━〈〉【】％\x00"
    assert legacy_fsmt.replace_unicode_punct(text) == framework_replace(text)
    assert legacy_fsmt.remove_non_printing_char(text) == framework_remove(text)


def test_fsmt_requires_sacremoses(tmp_path, monkeypatch):
    from gptqmodel_torch.tokenization.legacy_fsmt import FSMTTokenizer

    path = _write_fsmt(tmp_path / "fsmt")
    monkeypatch.setitem(sys.modules, "sacremoses", None)
    with pytest.raises(ImportError, match="sacremoses"):
        FSMTTokenizer.from_pretrained(str(path))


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


def test_batch12_tokenizers_load_without_transformers(tmp_path):
    checkpoints = {
        "dpr": str(_write_dpr(tmp_path / "dpr")),
        "led": str(_write_led(tmp_path / "led")),
        "fsmt": str(_write_fsmt(tmp_path / "fsmt")),
    }
    program = """
        import importlib.abc
        import json
        import sys
        import types

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        fake = types.ModuleType("sacremoses")

        class MosesPunctNormalizer:
            def __init__(self, lang=None, **kwargs):
                self.lang = lang

            def normalize(self, text):
                return text

        class MosesTokenizer:
            def __init__(self, lang=None, **kwargs):
                self.lang = lang

            def tokenize(self, text, return_str=False, escape=False, **kwargs):
                return text.split()

        class MosesDetokenizer:
            def __init__(self, lang=None, **kwargs):
                self.lang = lang

            def detokenize(self, tokens):
                return " ".join(tokens)

        fake.MosesPunctNormalizer = MosesPunctNormalizer
        fake.MosesTokenizer = MosesTokenizer
        fake.MosesDetokenizer = MosesDetokenizer
        sys.modules["sacremoses"] = fake

        from gptqmodel.models.ports.native.auto import NativeTokenizer, _tokenizer_by_name
        from gptqmodel.utils.hf import load_hf_tokenizer
        from gptqmodel_torch.tokenization import legacy
        from gptqmodel_torch.tokenization._tokenizer_classes import (
            package_tokenizer_class_from_name,
            tokenizer_class_from_name,
        )

        for name in (
            "DPRQuestionEncoderTokenizer",
            "FSMTTokenizer",
            "LEDTokenizer",
        ):
            cls = legacy.legacy_tokenizer_class(name)
            assert cls is not None
            assert package_tokenizer_class_from_name(name) is cls
            assert tokenizer_class_from_name(name) is cls
            assert _tokenizer_by_name(name) is cls
        assert tokenizer_class_from_name("UnportedTokenizer") is None

        paths = json.loads(sys.argv[1])
        expected = {
            "dpr": "DPRQuestionEncoderTokenizer",
            "led": "LEDTokenizer",
            "fsmt": "FSMTTokenizer",
        }
        for key, path in paths.items():
            for tokenizer in (
                NativeTokenizer.from_pretrained(path),
                load_hf_tokenizer(path, local_files_only=True),
            ):
                assert type(tokenizer).__name__ == expected[key], (
                    type(tokenizer),
                    expected[key],
                )
                assert tokenizer("hello world")["input_ids"]

        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("BATCH12_WITHOUT_TRANSFORMERS_OK")
    """
    result = _run_without_transformers(program, json.dumps(checkpoints))
    assert result.returncode == 0 and "BATCH12_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
