# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The tokenization package imports framework primitives only through its seam."""

import ast
import json
from pathlib import Path

import pytest

from gptqmodel_torch.tokenization import _framework


def test_framework_seam_preserves_framework_identities():
    from transformers.tokenization_utils_tokenizers import TokenizersBackend as FrameworkTokenizersBackend

    from gptqmodel.models.ports.runtime import PreTrainedTokenizerBase as PackagePreTrainedTokenizerBase
    from gptqmodel.models.ports.runtime import PythonBackend as PackagePythonBackend
    from gptqmodel.models.ports.runtime import TokenizersBackend
    from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

    assert _framework.PreTrainedTokenizerBase is PackagePreTrainedTokenizerBase
    assert _framework.PythonBackend is PackagePythonBackend
    assert issubclass(_framework.PythonBackend, _framework.PreTrainedTokenizerBase)
    assert _framework.TokenizersBackend is TokenizersBackend
    assert _framework.TokenizersBackend is not FrameworkTokenizersBackend
    assert not hasattr(_framework, "FrameworkPreTrainedTokenizerBase")
    assert tokenizer_class_from_name("PreTrainedTokenizerFast") is TokenizersBackend
    assert tokenizer_class_from_name("TokenizersBackend") is TokenizersBackend
    assert tokenizer_class_from_name("BloomTokenizer") is TokenizersBackend
    assert tokenizer_class_from_name("MissingTokenizer") is None


def test_framework_seam_routes_auto_classes_through_package():
    from transformers import AutoTokenizer as FrameworkAutoTokenizer

    from gptqmodel.models.ports.native.auto import AutoConfig as PackageAutoConfig

    assert _framework.AutoTokenizer is not FrameworkAutoTokenizer
    assert _framework.AutoConfig is PackageAutoConfig


def test_tokenizer_register_for_auto_class_validates_package_auto_classes():
    from gptqmodel_torch.runtime.tokenization import PreTrainedTokenizerBase

    class Registered(PreTrainedTokenizerBase):
        pass

    Registered.register_for_auto_class()
    assert Registered._auto_class == "AutoTokenizer"
    Registered.register_for_auto_class("AutoConfig")
    assert Registered._auto_class == "AutoConfig"
    with pytest.raises(ValueError, match="not a valid auto class"):
        Registered.register_for_auto_class("NotAnAutoClass")


def test_framework_seam_routes_converters_through_package():
    from gptqmodel.models.ports.runtime import tokenization_converters

    assert _framework.SLOW_TO_FAST_CONVERTERS is tokenization_converters.SLOW_TO_FAST_CONVERTERS
    assert _framework.SentencePieceExtractor is tokenization_converters.SentencePieceExtractor
    assert _framework.SpmConverter is tokenization_converters.SpmConverter
    assert _framework.TikTokenConverter is tokenization_converters.TikTokenConverter
    assert not hasattr(_framework, "FrameworkPreTrainedTokenizerBase")


def test_owned_tokenizer_registry_is_package_only():
    from gptqmodel_torch.tokenization._tokenizer_classes import (
        TOKENIZER_MAPPING_NAMES,
        package_tokenizer_class_from_name,
        tokenizer_class_from_name,
    )

    # The standalone registry includes independent ports and excludes
    # mistral_large4, which has no package tokenizer mapping.
    assert "mistral_large4" not in TOKENIZER_MAPPING_NAMES
    assert TOKENIZER_MAPPING_NAMES["step3p7"] == "TokenizersBackend"
    assert TOKENIZER_MAPPING_NAMES["plamo3"] == "Plamo3Tokenizer"
    assert TOKENIZER_MAPPING_NAMES["iquestloopcoder"] == "TokenizersBackend"
    for name in set(TOKENIZER_MAPPING_NAMES.values()) - {None}:
        assert package_tokenizer_class_from_name(name) is not None, name
    for name in (
        "LlamaTokenizer",
        "LlamaTokenizerFast",
        "PreTrainedTokenizer",
        "MistralCommonBackend",
        "MissingTokenizer",
        "FNetTokenizer",
    ):
        package_class = package_tokenizer_class_from_name(name)
        resolved = tokenizer_class_from_name(name)
        if package_class is None:
            assert resolved is None, name
        else:
            assert resolved is package_class, name


def _write_tokenizer_checkpoint(path, model_type, tokenizer_class, *, vocab_file=False):
    from tokenizers import Tokenizer, models, pre_tokenizers

    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    config = {"tokenizer_class": tokenizer_class}
    if vocab_file:
        config.update({"unk_token": "[UNK]", "pad_token": "[PAD]"})
        (path / "vocab.txt").write_text(
            "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]),
            encoding="utf-8",
        )
    else:
        config["pad_token"] = "<pad>"
        vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "[UNK]": 3, "a": 4, "b": 5, "Ġa": 6, "Ġb": 7}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def test_package_auto_tokenizer_loads_package_owned_class(tmp_path, monkeypatch):
    import transformers

    def fail(*args, **kwargs):
        raise AssertionError("framework AutoTokenizer should not be used")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(fail))
    path = _write_tokenizer_checkpoint(tmp_path / "qwen2", "qwen2", "Qwen2Tokenizer")
    tokenizer = _framework.AutoTokenizer.load(str(path))
    assert type(tokenizer).__module__.startswith("gptqmodel.models.ports.")
    assert tokenizer("a b")["input_ids"] == [4, 5]


def test_package_auto_tokenizer_rejects_unported_class_and_options(tmp_path):
    path = _write_tokenizer_checkpoint(tmp_path / "unported", "bert", "UnportedTokenizer")
    with pytest.raises(ValueError, match="not package-owned") as excinfo:
        _framework.AutoTokenizer.load(str(path))
    message = str(excinfo.value)
    assert "UnportedTokenizer" in message
    assert "trust_remote_code" in message
    assert "get_class_from_dynamic_module" in message

    qwen = _write_tokenizer_checkpoint(tmp_path / "qwen2", "qwen2", "Qwen2Tokenizer")
    with pytest.raises(ValueError, match="tokenizer_type"):
        _framework.AutoTokenizer.load(str(qwen), tokenizer_type="bert")
    with pytest.raises(ValueError, match="mistral_format"):
        _framework.AutoTokenizer.load(str(qwen), mistral_format="tekken")
    with pytest.raises(ValueError, match="positional initializer arguments"):
        _framework.AutoTokenizer.load(str(qwen), "positional")


def test_tokenization_package_imports_transformers_only_through_the_seam():
    root = Path("gptqmodel_torch/tokenization")
    offenders = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "_framework.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "transformers" or alias.name.startswith("transformers."):
                        offenders.append(f"{path}:{node.lineno}")
            elif (
                isinstance(node, ast.ImportFrom)
                and node.level == 0
                and node.module
                and (node.module == "transformers" or node.module.startswith("transformers."))
            ):
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


def test_native_asset_provider_skips_non_backend_tokenizers():
    from transformers.tokenization_python import PythonBackend

    from gptqmodel_torch.tokenization import _hf_assets

    assert _hf_assets._native_provider(PythonBackend) is PythonBackend
    wrapped = _hf_assets._native_provider(_framework.TokenizersBackend)
    assert wrapped is not _framework.TokenizersBackend
    assert wrapped._convert_from_sentencepiece.__func__ is _hf_assets._sentencepiece


def test_native_asset_provider_reads_framework_checkpoint(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from transformers.tokenization_utils_tokenizers import (
        TokenizersBackend as FrameworkTokenizersBackend,
    )

    from gptqmodel_torch.tokenization import _hf_assets

    assert _hf_assets._native_provider(FrameworkTokenizersBackend) is FrameworkTokenizersBackend
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"<pad>": 0, "<s>": 1, "</s>": 2, "hello": 3}, unk_token="<pad>")
        ),
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tokenizer.save_pretrained(tmp_path)
    from gptqmodel.models.ports.runtime import TokenizersBackend

    loaded = _hf_assets.load_provider(TokenizersBackend, str(tmp_path))
    assert loaded("hello", add_special_tokens=False)["input_ids"] == [3]
