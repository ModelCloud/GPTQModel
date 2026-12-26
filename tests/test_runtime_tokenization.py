# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned tokenization aliases and seams match the framework behavior."""

import ast
from pathlib import Path

import numpy as np
import pytest
import tokenizers
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    tokenization_python,
    tokenization_utils_base,
    tokenization_utils_tokenizers,
)

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import tokenization_base, tokenization_tokenizers


@pytest.fixture(scope="module", autouse=True)
def enable_tokenizer_interop():
    import transformers

    from gptqmodel import hf_compat

    hf_compat.enable(transformers)


def test_tokenization_aliases_match_the_framework():
    assert runtime.TextInput is tokenization_utils_base.TextInput
    assert runtime.PreTokenizedInput == tokenization_utils_base.PreTokenizedInput
    assert runtime.TextInputPair == tokenization_utils_base.TextInputPair
    assert runtime.PreTokenizedInputPair == tokenization_utils_base.PreTokenizedInputPair
    assert runtime.EncodedInput == tokenization_utils_base.EncodedInput
    assert runtime.EncodedInputPair == tokenization_utils_base.EncodedInputPair
    assert runtime.TOKENIZER_CONFIG_FILE == tokenization_utils_base.TOKENIZER_CONFIG_FILE == "tokenizer_config.json"


def test_tokenization_seams_preserve_framework_identity():
    assert runtime.AddedToken is tokenizers.AddedToken
    assert runtime.AddedToken is tokenization_utils_base.AddedToken
    assert runtime.PreTrainedTokenizerBase is tokenization_base.PreTrainedTokenizerBase
    assert runtime.PreTrainedTokenizerBase is not tokenization_utils_base.PreTrainedTokenizerBase
    assert issubclass(tokenization_utils_base.PreTrainedTokenizerBase, runtime.PreTrainedTokenizerBase)
    assert runtime.TokenizersBackend is not tokenization_utils_tokenizers.TokenizersBackend
    assert issubclass(runtime.TokenizersBackend, tokenization_base.PreTrainedTokenizerBase)
    assert issubclass(runtime.TokenizersBackend, tokenization_utils_base.PreTrainedTokenizerBase)
    assert issubclass(tokenization_utils_tokenizers.TokenizersBackend, runtime.TokenizersBackend)
    assert runtime.PreTrainedTokenizerFast is runtime.TokenizersBackend
    assert issubclass(runtime.TokenizersBackend, tokenization_tokenizers.TokenizersBackend)
    assert runtime.TokenizersBackend is not tokenization_tokenizers.TokenizersBackend
    assert runtime.PythonBackend is not tokenization_python.PythonBackend
    assert runtime.PreTrainedTokenizer is runtime.PythonBackend
    assert runtime.PythonBackend.__module__ == "gptqmodel_torch.runtime.tokenization_python"
    assert issubclass(runtime.PythonBackend, runtime.PreTrainedTokenizerBase)
    assert issubclass(tokenization_python.PythonBackend, runtime.PythonBackend)
    assert not issubclass(tokenization_utils_tokenizers.TokenizersBackend, runtime.PythonBackend)


def test_owned_python_backend_recognizes_framework_slow_tokenizers():
    class FrameworkSlowTokenizer(tokenization_python.PythonBackend):
        def get_vocab(self):
            return {}

        def _tokenize(self, text):
            return [text]

        def _convert_token_to_id(self, token):
            return 0

        def _convert_id_to_token(self, index):
            return "<unk>"

    class PackageSlowTokenizer(runtime.PythonBackend):
        def get_vocab(self):
            return {}

        def _tokenize(self, text):
            return [text]

        def _convert_token_to_id(self, token):
            return 0

        def _convert_id_to_token(self, index):
            return "<unk>"

    framework = FrameworkSlowTokenizer()
    package = PackageSlowTokenizer()
    assert isinstance(framework, runtime.PythonBackend)
    assert isinstance(framework, runtime.PreTrainedTokenizerBase)
    assert isinstance(package, runtime.PythonBackend)
    assert isinstance(package, runtime.PreTrainedTokenizerBase)
    assert not isinstance(framework, PackageSlowTokenizer)
    assert not issubclass(type(framework), PackageSlowTokenizer)


def test_owned_python_backend_does_not_import_transformers():
    path = Path("gptqmodel/models/ports/runtime/tokenization_python.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("transformers"), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("transformers"), node.module


def _slow_tokenizer_class(base):
    class SlowTokenizer(base):
        def __init__(self, **kwargs):
            self._vocab = {"a": 0, "b": 1, "ab": 2, "<unk>": 3, "<s>": 4, "</s>": 5}
            super().__init__(unk_token="<unk>", bos_token="<s>", eos_token="</s>", **kwargs)

        @property
        def vocab_size(self):
            return len(self._vocab)

        def get_vocab(self):
            return dict(self._vocab)

        def _tokenize(self, text):
            return [char for char in text if char in self._vocab]

        def _convert_token_to_id(self, token):
            return self._vocab.get(token, 3)

        def _convert_id_to_token(self, index):
            return {value: key for key, value in self._vocab.items()}.get(index, "<unk>")

        def save_vocabulary(self, save_directory, filename_prefix=None):
            return ()

    return SlowTokenizer


def test_owned_python_backend_matches_framework_slow_tokenizer():
    ours = _slow_tokenizer_class(runtime.PythonBackend)()
    theirs = _slow_tokenizer_class(tokenization_python.PythonBackend)()

    for text in ("ab", "a<unk>b", "<s>ab</s>"):
        assert ours.tokenize(text) == theirs.tokenize(text)
        assert ours(text)["input_ids"] == theirs(text)["input_ids"]
        assert ours(text, add_special_tokens=False)["input_ids"] == theirs(text, add_special_tokens=False)[
            "input_ids"
        ]

    assert ours.add_tokens(["new"]) == theirs.add_tokens(["new"]) == 1
    assert ours.convert_tokens_to_ids("new") == theirs.convert_tokens_to_ids("new")
    assert ours.convert_ids_to_tokens([0, 1, 6]) == theirs.convert_ids_to_tokens([0, 1, 6])
    assert ours.decode([0, 1, 6]) == theirs.decode([0, 1, 6])
    assert ours.encode("ab", add_special_tokens=False) == theirs.encode("ab", add_special_tokens=False)
    assert len(ours) == len(theirs)


def test_ports_do_not_import_tokenization_classes_from_transformers():
    banned = {
        "transformers.tokenization_utils_base",
        "transformers.tokenization_utils_tokenizers",
        "transformers.tokenization_python",
        "transformers.tokenization_utils",
    }
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in banned:
                offenders.append(f"{path}:{node.lineno}:{node.module}")
            if isinstance(node, ast.ImportFrom) and node.module == "transformers":
                for alias in node.names:
                    if alias.name in {
                        "AddedToken",
                        "BatchEncoding",
                        "PreTrainedTokenizer",
                        "PreTrainedTokenizerBase",
                        "PreTrainedTokenizerFast",
                        "TokenizersBackend",
                    }:
                        offenders.append(f"{path}:{node.lineno}:{alias.name}")
    assert offenders == []


def test_tokenization_base_does_not_import_transformers():
    tree = ast.parse(Path(tokenization_base.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            raise AssertionError(f"tokenization_base imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("transformers"), alias.name


def test_tokenization_tokenizers_does_not_import_transformers():
    tree = ast.parse(Path(tokenization_tokenizers.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            raise AssertionError(f"tokenization_tokenizers imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("transformers"), alias.name


def test_tokenization_module_does_not_import_transformers():
    tree = ast.parse(Path("gptqmodel/models/ports/runtime/tokenization.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            raise AssertionError(f"runtime.tokenization imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("transformers"), alias.name


def test_package_fast_backend_passes_framework_tokenizer_checks():
    backend = Tokenizer(models.WordLevel({"hello": 1, "world": 2, "[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    ours = runtime.TokenizersBackend(tokenizer_object=backend, unk_token="[UNK]")
    theirs = tokenization_utils_tokenizers.TokenizersBackend(tokenizer_object=backend, unk_token="[UNK]")

    class CustomBackend(runtime.TokenizersBackend):
        pass

    assert isinstance(ours, tokenization_utils_base.PreTrainedTokenizerBase)
    assert ours.__class__ is type(ours)
    assert isinstance(ours, runtime.TokenizersBackend)
    assert isinstance(ours, runtime.PreTrainedTokenizerBase)
    assert isinstance(theirs, runtime.TokenizersBackend)
    assert isinstance(theirs, runtime.PreTrainedTokenizerBase)
    assert not isinstance(ours, CustomBackend)
    assert not isinstance(theirs, CustomBackend)
    assert not issubclass(runtime.PythonBackend, runtime.TokenizersBackend)


def test_owned_batch_encoding_and_prepend_scheme_are_package_owned():
    assert runtime.BatchEncoding is tokenization_base.BatchEncoding
    assert runtime.BatchEncoding is not tokenization_utils_base.BatchEncoding
    assert runtime._get_prepend_scheme is tokenization_base._get_prepend_scheme
    assert runtime._get_prepend_scheme is not tokenization_utils_base._get_prepend_scheme


@pytest.mark.parametrize(
    "data,tensor_type,prepend_batch_axis",
    [
        ({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}, None, False),
        ({"input_ids": [[1, 2], [3, 4]]}, "pt", False),
        ({"input_ids": [[1, 2], [3, 4]]}, "np", False),
        ({"input_ids": [1, 2]}, "pt", True),
        ({"input_ids": [[1, 2], [3, 4]], "labels": np.array([0, 1])}, None, False),
        ({"input_ids": []}, "pt", False),
        ({"input_ids": []}, "np", False),
    ],
)
def test_owned_batch_encoding_matches_framework_conversion(data, tensor_type, prepend_batch_axis):
    ours = runtime.BatchEncoding(dict(data), tensor_type=tensor_type, prepend_batch_axis=prepend_batch_axis)
    theirs = tokenization_utils_base.BatchEncoding(
        dict(data), tensor_type=tensor_type, prepend_batch_axis=prepend_batch_axis
    )
    assert list(ours.keys()) == list(theirs.keys())
    for key in ours:
        ours_value, theirs_value = ours[key], theirs[key]
        assert type(ours_value) is type(theirs_value)
        if isinstance(ours_value, torch.Tensor):
            assert torch.equal(ours_value, theirs_value)
        elif isinstance(ours_value, np.ndarray):
            assert np.array_equal(ours_value, theirs_value)
        else:
            assert ours_value == theirs_value


def test_owned_batch_encoding_rejects_ragged_inputs_like_framework():
    with pytest.raises(ValueError, match="Unable to create tensor"):
        runtime.BatchEncoding({"input_ids": [[1, 2], [3]]}, tensor_type="pt")
    with pytest.raises(ValueError, match="Unable to create tensor"):
        tokenization_utils_base.BatchEncoding({"input_ids": [[1, 2], [3]]}, tensor_type="pt")


def _fast_encoding():
    tokenizer = Tokenizer(models.WordLevel({"hello": 1, "world": 2, "[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer.encode("hello world")


def test_owned_batch_encoding_matches_framework_encoding_accessors():
    encoding = _fast_encoding()
    data = {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask}
    ours = runtime.BatchEncoding(dict(data), encoding=encoding)
    theirs = tokenization_utils_base.BatchEncoding(dict(data), encoding=encoding)
    assert ours.n_sequences == theirs.n_sequences == encoding.n_sequences
    assert ours.is_fast is theirs.is_fast is True
    assert ours.encodings == theirs.encodings == [encoding]
    assert ours.tokens() == theirs.tokens()
    assert ours.word_ids() == theirs.word_ids()
    assert ours.sequence_ids() == theirs.sequence_ids()
    assert ours[0] is encoding and theirs[0] is encoding
    assert ours[0:1] == theirs[0:1] == [encoding]
    assert ours.input_ids == theirs.input_ids == encoding.ids
    with pytest.raises(AttributeError):
        _ = ours.missing
    plain_ours = runtime.BatchEncoding({"input_ids": [1]})
    plain_theirs = tokenization_utils_base.BatchEncoding({"input_ids": [1]})
    with pytest.raises(KeyError):
        _ = plain_ours[object()]
    with pytest.raises(KeyError):
        _ = plain_theirs[object()]


def test_owned_batch_encoding_matches_framework_token_and_char_mapping():
    encoding = _fast_encoding()
    ours = runtime.BatchEncoding({"input_ids": encoding.ids}, encoding=[encoding])
    theirs = tokenization_utils_base.BatchEncoding({"input_ids": encoding.ids}, encoding=[encoding])
    for method in ("token_to_sequence", "token_to_word"):
        assert getattr(ours, method)(0) == getattr(theirs, method)(0)
    for method, args in (
        ("word_to_tokens", (0,)),
        ("token_to_chars", (0,)),
        ("word_to_chars", (0,)),
    ):
        ours_value, theirs_value = getattr(ours, method)(*args), getattr(theirs, method)(*args)
        assert (ours_value is None) is (theirs_value is None)
        if ours_value is not None:
            assert isinstance(ours_value, tuple)
            assert tuple(ours_value) == tuple(theirs_value)
            assert ours_value.start == theirs_value.start
            assert ours_value.end == theirs_value.end
    assert ours.char_to_token(0) == theirs.char_to_token(0)
    assert ours.char_to_word(0) == theirs.char_to_word(0)


def test_owned_batch_encoding_slow_tokenizer_errors_match_framework():
    ours = runtime.BatchEncoding({"input_ids": [1, 2]})
    theirs = tokenization_utils_base.BatchEncoding({"input_ids": [1, 2]})
    assert ours.is_fast is theirs.is_fast is False
    assert ours.encodings is None and theirs.encodings is None
    for method in ("tokens", "sequence_ids", "word_ids"):
        with pytest.raises(ValueError):
            getattr(ours, method)()
        with pytest.raises(ValueError):
            getattr(theirs, method)()
    for method in ("token_to_sequence", "token_to_word", "char_to_word"):
        with pytest.raises(ValueError):
            getattr(ours, method)(0)
        with pytest.raises(ValueError):
            getattr(theirs, method)(0)


def test_owned_batch_encoding_to_moves_tensors_and_keeps_other_values():
    ours = runtime.BatchEncoding({"input_ids": torch.tensor([1, 2]), "raw": [1, 2]})
    result = ours.to("cpu")
    assert result is ours
    assert torch.equal(ours["input_ids"], torch.tensor([1, 2]))
    assert ours["raw"] == [1, 2]


def test_owned_batch_encoded_state_round_trip():
    encoding = _fast_encoding()
    ours = runtime.BatchEncoding({"input_ids": [1, 2]}, encoding=[encoding])
    state = ours.__getstate__()
    restored = runtime.BatchEncoding.__new__(runtime.BatchEncoding)
    restored.__setstate__(state)
    assert restored.data == {"input_ids": [1, 2]}
    assert restored.encodings == [encoding]


class _NoLegacy:
    pass


@pytest.mark.parametrize(
    "add_prefix_space,tokenizer,expected",
    [
        (True, type("Legacy", (), {"legacy": True})(), "always"),
        (True, type("Modern", (), {"legacy": False})(), "first"),
        (False, type("Legacy", (), {"legacy": True})(), "never"),
        (False, _NoLegacy(), "never"),
        (True, _NoLegacy(), "always"),
    ],
)
def test_owned_get_prepend_scheme_matches_framework(add_prefix_space, tokenizer, expected):
    assert runtime._get_prepend_scheme(add_prefix_space, tokenizer) == expected
    assert runtime._get_prepend_scheme(add_prefix_space, tokenizer) == tokenization_utils_base._get_prepend_scheme(
        add_prefix_space, tokenizer
    )
