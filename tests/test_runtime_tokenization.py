# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned tokenization aliases and seams match the framework behavior."""

import ast
from pathlib import Path

import tokenizers
from transformers import (
    tokenization_python,
    tokenization_utils,
    tokenization_utils_base,
    tokenization_utils_tokenizers,
)

from gptqmodel.models.ports import runtime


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
    assert runtime.BatchEncoding is tokenization_utils_base.BatchEncoding
    assert runtime.PreTrainedTokenizerBase is tokenization_utils_base.PreTrainedTokenizerBase
    assert runtime._get_prepend_scheme is tokenization_utils_base._get_prepend_scheme
    assert runtime.TokenizersBackend is tokenization_utils_tokenizers.TokenizersBackend
    assert runtime.PreTrainedTokenizerFast is tokenization_utils_tokenizers.PreTrainedTokenizerFast
    assert runtime.PythonBackend is tokenization_python.PythonBackend
    assert runtime.PreTrainedTokenizer is tokenization_utils.PreTrainedTokenizer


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
