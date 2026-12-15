# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The tokenization package imports framework primitives only through its seam."""

import ast
from pathlib import Path

from gptqmodel_torch.tokenization import _framework


def test_framework_seam_preserves_framework_identities():
    from transformers import AutoTokenizer, PreTrainedTokenizerBase
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    assert _framework.AutoTokenizer is AutoTokenizer
    assert _framework.PreTrainedTokenizerBase is PreTrainedTokenizerBase
    assert _framework.TokenizersBackend is TokenizersBackend
    assert _framework.resolve_tokenizer_class("AutoTokenizer") is AutoTokenizer
    assert _framework.resolve_tokenizer_class("MissingTokenizer") is None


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
