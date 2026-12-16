# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The tokenization package imports framework primitives only through its seam."""

import ast
from pathlib import Path

from gptqmodel_torch.tokenization import _framework


def test_framework_seam_preserves_framework_identities():
    from transformers import AutoTokenizer, PreTrainedTokenizerBase
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    from gptqmodel.models.ports.runtime import PreTrainedTokenizerBase as PackagePreTrainedTokenizerBase
    from gptqmodel.models.ports.runtime import PythonBackend as PackagePythonBackend
    from gptqmodel_torch.tokenization._tokenizer_classes import tokenizer_class_from_name

    assert _framework.AutoTokenizer is AutoTokenizer
    assert _framework.PreTrainedTokenizerBase is PackagePreTrainedTokenizerBase
    assert _framework.FrameworkPreTrainedTokenizerBase is PreTrainedTokenizerBase
    assert _framework.PythonBackend is PackagePythonBackend
    assert issubclass(_framework.PythonBackend, _framework.PreTrainedTokenizerBase)
    assert _framework.TokenizersBackend is TokenizersBackend
    assert tokenizer_class_from_name("PreTrainedTokenizerFast") is TokenizersBackend
    assert tokenizer_class_from_name("MissingTokenizer") is None


def test_owned_tokenizer_registry_matches_framework():
    from transformers.models.auto.tokenization_auto import (
        TOKENIZER_MAPPING_NAMES as framework_names,
    )
    from transformers.models.auto.tokenization_auto import (
        tokenizer_class_from_name as framework_lookup,
    )

    from gptqmodel_torch.tokenization._tokenizer_classes import (
        TOKENIZER_MAPPING_NAMES,
        tokenizer_class_from_name,
    )

    assert TOKENIZER_MAPPING_NAMES == framework_names
    for name in (
        "LlamaTokenizer",
        "LlamaTokenizerFast",
        "PreTrainedTokenizerFast",
        "PreTrainedTokenizer",
        "BloomTokenizer",
        "TokenizersBackend",
        "MistralCommonBackend",
        "MissingTokenizer",
    ):
        assert tokenizer_class_from_name(name) is framework_lookup(name), name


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
