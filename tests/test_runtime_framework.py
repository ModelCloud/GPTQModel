# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The auto registry resolves infrastructure classes from package runtime seams."""

import ast
from pathlib import Path

from gptqmodel.models.ports.runtime import (
    DynamicCache,
    PreTrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    framework,
)


def test_resolve_framework_class_returns_runtime_infrastructure_classes():
    assert framework.resolve_framework_class("PreTrainedModel") is PreTrainedModel
    assert framework.resolve_framework_class("DynamicCache") is DynamicCache
    assert framework.resolve_framework_class("PreTrainedConfig") is PreTrainedConfig
    assert framework.resolve_framework_class("PreTrainedTokenizerBase") is PreTrainedTokenizerBase


def test_resolve_framework_class_rejects_model_families_and_unknown_names():
    assert framework.resolve_framework_class("LlamaForCausalLM") is None
    assert framework.resolve_framework_class("BertTokenizer") is None
    assert framework.resolve_framework_class("NotARealClass") is None
    # Non-class exports from runtime seams are not infrastructure classes.
    assert framework.resolve_framework_class("load_checkpoint") is None
    assert framework.resolve_framework_class(None) is None


def test_runtime_framework_seams_never_resolve_transformers_model_classes():
    runtime_classes = framework._runtime_classes()
    assert runtime_classes
    leaked = [
        (name, cls.__module__)
        for name, cls in runtime_classes.items()
        if cls.__module__.startswith("transformers.models.")
    ]
    assert leaked == []
    for name in framework._EXTRA_CLASSES:
        resolved = framework.resolve_framework_class(name)
        assert resolved is not None
        assert not resolved.__module__.startswith("transformers.models.")


def test_known_tokenizer_class_names_are_package_owned():
    names = framework.known_tokenizer_class_names()
    assert {"PreTrainedTokenizerFast", "TokenizersBackend", "LlamaTokenizer", "BertTokenizer"} <= names
    assert "EvilTokenizer" not in names


def test_known_tokenizer_class_names_match_framework_tokenization_exports():
    import transformers

    expected = frozenset(
        name
        for name, module in getattr(transformers, "_class_to_module", {}).items()
        if "tokeniz" in module
    )
    assert framework.known_tokenizer_class_names() == expected


def test_ports_do_not_import_transformers_outside_runtime():
    root = Path("gptqmodel/models/ports")
    offenders = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if relative.parts[0] == "runtime":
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
