# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The framework-class seam keeps framework lookups out of the ports."""

import ast
from pathlib import Path

import transformers

from gptqmodel.models.ports.runtime import framework


def test_resolve_framework_class_returns_infrastructure_classes():
    assert framework.resolve_framework_class("PreTrainedModel") is transformers.PreTrainedModel
    assert framework.resolve_framework_class("DynamicCache") is transformers.DynamicCache


def test_resolve_framework_class_rejects_model_families_and_unknown_names():
    assert framework.resolve_framework_class("LlamaForCausalLM") is None
    assert framework.resolve_framework_class("BertTokenizer") is None
    assert framework.resolve_framework_class("NotARealClass") is None


def test_framework_export_names_matches_the_lazy_export_table():
    expected = frozenset(getattr(transformers, "_class_to_module", {}))
    assert framework.framework_export_names() == expected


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
