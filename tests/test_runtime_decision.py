# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned decision seam preserves framework identity."""

import ast
from pathlib import Path

import transformers.decision as framework

from gptqmodel.models.ports import runtime


def test_decision_seam_preserves_framework_identity():
    for name in (
        "DECISION_PROMPT",
        "DecisionConfig",
        "DecisionMixin",
        "Question",
        "label_token_ids",
        "parse_questions",
        "prepare_inputs",
        "read_marks",
    ):
        assert getattr(runtime, name) is getattr(framework, name)


def test_modeling_code_does_not_import_transformers_decision():
    offenders = []
    for path in sorted(Path("gptqmodel").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers.decision"):
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
