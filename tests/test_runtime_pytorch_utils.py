# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned PyTorch utility seam preserves framework identity."""

import ast
from pathlib import Path

import transformers.pytorch_utils as framework

from gptqmodel.models.ports import runtime


def test_pytorch_utils_seam_preserves_framework_identity():
    assert runtime.Conv1D is framework.Conv1D
    assert runtime.id_tensor_storage is framework.id_tensor_storage


def test_package_does_not_import_pytorch_utils_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.pytorch_utils":
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
