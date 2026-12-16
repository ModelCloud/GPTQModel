# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Defusing consumes package-owned checkpoint mappings, never framework imports.

``model_registry.MODEL_CONFIG`` keeps framework model class paths as strings
for patch matching; those strings are data, not imports.
"""

import ast
from pathlib import Path


_ALLOWED_TRANSFORMERS_IMPORTS = {}


def _transformers_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "transformers" or alias.name.startswith("transformers."):
                    yield node.lineno, alias.name
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and (node.module == "transformers" or node.module.startswith("transformers."))
        ):
            yield node.lineno, node.module


def test_defusing_package_does_not_import_transformers():
    root = Path("gptqmodel_torch/defusing")
    offenders = []
    allowed = set()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        for lineno, module in _transformers_imports(path):
            key = (relative, module)
            if key in _ALLOWED_TRANSFORMERS_IMPORTS:
                allowed.add(key)
                continue
            offenders.append(f"{path}:{lineno} {module}")
    assert offenders == []
    stale = sorted(
        f"{path} {module}"
        for path, module in _ALLOWED_TRANSFORMERS_IMPORTS
        if (path, module) not in allowed
    )
    assert stale == [], f"Remove stale defusing import allowlist entries: {stale}"
