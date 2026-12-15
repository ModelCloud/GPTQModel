# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package hub boundary used by the ports."""

import ast
from pathlib import Path

from transformers.utils import hub as framework_hub

from gptqmodel.utils import hub as package_hub


HUB_HELPERS = ("cached_file", "cached_files", "extract_commit_hash", "resolve_revision")


def test_hub_helpers_re_export_the_framework_implementations():
    for name in HUB_HELPERS:
        assert getattr(package_hub, name) is getattr(framework_hub, name), name


def test_cached_file_resolves_a_local_directory(tmp_path):
    config = tmp_path / "tokenizer_config.json"
    config.write_text("{}", encoding="utf-8")
    assert package_hub.cached_file(str(tmp_path), "tokenizer_config.json") == str(config)


def test_extract_commit_hash_reads_a_snapshot_path():
    commit = "a" * 40
    resolved = f"/cache/models--org--name/snapshots/{commit}/config.json"
    assert package_hub.extract_commit_hash(resolved, None) == commit


def test_package_code_imports_hub_helpers_only_from_the_hub_module():
    offenders = []
    for base in (Path("gptqmodel/models/ports"), Path("gptqmodel/utils")):
        for path in sorted(base.rglob("*.py")):
            if path == Path("gptqmodel/utils/hub.py"):
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.module is None:
                    continue
                if not node.module.startswith("transformers.utils"):
                    continue
                for alias in node.names:
                    if alias.name in HUB_HELPERS:
                        offenders.append(f"{path}:{node.lineno} {alias.name}")
    assert offenders == []
