# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package hub boundary used by the ports."""

import ast
from pathlib import Path

from gptqmodel.utils import hub as package_hub


HUB_HELPERS = ("cached_file", "cached_files", "extract_commit_hash", "resolve_revision")


def test_hub_module_does_not_import_transformers():
    tree = ast.parse(Path("gptqmodel/utils/hub.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            raise AssertionError(f"hub imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("transformers"):
                    raise AssertionError(f"hub imports {alias.name}")


def test_cached_file_resolves_a_local_directory(tmp_path):
    config = tmp_path / "tokenizer_config.json"
    config.write_text("{}", encoding="utf-8")
    assert package_hub.cached_file(str(tmp_path), "tokenizer_config.json") == str(config)


def test_cached_files_and_has_file_resolve_a_local_directory(tmp_path):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")
    assert package_hub.cached_files(str(tmp_path), ["config.json", "model.safetensors"]) == [
        str(config),
        str(weights),
    ]
    assert package_hub.has_file(str(tmp_path), "config.json")
    assert not package_hub.has_file(str(tmp_path), "missing.json")


def test_resolve_revision_returns_local_paths_unchanged(tmp_path):
    assert package_hub.resolve_revision(tmp_path, "main") == "main"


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
