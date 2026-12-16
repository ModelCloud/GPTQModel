# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The attention registry is package-owned; it never resolves through Transformers."""

import pytest

from gptqmodel.models.ports.runtime import ALL_ATTENTION_FUNCTIONS
from gptqmodel.models.ports.runtime import attention as runtime_attention


@pytest.mark.parametrize(
    "name",
    ["flash_attention_4", "flash_attention_3", "flash_attention_2", "flex_attention", "sdpa", "paged|eager"],
)
def test_registered_backends_are_package_functions(name):
    sentinel = object()
    resolved = ALL_ATTENTION_FUNCTIONS.get_interface(name, sentinel)
    assert resolved is not sentinel
    assert resolved.__module__.startswith("gptqmodel.models.ports.runtime.")


def test_unknown_backend_falls_back_to_the_caller_default():
    sentinel = object()
    assert ALL_ATTENTION_FUNCTIONS.get_interface("not_a_backend", sentinel) is sentinel
    assert ALL_ATTENTION_FUNCTIONS.get_interface("eager", sentinel) is sentinel
    assert ALL_ATTENTION_FUNCTIONS.get_interface(None, sentinel) is sentinel


def test_paged_prefix_resolves_to_the_unprefixed_backend():
    sentinel = object()
    assert ALL_ATTENTION_FUNCTIONS.get_interface("paged|sdpa", sentinel) is ALL_ATTENTION_FUNCTIONS["sdpa"]


def test_runtime_bridge_has_no_attention_resolver():
    from gptqmodel.models.ports.runtime import checkpoint_io

    assert not hasattr(checkpoint_io, "get_framework_attention_interface")


def test_runtime_attention_module_has_no_framework_import():
    """The attention registry is package-owned; only optional kernels import framework code."""
    import ast
    from pathlib import Path


    tree = ast.parse(Path(runtime_attention.__file__).read_text())
    module_level = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert not [
        node for node in module_level
        if (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers"))
        or (isinstance(node, ast.Import) and any(alias.name.startswith("transformers") for alias in node.names))
    ]


def test_flex_attention_module_has_no_framework_import():
    import ast
    from pathlib import Path

    path = Path("gptqmodel/models/ports/runtime/flex_attention.py")
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers"):
            raise AssertionError(f"{path} imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("transformers"):
                    raise AssertionError(f"{path} imports {alias.name}")


def test_flash_attention_module_has_no_framework_import():
    import ast
    from pathlib import Path

    path = Path("gptqmodel/models/ports/runtime/flash_attention.py")
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers"):
            raise AssertionError(f"{path} imports {node.module}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("transformers"):
                    raise AssertionError(f"{path} imports {alias.name}")
