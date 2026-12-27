# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The ports take ``Unpack`` from the runtime package, not the framework."""

import ast
import typing
from pathlib import Path

from gptqmodel.models.ports.runtime import Unpack


def test_unpack_is_typing_unpack():
    assert Unpack is typing.Unpack


def test_no_modeling_module_imports_unpack_from_the_framework():
    """Every port takes ``Unpack`` from the package."""

    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.processing_utils":
                for alias in node.names:
                    if alias.name == "Unpack":
                        offenders.append(f"{path}:{node.lineno}")
    assert not offenders, offenders


def test_unpack_is_usable_as_a_typing_construct():
    class _Kwargs(typing.TypedDict, total=False):
        hidden: int

    def forward(**kwargs: Unpack[_Kwargs]) -> dict:
        return kwargs

    assert forward(hidden=1) == {"hidden": 1}
