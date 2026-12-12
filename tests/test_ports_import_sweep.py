# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every modeling port must import on its own.

A shared-helper removal can leave a dangling ``from ... import`` in a port that
no focused suite happens to import. This sweep imports every module under
``gptqmodel/models/ports`` and reports the first failing module with its
original exception.
"""

from __future__ import annotations

import importlib
import pathlib

import pytest


PORTS = pathlib.Path(__file__).resolve().parents[1] / "gptqmodel" / "models" / "ports"


def _module_names():
    names = []
    for path in sorted(PORTS.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        relative = path.relative_to(PORTS.parents[1]).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts.pop()
        names.append(".".join(("gptqmodel", *parts)))
    return names


@pytest.mark.parametrize("name", _module_names())
def test_port_module_imports(name):
    importlib.import_module(name)
