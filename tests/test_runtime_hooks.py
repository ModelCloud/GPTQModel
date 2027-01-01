# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned module-hook helper and remaining port import guards."""

import ast
from pathlib import Path

from torch import nn

from gptqmodel.models.ports.runtime import force_module_hooks


class _Hook:
    def __init__(self, events):
        self.events = events

    def pre_forward(self, module, *args, **kwargs):
        self.events.append(("pre", module))

    def post_forward(self, module, output):
        self.events.append(("post", module, output))


class _Parent(nn.Module):
    def __init__(self, child, events):
        super().__init__()
        self.child = child
        self.events = events

    @force_module_hooks("child")
    def forward(self, value):
        self.events.append(("forward", value))
        return value * 2


def test_force_module_hooks_wraps_the_child_hook():
    child = nn.Linear(2, 2)
    events = []
    child._placement_hook = _Hook(events)
    parent = _Parent(child, events)

    assert parent(3) == 6
    assert events == [("pre", child), ("forward", 3), ("post", child, ())]


def test_force_module_hooks_ignores_children_without_hooks():
    child = nn.Linear(2, 2)
    events = []
    parent = _Parent(child, events)

    assert parent(4) == 8
    assert events == [("forward", 4)]


def test_ports_do_not_import_the_migrated_helpers_from_transformers():
    moved = {
        "force_accelerate_hooks",
        "is_deepspeed_zero3_enabled",
        "bytes_to_unicode",
    }
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            if not node.module.startswith("transformers"):
                continue
            for alias in node.names:
                if alias.name in moved:
                    offenders.append(f"{path}:{node.lineno} {alias.name}")
    assert offenders == []
