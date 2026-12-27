# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Pin the in-repo package dependency graph.

``gptqmodel_torch`` is the leaf: it ships as the standalone ``gptqmodel-torch``
wheel and must never import ``gptqmodel`` or ``gptqmodel_nfx``.
``gptqmodel_nfx`` may import ``gptqmodel_torch`` but not ``gptqmodel``, and
``gptqmodel`` may import both. Anything two lower layers share lives in
``gptqmodel_torch`` (see ``gptqmodel_torch/mlx_bridge.py``), not in a copy.
"""

from __future__ import annotations

from pathlib import Path


_ROOT = Path(__file__).resolve().parent.parent

#: Package -> packages it must never import.
_FORBIDDEN = {
    "gptqmodel_torch": ("gptqmodel", "gptqmodel_nfx"),
    "gptqmodel_nfx": ("gptqmodel",),
}


def _imported_packages(path: Path) -> set[str]:
    """Return the in-repo package names a module imports."""

    found: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not (text.startswith("import ") or text.startswith("from ")):
            continue
        if text.startswith("from "):
            module = text[len("from ") :].split(" ", 1)[0]
        else:
            module = text[len("import ") :].split(" ", 1)[0]
        head = module.split(".", 1)[0]
        if head in {"gptqmodel", "gptqmodel_torch", "gptqmodel_nfx", "gptqmodel_ext"}:
            found.add(head)
    return found


def _violations(package: str) -> list[str]:
    forbidden = _FORBIDDEN[package]
    problems = []
    for path in (_ROOT / package).rglob("*.py"):
        for imported in sorted(_imported_packages(path) & set(forbidden)):
            problems.append(f"{path.relative_to(_ROOT)} imports {imported}")
    return problems


def test_leaf_packages_do_not_import_upward():
    for package in _FORBIDDEN:
        assert _violations(package) == [], (
            f"{package} must not import a higher layer: "
            + "; ".join(_violations(package))
        )


def test_nfx_mlx_bridge_is_shared_not_duplicated():
    """The conversion lives in the leaf; NFX re-exports it."""

    bridge = _ROOT / "gptqmodel_nfx" / "_mlx_bridge.py"
    source = bridge.read_text(encoding="utf-8")
    assert "gptqmodel_torch.mlx_bridge" in source
    # A second implementation would redefine the dtype table here.
    assert "_TORCH_TO_MLX = {" not in source
