# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyPcre is the only regular-expression engine (AGENTS.md).

Every Python source in the repository, tests and tools included, must import
``pcre`` for patterns. Python's ``re`` module and the third-party ``regex``
package are not allowed, even as a fallback.
"""

import ast
from pathlib import Path

import pcre


REPO = Path(__file__).resolve().parents[1]
_SKIP_PARTS = {".git", "__pycache__", ".ruff_cache", ".venv", "build", "dist"}
_FORBIDDEN = {"re", "regex"}


def _python_files():
    for path in REPO.rglob("*.py"):
        if _SKIP_PARTS.intersection(path.parts):
            continue
        yield path


def _forbidden_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _FORBIDDEN:
                    yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in _FORBIDDEN:
            yield node.lineno, node.module


def test_no_stdlib_or_regex_imports():
    violations = [
        f"{path.relative_to(REPO)}:{lineno}: {name}"
        for path in _python_files()
        for lineno, name in _forbidden_imports(path)
    ]
    assert not violations, "Non-PyPcre regex imports:\n" + "\n".join(violations)


def test_pypcre_exposes_the_re_compatible_surface():
    pattern = pcre.compile(r"(?P<word>\w+)", pcre.IGNORECASE)
    match = pattern.search("hello")
    assert match is not None
    assert match.group("word") == "hello"
    assert pcre.sub(r"(\w+)", r"<\1>", "hi") == "<hi>"
    assert pcre.findall(r"\d+", "a1b22") == ["1", "22"]
