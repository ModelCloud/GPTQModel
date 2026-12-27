# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyPcre is the only regular-expression engine (AGENTS.md).

Every Python source in the repository, tests and tools included, must import
``pcre`` for patterns. Python's ``re`` module and the third-party ``regex``
package are not allowed, even as a fallback.
"""

import ast
import sys
from pathlib import Path

import pcre
import pytest


REPO = Path(__file__).resolve().parents[1]
_SKIP_PARTS = {".git", "__pycache__", ".ruff_cache", ".venv", "build", "dist"}
_FORBIDDEN = {"re", "regex"}
_DYNAMIC_IMPORTERS = {
    "__import__",
    "builtins.__import__",
    "importlib.__import__",
    "importlib.import_module",
}


def _python_files():
    for path in REPO.rglob("*.py"):
        if _SKIP_PARTS.intersection(path.relative_to(REPO).parts):
            continue
        yield path


def _root_module(name):
    return name.split(".", 1)[0]


def _resolve_name(node, aliases):
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        owner = _resolve_name(node.value, aliases)
        return f"{owner}.{node.attr}" if owner else None
    return None


def _forbidden_imports_from_tree(tree):
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _root_module(alias.name) in _FORBIDDEN:
                    yield node.lineno, alias.name
                if alias.name in {"builtins", "importlib"}:
                    aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level == 0 and _root_module(module) in _FORBIDDEN:
                yield node.lineno, module
            if node.level == 0:
                for alias in node.names:
                    imported = f"{module}.{alias.name}" if module else alias.name
                    if imported in {
                        "builtins.__import__",
                        "importlib.__import__",
                        "importlib.import_module",
                    }:
                        aliases[alias.asname or alias.name] = imported

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _resolve_name(node.func, aliases) not in _DYNAMIC_IMPORTERS:
            continue
        argument = node.args[0] if node.args else None
        if argument is None:
            argument = next((keyword.value for keyword in node.keywords if keyword.arg == "name"), None)
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            if _root_module(argument.value) in _FORBIDDEN:
                yield node.lineno, argument.value


def _forbidden_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    yield from _forbidden_imports_from_tree(tree)


def _has_utf8_bom(path):
    with path.open("rb") as source:
        return source.read(3) == b"\xef\xbb\xbf"


def test_guard_detects_forbidden_import_forms():
    sources = (
        "import re\n",
        "import re.compile\n",
        "from re import match\n",
        "import regex\n",
        "from regex import compile\n",
        "import importlib\nimportlib.import_module('re')\n",
        "from importlib import import_module as load\nload('regex')\n",
        "import builtins\nbuiltins.__import__('re')\n",
        "__import__('regex')\n",
    )
    for source in sources:
        tree = ast.parse(source)
        assert list(_forbidden_imports_from_tree(tree)), source

    allowed = (
        "import pcre\nimport resource\nfrom .re import local_name\n"
        "from pathlib import Path\npattern = 'import re'\n"
    )
    assert not list(_forbidden_imports_from_tree(ast.parse(allowed)))


def test_no_stdlib_or_regex_imports():
    violations = [
        f"{path.relative_to(REPO)}:{lineno}: {name}"
        for path in _python_files()
        for lineno, name in _forbidden_imports(path)
    ]
    assert not violations, "Non-PyPcre regex imports:\n" + "\n".join(violations)


def test_python_sources_have_no_utf8_bom():
    bom_files = [
        str(path.relative_to(REPO))
        for path in _python_files()
        if _has_utf8_bom(path)
    ]
    assert not bom_files, "UTF-8 BOM found in Python sources:\n" + "\n".join(bom_files)


def test_bom_check_reads_only_prefix(monkeypatch):
    class PrefixOnlyPath:
        def __init__(self, payload):
            self.payload = payload
            self.read_sizes = []

        def relative_to(self, _root):
            return Path("sample.py")

        def read_bytes(self):
            raise AssertionError("BOM scan must not read the entire file")

        def open(self, mode="r", *args, **kwargs):
            assert mode == "rb"
            path = self

            class Source:
                def __enter__(self):
                    return self

                def __exit__(self, *exc_info):
                    return False

                def read(self, size=-1):
                    path.read_sizes.append(size)
                    return path.payload[:size]

            return Source()

    module = sys.modules[__name__]
    clean = PrefixOnlyPath(b"x = 1\n")
    monkeypatch.setattr(module, "_python_files", lambda: [clean])
    test_python_sources_have_no_utf8_bom()
    assert clean.read_sizes == [3]

    with_bom = PrefixOnlyPath(b"\xef\xbb\xbfx = 1\n")
    monkeypatch.setattr(module, "_python_files", lambda: [with_bom])
    with pytest.raises(AssertionError, match="UTF-8 BOM found"):
        test_python_sources_have_no_utf8_bom()
    assert with_bom.read_sizes == [3]


def test_pypcre_exposes_the_re_compatible_surface():
    pattern = pcre.compile(r"(?P<word>\w+)", pcre.IGNORECASE)
    match = pattern.search("hello")
    assert match is not None
    assert match.group("word") == "hello"
    assert pcre.sub(r"(\w+)", r"<\1>", "hi") == "<hi>"
    assert pcre.findall(r"\d+", "a1b22") == ["1", "22"]
