# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Keep JUnit user properties serializable by pytest-xdist.

``record_property`` values travel between the worker and the controller through
execnet whenever the suite runs with ``pytest -n``. execnet only understands
exact builtin primitives, so a ``torch.__version__`` (``TorchVersion`` is a
``str`` subclass with extra state), a ``torch.dtype``, a ``pathlib.Path`` or an
enum member aborts the whole worker session with ``DumpError`` before any
result is reported. The AST guard below rejects those expressions unless they
are explicitly coerced to a builtin primitive, and a two-worker subprocess
smoke test exercises the coercion pattern end to end.
"""

import ast
import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


TESTS_DIR = Path(__file__).resolve().parent
RECORD_CALLS = frozenset({"record_property", "record_xml_attribute"})
COERCIONS = frozenset({"str", "int", "float", "bool", "repr"})
ENUM_ROOTS = frozenset({"DEVICE", "BACKEND", "FORMAT", "METHOD", "QUANT_METHOD"})
NON_PRIMITIVE_ATTRS = frozenset({"__version__", "dtype", "device"})
NUMERIC_ROOTS = frozenset({"torch", "np", "numpy", "mx"})
TENSOR_METHODS = frozenset({"numpy", "to_numpy", "cpu", "cuda", "to"})
SAFE_ATTR_CALLS = frozenset({"get_device_name", "item"})


def _root_name(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _is_coerced(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in COERCIONS
    )


def _unsafe_reason(node, tainted):
    """Return why ``node`` may not be execnet-serializable, else ``None``."""
    if node is None or _is_coerced(node) or isinstance(node, ast.JoinedStr):
        return None
    if isinstance(node, ast.Constant):
        return None
    if isinstance(node, ast.Name):
        return tainted.get(node.id)
    if isinstance(node, ast.Attribute):
        if node.attr == "__version__":
            return "version object"
        if node.attr in NON_PRIMITIVE_ATTRS:
            return f"{node.attr} object"
        root = _root_name(node)
        if root in NUMERIC_ROOTS:
            return f"{root}.{node.attr} constant"
        if root in ENUM_ROOTS and node.attr != "value":
            return f"enum member {root}.{node.attr}"
        return None
    if isinstance(node, ast.Subscript):
        return _unsafe_reason(node.value, tainted)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "Path":
            return "Path object"
        if isinstance(func, ast.Attribute):
            if func.attr in TENSOR_METHODS:
                return f"tensor-returning .{func.attr}()"
            root = _root_name(func)
            if root in NUMERIC_ROOTS and func.attr not in SAFE_ATTR_CALLS:
                return f"{root}.{func.attr}()"
        return None
    if isinstance(node, ast.Compare):
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return None
    if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.IfExp)):
        for child in ast.iter_child_nodes(node):
            reason = _unsafe_reason(child, tainted)
            if reason:
                return reason
        return None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for element in node.elts:
            reason = _unsafe_reason(element, tainted)
            if reason:
                return reason
        return None
    return None


def _walk_scope(scope):
    """Walk ``scope`` without descending into nested function definitions."""
    yield scope
    for child in ast.iter_child_nodes(scope):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        yield from _walk_scope(child)


def _target_names(target):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_names(element)
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)


def _scope_taint(scope):
    tainted = {}
    for node in _walk_scope(scope):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        elif isinstance(node, ast.NamedExpr):
            targets, value = [node.target], node.value
        else:
            continue
        reason = _unsafe_reason(value, tainted)
        if reason is None:
            continue
        for target in targets:
            for name in _target_names(target):
                tainted[name] = reason
    return tainted


def _record_calls(scope, path):
    tainted = _scope_taint(scope)
    for node in _walk_scope(scope):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Name) or func.id not in RECORD_CALLS:
            continue
        if len(node.args) >= 2:
            value = node.args[1]
        else:
            value = next(
                (keyword.value for keyword in node.keywords if keyword.arg in {"value", "val"}),
                None,
            )
        reason = _unsafe_reason(value, tainted)
        if reason:
            yield path, node.lineno, ast.unparse(value), reason


def _unsafe_record_calls(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    scopes = [tree]
    scopes.extend(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    for scope in scopes:
        yield from _record_calls(scope, path)


def test_every_recorded_property_is_execnet_safe():
    failures = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        failures.extend(_unsafe_record_calls(path))
    details = "\n".join(
        f"  {path.relative_to(TESTS_DIR.parent)}:{lineno}: {expression} ({reason})"
        for path, lineno, expression, reason in failures
    )
    assert not failures, (
        "record_property/record_xml_attribute values must be plain builtin "
        "primitives so `pytest -n` does not abort with DumpError; wrap them "
        f"with str(...)/int(...)/float(...)/bool(...):\n{details}"
    )


@pytest.mark.parametrize(
    ("expression", "unsafe"),
    [
        ("torch.__version__", True),
        ("torch.version.hip", True),
        ("torch.float16", True),
        ("torch.device('cpu')", True),
        ("Path('checkpoint')", True),
        ("DEVICE.CUDA", True),
        ("tensor.dtype", True),
        ("tensor.numpy()", True),
        ("family.value", False),
        ("torch.cuda.get_device_name(0)", False),
        ("str(torch.__version__)", False),
        ("float(np.max(values))", False),
        ("0", False),
        ('"cpu"', False),
        ("True", False),
    ],
)
def test_guard_classifies_expressions(expression, unsafe):
    node = ast.parse(expression, mode="eval").body
    reason = _unsafe_reason(node, {})
    assert (reason is not None) is unsafe, (expression, reason)


def test_guard_follows_local_assignments():
    tree = ast.parse(
        "def test_property(record_property):\n"
        "    version = torch.__version__\n"
        "    record_property('torch', version)\n"
    )
    failures = list(_record_calls(tree.body[0], Path("sample.py")))
    assert failures == [(Path("sample.py"), 3, "version", "version object")]


def test_coerced_properties_survive_two_xdist_workers(tmp_path):
    if importlib.util.find_spec("xdist") is None:
        pytest.skip("pytest-xdist is not installed")
    module = tmp_path / "test_record_property_smoke.py"
    module.write_text(
        textwrap.dedent(
            """
            import torch


            def test_recorded_values(record_property):
                record_property("torch", str(torch.__version__))
                record_property("dtype", str(torch.float16))
                record_property("count", 3)
                record_property("ratio", 0.5)
                record_property("flag", True)
            """
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(module),
            "-q",
            "-n",
            "2",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
        env={key: value for key, value in os.environ.items() if key != "PYTEST_ADDOPTS"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
