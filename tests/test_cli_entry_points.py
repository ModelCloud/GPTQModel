# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Smoke-check the shipped ``optimize/`` and ``scripts/`` entry points.

Those files are user-facing command-line tools, but the package test suite does
not import most of them.  A rename or signature change in ``gptqmodel`` can
therefore break them silently.  For every module under ``optimize/`` and
``scripts/`` this file:

* resolves every ``gptqmodel`` import statically against the live package,
* checks every keyword passed to a resolved ``gptqmodel`` callable against its
  :func:`inspect.signature`,
* imports the module (CPU only; no model download or GPU work), and
* calls a module-level ``parse_args``-style helper with ``--help``.

The tests never execute a benchmark or a quantization workload.
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.util
import inspect
import signal
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

import pcre
import pytest


_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLI_DIRS = ("optimize", "scripts")
_IMPORT_TIMEOUT_SECONDS = 20

# Files that are helpers rather than entry points but are still imported by the
# tools, so they get the same API checks.
_SUPPORT_MODULES = {
    "optimize/_common.py",
    "scripts/marlin_scratch_fixture.py",
}

# ``scripts/benchmark_paro_pair_cache_real_workload.py`` benchmarks a
# per-config pair-schedule cache that the package no longer provides: the
# ``_build_random_rotation_buffers_cached_cpu`` /
# ``_clear_random_rotation_buffers_cache`` / ``_warm_random_rotation_buffers_cache``
# helpers are gone, and only the group-size-keyed
# ``_round_robin_pair_template`` cache remains.  That is a lost capability, not
# a rename, so the script needs a rewrite rather than a mechanical update.
_KNOWN_BROKEN = {
    "scripts/benchmark_paro_pair_cache_real_workload.py": (
        "gptqmodel removed the per-config pair-schedule cache "
        "(_build_random_rotation_buffers_cached_cpu and friends); this "
        "benchmark needs a rewrite, not a rename"
    ),
}

# ``GPTQModel`` is a factory class: ``load``/``from_pretrained`` return a
# ``BaseGPTQModel`` instance, not a ``GPTQModel`` instance.  Without this map
# the resolver would check ``model.<method>`` against the factory class.
_FACTORY_RETURN_TYPES = {
    ("gptqmodel.models.auto", "GPTQModel", "load"): "gptqmodel.models.base.BaseQModel",
    ("gptqmodel.models.auto", "GPTQModel", "from_pretrained"): "gptqmodel.models.base.BaseQModel",
    ("gptqmodel.models.auto", "GPTQModel", "from_quantized"): "gptqmodel.models.base.BaseQModel",
}

_OPTIONAL_DEPENDENCY_RE = pcre.compile(r"No module named '([^']+)'")
_HELP_HELPER_NAMES = ("parse_args", "_parse_args", "build_parser", "make_parser")
_HAS_IMPORT_TIMEOUT = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")


def _read_tree(rel_path: str) -> ast.Module:
    return ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)


def _has_main_guard(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)
        for node in tree.body
    )


def _python_files() -> list[str]:
    return sorted(
        path.relative_to(_REPO_ROOT).as_posix()
        for directory in _CLI_DIRS
        for path in (_REPO_ROOT / directory).glob("*.py")
        if path.name != "__init__.py"
    )


_ALL_FILES = _python_files()
_ENTRY_POINTS = [rel for rel in _ALL_FILES if _has_main_guard(_read_tree(rel))]


def _param(rel_path: str) -> Any:
    if rel_path in _KNOWN_BROKEN:
        return pytest.param(
            rel_path,
            marks=pytest.mark.xfail(strict=True, reason=_KNOWN_BROKEN[rel_path]),
        )
    return pytest.param(rel_path)


_ALL_FILE_PARAMS = [_param(rel) for rel in _ALL_FILES]
# The known-broken script still has valid keyword usage; only the tests that
# actually hit the removed names are expected to fail.
_PLAIN_FILE_PARAMS = [pytest.param(rel) for rel in _ALL_FILES]


def _import_symbol(dotted: str) -> Any:
    module_name, _, attr = dotted.rpartition(".")
    return getattr(importlib.import_module(module_name), attr)


def _signature(obj: Any) -> inspect.Signature | None:
    try:
        return inspect.signature(obj, eval_str=True)
    except (NameError, TypeError, ValueError):
        pass
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        return None


class _Resolver:
    """Resolve the ``gptqmodel`` names used by one script via ``ast``."""

    def __init__(self) -> None:
        self.env: dict[str, tuple[str, Any]] = {}
        self.errors: list[tuple[str, str, str]] = []
        self.imports: list[str] = []
        self.var_types: dict[str, type] = {}
        self._assign_counts: dict[str, int] = {}
        self._assigned_types: dict[str, set[type]] = {}

    # -- import collection -------------------------------------------------
    def collect(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self._collect_import_from(node)
            elif isinstance(node, ast.Import):
                self._collect_import(node)

    def _collect_import_from(self, node: ast.ImportFrom) -> None:
        module_name = node.module or ""
        if not (module_name == "gptqmodel" or module_name.startswith("gptqmodel.")):
            return
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - reported as a test failure
            self.errors.append(("module", module_name, f"{type(exc).__name__}: {exc}"))
            for alias in node.names:
                self.env[alias.asname or alias.name] = ("unresolved", f"{module_name}.{alias.name}")
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            dotted = f"{module_name}.{alias.name}"
            try:
                obj = getattr(module, alias.name)
            except AttributeError:
                # ``from package import submodule`` imports the submodule even
                # when the package ``__init__`` does not re-export it.
                try:
                    obj = importlib.import_module(dotted)
                except ModuleNotFoundError as exc:
                    if exc.name and exc.name.startswith("gptqmodel"):
                        # The submodule itself is gone, not merely hidden by
                        # the package ``__init__``.
                        self.errors.append(
                            (
                                "attr",
                                dotted,
                                f"AttributeError: module {module_name!r} has no attribute {alias.name!r}",
                            )
                        )
                    else:
                        # The submodule exists but an optional dependency it
                        # imports is unavailable. Preserve that name so
                        # ``_optional_dependency`` can skip instead of
                        # reporting one missing dependency as stale imports.
                        self.errors.append(
                            ("module", dotted, f"{type(exc).__name__}: {exc}")
                        )
                    self.env[local] = ("unresolved", dotted)
                    continue
                except Exception as exc:  # noqa: BLE001 - reported below
                    self.errors.append(
                        ("module", dotted, f"{type(exc).__name__}: {exc}")
                    )
                    self.env[local] = ("unresolved", dotted)
                    continue
            self.imports.append(dotted)
            self.env[local] = ("obj", obj)

    def _collect_import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not (alias.name == "gptqmodel" or alias.name.startswith("gptqmodel.")):
                continue
            try:
                module = importlib.import_module(alias.name)
            except Exception as exc:  # noqa: BLE001 - reported as a test failure
                self.errors.append(("module", alias.name, f"{type(exc).__name__}: {exc}"))
                self.env[alias.asname or alias.name.split(".")[0]] = ("unresolved", alias.name)
                continue
            self.imports.append(alias.name)
            self.env[alias.asname or alias.name.split(".")[0]] = ("obj", module)

    # -- simple local type tracking ---------------------------------------
    def collect_var_types(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                continue
            name = node.targets[0].id
            self._assign_counts[name] = self._assign_counts.get(name, 0) + 1
            inferred = self._infer_type(node.value)
            if inferred is not None:
                self._assigned_types.setdefault(name, set()).add(inferred)
        for name, types in self._assigned_types.items():
            if self._assign_counts.get(name) == 1 and len(types) == 1:
                inferred = next(iter(types))
                if isinstance(inferred, type):
                    self.var_types[name] = inferred

    def _infer_type(self, node: ast.expr) -> type | None:
        if isinstance(node, (ast.Name, ast.Attribute)):
            obj = self.obj_of(node)
            return obj if isinstance(obj, type) else None
        if not isinstance(node, ast.Call):
            return None

        if isinstance(node.func, ast.Attribute):
            base = self.obj_of(node.func.value)
            if isinstance(base, type):
                key = (getattr(base, "__module__", ""), base.__name__, node.func.attr)
                if key in _FACTORY_RETURN_TYPES:
                    return _import_symbol(_FACTORY_RETURN_TYPES[key])

        obj = self.obj_of(node.func)
        if obj is None:
            return None
        if inspect.isclass(obj):
            return obj
        # A bound classmethod returns an instance of its own class unless it
        # declares a different return annotation.
        if inspect.ismethod(obj) and inspect.isclass(getattr(obj, "__self__", None)):
            signature = _signature(obj)
            annotation = signature.return_annotation if signature is not None else inspect.Signature.empty
            if annotation is inspect.Signature.empty:
                return obj.__self__

        signature = _signature(obj)
        if signature is None or signature.return_annotation is inspect.Signature.empty:
            return None
        annotation = signature.return_annotation
        if isinstance(annotation, type):
            return annotation
        if isinstance(annotation, str):
            namespace = getattr(obj, "__globals__", {})
            try:
                resolved = eval(annotation, namespace)  # noqa: S307 - package annotation
            except Exception:  # noqa: BLE001 - unresolved string annotation
                return None
            if isinstance(resolved, type):
                return resolved
        return None

    # -- expression resolution --------------------------------------------
    def obj_of(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Name):
            entry = self.env.get(node.id)
            if entry is not None and entry[0] == "obj":
                return entry[1]
            return self.var_types.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self.obj_of(node.value)
            if base is None:
                return None
            try:
                return getattr(base, node.attr)
            except Exception:  # noqa: BLE001 - not a package attribute
                return None
        return None

    @staticmethod
    def dotted(node: ast.expr) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            base = _Resolver.dotted(node.value)
            return None if base is None else f"{base}.{node.attr}"
        return None

    # -- checks ------------------------------------------------------------
    def stale_calls(self, tree: ast.Module) -> list[str]:
        findings: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            # Calling an instance (for example a tokenizer) goes through
            # ``__call__``, which ``inspect`` cannot always resolve.  Method
            # calls on the same instance are still checked below.
            if isinstance(node.func, ast.Name) and node.func.id in self.var_types:
                continue
            obj = self.obj_of(node.func)
            if obj is None:
                continue
            kwargs = [keyword.arg for keyword in node.keywords if keyword.arg is not None]
            if not kwargs:
                continue
            signature = _signature(obj)
            if signature is None:
                continue
            parameters = signature.parameters
            accepts_any = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
            missing = [name for name in kwargs if name not in parameters and not accepts_any]
            if missing:
                call = self.dotted(node.func) or "<expression>"
                findings.append(
                    f"{node.lineno}: {call}(... {', '.join(missing)} ...) "
                    f"does not accept {missing}; signature is {signature}"
                )
        return findings


def _optional_dependency(errors: Iterable[tuple[str, str, str]]) -> str | None:
    """Return the first non-gptqmodel module that is missing, if any."""
    for _, _, message in errors:
        match = _OPTIONAL_DEPENDENCY_RE.search(message)
        if match and not match.group(1).startswith("gptqmodel"):
            return match.group(1)
    return None


def _resolved(rel_path: str) -> _Resolver:
    tree = _read_tree(rel_path)
    resolver = _Resolver()
    resolver.collect(tree)
    resolver.collect_var_types(tree)
    missing = _optional_dependency(resolver.errors)
    if missing is not None:
        pytest.skip(f"optional dependency {missing!r} is not installed")
    return resolver


class _ImportTimeout(Exception):
    pass


@functools.lru_cache(maxsize=None)
def _import_cli_module(rel_path: str) -> ModuleType:
    path = _REPO_ROOT / rel_path
    module_name = "_cli_smoke_" + rel_path.replace("/", "_").replace(".", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create an import spec for {rel_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.path.insert(0, str(path.parent))

    previous_handler = signal.getsignal(signal.SIGALRM) if _HAS_IMPORT_TIMEOUT else None

    def _on_timeout(_signum: int, _frame: Any) -> None:
        raise _ImportTimeout(f"importing {rel_path} exceeded {_IMPORT_TIMEOUT_SECONDS}s")

    if _HAS_IMPORT_TIMEOUT:
        signal.signal(signal.SIGALRM, _on_timeout)
        signal.setitimer(signal.ITIMER_REAL, _IMPORT_TIMEOUT_SECONDS)
    try:
        spec.loader.exec_module(module)
    finally:
        if _HAS_IMPORT_TIMEOUT:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
        sys.path.remove(str(path.parent))
        sys.modules.pop(module_name, None)
    return module


def _import_or_skip(rel_path: str) -> ModuleType:
    try:
        return _import_cli_module(rel_path)
    except ModuleNotFoundError as exc:
        missing = exc.name
        if missing and not missing.startswith("gptqmodel"):
            pytest.skip(f"optional dependency {missing!r} is not installed")
        raise
    except _ImportTimeout as exc:
        pytest.fail(str(exc))


def test_inventory_is_complete() -> None:
    """Guard against the glob silently finding fewer files than the repo ships."""

    assert len(_ENTRY_POINTS) >= 80, _ENTRY_POINTS
    assert len(_ALL_FILES) >= 85, _ALL_FILES
    entry_names = {Path(rel).name for rel in _ENTRY_POINTS}
    assert "requant_embed_lm_head.py" in entry_names
    assert "dequantize_model.py" in entry_names
    assert "vendor_transformers_ports.py" in entry_names
    assert _SUPPORT_MODULES <= set(_ALL_FILES)


def test_resolver_distinguishes_missing_submodule_from_optional_dependency(
    monkeypatch,
) -> None:
    """#7900: one unavailable optional dep must not look like stale imports."""

    package = ModuleType("gptqmodel.fake_package")
    real_import = importlib.import_module

    def fake_import(name: str, package_name: str | None = None) -> ModuleType:
        if name == "gptqmodel.fake_package":
            return package
        if name == "gptqmodel.fake_package.removed":
            raise ModuleNotFoundError(
                "No module named 'gptqmodel.fake_package.removed'",
                name="gptqmodel.fake_package.removed",
            )
        if name == "gptqmodel.fake_package.optional":
            raise ModuleNotFoundError(
                "No module named 'triton'", name="triton"
            )
        return real_import(name, package_name)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    resolver = _Resolver()
    resolver.collect(
        ast.parse("from gptqmodel.fake_package import removed, optional\n")
    )

    assert resolver.errors == [
        (
            "attr",
            "gptqmodel.fake_package.removed",
            "AttributeError: module 'gptqmodel.fake_package' has no attribute 'removed'",
        ),
        (
            "module",
            "gptqmodel.fake_package.optional",
            "ModuleNotFoundError: No module named 'triton'",
        ),
    ]
    # The optional dependency is preserved, so the smoke test skips instead of
    # reporting the seven Triton-backed imports as stale.
    assert _optional_dependency(resolver.errors) == "triton"


@pytest.mark.parametrize("rel_path", _ALL_FILE_PARAMS)
def test_gptqmodel_imports_resolve(rel_path: str) -> None:
    resolver = _resolved(rel_path)
    assert resolver.errors == [], (
        f"{rel_path} imports names that no longer exist in gptqmodel: "
        f"{resolver.errors}"
    )


@pytest.mark.parametrize("rel_path", _PLAIN_FILE_PARAMS)
def test_gptqmodel_call_kwargs_exist(rel_path: str) -> None:
    resolver = _resolved(rel_path)
    findings = resolver.stale_calls(_read_tree(rel_path))
    assert findings == [], (
        f"{rel_path} passes keyword arguments that the current gptqmodel "
        f"signatures do not accept:\n" + "\n".join(findings)
    )


@pytest.mark.parametrize("rel_path", _ALL_FILE_PARAMS)
def test_entry_point_imports(rel_path: str) -> None:
    _import_or_skip(rel_path)


@pytest.mark.parametrize("entry_point", [_param(rel) for rel in _ENTRY_POINTS])
def test_parse_args_help(entry_point: str) -> None:
    module = _import_or_skip(entry_point)
    helper_name, helper = next(
        (
            (name, getattr(module, name))
            for name in _HELP_HELPER_NAMES
            if callable(getattr(module, name, None))
        ),
        (None, None),
    )
    if helper is None:
        pytest.skip("argparse is built inline in main(); no module-level parser helper")

    if helper_name in ("build_parser", "make_parser"):
        with pytest.raises(SystemExit) as exit_info:
            helper().parse_args(["--help"])
        assert exit_info.value.code == 0, f"--help exited with {exit_info.value.code}"
        return

    positional = [
        parameter
        for parameter in inspect.signature(helper).parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    previous_argv = sys.argv
    try:
        with pytest.raises(SystemExit) as exit_info:
            if positional:
                helper(["--help"])
            else:
                sys.argv = [str(_REPO_ROOT / entry_point), "--help"]
                helper()
    finally:
        sys.argv = previous_argv
    assert exit_info.value.code == 0, f"--help exited with {exit_info.value.code}"
