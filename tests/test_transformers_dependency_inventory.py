# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keep the remaining Transformers dependency surface monotonic.

The repository is removing its Hugging Face Transformers dependency in small
PRs. This inventory pins every remaining ``transformers`` import outside the
vendored native ports so a change cannot quietly add a new one, and so every
removal must update the allowlist in the same commit.
"""

import ast
from pathlib import Path

from packaging.requirements import Requirement


_ROOTS = ("gptqmodel", "gptqmodel_torch", "gptqmodel_nfx")
_NATIVE_PREFIX = "gptqmodel/models/ports/native/"
_NATIVE_REGISTRY = Path("gptqmodel/models/ports/native/auto/_registry.py")

_REMAINING_IMPORTS = {
    "gptqmodel/_accelerate_isolation.py": {
        "transformers.generation.utils",
        "transformers.modeling_utils",
        "transformers.utils",
        "transformers.utils.import_utils",
    },
    "gptqmodel/utils/torch.py": {
        "transformers",
    },
}


def _is_transformers_module(name):
    return isinstance(name, str) and (name == "transformers" or name.startswith("transformers."))


def _call_name(node):
    """Return the imported module name passed to an import call, if literal."""
    arguments = list(node.args)
    if not arguments:
        for keyword in node.keywords:
            if keyword.arg == "name":
                arguments = [keyword.value]
                break
    if not arguments:
        return None
    argument = arguments[0]
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    return None


def _transformers_imports_in_tree(tree):
    found = set()
    importlib_aliases = set()
    import_module_aliases = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_transformers_module(alias.name):
                    found.add(alias.name)
                if alias.name == "importlib":
                    importlib_aliases.add(alias.asname or "importlib")
                elif alias.name.startswith("importlib.") and alias.asname is None:
                    importlib_aliases.add("importlib")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and _is_transformers_module(node.module):
                found.add(node.module)
            if node.level == 0 and node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        import_module_aliases.add(alias.asname or "import_module")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        is_import_module = (
            isinstance(function, ast.Name) and function.id in import_module_aliases
        ) or (
            isinstance(function, ast.Attribute)
            and function.attr == "import_module"
            and isinstance(function.value, ast.Name)
            and function.value.id in importlib_aliases
        )
        is_dunder_import = isinstance(function, ast.Name) and function.id == "__import__"
        if not (is_import_module or is_dunder_import):
            continue
        module_name = _call_name(node)
        if _is_transformers_module(module_name):
            found.add(module_name)
    return found


def _transformers_imports_from_source(source):
    return _transformers_imports_in_tree(ast.parse(source))


def _transformers_imports():
    found = {}
    for root in _ROOTS:
        for path in sorted(Path(root).rglob("*.py")):
            relative = path.as_posix()
            if relative.startswith(_NATIVE_PREFIX):
                continue
            modules = _transformers_imports_from_source(path.read_text())
            if modules:
                found[relative] = modules
    return found


def test_transformers_imports_match_the_removal_inventory():
    found = _transformers_imports()
    added = {path: sorted(mods - _REMAINING_IMPORTS.get(path, set())) for path, mods in found.items()}
    added = {path: mods for path, mods in added.items() if mods}
    stale = {
        path: sorted(mods - found.get(path, set()))
        for path, mods in _REMAINING_IMPORTS.items()
        if mods - found.get(path, set())
    }
    assert not added, f"New Transformers imports outside the vendored ports: {added}"
    assert not stale, f"Stale inventory entries; remove them from _REMAINING_IMPORTS: {stale}"


def test_only_the_two_runtime_seams_import_transformers():
    expected = {
        "gptqmodel/_accelerate_isolation.py",
        "gptqmodel/utils/torch.py",
    }
    assert set(_REMAINING_IMPORTS) == expected
    found = _transformers_imports()
    assert set(found) == expected
    for path, modules in found.items():
        assert not any(
            module == "transformers.models" or module.startswith("transformers.models.")
            for module in modules
        ), (path, sorted(modules))


def test_no_model_family_transformer_imports_outside_vendored_ports():
    offenders = []
    for root in ("gptqmodel", "gptqmodel_torch"):
        for path in sorted(Path(root).rglob("*.py")):
            relative = path.as_posix()
            if relative.startswith(_NATIVE_PREFIX) or relative.startswith(
                "gptqmodel_torch/defusing/"
            ):
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                stripped = line.lstrip()
                if stripped.startswith(("import transformers.models", "from transformers.models")):
                    offenders.append(f"{relative}:{number}")
    assert not offenders, f"Transformers model-family imports found: {offenders}"


def test_transformers_import_detector_catches_static_and_dynamic_forms():
    cases = {
        "import transformers": {"transformers"},
        "from transformers.utils import logging": {"transformers.utils"},
        'import importlib\nimportlib.import_module("transformers.models.auto")': {"transformers.models.auto"},
        'import importlib as loader\nloader.import_module("transformers")': {"transformers"},
        'from importlib import import_module\nimport_module("transformers.utils")': {"transformers.utils"},
        'from importlib import import_module as load\nload(name="transformers")': {"transformers"},
        '__import__("transformers.models.auto.tokenization_auto")': {"transformers.models.auto.tokenization_auto"},
    }
    for source, expected in cases.items():
        assert _transformers_imports_from_source(source) == expected, source

    ignored = """
import importlib
import importlib.util
from importlib import import_module

importlib.import_module("torch")
import_module("numpy")
__import__("safetensors")
importlib.util.find_spec("transformers")
"""
    assert _transformers_imports_from_source(ignored) == set()


def test_native_registry_names_only_package_owned_modules():
    tree = ast.parse(_NATIVE_REGISTRY.read_text(encoding="utf-8"))
    offenders = sorted(
        {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _is_transformers_module(node.value)
        }
    )
    assert not offenders, f"_registry.py names framework modules: {offenders}"


def test_defusing_conversion_mapping_uses_package_transforms():
    from gptqmodel.models.ports.runtime.checkpoint_engine import WeightConverter, WeightRenaming
    from gptqmodel_torch.defusing import get_checkpoint_conversion_mapping

    for model_type in ("mixtral", "glm4v", "qwen2_moe"):
        mapping = get_checkpoint_conversion_mapping(model_type)
        assert mapping
        assert all(isinstance(transform, (WeightConverter, WeightRenaming)) for transform in mapping)


def test_model_definitions_do_not_require_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/definitions").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            if not any(
                isinstance(target, ast.Name) and target.id == "require_pkgs"
                for target in targets
            ):
                continue
            if node.value is None:
                continue
            for value in ast.walk(node.value):
                if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                    continue
                if Requirement(value.value).name.lower() == "transformers":
                    offenders.append(f"{path.as_posix()}:{node.lineno}")
                    break
    assert not offenders, f"Model definitions require Transformers at runtime: {offenders}"
