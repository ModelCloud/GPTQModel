# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned remote-code module export."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptqmodel.utils import remote_code
from gptqmodel.utils.remote_code import (
    custom_object_save,
    get_class_from_dynamic_module,
    parse_class_reference,
)


@pytest.fixture
def isolated_dynamic_modules(tmp_path, monkeypatch):
    cache_root = tmp_path / "hf_modules"
    monkeypatch.setenv("HF_MODULES_CACHE", str(cache_root))
    saved_path = list(sys.path)
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "transformers_modules" or name.startswith("transformers_modules.")
    }
    for name in saved_modules:
        sys.modules.pop(name, None)
    try:
        yield cache_root
    finally:
        sys.path[:] = saved_path
        for name in list(sys.modules):
            if name == "transformers_modules" or name.startswith("transformers_modules."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def test_custom_object_save_copies_relative_imports(tmp_path, monkeypatch):
    package = tmp_path / "remote_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (package / "model.py").write_text(
        "from .helper import VALUE\n\n\nclass RemoteModel:\n    _auto_class = 'AutoModel'\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    module = import_module("remote_pkg.model")
    output = tmp_path / "out"
    output.mkdir()
    config = SimpleNamespace(auto_map=None)

    saved = custom_object_save(module.RemoteModel(), output, config=config)

    assert {Path(path).name for path in saved} == {"model.py", "helper.py"}
    assert (output / "model.py").read_text(encoding="utf-8") == (
        package / "model.py"
    ).read_text(encoding="utf-8")
    assert (output / "helper.py").exists()
    assert config.auto_map == {"AutoModel": "model.RemoteModel"}


def test_parse_class_reference_handles_repo_and_revision():
    reference = parse_class_reference(
        "modeling_fixture.FixtureModel", "/models/local", revision="main"
    )
    assert reference.repo_id == "/models/local"
    assert reference.module_file == "modeling_fixture.py"
    assert reference.class_name == "FixtureModel"
    assert reference.code_revision == "main"

    reference = parse_class_reference(
        "org/other--sub/modeling_fixture.FixtureModel",
        "/models/local",
        revision="main",
    )
    assert reference.repo_id == "org/other"
    assert reference.module_file == "sub/modeling_fixture.py"
    assert reference.class_name == "FixtureModel"
    assert reference.code_revision is None


def test_dynamic_module_namespace_stays_compatible_with_transformers():
    # The directory and import prefix are part of Transformers' dynamic-module
    # cache ABI; changing them splits sys.modules identity and orphans caches.
    assert remote_code._DYNAMIC_MODULE_NAME == "transformers_modules"


@pytest.mark.parametrize(
    "class_reference",
    ["", "NoDot", "modeling.", ".FixtureModel", "a--b--modeling.FixtureModel", "../modeling.FixtureModel"],
)
def test_parse_class_reference_rejects_invalid_references(class_reference):
    with pytest.raises(ValueError):
        parse_class_reference(class_reference, "/models/local")


def test_local_module_loads_relative_imports_and_reuses_cache(
    tmp_path, isolated_dynamic_modules
):
    source = tmp_path / "source_model"
    source.mkdir()
    marker = tmp_path / "imports.txt"
    (source / "helper.py").write_text("VALUE = 40\n", encoding="utf-8")
    (source / "modeling_fixture.py").write_text(
        "from pathlib import Path\n"
        "from .helper import VALUE\n"
        f"_MARKER = Path({str(marker)!r})\n"
        "_MARKER.write_text((_MARKER.read_text() if _MARKER.exists() else '') + 'x')\n"
        "class FixtureModel:\n"
        "    value = VALUE + 2\n",
        encoding="utf-8",
    )

    first = get_class_from_dynamic_module("modeling_fixture.FixtureModel", source)
    second = get_class_from_dynamic_module("modeling_fixture.FixtureModel", source)

    assert first is second
    assert first.value == 42
    assert first.__module__.startswith("transformers_modules.")
    assert marker.read_text(encoding="utf-8") == "x"
    assert list(
        (isolated_dynamic_modules / "transformers_modules").rglob("modeling_fixture.py")
    )

    reloaded = get_class_from_dynamic_module(
        "modeling_fixture.FixtureModel",
        source,
        force_download=True,
    )
    assert reloaded is not first
    assert reloaded.value == 42
    assert marker.read_text(encoding="utf-8") == "xx"


def test_remote_module_fetches_relative_imports_and_reuses_cache(
    tmp_path, isolated_dynamic_modules, monkeypatch
):
    snapshot = tmp_path / "hub" / "snapshots" / ("a" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "helper.py").write_text("VALUE = 7\n", encoding="utf-8")
    (snapshot / "modeling_fixture.py").write_text(
        "from .helper import VALUE\n\n"
        "class RemoteFixture:\n"
        "    value = VALUE\n",
        encoding="utf-8",
    )
    calls = []

    def fake_resolve_revision(repo_id, revision, **kwargs):
        calls.append(("resolve", repo_id, revision))
        return revision

    def fake_cached_file(path_or_repo, filename, **kwargs):
        calls.append(
            ("cached", path_or_repo, filename, kwargs.get("force_download"))
        )
        return str(snapshot / filename)

    monkeypatch.setattr(remote_code, "resolve_revision", fake_resolve_revision)
    monkeypatch.setattr(remote_code, "cached_file", fake_cached_file)

    first = get_class_from_dynamic_module(
        "org/model--modeling_fixture.RemoteFixture",
        "ignored",
        force_download=True,
    )
    second = get_class_from_dynamic_module(
        "org/model--modeling_fixture.RemoteFixture",
        "ignored",
    )

    assert first.value == 7
    assert second is first
    assert ("resolve", "org/model", None) in calls
    assert ("cached", "org/model", "modeling_fixture.py", True) in calls
    assert ("cached", "org/model", "helper.py", True) in calls
