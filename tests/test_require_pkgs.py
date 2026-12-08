# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# GPU=-1
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pcre
import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from gptqmodel.models import loader
from gptqmodel.models.definitions.phi4 import Phi4MMGPTQ


class DummyModel:
    pass


def _deps_yaml_block_for(test_name: str) -> set[str]:
    deps_yaml = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "deps.yaml"
    text = deps_yaml.read_text(encoding="utf-8")
    match = pcre.search(rf"(?ms)^  {pcre.escape(test_name)}:\n((?:    - .*\n)+)", text)
    assert match is not None, f"Missing deps.yaml entry for {test_name}"
    return {
        line.strip()[2:].strip()
        for line in match.group(1).splitlines()
        if line.strip().startswith("- ")
    }


def test_check_versions_accepts_satisfied_requirements(monkeypatch):
    def fake_version(pkg):
        return {"transformers": "4.44.2"}[pkg]

    monkeypatch.setattr(loader, "version", fake_version)

    loader.check_versions(DummyModel, ["transformers<=4.44.2"])


def test_check_versions_accepts_bare_package_requirement(monkeypatch):
    monkeypatch.setattr(loader, "version", lambda pkg: "2.8.3")

    loader.check_versions(DummyModel, ["flash-attn"])


def test_check_versions_rejects_unsatisfied_requirements(monkeypatch):
    monkeypatch.setattr(loader, "version", lambda pkg: "4.50.0")

    with pytest.raises(ValueError, match="requires version transformers<=4.44.2"):
        loader.check_versions(DummyModel, ["transformers<=4.44.2"])


def test_check_versions_rejects_missing_package(monkeypatch):
    def fake_version(pkg):
        raise PackageNotFoundError(pkg)

    monkeypatch.setattr(loader, "version", fake_version)

    with pytest.raises(ValueError, match="not installed"):
        loader.check_versions(DummyModel, ["retention>=1.0.7"])


def test_check_versions_rejects_missing_bare_package(monkeypatch):
    def fake_version(pkg):
        raise PackageNotFoundError(pkg)

    monkeypatch.setattr(loader, "version", fake_version)

    with pytest.raises(ValueError, match="requires package flash-attn"):
        loader.check_versions(DummyModel, ["flash-attn"])


def test_check_versions_handles_multiple_requirements(monkeypatch):
    def fake_version(pkg):
        versions = {"transformers": "4.38.2", "tokenizers": "0.15.2"}
        return versions[pkg]

    monkeypatch.setattr(loader, "version", fake_version)

    loader.check_versions(DummyModel, ["transformers<=4.38.2", "tokenizers<=0.15.2"])


def test_phi4_ci_deps_cover_required_packages():
    pkgs = _deps_yaml_block_for("test_phi_4.py")

    assert "scipy" in pkgs
    for requirement in Phi4MMGPTQ.require_pkgs:
        assert requirement in pkgs


@pytest.mark.parametrize(
    "package", ["datashoal", "defuser", "transformers", "tokenicer", "logbar", "pypcre"]
)
def test_tenstorrent_manifest_satisfies_project_runtime_requirements(package):
    """TT's model and tokenizer dependencies must satisfy requirements.txt.

    Older releases leave the Granite MoE SWA routed experts packed, so
    ``tests/module_tree/test_granite_swa_model_tree.py`` cannot expose the
    quantizable expert projections.
    """

    repo = Path(__file__).resolve().parents[1]
    project = (repo / "requirements.txt").read_text(encoding="utf-8")
    requirements = [
        line.strip()
        for line in project.splitlines()
        if line.strip().startswith(package)
    ]
    assert len(requirements) == 1, requirements
    specifier = SpecifierSet(requirements[0].removeprefix(package))

    manifest = (repo / "requirements" / "tenstorrent-py312.txt").read_text(encoding="utf-8")
    pins = [
        line.strip()
        for line in manifest.splitlines()
        if line.strip().startswith(f"{package}==")
    ]
    assert len(pins) == 1, pins
    pinned = Version(pins[0].split("==", 1)[1])

    assert specifier.contains(pinned), (
        f"Tenstorrent manifest pins {package}=={pinned}, which does not satisfy "
        f"{requirements[0]}; model dispatch and tokenizer trust require compatible versions"
    )
