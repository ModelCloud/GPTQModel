# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keep the Transformers oracle and external integrations out of wheel metadata.

The test/parity oracle is installed from ``requirements/test.txt``. Optimum
and Evalution also install Transformers and are installed separately for
interoperability and benchmarks.
"""

import tomllib
from pathlib import Path

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name


REPO = Path(__file__).resolve().parents[1]
MAIN_CONFIG = REPO / "pyproject.toml"
STANDALONE_CONFIG = REPO / "scripts" / "standalone-wheel.toml"
MAIN_REQUIREMENTS = REPO / "requirements.txt"
TEST_REQUIREMENTS = REPO / "requirements" / "test.txt"
UNIT_TEST_WORKFLOW = REPO / ".github" / "workflows" / "unit_tests_reusable.yml"
EXTERNAL_TRANSFORMERS_TOOLS = {"transformers", "accelerate", "optimum", "peft", "evalution"}


def _requirements_from_file(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _requires_dist(config_path: Path) -> list[str]:
    """Reconstruct the wheel's ``Requires-Dist`` entries from a build config."""

    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    project = config["project"]
    entries = list(project.get("dependencies", ()))
    dynamic = config.get("tool", {}).get("setuptools", {}).get("dynamic", {})
    dynamic_dependencies = dynamic.get("dependencies")
    if dynamic_dependencies is not None:
        for relative_path in dynamic_dependencies["file"]:
            entries.extend(_requirements_from_file(config_path.parent / relative_path))
    for extra, requirements in project.get("optional-dependencies", {}).items():
        extra_marker = f'extra == "{extra}"'
        for raw in requirements:
            requirement = Requirement(raw)
            if requirement.marker is None:
                requirement.marker = Marker(extra_marker)
            else:
                requirement.marker = Marker(f"({requirement.marker}) and {extra_marker}")
            entries.append(str(requirement))
    return entries


def test_wheel_metadata_excludes_transformers_and_external_tools():
    for config_path in (MAIN_CONFIG, STANDALONE_CONFIG):
        entries = _requires_dist(config_path)
        assert entries, f"{config_path.relative_to(REPO)} declares no requirements"
        offenders = [
            entry for entry in entries
            if canonicalize_name(Requirement(entry).name) in EXTERNAL_TRANSFORMERS_TOOLS
        ]
        assert not offenders, (
            f"{config_path.relative_to(REPO)} Requires-Dist contains external tools: {offenders}"
        )


def test_transformers_is_test_only_and_wired_into_unit_tests():
    runtime_names = {
        canonicalize_name(Requirement(line).name)
        for line in _requirements_from_file(MAIN_REQUIREMENTS)
    }
    assert "transformers" not in runtime_names

    test_requirements = [Requirement(line) for line in _requirements_from_file(TEST_REQUIREMENTS)]
    transformers = [
        requirement
        for requirement in test_requirements
        if canonicalize_name(requirement.name) == "transformers"
    ]
    assert len(transformers) == 1, transformers
    # Parity tests compare with the vendored 5.26 sources, so no later minor.
    assert transformers[0].specifier == SpecifierSet(">=5.26.0,<5.27"), transformers[0]
    assert transformers[0].marker is None

    workflow = UNIT_TEST_WORKFLOW.read_text(encoding="utf-8")
    install_lines = [
        line.strip()
        for line in workflow.splitlines()
        if not line.lstrip().startswith("#")
        and "uv pip install" in line
        and "-r requirements.txt" in line
    ]
    assert install_lines, "unit-test workflow does not install requirements.txt"
    assert any("-r requirements/test.txt" in line for line in install_lines), (
        "unit-test workflow must install requirements/test.txt alongside requirements.txt"
    )
