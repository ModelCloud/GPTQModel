# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The integrated and standalone wheels must not own the same module files."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _clean_env():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _run(*args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, text=True, **kwargs)


def _build_wheels(tmp_path):
    if shutil.which("uv") is None:
        pytest.skip("uv is required to build both distributions")
    _run("uv", "build", "--wheel", "--out-dir", str(tmp_path), cwd=ROOT)
    _run(
        sys.executable,
        str(ROOT / "scripts/build_standalone_wheel.py"),
        "--out-dir",
        str(tmp_path),
        cwd=tmp_path,
    )
    (integrated,) = tmp_path.glob("gptqmodel-*.whl")
    (standalone,) = tmp_path.glob("gptqmodel_torch-*.whl")
    return integrated, standalone


def _names(wheel):
    with ZipFile(wheel) as archive:
        return set(archive.namelist())


def _find_spec(venv):
    return _run(
        str(venv / "bin/python"),
        "-c",
        "from importlib.util import find_spec; print(find_spec('gptqmodel_torch').origin)",
        cwd=venv,
        env=_clean_env(),
    ).stdout.strip()


def test_wheels_do_not_share_installed_files(tmp_path):
    integrated, standalone = _build_wheels(tmp_path)
    integrated_names = _names(integrated)
    standalone_names = _names(standalone)

    shared = {name for name in integrated_names & standalone_names if ".dist-info/" not in name}
    assert not shared, f"both distributions install {sorted(shared)[:5]}"
    assert not any(name.startswith("gptqmodel_torch/") for name in integrated_names)
    assert any(name.startswith("gptqmodel/_vendor/gptqmodel_torch/") for name in integrated_names)
    assert "gptqmodel_torch_vendor.pth" in integrated_names
    assert any(name.startswith("gptqmodel_torch/") for name in standalone_names)


def test_uninstalling_either_distribution_keeps_the_other_runtime_importable(tmp_path):
    integrated, standalone = _build_wheels(tmp_path)
    venv = tmp_path / "venv"
    _run("uv", "venv", "--python", sys.executable, str(venv))
    python = str(venv / "bin/python")
    _run("uv", "pip", "install", "--python", python, "--no-deps", str(integrated), str(standalone))

    _run("uv", "pip", "uninstall", "--python", python, "gptqmodel")
    assert _find_spec(venv).endswith("gptqmodel_torch/__init__.py")

    _run("uv", "pip", "install", "--python", python, "--no-deps", str(integrated))
    _run("uv", "pip", "uninstall", "--python", python, "gptqmodel-torch")
    origin = _find_spec(venv)
    assert origin.endswith("gptqmodel/_vendor/gptqmodel_torch/__init__.py")
