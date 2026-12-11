# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packaging guards for the standalone ``gptqmodel_torch.linalg`` package.

The Metal linear algebra kernels are JIT-compiled from Python strings, so the
standalone ``gptqmodel-torch`` wheel must ship only ``.py`` files for this
package and must never reach back into ``gptqmodel`` for its implementation.
These tests pin both properties plus the laziness of the optional MLX import.
"""

import importlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LINALG = ROOT / "gptqmodel_torch" / "linalg"

#: Public ops that expose a ``<op>_supported`` predicate. ``cholesky_ex``
#: shares ``cholesky_supported`` because both factor the same envelope.
_SUPPORTED = {
    "cholesky": "cholesky_supported",
    "cholesky_ex": "cholesky_supported",
    "cholesky_inverse": "cholesky_inverse_supported",
    "eigh": "eigh_supported",
    "inv": "inv_supported",
    "inv_ex": "inv_ex_supported",
    "inverse_cholesky_factor": "inverse_cholesky_factor_supported",
    "pinv": "pinv_supported",
    "qr": "qr_supported",
    "solve": "solve_supported",
    "solve_ex": "solve_ex_supported",
    "solve_triangular": "solve_triangular_supported",
    "svd": "svd_supported",
    "vector_norm": "vector_norm_supported",
}

_BINARY_SUFFIXES = {
    ".metal",
    ".cu",
    ".cuh",
    ".m",
    ".mm",
    ".so",
    ".dylib",
    ".dll",
    ".a",
    ".o",
    ".obj",
    ".bin",
    ".pt",
    ".pth",
    ".safetensors",
}

_BLOCK_GPTQMODEL = """
import importlib.abc
import sys


class _BlockGPTQModel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "gptqmodel" or fullname.startswith("gptqmodel."):
            raise ModuleNotFoundError("No module named 'gptqmodel'", name="gptqmodel")
        return None


sys.meta_path.insert(0, _BlockGPTQModel())
"""

_BLOCK_MLX = """
import importlib.abc
import sys


class _BlockMLX(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ModuleNotFoundError("No module named 'mlx'", name="mlx")
        return None


sys.meta_path.insert(0, _BlockMLX())
"""


def _module_names():
    names = []
    for path in sorted(LINALG.glob("*.py")):
        if path.stem == "__init__":
            names.append("gptqmodel_torch.linalg")
        else:
            names.append(f"gptqmodel_torch.linalg.{path.stem}")
    return names


def _run(code):
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_linalg_module_imports_without_gptqmodel():
    _run(
        _BLOCK_GPTQMODEL
        + f"""
import importlib
import sys

for name in {json.dumps(_module_names())}:
    importlib.import_module(name)

assert "gptqmodel" not in sys.modules
"""
    )


def test_linalg_ships_no_compiled_or_binary_artifacts():
    offenders = []
    for path in sorted(LINALG.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if path.suffix not in {".py", ".md"}:
            offenders.append(relative)
        elif b"\x00" in path.read_bytes():
            offenders.append(relative)
        assert path.suffix not in _BINARY_SUFFIXES, relative
    assert not offenders, f"unexpected non-Python artifacts under {LINALG}: {offenders}"


def test_public_ops_and_supported_predicates_are_reachable():
    linalg = importlib.import_module("gptqmodel_torch.linalg")
    public_ops = {name for name in linalg.__all__ if not name.isupper() and not name.startswith("_")}

    assert set(_SUPPORTED) <= public_ops
    for name in public_ops:
        assert callable(getattr(linalg, name)), f"gptqmodel_torch.linalg.{name} is not callable"
    for op, predicate in _SUPPORTED.items():
        assert callable(getattr(linalg, predicate)), f"{predicate} for {op} is not callable"


def test_package_import_and_metal_probe_do_not_require_mlx():
    _run(
        _BLOCK_MLX
        + """
import sys

import gptqmodel_torch.linalg as linalg

assert "mlx" not in sys.modules
assert linalg.metal_available() is False
assert linalg.metal_enabled() is False
"""
    )
