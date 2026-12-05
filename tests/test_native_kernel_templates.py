# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from gptqmodel.utils.machete import _cutlass_cache_dir, _validate_cutlass_checkout


_ROOT = Path(__file__).resolve().parents[1]
_NO_JINJA = """
import importlib.abc
import runpy
import sys

class BlockJinja(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "jinja2":
            raise ModuleNotFoundError("Jinja2 is blocked for this generator")
        return None

assert not any(name == "jinja2" or name.startswith("jinja2.") for name in sys.modules)
sys.meta_path.insert(0, BlockJinja())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


@pytest.mark.parametrize(("generator", "count", "expected_sha256"), [
    ("marlin/generate_kernels.py", 12, "d24ed4e015c2a59d6654a4f8e302aaece89773198137f78d15b718d590d838dd"),
    ("machete/generate.py", 10, "a1ab5b8ed45332f58a70688af9dd12fb56f1d6b8cd3438aec69e812b18f78a03"),
])
def test_native_kernel_sources_match_jinja2_baseline(tmp_path, generator, count, expected_sha256):
    env = os.environ.copy()
    if generator.startswith("machete/"):
        # The golden digest uses the pinned source archive. Local CUTLASS
        # overrides can change the output while retaining the same version.
        cutlass_dir = _cutlass_cache_dir()
        if not cutlass_dir.is_dir():
            pytest.skip("The pinned CUTLASS source cache is required to verify Machete source generation")
        _validate_cutlass_checkout(cutlass_dir, require_marker=True)
        env["GPTQMODEL_CUTLASS_DIR"] = str(cutlass_dir)

    result = subprocess.run(
        [sys.executable, "-c", _NO_JINJA, str(_ROOT / "gptqmodel_ext" / generator), "--output-dir", str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    paths = sorted(tmp_path.glob("*.cu"))
    assert len(paths) == count
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0")
        # Normalize platform newlines when comparing the original CUDA source.
        digest.update(path.read_text(encoding="utf-8").encode())
    # The expected digests were generated with the original generators at
    # f39a85ffd and the checked CUTLASS 4.7.1 inputs.
    assert digest.hexdigest() == expected_sha256
