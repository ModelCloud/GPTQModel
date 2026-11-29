# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The W4A experiment module must collect outside the GB10 scope (#6341).

#6291 evaluated ``require_w4a_test_headroom(require_scope=True)`` at import
time. That helper calls ``pytest.skip()`` when the cgroup scope is absent, and
``pytest.skip()`` is illegal during collection: the module raised a collection
error that interrupted every pytest session collecting it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
MODULE = "models/test_w4a_nvfp4_gptaq_experiment.py"


def test_w4a_experiment_module_collects_outside_the_gb10_scope():
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), str(TESTS_DIR), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            MODULE,
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=TESTS_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = result.stdout + result.stderr

    assert "Using pytest.skip outside of a test" not in output, output
    assert result.returncode == 0, output
    assert "collected 2 items" in output or "2 tests collected" in output, output
