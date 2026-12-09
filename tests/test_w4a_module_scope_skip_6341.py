# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A module-scope W4A probe must not turn collection into a hard error (#6341).

`test_w4a_nvfp4_gptaq_experiment.py` asks, at import time, whether the cgroup
scope that `tests/models/run_w4a_gb10_safe.sh` creates is present. The probe
used `require_w4a_test_headroom`, which calls `pytest.skip`; outside a test
that aborts collection unless `allow_module_level=True` is passed, so a plain
`pytest` run of the file died with

    Using pytest.skip outside of a test will skip the entire module.
    If that's your intention, pass `allow_module_level=True`.
    !!!! Interrupted: 1 error during collection !!!!

and took the rest of the session with it. The probe now catches the skip and
keeps the `pytestmark` skip.
"""

import os
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def _collect(*nodes: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    # Keep ``tests`` off ``sys.path``: it contains a ``kernels`` package that
    # would shadow the installed ``kernels`` dependency during collection.
    env["PYTHONPATH"] = str(REPO)
    return subprocess.run(
        [
            sys.executable,
            "-P",
            "-m",
            "pytest",
            *nodes,
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_gptaq_experiment_module_collects_without_a_scope():
    completed = _collect("tests/models/test_w4a_nvfp4_gptaq_experiment.py")

    assert "error during collection" not in completed.stdout, completed.stdout[-4000:]
    assert "allow_module_level" not in completed.stdout, completed.stdout[-4000:]
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-2000:]


def test_gptaq_experiment_does_not_interrupt_a_shared_session():
    """Collecting it next to another module must not drop that module."""

    completed = _collect(
        "tests/models/test_w4a_nvfp4_gptaq_experiment.py",
        "tests/models/test_llama3_2_w4a_nvfp4.py",
    )

    assert "Interrupted" not in completed.stdout, completed.stdout[-4000:]
    assert completed.returncode == 0, completed.stdout[-4000:]
