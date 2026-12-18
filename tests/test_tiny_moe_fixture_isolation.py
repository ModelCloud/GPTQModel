# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Importing the tiny MoE fixture must not hide accelerators from later tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = [pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json
import os
import subprocess
import sys

sys.path.append("tests")


def visible_devices():
    return subprocess.check_output(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
        text=True,
    ).strip()


before_env = os.environ.get("CUDA_VISIBLE_DEVICES")
before_devices = visible_devices()

import test_tiny_moe_quant_smoke  # noqa: F401

after_env = os.environ.get("CUDA_VISIBLE_DEVICES")
after_devices = visible_devices()
print(json.dumps({
    "before_env": before_env,
    "after_env": after_env,
    "before_devices": before_devices,
    "after_devices": after_devices,
}))
"""


def test_importing_tiny_moe_fixture_does_not_hide_accelerators():
    env = dict(os.environ)
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(name, None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))

    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["after_env"] == payload["before_env"]
    assert payload["after_devices"] == payload["before_devices"]
