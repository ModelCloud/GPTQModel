# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Importing GPT-QModel must preserve caller device-visibility variables.

Every case runs in a fresh interpreter because the environment is
process-global and the previous implementation mutated it during import.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch


pytestmark = [pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEVICE_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
)

_PROBE = r"""
import json
import os
import subprocess
import sys

VARS = ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")

before = {name: os.environ.get(name) for name in VARS}

import gptqmodel  # noqa: F401 - the import under test

after = {name: os.environ.get(name) for name in VARS}

child_code = (
    "import json, os; "
    "print(json.dumps({name: os.environ.get(name) for name in %r}))" % (VARS,)
)
child = subprocess.run(
    [sys.executable, "-c", child_code],
    capture_output=True,
    text=True,
    check=True,
)

print(json.dumps({
    "before": before,
    "after": after,
    "child": json.loads(child.stdout.strip().splitlines()[-1]),
}))
"""


def _run_probe(**visibility: str) -> dict:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in DEVICE_ENV_VARS
    }
    env.update(visibility)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(REPO_ROOT) if not pythonpath else f"{REPO_ROOT}{os.pathsep}{pythonpath}"
    )

    proc = subprocess.run(
        [sys.executable, "-u", "-c", textwrap.dedent(_PROBE)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    payload["warnings"] = (proc.stdout + proc.stderr).count("ROCm may filter devices twice")
    return payload


@pytest.mark.parametrize(
    "visibility",
    [
        {"CUDA_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "1,2"},
        {"CUDA_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0"},
        {"ROCR_VISIBLE_DEVICES": "1"},
        {"CUDA_VISIBLE_DEVICES": "0"},
    ],
    ids=["cuda-and-rocr", "all-visibility", "rocr-only", "cuda-only"],
)
def test_import_preserves_device_visibility(visibility):
    payload = _run_probe(**visibility)

    expected = {name: visibility.get(name) for name in DEVICE_ENV_VARS}
    assert payload["before"] == expected
    assert payload["after"] == expected
    assert payload["child"] == expected
    combined = "CUDA_VISIBLE_DEVICES" in visibility and "ROCR_VISIBLE_DEVICES" in visibility
    assert payload["warnings"] == int(torch.version.hip is not None and combined)
