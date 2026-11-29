# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The GIL ledger probe must not report hardware absence as an API ERROR (#6319).

``scripts/gil0_api_probe.py`` regenerates the tables in
``pytorch_gil_0_compat.md``. On a CPU-only host the ``Tensor.index_select row
gather`` probe raised ``RuntimeError: No CUDA GPUs are available`` and the
ledger recorded ``ERROR`` — which reads as "this API is not thread-safe" when
the machine simply has no GPU. The probe also picked its device with
``% 2``, so a one-GPU host was handed ``cuda:1`` on the second invocation.

Both are probe-script faults. The probe must SKIP without a GPU and stay on a
device that exists.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "gil0_api_probe.py"
PROBE = "Tensor.index_select row gather"


def _run_probe(only: str, env_extra: dict) -> dict:
    env = dict(os.environ)
    env.update(env_extra)
    env.setdefault("GPTQMODEL_DISABLE_GIL_WARNING", "1")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--only", only],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = completed.stdout[completed.stdout.index("{"):]
    return json.loads(payload)["results"][only]


def test_index_select_probe_skips_without_a_gpu():
    result = _run_probe(PROBE, {"CUDA_VISIBLE_DEVICES": ""})

    assert result["status"] == "SKIP", result
    assert "GPU" in result.get("detail", "")


def test_probe_source_does_not_hardcode_two_devices():
    source = SCRIPT.read_text(encoding="utf-8")

    assert "embedding_row_next_device[0] % 2" not in source
    assert "_gpu_count()" in source
