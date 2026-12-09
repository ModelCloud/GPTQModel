# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_audit_reports_published_marin_route_and_preserves_exact_key_gate(tmp_path):
    output = tmp_path / "coverage.json"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/audit_standalone_models.py"), "--require-all", "--json", str(output)],
        cwd=ROOT, capture_output=True, text=True, check=False, timeout=180,
    )
    assert completed.returncode == 1, completed.stderr
    rows = json.loads(output.read_text())
    marin = rows["marin"]
    assert marin["standalone_registered"] is False and marin["standalone_decoder"] is None
    assert "marin" in completed.stdout.rsplit("Missing: ", 1)[1].strip().split(", ")
    route = marin.get("published_checkpoint_route")
    assert route == {
        "repository": "marin-community/marin-32b-base",
        "revision": "f19b346615212ff9a6d92c10861a9cdb100cbf97",
        "model_type": "qwen3",
    }
    assert rows[route["model_type"]]["standalone_decoder"] == "gptqmodel_torch.llama.StandaloneQwen3"
    assert rows[route["model_type"]]["standalone_calibrated_gptq"] is True
    assert "marin uses qwen3" in completed.stdout


def test_raw_marin_metadata_still_rejected_by_standalone_load(tmp_path):
    from gptqmodel_torch import load_checkpoint

    (tmp_path / "config.json").write_text('{"model_type": "marin", "architectures": ["Qwen3ForCausalLM"]}')
    with pytest.raises(ValueError, match="Unsupported standalone decoder model_type='marin'"):
        load_checkpoint(tmp_path)
