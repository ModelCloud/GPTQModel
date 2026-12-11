# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for scripts/benchmark_rdna4_quant.py.

The dry-run path must emit the plan without touching a GPU (issue #7811), and
each stage must report its own peak VRAM instead of inheriting the high-water
mark of the stages before it (issue #7823).
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_rdna4_quant.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("benchmark_rdna4_quant", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_dry_run_prints_the_plan_without_a_gpu(bench, monkeypatch, capsys):
    """``--dry-run`` exits 0 and emits the JSON plan before any GPU work."""
    monkeypatch.setattr(sys, "argv", ["benchmark_rdna4_quant.py", "--dry-run"])

    assert bench.main() == 0

    output = capsys.readouterr().out
    plan = json.loads(output[output.index("{"):output.rindex("}") + 1])
    assert plan["mode"] == "dry-run"
    assert plan["script"] == "benchmark_rdna4_quant.py"
    assert plan["method"] == "gptq"
    assert plan["stages"]
    assert "rocm_quant_blas" in plan["kernel_policy"]


def test_peak_vram_is_reset_per_timed_stage(bench, monkeypatch):
    """A later, smaller stage must not report an earlier stage's peak."""

    class FakeCuda:
        def __init__(self) -> None:
            self.allocated = 0
            self.peak = 0
            self.resets = 0

        def synchronize(self, device=None) -> None:
            pass

        def reset_peak_memory_stats(self, device=None) -> None:
            self.resets += 1
            self.peak = self.allocated

        def memory_allocated(self, device=None) -> int:
            return self.allocated

        def max_memory_allocated(self, device=None) -> int:
            return self.peak

    cuda = FakeCuda()
    monkeypatch.setattr(bench, "torch", SimpleNamespace(cuda=cuda))

    def allocate(amount: int):
        def stage() -> int:
            cuda.allocated = amount
            cuda.peak = max(cuda.peak, amount)
            return amount

        return stage

    bench._timed("cuda:0", allocate(1000))
    # The first stage's transient allocation is released before the next one.
    cuda.allocated = 100
    bench._timed("cuda:0", allocate(110))

    assert cuda.resets == 2
    assert cuda.peak == 110
