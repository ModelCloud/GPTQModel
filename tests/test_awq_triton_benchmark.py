import pytest


pytest.importorskip("tabulate")

from gptqmodel.quantization.awq.modules.triton.scheduler import AwqTritonPlan
from scripts.benchmark_awq_triton_fp32_ab import _module_forward


class _FakeModule:
    def __init__(self):
        self.calls = []

    def __call__(self, entry):
        self.calls.append((self.awq_triton_schedule_mode, self.awq_triton_schedule))
        return entry


def test_module_benchmark_sets_and_clears_explicit_schedule():
    module = _FakeModule()
    candidate = AwqTritonPlan("fused", 16, 64, 64, 1, 4, 2)

    assert _module_forward(module, "selected", "auto", candidate) == "selected"
    assert _module_forward(module, "legacy", "legacy", None) == "legacy"
    assert module.calls == [("auto", candidate), ("legacy", None)]


def test_benchmark_help_without_triton():
    import subprocess
    import sys

    script = """
import sys
sys.modules["triton"] = None
from scripts import benchmark_awq_triton_fp32_ab, benchmark_paro_triton_ab, benchmark_kernel_prefix
for benchmark in (benchmark_awq_triton_fp32_ab, benchmark_paro_triton_ab):
    sys.argv = [benchmark.__name__, "--help"]
    try:
        benchmark.main()
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected argparse to exit after printing help")
"""
    subprocess.run([sys.executable, "-c", script], check=True)
