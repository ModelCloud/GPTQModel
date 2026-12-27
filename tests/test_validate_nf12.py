# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Validation CLI backend selection contracts."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_validate_inkling2_nf12_tenstorrent_imports_and_interpolates(monkeypatch):
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts_dir))

    from gptqmodel_torch.inkling2_vision import _bilinear_taps
    from scripts import validate_inkling2_nf12_tenstorrent as validator

    assert validator._bilinear_taps is _bilinear_taps

    indices, weights = validator._bilinear_taps(4, 4, 8, 2)
    assert indices.shape == (16, 4)
    assert weights.shape == (16, 4)
    torch.testing.assert_close(weights.sum(-1), torch.ones(16))


def test_explicit_cuda_backend_reports_unavailable_native_kernel(monkeypatch):
    from gptqmodel.utils import nf12
    from scripts import validate_nf12

    monkeypatch.setattr(nf12, "load", lambda: False)
    monkeypatch.setattr(nf12, "last_error", lambda: "nvcc unavailable")

    with pytest.raises(RuntimeError, match="nvcc unavailable"):
        validate_nf12.backend_module("cuda", "cuda:0")


def test_auto_backend_uses_torch_for_cpu_even_when_cuda_extension_loads(monkeypatch):
    from gptqmodel.utils import nf12
    from scripts import validate_nf12

    def unexpected_probe():
        raise AssertionError("CPU validation must not probe the CUDA extension")

    monkeypatch.setattr(nf12, "load", unexpected_probe)

    assert validate_nf12.backend_module("auto", "cpu") == (None, "torch")


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_explicit_gpu_backend_rejects_cpu_device(backend):
    from scripts import validate_nf12

    with pytest.raises(ValueError, match="requires a CUDA/HIP device"):
        validate_nf12.backend_module(backend, "cpu")


def test_perf_helpers_synchronize_requested_gpu(monkeypatch):
    from scripts import validate_nf12

    observed = []
    tiny = validate_nf12.torch.ones(1)
    monkeypatch.setattr(validate_nf12.torch.cuda, "synchronize",
                        lambda device=None: observed.append(device))
    monkeypatch.setattr(validate_nf12.torch.cuda, "empty_cache", lambda: None)

    class _Event:
        # A CPU-only torch build exposes ``torch.cuda.Event`` as a dummy that
        # refuses construction; this test only observes synchronize targets.
        def __init__(self, enable_timing=False):
            pass

        def record(self, stream=None):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    monkeypatch.setattr(validate_nf12.torch.cuda, "Event", _Event)
    monkeypatch.setattr(validate_nf12.torch, "empty", lambda *args, **kwargs: tiny)
    monkeypatch.setattr(validate_nf12.torch, "randn", lambda *args, **kwargs: tiny)

    validate_nf12.timed(lambda: None, "cuda:1", warmup=0, iters=1)
    validate_nf12.measure_bandwidth("cuda:1")
    validate_nf12.measure_cache_size("cuda:1", repetitions=1)

    assert observed and set(observed) == {"cuda:1"}


def test_hip_perf_uses_native_encoder(monkeypatch):
    from gptqmodel.utils import nf12_codec
    from scripts import validate_nf12

    tiny = validate_nf12.torch.ones((1, 1), dtype=validate_nf12.torch.bfloat16)
    calls = []

    class Runtime:
        def encode(self, weight):
            calls.append(weight)
            return tiny, tiny, 0

        def decode(self, *args):
            return tiny

        def linear(self, *args):
            return tiny

    def timed_once(fn, *args, **kwargs):
        fn()
        return 1.0, 1.0

    monkeypatch.setattr(validate_nf12, "backend_module", lambda *args: (Runtime(), "hip"))
    monkeypatch.setattr(validate_nf12, "measure_bandwidth", lambda device: 1.0)
    monkeypatch.setattr(validate_nf12, "measure_cache_size", lambda device: (1.0, []))
    monkeypatch.setattr(validate_nf12, "timed", timed_once)
    monkeypatch.setattr(validate_nf12.torch.cuda, "get_device_properties", lambda device:
                        SimpleNamespace(major=12, minor=0, total_memory=1, multi_processor_count=1))
    monkeypatch.setattr(validate_nf12.torch.cuda, "get_device_name", lambda device: "test")
    monkeypatch.setattr(validate_nf12.torch, "randn", lambda *args, **kwargs: tiny)
    monkeypatch.setattr(nf12_codec, "encode", lambda *args: pytest.fail("CPU codec used for HIP perf"))

    results = {"device": {}, "perf": [], "notes": [], "backend": None}
    validate_nf12.run_perf("cuda:0", "hip", quick=True, results=results)

    assert len(calls) == 4
    assert results["backend"] == "hip"


def test_perf_only_failure_returns_nonzero_status(monkeypatch):
    from scripts import validate_nf12

    def fail_perf(*args):
        raise RuntimeError("native backend unavailable")

    monkeypatch.setattr(validate_nf12, "run_perf", fail_perf)
    monkeypatch.setattr(validate_nf12, "print_reports", lambda results: None)
    monkeypatch.setattr(sys, "argv", ["validate_nf12", "--backend", "cuda", "--perf-only"])

    assert validate_nf12.main() == 1
