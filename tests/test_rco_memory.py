# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""RCO reconstruction scratch bounds, interpolation reuse and numerical parity."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import gptqmodel.quantization.rco_formats as rco_formats
from gptqmodel.quantization.rco import InterpolatedLlamaLayers
from gptqmodel.quantization.rco_formats import (
    RCOFormatError,
    reconstruction_scores,
    relative_reconstruction_error,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024


def _run_memory_script(script: str) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return int(lines[-1])


def _fp64_oracle(reference, dequantized, hessian):
    with torch.no_grad():
        ref = reference.double()
        err = dequantized.double() - ref
        if hessian is None:
            numerator = err.pow(2).sum()
            denominator = ref.pow(2).sum()
        else:
            h = hessian.double()
            numerator = ((err @ h) * err).sum()
            denominator = ((ref @ h) * ref).sum()
        return float(numerator / denominator)


@pytest.mark.parametrize("with_hessian", [False, True])
def test_chunked_reconstruction_energies_match_fp64_oracle(monkeypatch, with_hessian):
    """Chunked row/column accumulation stays within FP64 oracle rounding."""
    torch.manual_seed(17)
    reference = torch.randn(12, 16, dtype=torch.float32).t().contiguous().t()
    dequantized = (reference + 0.05 * torch.randn(12, 16, dtype=torch.float32)).to(
        torch.float16
    )
    if with_hessian:
        basis = torch.randn(16, 8, dtype=torch.float32)
        hessian = basis @ basis.t()
        hessian.requires_grad_(True)
    else:
        hessian = None
    # Force multiple row chunks and multiple Hessian column chunks.
    monkeypatch.setattr(rco_formats, "_RECONSTRUCTION_CHUNK_ELEMENTS", 16, raising=False)

    expected = _fp64_oracle(reference, dequantized, hessian)
    actual = relative_reconstruction_error(reference, dequantized, hessian)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)

    options = (1, 2, 3)

    def quantize(option):
        return (reference.float() + 0.01 * option).to(torch.float16)

    scores = reconstruction_scores(reference, quantize, options, hessian=hessian)
    oracle = torch.tensor(
        [-_fp64_oracle(reference, quantize(option), hessian) for option in options],
        dtype=torch.float32,
    )
    torch.testing.assert_close(scores, oracle, rtol=1e-6, atol=1e-12)


def test_reconstruction_error_boundaries_survive_chunking(monkeypatch):
    monkeypatch.setattr(rco_formats, "_RECONSTRUCTION_CHUNK_ELEMENTS", 16, raising=False)
    zero = torch.zeros(8, 16)
    assert relative_reconstruction_error(zero, zero, torch.eye(16)) == 0.0
    with pytest.raises(RCOFormatError):
        relative_reconstruction_error(zero, torch.ones(8, 16), torch.eye(16))
    weight = torch.full((8, 16), 2.0**-60)
    assert relative_reconstruction_error(weight, torch.zeros_like(weight)) == 1.0


def test_reconstruction_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
def hwm():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
from gptqmodel.quantization import rco_formats
torch.set_num_threads(4)
torch.manual_seed(0)
reference = torch.randn(4096, 4096, dtype=torch.float16)
dequantized = (reference.float() + 0.01).to(torch.float16)
hessian = torch.eye(4096, dtype=torch.float32)
gc.collect()
baseline = hwm()
value = rco_formats.relative_reconstruction_error(reference, dequantized, hessian)
assert 0.0 <= value < 1.0
print(hwm() - baseline)
"""
    peak_kb = _run_memory_script(script)
    # Unchunked FP64 scoring peaks near 768 MiB above the inputs; bounded chunks
    # keep the transient well under 220 MiB.
    assert peak_kb < 220 * 1024, f"CPU peak {peak_kb / 1024:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_reconstruction_peak_memory_bounded_cuda():
    torch.manual_seed(0)
    device = torch.device("cuda")
    reference = torch.randn(4096, 4096, dtype=torch.bfloat16, device=device)
    dequantized = (reference.float() + 0.01).to(torch.bfloat16)
    hessian = torch.eye(4096, device=device)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    value = relative_reconstruction_error(reference, dequantized, hessian)
    torch.cuda.synchronize()
    single_peak = torch.cuda.max_memory_allocated() - baseline
    assert 0.0 <= value < 1.0
    assert single_peak < 192 * MIB, f"single peak {single_peak / MIB:.1f} MiB"

    options = (1, 2, 3)

    def quantize(option):
        return (reference.float() + 0.01 * option).to(torch.bfloat16)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    scores = reconstruction_scores(reference, quantize, options, hessian=hessian)
    torch.cuda.synchronize()
    scores_peak = torch.cuda.max_memory_allocated() - baseline
    assert torch.isfinite(scores).all()
    assert scores_peak < 288 * MIB, f"scores peak {scores_peak / MIB:.1f} MiB"


def test_interpolation_setup_reuses_reference_candidate_storage():
    """No second full-size clone is retained for the parametrized original."""
    torch.manual_seed(0)
    dtype = torch.float16
    candidates = [torch.randn(256, 256, dtype=dtype) for _ in range(3)]
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(256, 256, bias=False, dtype=dtype)
    model.proj.weight.data.copy_(candidates[-1])
    owner = InterpolatedLlamaLayers(
        model,
        {"proj": [candidate.clone() for candidate in candidates]},
        torch.ones(3),
        torch.tensor([2.0, 3.0, 4.0]),
        control_device="cpu",
    ).setup()
    try:
        reference = owner.candidates("proj")[owner.reference_index()]
        original = model.proj.parametrizations.weight.original
        assert original.data_ptr() == reference.data_ptr()
        owner.set_probs(torch.tensor([[0.0, 0.0, 1.0]]))
        with torch.no_grad():
            output = model.proj(torch.ones(4, 256, dtype=dtype))
        assert output.dtype is dtype
        assert bool(torch.isfinite(output).all())
    finally:
        owner.cleanup()
    assert torch.equal(model.proj.weight, candidates[-1])
