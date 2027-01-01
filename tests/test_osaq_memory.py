# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""OSAQ bounded-scratch regressions and numerical parity guards."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.quantization import osaq
from gptqmodel.quantization.config import GPTQConfig, OSAQConfig
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.quantization.osaq import osaq_preprocess


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_peak_script(script: str) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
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


def test_bounded_symmetrization_and_row_chunks_match_full_reference(monkeypatch):
    rows, columns = 48, 12
    generator = torch.Generator().manual_seed(1009)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float64)
    base = factor.T @ factor + torch.eye(columns, dtype=torch.float64)
    skew = torch.triu(
        torch.randn((columns, columns), generator=generator, dtype=torch.float64),
        diagonal=1,
    )
    hessian = base + 0.1 * (skew - skew.T)
    weight_before = weight.clone()
    hessian_before = hessian.clone()

    # Force several symmetry blocks and row chunks.
    monkeypatch.setattr(osaq, "_WORK_BYTES", 4 * (columns + 2) * 8)
    actual = osaq_preprocess(
        weight,
        hessian,
        gamma=0.2,
        temperature=0.2,
        mu1=1e-3,
        mu2=2e-3,
        return_aux=True,
    )

    monkeypatch.setattr(osaq, "_WORK_BYTES", 1 << 30)
    expected = osaq_preprocess(
        weight,
        hessian,
        gamma=0.2,
        temperature=0.2,
        mu1=1e-3,
        mu2=2e-3,
        return_aux=True,
    )

    # Different row-chunk shapes change the BLAS batch geometry, so allow
    # FP64 rounding noise while the basis and per-row coefficients stay exact.
    torch.testing.assert_close(actual.weight, expected.weight, atol=1e-12, rtol=1e-12)
    assert torch.equal(actual.coefficients, expected.coefficients)
    assert torch.equal(actual.basis, expected.basis)
    assert actual.k == expected.k
    assert torch.equal(weight, weight_before)
    assert torch.equal(hessian, hessian_before)


def test_owned_handoffs_match_public_solver_and_keep_late_guards(monkeypatch):
    rows, columns = 32, 16
    generator = torch.Generator().manual_seed(1013)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64)
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float64)
    hessian = factor.T @ factor + torch.eye(columns, dtype=torch.float64)
    kwargs = {
        "gamma": 0.2,
        "temperature": 0.2,
        "mu1": 1e-3,
        "mu2": 2e-3,
        "return_aux": True,
    }
    public = osaq_preprocess(weight, hessian, **kwargs)

    weight_buffer = weight.clone()
    owned_hessian = hessian.clone()
    owned = osaq_preprocess(
        weight_buffer,
        owned_hessian,
        _hessian_owned=True,
        _output_buffer=weight_buffer,
        **kwargs,
    )
    assert owned.weight is weight_buffer
    assert torch.equal(owned.weight, public.weight)
    assert torch.equal(owned.coefficients, public.coefficients)
    assert torch.equal(owned.basis, public.basis)
    assert owned.k == public.k

    # A non-finite value in a late chunk must still be rejected after the
    # working weight and Hessian are handed to the solver.
    monkeypatch.setattr(osaq, "_WORK_BYTES", 4 * (columns + 2) * 8)
    wide = torch.zeros((rows, columns), dtype=torch.float64)
    wide[-1, 0] = 1e300
    with pytest.raises(ValueError, match="after dtype conversion"):
        osaq_preprocess(
            wide,
            hessian,
            work_dtype=torch.float32,
            _output_buffer=wide,
            **kwargs,
        )

    with pytest.raises(ValueError, match="output buffer"):
        osaq_preprocess(
            weight,
            hessian,
            _output_buffer=torch.empty((rows, columns + 1), dtype=torch.float64),
            **kwargs,
        )


def test_scalar_extractions_do_not_scale_with_output_rows():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Count(TorchDispatchMode):
        def __init__(self):
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._local_scalar_dense.default:
                self.count += 1
            return func(*args, **(kwargs or {}))

    columns = 128
    hessian = torch.eye(columns, dtype=torch.float64) * 1.0
    hessian[:8, :8] *= 1e-6
    generator = torch.Generator().manual_seed(11890)
    base = torch.randn((256, columns), generator=generator, dtype=torch.float64) * 1.0

    def run(rows):
        weight = base[:rows]
        with Count() as counter:
            result = osaq_preprocess(weight, hessian, device=weight.device)
        return counter.count, result

    small_count, small = run(16)
    large_count, large = run(256)

    assert small.k == large.k == columns
    assert large_count <= small_count + 32
    assert large_count < 96
    torch.testing.assert_close(large.weight[:16], small.weight, atol=1e-10, rtol=1e-10)
    assert large.max_residual <= 1e-8


def test_public_solver_keeps_autograd_path():
    rows, columns = 4, 5
    generator = torch.Generator().manual_seed(1017)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64, requires_grad=True)
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float64)
    hessian = factor.T @ factor + torch.eye(columns, dtype=torch.float64)

    result = osaq_preprocess(weight, hessian, gamma=0.2, temperature=0.2)
    assert result.weight.requires_grad
    result.weight.sum().backward()
    assert weight.grad is not None
    assert torch.isfinite(weight.grad).all()


def test_awq_osaq_padded_features_stay_a_strided_view_and_match_unpadded():
    generator = torch.Generator().manual_seed(1019)
    feature = torch.randn((2, 24, 18), generator=generator, dtype=torch.float64)

    rows = AWQProcessor._osaq_feature_rows(
        feature,
        original_cols=16,
        padded_cols=18,
        module_label="proj",
    )
    assert rows.shape == (48, 16)
    assert rows.untyped_storage().data_ptr() == feature.untyped_storage().data_ptr()
    assert not rows.is_contiguous()
    assert torch.equal(rows, feature.reshape(-1, 18)[:, :16])

    # Padding columns must not participate in the Hessian or row softmax.
    feature[..., 16:] = 1e6
    weight = torch.randn((17, 18), generator=generator, dtype=torch.float64) * 0.1
    weight[:, 16:].zero_()
    cfg = OSAQConfig(gamma=0.2, temperature=0.1, dtype="float64")

    padded_named = SimpleNamespace(name="proj", full_name="proj", layer_index=0, state={})
    unpadded_named = SimpleNamespace(name="proj", full_name="proj", layer_index=0, state={})
    processor = object.__new__(AWQProcessor)
    padded = processor._apply_osaq_to_module(
        padded_named,
        "proj",
        {"proj": feature},
        weight,
        16,
        cfg=cfg,
    )
    unpadded = processor._apply_osaq_to_module(
        unpadded_named,
        "proj",
        {"proj": feature[..., :16].contiguous()},
        weight[:, :16].contiguous(),
        16,
        cfg=cfg,
    )
    assert torch.equal(padded[:, :16], unpadded)
    assert torch.equal(padded[:, 16:], torch.zeros((17, 2), dtype=torch.float64))
    assert padded_named.state["osaq_diagnostics"] == unpadded_named.state["osaq_diagnostics"]


def test_awq_osaq_hessian_chunks_and_rejects_late_nonfinite(monkeypatch):
    generator = torch.Generator().manual_seed(1021)
    rows = torch.randn((96, 16), generator=generator, dtype=torch.float64)
    monkeypatch.setattr(
        "gptqmodel.looper.awq_processor._OSAQ_HESSIAN_CHUNK_BYTES",
        4 * 16 * 8,
    )
    hessian = AWQProcessor._osaq_hessian_from_rows(
        rows,
        module_label="proj",
        work_dtype=torch.float64,
    )
    expected = rows.T @ rows / float(rows.shape[0])
    torch.testing.assert_close(hessian, expected, atol=1e-12, rtol=1e-12)

    bad = rows.clone()
    bad[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        AWQProcessor._osaq_hessian_from_rows(
            bad,
            module_label="proj",
            work_dtype=torch.float64,
        )


@pytest.mark.parametrize("pad_cols", [0, 2], ids=["unpadded", "tp-padded"])
def test_gptq_osaq_writes_corrected_rows_into_owned_working_weight(pad_cols):
    rows, columns = 24, 12
    generator = torch.Generator().manual_seed(1031)
    hessian = torch.randn((columns, columns), generator=generator, dtype=torch.float64)
    hessian = hessian.T @ hessian + torch.eye(columns, dtype=torch.float64)
    weight = torch.randn((rows, columns + pad_cols), generator=generator, dtype=torch.float64)
    if pad_cols:
        weight[:, columns:].zero_()
    layer = nn.Linear(columns + pad_cols, rows, bias=False, dtype=torch.float64)
    qcfg = GPTQConfig(
        bits=4,
        group_size=4,
        sym=True,
        desc_act=False,
        act_group_aware=False,
        osaq=OSAQConfig(gamma=0.2, temperature=0.1, dtype="float64"),
        fallback=None,
        offload=OffloadConfig(enabled=False),
        mse=0,
    )
    task = GPTQ(layer, qcfg=qcfg)
    task.H = hessian
    task._original_columns = columns
    task._tp_pad_cols = pad_cols

    source = weight.clone()
    expected = osaq_preprocess(
        source[:, :columns],
        hessian,
        gamma=0.2,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
        work_dtype=torch.float64,
        hessian_scale=0.5,
    ).weight
    actual = task._osaq_preprocess_weight(weight)
    assert actual.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    assert torch.equal(actual[:, :columns], expected)
    if pad_cols:
        assert torch.equal(actual[:, columns:], torch.zeros((rows, pad_cols), dtype=torch.float64))


def test_osaq_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, threading, time, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
from gptqmodel.quantization.osaq import osaq_preprocess
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
torch.set_num_threads(4)
rows, cols = 4096, 1024
gen = torch.Generator().manual_seed(2026)
x = torch.randn((cols, 256), generator=gen, dtype=torch.float32)
hessian = (x @ x.T) / 256
hessian.diagonal().add_(1e-2)
del x
weight = torch.randn((rows, cols), generator=gen, dtype=torch.float16)
gc.collect()
base = rss()
peak = [base]
stop = [False]
def sampler():
    while not stop[0]:
        value = rss()
        if value > peak[0]:
            peak[0] = value
        time.sleep(0.001)
thread = threading.Thread(target=sampler)
thread.start()
result = osaq_preprocess(
    weight,
    hessian,
    gamma=1e-4,
    temperature=0.1,
    mu1=1e-3,
    mu2=1e-3,
    work_dtype=torch.float64,
    hessian_scale=1.0,
)
stop[0] = True
thread.join()
assert torch.isfinite(result.weight).all()
print(peak[0] - base)
"""
    peak_kb = _run_peak_script(script)
    assert peak_kb < 150 * 1024


def test_awq_osaq_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, threading, time, torch
from types import SimpleNamespace
sys.path.insert(0, {str(REPO_ROOT)!r})
from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.quantization.config import OSAQConfig
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
torch.set_num_threads(4)
rows, cols, feat_rows = 2048, 1024, 2048
gen = torch.Generator().manual_seed(2026)
feature = torch.randn((feat_rows, cols), generator=gen, dtype=torch.float16)
weight = torch.randn((rows, cols), generator=gen, dtype=torch.float16)
named = SimpleNamespace(name="proj", full_name="proj", layer_index=0, state={{}})
processor = object.__new__(AWQProcessor)
cfg = OSAQConfig(gamma=1e-4, temperature=0.1, dtype="float64")
gc.collect()
base = rss()
peak = [base]
stop = [False]
def sampler():
    while not stop[0]:
        value = rss()
        if value > peak[0]:
            peak[0] = value
        time.sleep(0.001)
thread = threading.Thread(target=sampler)
thread.start()
got = processor._apply_osaq_to_module(
    named,
    "proj",
    {{"proj": feature}},
    weight,
    cols,
    cfg=cfg,
)
stop[0] = True
thread.join()
assert torch.isfinite(got).all()
print(peak[0] - base)
"""
    peak_kb = _run_peak_script(script)
    assert peak_kb < 120 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_osaq_peak_memory_bounded_cuda():
    rows, columns = 4096, 1024
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(2026)
    factor = torch.randn((columns, 256), generator=generator, device=device, dtype=torch.float32)
    hessian = (factor @ factor.T) / 256
    hessian.diagonal().add_(1e-2)
    del factor
    weight = torch.randn((rows, columns), generator=generator, device=device, dtype=torch.float16)

    # Warm cuBLAS/cuSOLVER before measuring tensor allocations.
    warm_weight = torch.randn((8, 64), device=device, dtype=torch.float16)
    warm_hessian = torch.eye(64, device=device, dtype=torch.float32)
    osaq_preprocess(warm_weight, warm_hessian, device=device)
    del warm_weight, warm_hessian
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)

    result = osaq_preprocess(
        weight,
        hessian,
        gamma=1e-4,
        temperature=0.1,
        mu1=1e-3,
        mu2=1e-3,
        work_dtype=torch.float64,
        device=device,
        hessian_scale=1.0,
    )
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    assert torch.isfinite(result.weight).all()
    assert peak < 90 * 1024 * 1024, f"CUDA peak was {peak / 1048576:.1f} MiB"
