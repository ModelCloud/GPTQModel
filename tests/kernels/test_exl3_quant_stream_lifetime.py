# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""EXL3 quantizer cross-stream lifetime and pinned staging checks."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as exl3_quantize


def _require_cuda_quantizer():
    from tests.accelerator_gates import requires_nvidia_cuda

    if not requires_nvidia_cuda():
        pytest.skip("requires NVIDIA CUDA")
    from gptqmodel.exllamav3.ext import exllamav3_runtime_available, exllamav3_runtime_error

    if not exllamav3_runtime_available():
        pytest.skip(f"EXL3 native extension unavailable: {exllamav3_runtime_error()}")
    return exl3_quantize.quantize_exl3


@pytest.mark.cuda
def test_get_pinned_is_thread_local_without_cross_thread_aliasing():
    _require_cuda_quantizer()
    barrier = threading.Barrier(4)

    def worker(idx: int):
        barrier.wait()
        a, b, c = exl3_quantize.get_pinned(16 + idx * 4)
        return a.data_ptr(), b.data_ptr(), c.data_ptr(), a.shape[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))

    assert len({r[0] for r in results}) == 4
    assert len({r[1] for r in results}) == 4
    assert len({r[2] for r in results}) == 4
    assert [r[3] for r in results] == [16, 20, 24, 28]


@pytest.mark.cuda
def test_quantize_exl3_records_quant_stream_and_matches_concurrent_runs(monkeypatch):
    """Caller-stream weight and H (whose storage becomes L) must be recorded on the
    quant stream before they are freed, and concurrent calls must stay bit-exact."""
    quantize_exl3 = _require_cuda_quantizer()
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(55)
    w = torch.randn((256, 256), generator=gen, dtype=torch.float32) * 0.05
    h = torch.eye(256, dtype=torch.float32) * 256.0

    def args():
        return {"K": 4, "devices": [device], "apply_out_scales": True, "sigma_reg": 0.025, "seed": 787, "mul1": True}

    recorded = []
    original = torch.Tensor.record_stream

    def spy(self, stream):
        if self.ndim == 2 and tuple(self.shape) == (256, 256):
            recorded.append(stream)
        return original(self, stream)

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "record_stream", spy)
        _, _, ref = quantize_exl3(
            weight=w.to(device),
            H_data={"H": h.to(device), "count": 256, "finalized": False, "single_use": True},
            quant_args=args(),
            return_weight_q=False,
        )
    quant_stream = exl3_quantize.get_quant_stream(device)
    assert sum(stream == quant_stream for stream in recorded) >= 2

    barrier = threading.Barrier(3)

    def run_once(_idx: int):
        barrier.wait()
        _, _, tensors = quantize_exl3(
            weight=w.to(device),
            H_data={"H": h.to(device), "count": 256, "finalized": False, "single_use": True},
            quant_args=args(),
            return_weight_q=False,
        )
        torch.cuda.synchronize(device)
        return {key: value.cpu() for key, value in tensors.items()}

    with ThreadPoolExecutor(max_workers=3) as pool:
        outputs = list(pool.map(run_once, range(3)))

    for out in outputs:
        for key in ("trellis", "suh", "svh"):
            assert torch.equal(out[key], ref[key].cpu())
