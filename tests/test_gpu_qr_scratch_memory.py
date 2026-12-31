# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.linalg._gpu_bridge import supported_device
from gptqmodel_torch.linalg._gpu_qr import qr


MIB = 1 << 20


@pytest.fixture
def gpu_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm is required")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty(0, device=device), kernel="qr"):
        pytest.skip("native QR requires RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    return device


def _peak_bytes(action):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = action()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak, result


def _output_bytes(q, r):
    return sum(t.untyped_storage().nbytes() for t in (q, r))


@pytest.mark.parametrize(
    "shape,allowance",
    [
        ((8, 256, 256), 256 * 1024),
        ((8, 512, 64), 512 * 1024),
        ((8, 64, 128), 128 * 1024),
    ],
)
def test_qr_peak_allocation_excludes_full_workspace(gpu_device, shape, allowance):
    generator = torch.Generator().manual_seed(347)
    matrix = torch.randn(shape, generator=generator, dtype=torch.float32).to(gpu_device)
    peak, (q, r) = _peak_bytes(lambda: qr(matrix))
    returned = _output_bytes(q, r)
    # HIP keeps one packed-reflector workspace for tall reduced inputs.
    # CUDA uses the in-place path and keeps the tighter budget.
    tall_reduced = matrix.shape[-2] > matrix.shape[-1]
    workspace = matrix.numel() * matrix.element_size() if torch.version.hip and tall_reduced else 0
    budget = allowance + workspace
    assert peak <= returned + budget, (
        f"QR peak {peak / MIB:.2f} MiB exceeded outputs {returned / MIB:.2f} MiB "
        f"plus {budget / MIB:.2f} MiB for shape {shape}"
    )


def test_qr_tall_reduced_graph_replay(gpu_device):
    if torch.version.hip:
        pytest.skip("tall reduced in-place QR is CUDA-only")
    stream = torch.cuda.Stream(device=gpu_device)
    with torch.cuda.stream(stream):
        matrix = torch.randn((8, 512, 64), dtype=torch.float32, device=gpu_device)
        q, r = qr(matrix)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            q, r = qr(matrix)
        matrix.normal_()
        graph.replay()
        torch.cuda.synchronize()
    product = q.double().cpu() @ r.double().cpu()
    original = matrix.double().cpu()
    assert (product - original).norm() / original.norm() < 1e-6
    identity = torch.eye(64, dtype=torch.float64)
    q_wide = q.double().cpu()
    assert (q_wide.mT @ q_wide - identity).norm() / identity.norm() < 1e-6
