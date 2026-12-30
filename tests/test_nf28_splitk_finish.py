# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 compensated CUDA split-K reduction and bias application."""

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA",
)


def _reference(parts, bias):
    # The old 256-output tile reduced even and odd splits separately.
    values = parts
    while len(values) > 2:
        values = values.view(-1, 2, 2, *parts.shape[1:])
        values = (values[:, 0] + values[:, 1]).flatten(0, 1)
    result = values[0] if len(values) == 1 else values[0] + values[1]
    return result if bias is None else result + bias


@pytest.mark.parametrize("split", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("biased", [False, True])
def test_cuda_finish_preserves_split_order_and_bias(split, biased, monkeypatch):
    pytest.importorskip("triton")
    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx import _nf28_splitk as backend

    monkeypatch.setattr(backend, "cutlass_finish", None)
    with torch.cuda.stream(torch.cuda.Stream()):
        parts = torch.randn(split, 7, 192, dtype=torch.float32, device="cuda")
        parts[0, 0, :3] = parts.new_tensor([float("nan"), float("inf"), -float("inf")])
        bias = parts.new_empty(193).normal_()[1:] if biased else None
        y = torch.empty_like(parts[0])
        backend._finish(parts, bias, y)
        torch.testing.assert_close(y, _reference(parts, bias), rtol=0, atol=0, equal_nan=True)


def test_cuda_finish_graph_uses_live_operands():
    pytest.importorskip("triton")
    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx._nf28_splitk import _finish

    parts = torch.randn(8, 32, 4096, dtype=torch.float32, device="cuda")
    bias = parts.new_empty(4096).normal_()
    y = torch.empty_like(parts[0])
    _finish(parts, bias, y)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _finish(parts, bias, y)
    parts.normal_()
    bias.normal_()
    graph.replay()
    torch.testing.assert_close(y, _reference(parts, bias), rtol=0, atol=0)


@pytest.mark.parametrize("m", [2, 7])
def test_cuda_finish_shared_by_gemv_and_prefill(m, monkeypatch):
    pytest.importorskip("triton")
    pytest.importorskip("cuda.bindings")
    from gptqmodel_nfx import _nf28_splitk as backend
    from gptqmodel_nfx._nf28_planes import NF28Planes
    from gptqmodel_nfx._nf28_triton import _gemv

    monkeypatch.setattr(backend, "cutlass_finish", None)
    # The planes encode a constant 1.0 with binary32 exponent 2*60+7.
    k, n = 256, 64
    planes = NF28Planes(
        torch.full((k, n), 7 << 11, dtype=torch.uint16, device="cuda"),
        torch.zeros((k, n), dtype=torch.uint8, device="cuda"),
        torch.zeros(k * n // 2, dtype=torch.uint8, device="cuda"),
        torch.empty(0, dtype=torch.int32, device="cuda"),
        tag=-1, exp_base=60, wmma_safe=True,
    )
    x = torch.ones(m, k, dtype=torch.float32, device="cuda")
    bias = torch.arange(n, dtype=x.dtype, device=x.device)
    fn = _gemv if m <= 4 else backend.linear
    torch.testing.assert_close(fn(x, planes, bias), (bias + k).expand(m, n), rtol=0, atol=0)
