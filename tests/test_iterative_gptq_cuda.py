# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import GPTQConfig, IterativeGPTQConfig
from gptqmodel.quantization import gptq_cuda
from gptqmodel.quantization.iterative_gptq import IterativeGPTQ
from gptqmodel.quantization.quantizer import _mse_shrink_grid


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")


@pytest.fixture(scope="module")
def ops():
    residuals = gptq_cuda.iterative_residuals_op()
    dot = gptq_cuda.iterative_group_dot_op()
    if residuals is None or dot is None:
        pytest.skip("Iterative CUDA extension unavailable")
    return residuals, dot


@pytest.mark.parametrize("rows,groups", [(1, 1), (7, 3), (32, 16), (1024, 8)])
def test_group_dot_strided_tail(ops, rows, groups):
    _, dot = ops
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        a = torch.randn(rows, groups, 128, device="cuda", dtype=torch.double)
        b = torch.randint(-8, 8, (rows, groups + 1, 128), dtype=torch.int8, device="cuda")[:, 1:]
        expected = (a * b).sum(-1)
        assert torch.equal(dot(a, b), expected)
        assert torch.equal(dot(a, b), expected)


@pytest.mark.parametrize("maxq", [7, 15])
@pytest.mark.parametrize("weighted", [False, True])
def test_grid_residuals_and_winners(ops, maxq, weighted):
    residuals, _ = ops
    x = torch.randn(17, 256, device="cuda")[:, :128]
    x[0, :4] = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=x.device)
    scales = torch.rand(9, 17, device=x.device)
    scales[:2] = 1
    zeros = torch.full_like(scales, (maxq + 1) // 2)
    weights = torch.rand(128, device=x.device) if weighted else None
    norm = torch.full((17,), 2.0, device=x.device)
    lo, hi = (torch.ones_like(scales), zeros + 1) if weighted else (None, None)
    codes = (x / scales[..., None]).round() + zeros[..., None]
    codes = codes.clamp(lo[..., None], hi[..., None]) if weighted else codes.clamp(0, maxq)
    expected = ((((codes - zeros[..., None]) * scales[..., None]) - x).abs() / 2).square()
    if weighted:
        expected *= weights
    assert torch.equal(residuals(x, scales, zeros, norm, weights, lo, hi, maxq), expected)
    scales[3] = 0
    scales[4] = torch.nan
    kwargs = {
        "maxq_value": maxq, "groupwise": False, "guard_zero_scale": True, "scale": scales[0], "zero": zeros[0],
        "value_limit": 2.0 if weighted else None, "column_weights": weights,
    }
    ref = _mse_shrink_grid(x, scales, zeros, 2.0, **kwargs)
    actual = _mse_shrink_grid(x, scales, zeros, 2.0, iterative=True, **kwargs)
    assert all(torch.equal(a, b) for a, b in zip(ref, actual))


def test_cuda_layout_guards(ops):
    residuals, dot = ops
    a = torch.empty(1, 1, 128, device="cuda", dtype=torch.double)
    b = torch.zeros_like(a, dtype=torch.int8)
    assert dot(a[:0], b[:0]).shape == (0, 1)
    with pytest.raises(RuntimeError):
        dot(a, b[..., :-1])
    with pytest.raises(RuntimeError):
        dot(a, torch.zeros(129, device="cuda", dtype=torch.int8)[1:].view_as(b))
    s = torch.ones(1, 1, device="cuda")
    with pytest.raises(RuntimeError):
        residuals(a.float()[0], s, s, s, None, s, None, 15)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("mode", ["mirror", "symmetric"])
@torch.no_grad()
def test_native_matches_eager_refinement(ops, monkeypatch, bits, mode):
    dtype = torch.float16 if bits == 3 else torch.float32
    layer = torch.nn.Linear(384, 129, bias=False, device="cuda", dtype=dtype)
    layer.weight[:, :128].mul_(0.001)
    x = torch.randn(768, 384, device="cuda", dtype=dtype)
    x[:, 128:256] += 0.7 * x[:, :128]
    calls = set()

    def observe(name, op):
        def run(*args):
            calls.add(name)
            return op(*args)
        return run

    def solve():
        cfg = GPTQConfig(bits=bits, iterative=IterativeGPTQConfig(max_rounds=3, mode=mode), offload_to_disk=False)
        task = IterativeGPTQ(layer, cfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(x, layer(x))
        result = task.quantize()
        task.release_replay_pack()
        return result[:4], result[5], task.iterative_gptq_diagnostics

    monkeypatch.setattr(gptq_cuda, "iterative_residuals_op", lambda: observe("score", ops[0]))
    monkeypatch.setattr(gptq_cuda, "iterative_group_dot_op", lambda: observe("dot", ops[1]))
    native = solve()
    assert calls == {"score", "dot"}
    monkeypatch.setattr(gptq_cuda, "iterative_residuals_op", lambda: None)
    monkeypatch.setattr(gptq_cuda, "iterative_group_dot_op", lambda: None)
    eager = solve()
    assert all(torch.equal(a, b) for a, b in zip(native[0], eager[0]))
    assert native[1:] == eager[1:]
