# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent rounding and gradient oracles for decoder normalization policies."""

import pytest
import torch

from gptqmodel.models.ports.native.falcon_h1.modeling_falcon_h1 import FalconH1RMSNormGated
from gptqmodel_torch.llama_layers import Float32GainRMSNorm, LlamaRMSNorm
from gptqmodel_torch.norm import GainOrder, scan_gate_output


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("wide_gain", [True, False])
@pytest.mark.parametrize("compile_graph", [False, True])
def test_gain_order_and_checkpoint_roundtrip(dtype, wide_gain, compile_graph):
    if compile_graph:
        # Each dtype pair needs distinct Dynamo guards for the same forward.
        torch.compiler.reset()
    rng = torch.Generator().manual_seed(321)
    x = torch.randn((3, 2, 128), generator=rng).to(dtype)[..., ::2].requires_grad_()
    gain = torch.randn((64,), generator=rng).to(torch.float32 if wide_gain else dtype)
    values = x.float()
    normalized = values * torch.rsqrt((values * values).mean(-1, keepdim=True) + 1e-5)
    early = gain * normalized.to(dtype)
    late = (gain * normalized).to(dtype)
    if dtype != torch.float32:
        assert (early != late).any()
    for cls, order, expected in (
        (LlamaRMSNorm, GainOrder.ROUND_BEFORE_GAIN, early),
        (Float32GainRMSNorm, GainOrder.ROUND_AFTER_GAIN, late),
    ):
        norm = cls(64, eps=1e-5).to(gain.dtype)
        norm.load_state_dict({"weight": gain}, strict=True)
        assert norm.gain_order is order
        assert list(norm.state_dict()) == ["weight"]
        run = torch.compile(norm, backend="eager", fullgraph=True) if compile_graph else norm
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = run(x)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        actual_grad, = torch.autograd.grad(result.sum(), x)
        expected_grad, = torch.autograd.grad(expected.sum(), x, retain_graph=True)
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scan_gate_output_preserves_accumulator(before, dtype):
    norm = FalconH1RMSNormGated(8, 4, 1e-6, before).to(dtype)
    scan = torch.tensor([[[[1e5, -1e5, 1.0, 0.25], [1e-5, -1e-5, 1.125, 0.8125]]]])
    gate = torch.linspace(-2, 3, 8).reshape(1, 1, 8).to(dtype)
    gate32 = torch.nn.functional.silu(gate.float())
    values = scan if before else scan * gate32.reshape_as(scan)
    normalized = values * torch.rsqrt((values * values).mean(-1, keepdim=True) + 1e-6)
    expected = normalized.flatten(-2)
    if before:
        expected = expected * gate32
    actual = scan_gate_output(scan, gate, norm, dtype)
    torch.testing.assert_close(actual, expected.to(dtype), atol=0, rtol=0)
    if dtype == torch.float16:
        assert not torch.isfinite(norm(scan.to(dtype).flatten(-2), gate)).all()
