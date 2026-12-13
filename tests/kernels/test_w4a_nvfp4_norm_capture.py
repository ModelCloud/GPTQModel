# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
from gptqmodel.nn_modules.qlinear.w4a_llama_stream import _norm_forward


@pytest.mark.cuda
@torch.inference_mode()
def test_nvfp4_code_preserving_norm_runs_without_a_host_scalar_read():
    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("PTX FP8 conversion for NVFP4 carrier packing is required")

    device = torch.device("cuda")
    x = torch.full((2, 128), 0.75, dtype=torch.bfloat16, device=device)
    x[0].zero_()
    scale = torch.full((), 0.125, dtype=torch.float32, device=device)
    carrier = pack_activation(x, "w4a_nvfp4", global_scale=scale, recipe="nvidia_headroom", reference=x)
    norm = SimpleNamespace(
        variance_epsilon=1e-5, _w4a_preserve_norm_codes=True,
        _w4a_norm_mode="w4a_nvfp4", _w4a_norm_recipe="nvidia_headroom",
    )
    x32 = x.float()
    oracle = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + norm.variance_epsilon)
    _norm_forward(norm, carrier)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        eager = _norm_forward(norm, carrier)
    assert not any(event.key == "aten::_local_scalar_dense" for event in profile.key_averages())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _norm_forward(norm, carrier)
    graph.replay()

    for result in (eager, captured):
        assert result.codes is carrier.codes
        assert result.scales is carrier.scales
        torch.testing.assert_close(result.exact(), oracle.bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(result.decode(torch.float32), oracle, rtol=1e-6, atol=1e-6)

    bad_factor = torch.full((x.shape[0],), float("nan"), device=x.device)
    with pytest.raises(ValueError, match="Token multipliers must be finite"):
        carrier.rescale_tokens(bad_factor)
    graph.replay()
    torch.testing.assert_close(captured.exact(), oracle.bfloat16(), rtol=0, atol=0)
