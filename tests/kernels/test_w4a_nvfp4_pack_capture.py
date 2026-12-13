# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
from gptqmodel.nn_modules.qlinear.w4a_boundary import NVFP4BoundaryQuantizer


@pytest.mark.cuda
@pytest.mark.parametrize("calibrated", [True, False])
@torch.inference_mode()
def test_nvfp4_activation_global_scale_does_not_read_cuda_scalars(calibrated):
    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("PTX FP8 conversion for NVFP4 carrier packing is required")

    device = torch.device("cuda")
    x = torch.full((2, 128), 0.75, dtype=torch.bfloat16, device=device)
    x[0].zero_()
    boundary = NVFP4BoundaryQuantizer("test.boundary", device, scale=0.125 if calibrated else None)

    def pack():
        return boundary(x, "w4a_nvfp4", recipe="nvidia_headroom", reference=x)

    eager = pack()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        pack()
    assert not any(event.key == "aten::_local_scalar_dense" for event in profile.key_averages())

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = pack()
    graph.replay()
    torch.testing.assert_close(captured.codes.view(torch.uint8), eager.codes.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(captured.scales.view(torch.uint8), eager.scales.view(torch.uint8), rtol=0, atol=0)
    torch.testing.assert_close(captured.global_scale, eager.global_scale, rtol=0, atol=0)
    torch.testing.assert_close(captured.decode(), x, rtol=0 if calibrated else 0.01, atol=0)


@pytest.mark.cuda
@torch.inference_mode()
def test_nvfp4_captured_explicit_scale_revalidates_each_replay():
    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("PTX FP8 conversion for NVFP4 carrier packing is required")

    x = torch.full((1, 128), 0.75, dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor(0.125, device=x.device)

    def pack():
        return pack_activation(x, "w4a_nvfp4", global_scale=scale, recipe="nvidia_headroom")

    pack()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = pack()
    graph.replay()
    torch.testing.assert_close(captured.decode(), x, rtol=0, atol=0)
    scale.zero_()
    with pytest.raises(ValueError, match="positive finite FP32 scalar"):
        pack()
    graph.replay()
    assert torch.isnan(captured.global_scale)
    assert torch.isnan(captured.decode()).all()
    scale.fill_(0.125)
    graph.replay()
    torch.testing.assert_close(captured.decode(), x, rtol=0, atol=0)
