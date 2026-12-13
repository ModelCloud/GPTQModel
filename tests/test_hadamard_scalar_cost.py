# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.rotation.hadamard_utils import apply_online_hadamard, get_hadK
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
def test_repeated_online_hadamard_does_not_recompute_its_scalar(device):
    x = torch.arange(128, dtype=torch.float32, device=device).reshape(2, 64)
    factor, order = get_hadK(x.shape[-1])
    # Constant normalization is 1/8 for 64 columns.
    matrix = torch.tensor([
        [(-1) ** ((i & j).bit_count()) for j in range(64)] for i in range(64)
    ], dtype=torch.float64)
    expected = ((x.cpu().double() @ matrix) / 8).float()
    apply_online_hadamard(x, True, False, factor, order)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        output = apply_online_hadamard(x, True, False, factor, order)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    operations = {event.key for event in profile.key_averages()}
    assert "aten::sqrt" not in operations
    if device == "cuda":
        assert "aten::_local_scalar_dense" not in operations


def test_cpu_hadamard_never_probes_accelerator_extensions(monkeypatch):
    from gptqmodel.quantization.rotation import hadamard_utils

    calls = []
    monkeypatch.setattr(hadamard_utils, "import_fast_hadamard_transform", lambda: calls.append(True))
    x = torch.tensor([[2., 3., 5., 7.]])
    expected = torch.tensor([[8.5, -1.5, -3.5, 0.5]])

    actual = apply_online_hadamard(x, True, False, None, 1)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls == []
