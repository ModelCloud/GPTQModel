# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from gptqmodel.quantization.rotation.hadamard_utils import apply_online_hadamard, get_hadK
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
@pytest.mark.parametrize("width", [4, 48])
def test_online_hadamard_preserves_fp32_carrier_under_autocast(device, width):
    walsh = torch.tensor([
        [1, 1, 1, 1],
        [1, -1, 1, -1],
        [1, 1, -1, -1],
        [1, -1, -1, 1],
    ], dtype=torch.float64)
    factor, order = get_hadK(width)
    basis = walsh if factor is None else torch.kron(factor.T.double().contiguous(), walsh)
    x = torch.randn(19, width, generator=torch.Generator().manual_seed(8))
    expected = (x.double() @ basis / math.sqrt(width)).float()

    with torch.autocast(device, dtype=torch.bfloat16):
        actual = apply_online_hadamard(x.to(device), True, False, factor, order)

    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-6)
