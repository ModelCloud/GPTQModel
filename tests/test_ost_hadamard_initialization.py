# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.ost.state import _random_orthogonal
from gptqmodel.quantization.rotation.hadamard_utils import get_hadK
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
@pytest.mark.parametrize("width", [48, 64])
def test_ost_hadamard_initialization_uses_exact_signed_basis_and_deduplicates_work(device, width):
    factor, order = get_hadK(width)
    inner = width // order
    walsh = torch.tensor([
        [(-1) ** ((r & c).bit_count()) for c in range(inner)] for r in range(inner)
    ], dtype=torch.float64)
    basis = walsh if factor is None else torch.kron(factor.T.double().contiguous(), walsh)
    control = torch.Generator().manual_seed(19)
    signs = torch.randint(0, 2, (width,), generator=control) * 2 - 1
    expected = (basis * signs[:, None] / torch.tensor(width).sqrt()).to(torch.bfloat16)
    generator = torch.Generator().manual_seed(19)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = _random_orthogonal(width, generator, torch.device(device), torch.bfloat16)

    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert torch.equal(generator.get_state(), control.get_state())
    assert "aten::diag" not in {event.key for event in profile.key_averages()}
