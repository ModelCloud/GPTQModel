# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.rotation.hadamard_utils import get_hadK, random_hadamard_matrix
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
@pytest.mark.parametrize("width", [48, 128])
def test_signed_hadamard_matrix_uses_exact_basis_without_dense_diagonal(device, width):
    factor, order = get_hadK(width)
    inner = width // order
    walsh = torch.tensor([
        [(-1) ** ((row & column).bit_count()) for column in range(inner)]
        for row in range(inner)
    ], dtype=torch.float64)
    basis = walsh if factor is None else torch.kron(factor.T.double().contiguous(), walsh)
    with torch.random.fork_rng(devices=[]):
        seed = 193
        signs = torch.randint(0, 2, (width,), generator=torch.Generator().manual_seed(seed))
        expected = ((signs * 2 - 1)[:, None] * basis) / torch.tensor(width).sqrt()
        torch.random.default_generator.manual_seed(seed)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = random_hadamard_matrix(width, device)
        expected_generator = torch.Generator().manual_seed(seed)
        torch.randint(0, 2, (width,), generator=expected_generator)
        assert torch.equal(torch.random.get_rng_state(), expected_generator.get_state())

    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert actual.device.type == device
    assert "aten::diag" not in {event.key for event in profile.key_averages()}
