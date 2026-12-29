# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Helium RMSNorm applies the learned gain in float32."""

import pytest
import torch

from gptqmodel.models.ports.native.helium.modeling_helium import HeliumRMSNorm


DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _reference_norm():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.helium.modeling_helium import HeliumRMSNorm as ReferenceNorm

    return ReferenceNorm


@pytest.mark.parametrize("dtype", DTYPES)
def test_helium_rmsnorm_matches_reference(dtype):
    reference_norm = _reference_norm()
    torch.manual_seed(11)
    hidden = (torch.randn(2, 5, 16) * 2).to(dtype)
    reference = reference_norm(16, 1e-6).to(dtype)
    local = HeliumRMSNorm(16, 1e-6).to(dtype)
    with torch.no_grad():
        reference.weight.normal_(1, 0.2)
        local.weight.copy_(reference.weight)
        torch.testing.assert_close(local(hidden), reference(hidden), atol=0, rtol=0)
