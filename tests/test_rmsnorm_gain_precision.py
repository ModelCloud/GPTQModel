# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm gain rounding parity against Transformers 5.26."""

import pytest
import torch

from gptqmodel.models.ports.native.bailing_hybrid.modeling_bailing_hybrid import BailingHybridRMSNormGated
from gptqmodel.models.ports.native.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridRMSNormGated
from gptqmodel.models.ports.native.nemotron_h.modeling_nemotron_h import (
    NemotronHRMSNorm,
    NemotronHRMSNormGated,
)
from gptqmodel.models.ports.native.zamba2.modeling_zamba2 import Zamba2RMSNormGated
from gptqmodel_torch.mamba2_ops import gated_rms_norm


DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _reference():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.bailing_hybrid.modeling_bailing_hybrid import BailingHybridRMSNormGated
    from transformers.models.falcon_h1.modeling_falcon_h1 import FalconH1RMSNormGated
    from transformers.models.granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridRMSNormGated
    from transformers.models.mamba2.modeling_mamba2 import Mamba2RMSNormGated
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNorm, NemotronHRMSNormGated
    from transformers.models.zamba2.modeling_zamba2 import Zamba2RMSNormGated

    return {
        "bailing_hybrid_gated": BailingHybridRMSNormGated,
        "falcon_h1_gated": FalconH1RMSNormGated,
        "granite_hybrid_gated": GraniteMoeHybridRMSNormGated,
        "mamba2_gated": Mamba2RMSNormGated,
        "nemotron_norm": NemotronHRMSNorm,
        "nemotron_gated": NemotronHRMSNormGated,
        "zamba2_gated": Zamba2RMSNormGated,
    }


@pytest.mark.parametrize("dtype", DTYPES)
def test_nemotron_rmsnorm_matches_reference(dtype):
    reference_class = _reference()["nemotron_norm"]
    torch.manual_seed(11)
    hidden = (torch.randn(2, 5, 16) * 2).to(dtype)
    reference = reference_class(16, 1e-6).to(dtype)
    local = NemotronHRMSNorm(16, 1e-6).to(dtype)
    with torch.no_grad():
        reference.weight.normal_(1, 0.2)
        local.weight.copy_(reference.weight)
        torch.testing.assert_close(local(hidden), reference(hidden), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "family,reference_key,local_class",
    [
        ("zamba2", "zamba2_gated", Zamba2RMSNormGated),
        ("granite_hybrid", "granite_hybrid_gated", GraniteMoeHybridRMSNormGated),
        ("nemotron", "nemotron_gated", NemotronHRMSNormGated),
    ],
)
def test_gated_norm_matches_reference(family, reference_key, local_class, dtype):
    reference_class = _reference()[reference_key]
    torch.manual_seed(13)
    hidden = (torch.randn(2, 5, 16) * 2).to(dtype)
    gate = torch.randn(2, 5, 16).to(dtype)
    reference = reference_class(16, 8, 1e-6).to(dtype)
    local = local_class(16, 8, 1e-6).to(dtype)
    with torch.no_grad():
        reference.weight.normal_(1, 0.2)
        local.weight.copy_(reference.weight)
        torch.testing.assert_close(local(hidden, gate), reference(hidden, gate), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_bailing_hybrid_gated_norm_matches_reference(dtype):
    reference_class = _reference()["bailing_hybrid_gated"]
    torch.manual_seed(14)
    hidden = (torch.randn(2, 5, 16) * 2).to(dtype)
    gate = torch.randn(2, 5, 16).to(dtype)
    reference = reference_class(16, 1e-6).to(dtype)
    local = BailingHybridRMSNormGated(16, 1e-6).to(dtype)
    with torch.no_grad():
        reference.weight.normal_(1, 0.2)
        local.weight.copy_(reference.weight)
        torch.testing.assert_close(local(hidden, gate), reference(hidden, gate), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_standalone_gated_norm_matches_mamba2_reference(dtype):
    reference_class = _reference()["mamba2_gated"]
    torch.manual_seed(15)
    hidden = (torch.randn(2, 5, 16) * 2).to(dtype)
    gate = torch.randn(2, 5, 16).to(dtype)
    reference = reference_class(16, 8, 1e-6).to(dtype)
    with torch.no_grad():
        reference.weight.normal_(1, 0.2)
        actual = gated_rms_norm(hidden, gate, reference.weight, 8, 1e-6, round_before_weight=True)
        torch.testing.assert_close(actual, reference(hidden, gate), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("norm_before_gate", [True, False])
def test_falcon_h1_gated_norm_keeps_fp32_weight(dtype, norm_before_gate):
    reference_class = _reference()["falcon_h1_gated"]
    torch.manual_seed(17)
    hidden = (torch.randn(2, 5, 16) * 2).to(dtype)
    gate = torch.randn(2, 5, 16).to(dtype)
    reference = reference_class(16, 1e-6, 4, norm_before_gate).to(dtype)
    with torch.no_grad():
        reference.weight.normal_(1, 0.2)
        actual = gated_rms_norm(hidden, gate, reference.weight, 4, 1e-6, norm_before_gate=norm_before_gate)
        torch.testing.assert_close(actual, reference(hidden, gate), atol=0, rtol=0)
