# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cohere-family layer norms apply the learned weight in float32."""

import pytest
import torch

from gptqmodel.models.ports.native.cohere.modeling_cohere import CohereLayerNorm
from gptqmodel.models.ports.native.cohere2.modeling_cohere2 import Cohere2LayerNorm
from gptqmodel.models.ports.native.cohere2_moe.modeling_cohere2_moe import Cohere2MoeLayerNorm
from gptqmodel.models.ports.native.cohere_compass.modeling_cohere_compass import CohereCompassLayerNorm


DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _reference_classes():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.cohere.modeling_cohere import CohereLayerNorm as ReferenceCohere
    from transformers.models.cohere2.modeling_cohere2 import Cohere2LayerNorm as ReferenceCohere2
    from transformers.models.cohere2_moe.modeling_cohere2_moe import Cohere2MoeLayerNorm as ReferenceCohere2Moe
    from transformers.models.cohere_compass.modeling_cohere_compass import (
        CohereCompassLayerNorm as ReferenceCohereCompass,
    )

    return {
        "cohere": ReferenceCohere,
        "cohere2": ReferenceCohere2,
        "cohere2_moe": ReferenceCohere2Moe,
        "cohere_compass": ReferenceCohereCompass,
    }


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "family,local_class",
    [
        ("cohere", CohereLayerNorm),
        ("cohere2", Cohere2LayerNorm),
        ("cohere2_moe", Cohere2MoeLayerNorm),
        ("cohere_compass", CohereCompassLayerNorm),
    ],
)
def test_cohere_layernorm_matches_reference(family, local_class, dtype):
    reference_class = _reference_classes()[family]
    torch.manual_seed(11)
    hidden = (torch.randn(2, 5, 16) * 2).to(dtype)
    reference = reference_class(16, 1e-5).to(dtype)
    local = local_class(16, 1e-5).to(dtype)
    with torch.no_grad():
        reference.weight.normal_(1, 0.2)
        local.weight.copy_(reference.weight)
        torch.testing.assert_close(local(hidden), reference(hidden), atol=0, rtol=0)
