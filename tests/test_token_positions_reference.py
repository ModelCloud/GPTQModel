# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.trocr_positions import TokenPositions


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_token_positions_match_reference_sinusoidal_table(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.kosmos2_5.modeling_kosmos2_5 import (
        Kosmos2_5TextSinusoidalPositionalEmbedding,
    )

    reference = Kosmos2_5TextSinusoidalPositionalEmbedding(32, 32, 1)
    local = TokenPositions(32, 1)
    token_ids = torch.arange(32).unsqueeze(0)
    expected = reference(input_ids=token_ids).to(dtype)
    actual = local(token_ids, 0).to(dtype)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
