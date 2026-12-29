# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch.gemma import _gemma_attention
from gptqmodel_torch.gemma4_media import Gemma4VisionAttention


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    return request.param


def test_unmasked_vision_attention_is_bidirectional(device):
    config = SimpleNamespace(
        hidden_size=16, head_dim=4, attention_heads=4, key_value_heads=2,
        attention_dropout=1.0, rms_norm_eps=1e-6, use_clipped_linears=False,
    )
    torch.manual_seed(17)
    attention = Gemma4VisionAttention(config, 0).to(device).eval()
    hidden = torch.randn(2, 5, 16, device=device)
    rotation = torch.ones(2, 5, 4, device=device), torch.zeros(2, 5, 4, device=device)
    valid = torch.ones(2, 1, 1, 5, dtype=torch.bool, device=device)
    with torch.inference_mode():
        masked, _ = attention(hidden, rotation, attention_mask=valid)
        unmasked, _ = attention(hidden, rotation)
    torch.testing.assert_close(unmasked, masked, atol=0, rtol=0)

    attention.train()
    with torch.no_grad():
        dropped, _ = attention(hidden, rotation)
    assert torch.count_nonzero(dropped) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["causal", "padding", "additive"])
def test_grouped_gemma_matches_repeated_kv(device, dtype, mask_kind):
    torch.manual_seed(2026)
    q = torch.randn(2, 3, 8, 32, device=device, dtype=dtype).transpose(1, 2)
    k = torch.randn(2, 7, 2, 32, device=device, dtype=dtype).transpose(1, 2)
    v = torch.randn_like(k)
    scale, softcap = 0.125, 2.0
    scores = (q @ k.repeat_interleave(4, dim=1).transpose(-2, -1)) * scale
    scores = (scores / softcap).tanh() * softcap
    if mask_kind == "causal":
        visible = torch.arange(7, device=device) <= torch.arange(4, 7, device=device)[:, None]
        mask = None
    else:
        visible = torch.rand(2, 8, 3, 7, device=device) > 0.4
        visible[..., 0] = True
        mask = visible
    if mask_kind == "additive":
        mask = torch.randn_like(scores).masked_fill(~visible, torch.finfo(dtype).min)
        scores = scores + mask
    else:
        scores = scores.masked_fill(~visible, torch.finfo(dtype).min)
    expected = scores.softmax(-1, dtype=torch.float32).to(dtype) @ v.repeat_interleave(4, dim=1)
    actual = _gemma_attention(q, k, v, mask, scale, softcap)
    torch.testing.assert_close(actual, expected)
