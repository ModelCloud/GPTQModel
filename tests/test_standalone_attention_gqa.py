# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone SDPA attention uses native grouped-query attention."""

import pytest
import torch
from torch.nn import functional as F

from gptqmodel_torch.llama import _Attention


def _attention(heads=8, kv_heads=2, head_dim=8):
    config = {"model_type": "llama", "hidden_size": heads * head_dim}
    return _Attention(config, 0, heads, kv_heads, head_dim, None)


def _reference(q, k, v, mask, is_causal, repeats, scale):
    if repeats != 1:
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal, scale=scale)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mask_kind", ["none", "bool", "additive"])
def test_attend_uses_native_gqa_and_matches_repeated_reference(monkeypatch, device, dtype, mask_kind):
    torch.manual_seed(0)
    attention = _attention()
    attention = attention.to(device=device, dtype=dtype)
    heads, kv_heads, head_dim = 8, 2, 8
    q = torch.randn(2, heads, 3, head_dim, device=device, dtype=dtype)
    k = torch.randn(2, kv_heads, 7, head_dim, device=device, dtype=dtype)
    v = torch.randn(2, kv_heads, 7, head_dim, device=device, dtype=dtype)

    if mask_kind == "none":
        mask = None
    elif mask_kind == "bool":
        mask = torch.rand(2, 1, 3, 7, device=device) > 0.3
        mask[..., 0] = True
    else:
        mask = torch.randn(2, 1, 3, 7, device=device, dtype=dtype)
        mask[..., 0] = 0

    calls = []
    sdpa = F.scaled_dot_product_attention

    def recording_sdpa(query, key, value, **kwargs):
        calls.append((query.shape, key.shape, value.shape, kwargs))
        return sdpa(query, key, value, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording_sdpa)
    actual = attention.attend(q, k, v, mask)

    assert len(calls) == 1
    query_shape, key_shape, value_shape, kwargs = calls[0]
    assert query_shape == q.shape
    # Native GQA passes the compact K/V cache; repeating it materializes full head copies.
    assert key_shape == k.shape
    assert value_shape == v.shape
    assert kwargs.get("enable_gqa") is True

    is_causal = attention.is_causal and mask is None and q.shape[2] > 1
    expected = _reference(q, k, v, mask, is_causal, attention.repeats, attention.scale)
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(actual, expected, atol=atol, rtol=atol)


def test_attend_single_query_matches_repeated_reference():
    torch.manual_seed(1)
    attention = _attention(heads=4, kv_heads=2, head_dim=8)
    q = torch.randn(1, 4, 1, 8)
    k = torch.randn(1, 2, 11, 8)
    v = torch.randn(1, 2, 11, 8)
    actual = attention.attend(q, k, v, None)
    expected = _reference(q, k, v, None, False, attention.repeats, attention.scale)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_attend_multi_head_attention_skips_gqa():
    torch.manual_seed(2)
    attention = _attention(heads=4, kv_heads=4, head_dim=8)
    q = torch.randn(1, 4, 2, 8)
    k = torch.randn(1, 4, 5, 8)
    v = torch.randn(1, 4, 5, 8)
    actual = attention.attend(q, k, v, None)
    expected = _reference(q, k, v, None, True, 1, attention.scale)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
