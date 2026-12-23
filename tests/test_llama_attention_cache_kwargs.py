# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.llama import modeling_llama
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaAttention, LlamaConfig


pytestmark = [pytest.mark.cpu]


class _PagedCacheDouble:
    """Cache double whose update requires the continuous-batching kwargs dict."""

    def __init__(self):
        self.calls = []

    def update(self, key_states, value_states, layer_idx, kwargs):
        self.calls.append(layer_idx)
        kwargs["paged_cache_layer"] = layer_idx
        return key_states, value_states


def test_llama_attention_forwards_paged_cache_kwargs(monkeypatch):
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    config._attn_implementation = "sdpa"
    attention = LlamaAttention(config, layer_idx=3)

    captured = {}

    def fake_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        captured["kwargs"] = dict(kwargs)
        batch, _, length, _ = query.shape
        context = torch.zeros(
            batch,
            length,
            module.config.attention_heads,
            module.head_dim,
            dtype=query.dtype,
            device=query.device,
        )
        return context, None

    monkeypatch.setattr(
        modeling_llama.ALL_ATTENTION_FUNCTIONS,
        "get_interface",
        lambda *args, **kwargs: fake_attention,
    )

    cache = _PagedCacheDouble()
    hidden_states = torch.randn(1, 4, config.hidden_size)
    cos = torch.ones(1, 4, config.head_dim)
    sin = torch.zeros(1, 4, config.head_dim)

    output, weights = attention(
        hidden_states,
        position_embeddings=(cos, sin),
        attention_mask=None,
        cache=cache,
    )

    assert output.shape == (1, 4, config.hidden_size)
    assert weights is None
    assert cache.calls == [3]
    assert captured["kwargs"]["paged_cache_layer"] == 3
