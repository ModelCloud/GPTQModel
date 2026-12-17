# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.gpt_neo.configuration_gpt_neo import GPTNeoConfig
from gptqmodel.models.ports.native.gpt_neo.modeling_gpt_neo import GPTNeoForCausalLM
from gptqmodel.models.ports.runtime import StaticCache


@pytest.mark.parametrize("capacity", [8, 32])
def test_gpt_neo_local_attention_uses_logical_static_cache_offset(capacity):
    torch.manual_seed(42)
    config = GPTNeoConfig(
        vocab_size=37, hidden_size=32, num_layers=2, num_heads=4, max_position_embeddings=64,
        attention_types=[[["global", "local"], 1]], window_size=3, bos_token_id=1, eos_token_id=2,
        attn_implementation="eager",
    )
    model = GPTNeoForCausalLM(config).eval()
    tokens = torch.tensor([[1, 3, 4, 5, 6, 7]])
    cache = StaticCache(config=config, max_cache_len=capacity)
    with torch.inference_mode():
        expected = model(tokens, use_cache=False, output_attentions=True)
        filled = 0
        for chunk in (tokens[:, :4], tokens[:, 4:5], tokens[:, 5:]):
            actual = model(chunk, cache=cache, use_cache=True, output_attentions=True)
            start, filled = filled, filled + chunk.shape[-1]
            torch.testing.assert_close(actual.logits, expected.logits[:, start:filled], rtol=1e-6, atol=1e-6)
            weights = actual.attentions[1]
            torch.testing.assert_close(weights[..., :filled], expected.attentions[1][..., start:filled, :filled])
            assert torch.count_nonzero(weights[..., filled:]) == 0
