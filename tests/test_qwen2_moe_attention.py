# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers import Qwen2MoeConfig as ReferenceQwen2MoeConfig
from transformers.models.qwen2_moe.modeling_qwen2_moe import (
    Qwen2MoeAttention as ReferenceQwen2MoeAttention,
)

from gptqmodel.models.ports.native.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
from gptqmodel.models.ports.native.qwen2_moe.modeling_qwen2_moe import Qwen2MoeAttention


DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _config(config_cls, qkv_bias):
    return config_cls(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=3,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        max_position_embeddings=64,
        sliding_window=4,
        use_sliding_window=False,
        qkv_bias=qkv_bias,
        attn_implementation="eager",
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("qkv_bias", [False, True])
def test_qwen2_moe_attention_honors_qkv_bias(qkv_bias, dtype):
    torch.manual_seed(5)
    reference = ReferenceQwen2MoeAttention(
        _config(ReferenceQwen2MoeConfig, qkv_bias), 0
    ).to(dtype).eval()
    candidate = Qwen2MoeAttention(_config(Qwen2MoeConfig, qkv_bias), 0).to(dtype).eval()

    assert (candidate.q.bias is None) == (not qkv_bias)
    assert (candidate.k.bias is None) == (not qkv_bias)
    assert (candidate.v.bias is None) == (not qkv_bias)
    assert candidate.out.bias is None

    for local_name, reference_name in (
        ("q", "q_proj"),
        ("k", "k_proj"),
        ("v", "v_proj"),
        ("out", "o_proj"),
    ):
        local = getattr(candidate, local_name)
        expected = getattr(reference, reference_name)
        local.weight.data.copy_(expected.weight.data)
        if expected.bias is not None:
            local.bias.data.copy_(expected.bias.data)

    hidden = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(7)).to(dtype)
    cos = torch.ones(1, 5, 8, dtype=dtype)
    sin = torch.zeros(1, 5, 8, dtype=dtype)
    with torch.no_grad():
        expected_output, expected_weights = reference(hidden, (cos, sin), attention_mask=None)
        actual_output, actual_weights = candidate(hidden, (cos, sin), attention_mask=None)

    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
