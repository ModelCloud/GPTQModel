# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from transformers import DeepseekV4Config as ReferenceDeepseekV4Config
from transformers import DeepseekV4ForCausalLM as ReferenceDeepseekV4ForCausalLM
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4RMSNorm as ReferenceDeepseekV4RMSNorm,
)
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4UnweightedRMSNorm as ReferenceDeepseekV4UnweightedRMSNorm,
)
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    apply_rotary_pos_emb as reference_apply_rotary_pos_emb,
)

from gptqmodel.models.ports.native.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from gptqmodel.models.ports.native.deepseek_v4.modeling_deepseek_v4 import DeepseekV4ForCausalLM
from gptqmodel_torch.deepseek_v4_ops import (
    DeepseekV4RMSNorm,
    DeepseekV4UnweightedRMSNorm,
    _rotate,
)


ATTENTION_TYPES = (
    "sliding_attention",
    "compressed_sparse_attention",
    "heavily_compressed_attention",
)
DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _config(config_cls, attention):
    return config_cls(
        vocab_size=32,
        hidden_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        q_lora_rank=8,
        n_routed_experts=3,
        num_experts_per_tok=2,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        o_groups=2,
        o_lora_rank=8,
        sliding_window=4,
        layer_types=[attention],
        mlp_layer_types=["moe"],
        compress_rates={"compressed_sparse_attention": 2, "heavily_compressed_attention": 2},
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        partial_rotary_factor=0.5,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=1,
        attn_implementation="eager",
    )


def _canonical_state_dict(state_dict):
    result = {}
    for key, value in state_dict.items():
        key = key.replace("model.embed_tokens.", "model.token_embedding.")
        key = key.replace(".mlp.gate.", ".mlp.router.")
        key = key.replace(".mlp.experts.down_proj", ".mlp.experts.down")
        key = key.replace(".shared_experts.gate_proj.", ".shared_experts.gate.")
        key = key.replace(".shared_experts.up_proj.", ".shared_experts.up.")
        key = key.replace(".shared_experts.down_proj.", ".shared_experts.down.")
        key = key.replace(".compressor.gate_proj.", ".compressor.gate.")
        key = key.replace(".compressor.indexer.gate_proj.", ".compressor.indexer.gate.")
        result[key] = value
    return result


@pytest.mark.parametrize("attention", ATTENTION_TYPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_deepseek_v4_matches_reference(attention, dtype):
    torch.manual_seed(317)
    reference = ReferenceDeepseekV4ForCausalLM(_config(ReferenceDeepseekV4Config, attention)).to(dtype).eval()
    candidate = DeepseekV4ForCausalLM(_config(DeepseekV4Config, attention)).to(dtype).eval()
    candidate.load_state_dict(_canonical_state_dict(reference.state_dict()), strict=True)
    ids = torch.tensor([[2, 3, 4, 5, 6]])
    with torch.inference_mode():
        expected = reference(ids, use_cache=False).logits
        actual = candidate(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("attention", ATTENTION_TYPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_deepseek_v4_padded_batch_matches_reference(attention, dtype):
    torch.manual_seed(317)
    reference = ReferenceDeepseekV4ForCausalLM(_config(ReferenceDeepseekV4Config, attention)).to(dtype).eval()
    candidate = DeepseekV4ForCausalLM(_config(DeepseekV4Config, attention)).to(dtype).eval()
    candidate.load_state_dict(_canonical_state_dict(reference.state_dict()), strict=True)
    ids = torch.tensor([[0, 0, 2, 3, 4], [2, 3, 4, 5, 6]])
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    with torch.inference_mode():
        expected = reference(ids, attention_mask=attention_mask, use_cache=False).logits
        actual = candidate(ids, attention_mask=attention_mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_deepseek_v4_rotary_matches_reference(dtype):
    torch.manual_seed(7)
    x = torch.randn(2, 7, 4, 8, dtype=dtype)
    cos = torch.randn(2, 7, 8, dtype=dtype)
    sin = torch.randn(2, 7, 8, dtype=dtype)
    expected = reference_apply_rotary_pos_emb(x.transpose(1, 2), cos, sin)
    actual = _rotate(x, (cos, sin)).transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_deepseek_v4_rmsnorm_matches_reference(dtype):
    torch.manual_seed(9)
    x = torch.randn(4, 7, 16, dtype=dtype)
    weight = torch.randn(16, dtype=dtype)
    expected_unweighted = ReferenceDeepseekV4UnweightedRMSNorm(1e-6)(x)
    actual_unweighted = DeepseekV4UnweightedRMSNorm(1e-6)(x)
    torch.testing.assert_close(actual_unweighted, expected_unweighted, atol=0, rtol=0)

    reference_weighted = ReferenceDeepseekV4RMSNorm(16, 1e-6).to(dtype)
    candidate_weighted = DeepseekV4RMSNorm(16, 1e-6).to(dtype)
    with torch.no_grad():
        reference_weighted.weight.copy_(weight)
        candidate_weighted.weight.copy_(weight)
    torch.testing.assert_close(
        candidate_weighted(x),
        reference_weighted(x),
        atol=0,
        rtol=0,
    )
