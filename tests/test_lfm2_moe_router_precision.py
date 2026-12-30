# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.lfm2_moe.configuration_lfm2_moe import Lfm2MoeConfig
from gptqmodel.models.ports.native.lfm2_moe.modeling_lfm2_moe import Lfm2MoeTopKRouter


SETTINGS = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 32,
    "moe_intermediate_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_dense_layers": 1,
    "layer_types": ["full_attention", "conv"],
    "norm_topk_prob": True,
    "use_expert_bias": True,
    "routed_scaling_factor": 1.5,
    "max_position_embeddings": 64,
    "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
}


def _reference_config():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.lfm2_moe.configuration_lfm2_moe import Lfm2MoeConfig as ReferenceConfig

    return ReferenceConfig(**SETTINGS)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_native_lfm2_moe_router_matches_reference(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeTopKRouter as ReferenceRouter

    torch.manual_seed(0)
    router = Lfm2MoeTopKRouter(Lfm2MoeConfig(**SETTINGS))
    reference = ReferenceRouter(_reference_config())
    with torch.no_grad():
        router.weight.normal_(0, 0.1)
        reference.weight.copy_(router.weight)
    bias = torch.randn(8, generator=torch.Generator().manual_seed(1))
    hidden = torch.randn(4, SETTINGS["hidden_size"], generator=torch.Generator().manual_seed(2), dtype=dtype)
    router, reference = router.to(dtype), reference.to(dtype)
    bias = bias.to(dtype)
    with torch.inference_mode():
        logits, weights, selected = router(hidden, bias)
        reference_logits, reference_weights, reference_selected = reference(hidden, bias)
    assert logits.dtype == reference_logits.dtype == dtype
    assert weights.dtype == reference_weights.dtype == dtype
    torch.testing.assert_close(logits, reference_logits, atol=0, rtol=0)
    torch.testing.assert_close(weights, reference_weights, atol=0, rtol=0)
    assert torch.equal(selected, reference_selected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_standalone_lfm2_moe_router_matches_reference(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.lfm2_moe.modeling_lfm2_moe import Lfm2MoeSparseMoeBlock as ReferenceMoE

    from gptqmodel_torch.lfm2_moe import _Lfm2Experts

    settings = {
        "hidden_size": 32,
        "intermediate_size": 32,
        "experts": 8,
        "experts_per_token": 2,
        "norm_topk_prob": True,
        "use_expert_bias": True,
        "routed_scaling_factor": 1.5,
        "moe_intermediate_size": 16,
    }
    torch.manual_seed(0)
    moe = _Lfm2Experts(settings, group=None)
    reference = ReferenceMoE(_reference_config())
    with torch.no_grad():
        moe.router.weight.normal_(0, 0.1)
        moe.expert_bias.normal_(0, 0.1)
        for expert in moe.experts:
            for parameter in expert.parameters():
                parameter.normal_(0, 0.1)
        reference.gate.weight.copy_(moe.router.weight)
        reference.expert_bias.copy_(moe.expert_bias)
        for index, expert in enumerate(moe.experts):
            reference.experts.gate_up_proj[index].copy_(torch.cat((expert.gate.weight, expert.up.weight)))
            reference.experts.down_proj[index].copy_(expert.down.weight)
    moe, reference = moe.to(dtype), reference.to(dtype)
    hidden = torch.randn(2, 5, settings["hidden_size"], generator=torch.Generator().manual_seed(3), dtype=dtype)
    with torch.inference_mode():
        actual = moe(hidden)
        expected = reference(hidden)
    atol = 2e-8 if dtype == torch.float32 else 0
    torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
