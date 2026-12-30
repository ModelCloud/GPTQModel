# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Reference parity for Step-3.7-Flash MoE routing and expert precision."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.models.ports.step3p7.configuration_step3p7 import Step3p7TextConfig
from gptqmodel.models.ports.step3p7.modeling_step3p7 import Step3p7MoE


def _pair():
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.step3p7.configuration_step3p7 import (
        Step3p7TextConfig as ReferenceTextConfig,
    )
    from transformers.models.step3p7.modeling_step3p7 import (
        Step3p7SparseMoeBlock as ReferenceMoe,
    )

    local_config = Step3p7TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=4,
        num_hidden_layers=2,
        experts=4,
        moe_num_experts=4,
        moe_top_k=2,
        experts_per_token=2,
        moe_intermediate_size=8,
        share_expert_dim=8,
        moe_router_scaling_factor=0.7,
        rms_norm_eps=1e-5,
        attention_dropout=0.0,
    )
    reference_config = ReferenceTextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=4,
        num_hidden_layers=2,
        num_local_experts=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        share_expert_dim=8,
        moe_router_scaling_factor=0.7,
        rms_norm_eps=1e-5,
        attention_dropout=0.0,
    )

    torch.manual_seed(5)
    reference = ReferenceMoe(reference_config, 0).eval()
    local = Step3p7MoE(local_config).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.normal_(0, 0.1)
        for parameter in local.parameters():
            parameter.normal_(0, 0.1)
        reference.gate.weight.copy_(local.router.weight)
        reference.gate.e_score_correction_bias.copy_(local.router_bias)
        reference.experts.gate_up_proj.copy_(
            torch.cat((local.experts.gate, local.experts.up), dim=1)
        )
        reference.experts.down_proj.copy_(local.experts.down)
        reference.shared_experts.gate_proj.weight.copy_(
            local.shared_experts.gate.weight
        )
        reference.shared_experts.up_proj.weight.copy_(
            local.shared_experts.up.weight
        )
        reference.shared_experts.down_proj.weight.copy_(
            local.shared_experts.down.weight
        )
        for name in ("gate_proj", "up_proj", "down_proj"):
            getattr(reference.shared_experts, name).bias = None
    return local, reference


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
def test_step3p7_router_matches_reference(dtype):
    local, reference = _pair()
    local = local.to(dtype)
    reference = reference.to(dtype)
    torch.manual_seed(11)
    hidden = torch.randn(2, 7, 16, dtype=dtype)

    with torch.inference_mode():
        expected_logits, expected_weights, expected_selected = reference.gate(hidden)
        actual_logits, actual_weights, actual_selected = local.router(
            hidden, local.router_bias
        )

    torch.testing.assert_close(actual_logits, expected_logits, atol=0, rtol=0)
    torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    assert torch.equal(actual_selected, expected_selected)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
def test_step3p7_experts_match_reference(dtype):
    local, reference = _pair()
    local = local.to(dtype)
    reference = reference.to(dtype)
    torch.manual_seed(13)
    hidden = torch.randn(2, 7, 16, dtype=dtype)

    with torch.inference_mode():
        _, routing_weights, selected = local.router(hidden, local.router_bias)
        tokens = hidden.reshape(-1, 16)
        expected = reference.experts(tokens, selected, routing_weights)
        actual = local.experts(tokens, selected, routing_weights)

    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16]
)
def test_step3p7_moe_block_matches_reference(dtype):
    local, reference = _pair()
    local = local.to(dtype)
    reference = reference.to(dtype)
    torch.manual_seed(17)
    hidden = torch.randn(2, 7, 16, dtype=dtype)

    with torch.inference_mode():
        expected = reference(hidden)
        actual = local(hidden)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
