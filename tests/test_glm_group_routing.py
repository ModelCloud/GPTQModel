# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GLM grouped routing through native, defused and standalone blocks."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.native.glm4_moe.modeling_glm4_moe import Glm4MoeTopkRouter
from gptqmodel.models.ports.native.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteTopkRouter
from gptqmodel_torch.defusing.modeling.unfused_moe.glm4_moe import LinearGlm4MoeMoE
from gptqmodel_torch.defusing.modeling.unfused_moe.glm4_moe_lite import LinearGlm4MoeLiteMoE
from gptqmodel_torch.glm4_moe import StandaloneGlm4Moe
from gptqmodel_torch.glm_mla import StandaloneGlm4MoeLite


class _Scale(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return self.factor * x


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("native,defused,standalone", [
    (Glm4MoeTopkRouter, LinearGlm4MoeMoE, StandaloneGlm4Moe),
    (Glm4MoeLiteTopkRouter, LinearGlm4MoeLiteMoE, StandaloneGlm4MoeLite),
])
def test_negative_group_scores(device, native, defused, standalone):
    cfg = SimpleNamespace(
        model_type=standalone.family, hidden_size=2, hidden_act="silu", moe_intermediate_size=2,
        n_routed_experts=4, num_local_experts=4, n_shared_experts=1, n_group=2, topk_group=1,
        experts_per_token=2, num_experts_per_tok=2, norm_topk_prob=True, routed_scaling_factor=2.5,
    )
    gate = native(cfg).to(device)
    block = defused(cfg).to(device)
    packed = standalone.layer_class.routed_mlp_class(vars(cfg), None).to(device)
    x = torch.tensor([[[1., 0.], [0., 1.]]], device=device, requires_grad=True)
    projection = x.new_tensor([[1., -1.], [0., 0.], [-1., 1.], [-2., 0.]])
    bias = x.new_tensor([-1., -1.1, -1., -1.1])
    with torch.no_grad():
        for router in (gate, block.gate, packed.router):
            router.weight.copy_(projection)
            router.e_score_correction_bias.copy_(bias)
    block.experts = nn.ModuleList(_Scale(i + 1) for i in range(4))
    block.shared_experts = _Scale(0.25)
    logits = x.flatten(0, 1) @ projection.T
    ids = torch.tensor([[0, 1], [2, 3]], device=device)
    scores = logits.sigmoid().gather(1, ids)
    weights = scores / scores.sum(1, keepdim=True) * 2.5
    expected = x * ((weights * (ids + 1)).sum(1) + 0.25)[None, :, None]
    raw_ids, raw_weights = block.route_tokens_to_experts(logits)
    torch.testing.assert_close(raw_ids, ids)
    torch.testing.assert_close(raw_weights, weights)
    actual = block(x)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x))
    _, native_weights, native_ids = gate(x)
    for values, selected in ((native_weights, native_ids), packed.route(logits)):
        torch.testing.assert_close(selected, ids)
        torch.testing.assert_close(values, weights)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_glm5_next_retains_negative_winners(device):
    from gptqmodel.models.ports.native.glm5_next.modeling_glm5_next import Glm5NextTextTopkRouter

    gate = Glm5NextTextTopkRouter(SimpleNamespace(
        hidden_size=2, n_routed_experts=4, n_group=2, topk_group=1,
        experts_per_token=2, norm_topk_prob=True, routed_scaling_factor=2.5,
    )).to(device)
    nn.init.zeros_(gate.weight)
    gate.e_score_correction_bias.copy_(torch.tensor([-1.0, -1.1, -2.0, -2.1], device=device))
    _, weights, ids = gate(torch.zeros(1, 2, device=device))
    torch.testing.assert_close(ids.sort(stable=True).values, torch.tensor([[0, 1]], device=device))
    torch.testing.assert_close(weights, torch.full_like(weights, 1.25))
