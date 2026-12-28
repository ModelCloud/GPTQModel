# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Router output precision, gradients and index storage."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from gptqmodel.models.ports.native.afmoe.modeling_afmoe import AfmoeTokenChoiceRouter
from gptqmodel.models.ports.native.granitemoe.modeling_granitemoe import GraniteMoeTopKRouter
from gptqmodel_torch.afmoe import _AfmoeRouter
from gptqmodel_torch.aria import _AriaMLP
from gptqmodel_torch.gpt_oss import _GptOssMLP
from gptqmodel_torch.mixtral import select_expert_scores
from gptqmodel_torch.router_loss import load_balancing_loss_func


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    return request.param


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("family", ["afmoe", "granite"])
def test_router_auxiliary_logits_and_gradients(device, dtype, family):
    cfg = SimpleNamespace(experts=4, local_experts=4, experts_per_token=2, hidden_size=2, route_scale=2.826)
    x = torch.tensor([[[1., 0.], [0., 1.]]], device=device, dtype=dtype, requires_grad=True)
    projection = x.new_tensor([[1., 2.], [0.5, 0.25], [-1., 0.75], [-2., -0.5]])
    expected = F.linear(x.flatten(0, 1), projection).float()
    if family == "afmoe":
        gate = AfmoeTokenChoiceRouter(cfg).to(x)
        with torch.no_grad():
            gate.gate.weight.copy_(projection)
        bias = torch.tensor([0., 0., 1., 0.], device=device)
        logits, weights, ids = gate(x, bias)
        values = expected.sigmoid()
        selected = (values + bias).topk(2).indices
        raw = values.gather(1, selected)
        target = raw / raw.sum(-1, keepdim=True) * cfg.route_scale
    else:
        gate = GraniteMoeTopKRouter(cfg).to(x)
        with torch.no_grad():
            gate.weight.copy_(projection)
        logits, weights, ids = gate(x.flatten(0, 1))
        raw, selected = expected.topk(2)
        target = raw.softmax(-1).to(dtype)
    torch.testing.assert_close(logits, expected)
    torch.testing.assert_close(weights, target)
    torch.testing.assert_close(ids, selected)
    loss = load_balancing_loss_func((logits,), 4, 2)
    counts = F.one_hot(expected.topk(2).indices, 4).float().sum(1).mean(0)
    reference = (counts * expected.softmax(-1).mean(0)).sum() * 4
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(torch.autograd.grad(loss, x), torch.autograd.grad(reference, x))


def test_standalone_routes_keep_only_selected_indices(device):
    x = torch.zeros(3, 64, device=device, dtype=torch.bfloat16)
    router = SimpleNamespace(top_k=2, router=torch.nn.Identity())
    afmoe = _AfmoeRouter({
        "hidden_size": 64, "experts": 64, "experts_per_token": 2,
        "route_scale": 1, "score_func": "sigmoid", "route_norm": True,
    }).to(x)
    for weights, ids in (
        _GptOssMLP.route(router, x), _AriaMLP.route(router, x),
        afmoe(x, torch.zeros(64, device=device)), select_expert_scores(x.float().sigmoid(), None, 2, normalize=True),
    ):
        torch.testing.assert_close(weights, torch.full_like(weights, 0.5))
        torch.testing.assert_close(ids, torch.arange(2, device=device).expand(3, -1))
        assert ids.untyped_storage().nbytes() == ids.numel() * ids.element_size()


@pytest.mark.parametrize("length", [1, 5])
def test_iquest_routes_every_token_independently(device, length):
    from gptqmodel_torch.iquest_q1 import _IQuestQ1MoE

    config = {
        "local_experts": 4, "experts_per_token": 2, "hidden_size": 4,
        "moe_router_dtype": "float32", "moe_intermediate_size": 4,
    }
    moe = _IQuestQ1MoE(config, None).to(device)
    identity = torch.eye(4, device=device)
    with torch.no_grad():
        moe.router.weight.copy_(identity)
        for index, expert in enumerate(moe.experts):
            expert.gate.weight.copy_(identity)
            expert.up.weight.copy_(identity)
            expert.down.weight.copy_(identity * (index + 1))
        x = identity[torch.arange(2 * length, device=device) % 4].reshape(2, length, 4)
        # Each token selects its active coordinate and the first remaining tied expert.
        active = x.argmax(-1)
        other = (active == 0).long()
        weights = x.new_tensor([1., 0.]).softmax(0)
        scale = weights[0] * (active + 1) + weights[1] * (other + 1)
        expected = F.silu(x) * x * scale.unsqueeze(-1)
        torch.testing.assert_close(moe(x), expected)
        torch.testing.assert_close(moe(x), moe(x.flatten(0, 1)).reshape_as(x))


def test_iquest_port_keeps_only_selected_indices(device):
    from gptqmodel.models.ports.iquest_q1.modeling_iquest_q1 import IQuestQ1MoE

    router = SimpleNamespace(config=SimpleNamespace(experts_per_token=2))
    logits = torch.zeros(8, 64, device=device, dtype=torch.bfloat16)
    indices, weights = IQuestQ1MoE._route(router, logits)
    torch.testing.assert_close(indices, torch.arange(2, device=device).expand(8, 2))
    torch.testing.assert_close(weights, torch.full((8, 2), 0.5, device=device))
    assert indices.untyped_storage().nbytes() == indices.numel() * indices.element_size()


@pytest.mark.parametrize("count, normalize", [(1, True), (2, True), (2, False)])
def test_kimi_vl_bias_only_changes_selection(device, count, normalize):
    from gptqmodel.models.ports.kimi_vl.modeling_kimi_vl import _MoEMLP

    config = SimpleNamespace(
        hidden_size=2, n_routed_experts=4, moe_intermediate_size=2, n_shared_experts=0,
        num_experts_per_tok=count, norm_topk_prob=normalize, routed_scaling_factor=2.446,
    )
    module = _MoEMLP(config).to(device)
    module.router.e_score_correction_bias[1] = 1
    logits = torch.tensor([[1., -1., 0., -2.], [0., 0., 1., -2.]], device=device, requires_grad=True)
    logits = logits.unsqueeze(1)
    weights, ids = module.route(logits)
    expected_ids = torch.tensor([[1, 0], [1, 2]], device=device)[:, None, :count]
    torch.testing.assert_close(ids, expected_ids)
    expected = logits.sigmoid().gather(-1, expected_ids)
    if count > 1 and normalize:
        expected = expected / expected.sum(-1, keepdim=True)
    expected = expected * config.routed_scaling_factor
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(
        torch.autograd.grad(weights[..., 0].sum(), logits)[0],
        torch.autograd.grad(expected[..., 0].sum(), logits)[0],
    )
    assert ids.untyped_storage().nbytes() == ids.numel() * ids.element_size()
