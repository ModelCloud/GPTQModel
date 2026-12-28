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
