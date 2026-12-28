# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Defused expert dispatch and routing parity."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel_torch.defusing.modeling.runtime_defusion import patch_longcat_flash_experts
from gptqmodel_torch.defusing.modeling.unfused_moe.common import DefusedSoftmaxRouter, run_routed_experts


DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [1, 2])
def test_longcat_learned_and_identity_routes(device, k):
    bank = nn.Module()
    bank.total_experts = 3
    bank.num_routed_experts = 1
    bank.hidden_size = bank.intermediate_size = 2
    bank.act_fn = nn.SiLU()
    eye = torch.eye(2, device=device)
    bank.gate_up_proj = nn.Parameter(torch.cat((eye, 2 * eye))[None])
    bank.down = nn.Parameter(3 * eye[None])
    assert patch_longcat_flash_experts(bank)

    x = torch.tensor([[1., -2.], [0.5, 2.]], device=device, requires_grad=True)
    ids = torch.tensor([[0, 2], [2, 0]], device=device)[:, :k]
    weights = torch.tensor([[0.25, 0.75], [0.6, 0.4]], device=device)[:, :k].requires_grad_()
    actual = bank(x, ids, weights)
    learned = 3 * (nn.functional.silu(x) * (2 * x))
    values = torch.where((ids == 0)[..., None], learned[:, None], x[:, None])
    expected = (values * weights[..., None]).sum(1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (x, weights)), torch.autograd.grad(expected.sum(), (x, weights))
    )


@pytest.mark.parametrize("device", DEVICES)
def test_defused_mixtral_ties(device):
    config = SimpleNamespace(hidden_size=2, num_local_experts=4, num_experts_per_tok=2)
    router = DefusedSoftmaxRouter(config, mixtral=True).to(device)
    nn.init.zeros_(router.weight)
    _, weights, indices = router(torch.ones(1, 2, device=device))
    torch.testing.assert_close(indices, torch.tensor([[0, 1]], device=device))
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))


@pytest.mark.parametrize("device", DEVICES)
def test_defused_expert_rows_follow_slot_then_token(device):
    seen = []
    experts = nn.ModuleList([nn.Identity(), nn.Identity()])
    experts[0].register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    tokens = torch.arange(3., device=device)[:, None]
    ids = torch.tensor([[1, 0], [0, 1], [0, 1]], device=device)
    output = run_routed_experts(experts, tokens, torch.full((3, 2), 0.5, device=device), ids, 2)
    torch.testing.assert_close(output, tokens)
    torch.testing.assert_close(seen[0], tokens[[1, 2, 0]])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", ["step5", "step5_vl"])
def test_step5_defusion_preserves_expert_order(device, family):
    from gptqmodel.models.ports.step5.modeling_step5 import Step5Experts
    from gptqmodel_torch.defusing.modeling.moe_experts_interface import prepare_model_for_moe_quantization

    model = nn.Module()
    model.config = SimpleNamespace(
        model_type=family, moe_num_experts=3, hidden_size=1, moe_intermediate_size=1, swiglu_limits=7.0
    )
    model.bank = Step5Experts(model.config, 0).to(device)
    with torch.no_grad():
        model.bank.gate.fill_(1)
        model.bank.up.fill_(1)
        model.bank.down[:, 0, 0] = torch.tensor([1e8, -1e8, 1.0], device=device)
    x = torch.ones(1, 1, device=device)
    ids = torch.tensor([[0, 2, 1]], device=device)
    weights = torch.full((1, 3), 1 / 3, device=device)
    expected = model.bank(x, ids, weights)
    assert expected.item() > 0
    assert prepare_model_for_moe_quantization(model) == ["bank"]
    torch.testing.assert_close(model.bank(x, ids, weights), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("preserve", [True, False])
def test_linear_loop_strided_batches_and_routing_precision(device, preserve):
    from gptqmodel_torch.defusing.modeling.moe_experts_interface import linear_loop_experts_forward

    bank = nn.Module()
    bank.num_experts = 2
    bank.act_fn = nn.Identity()
    for index in range(2):
        expert = nn.Module()
        expert.up = nn.Identity()
        expert.down = nn.Identity()
        bank.add_module(str(index), expert)
    x = torch.arange(1, 13, device=device, dtype=torch.float16).view(2, 3, 2).transpose(0, 1).requires_grad_()
    ids = torch.tensor([0, 1], device=device).expand(3, 2, 2)
    weights = torch.tensor([0.3334, 0.2223], device=device).expand_as(ids).requires_grad_()
    actual = linear_loop_experts_forward(bank, x, ids, weights, preserve_routing_weights_dtype=preserve)
    applied = weights if preserve else weights.half()
    expected = (x.unsqueeze(-2) * applied.unsqueeze(-1)).sum(-2).half()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (x, weights)), torch.autograd.grad(expected.sum(), (x, weights))
    )
