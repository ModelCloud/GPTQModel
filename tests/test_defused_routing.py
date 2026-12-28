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
