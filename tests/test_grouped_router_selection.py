# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Grouped expert selection and retained index storage."""

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.native.axk2.modeling_axk2 import AXK2TopkRouter
from gptqmodel.models.ports.native.deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter
from gptqmodel.models.ports.native.deepseek_v32.modeling_deepseek_v32 import DeepseekV32TopkRouter
from gptqmodel.models.ports.native.kimi_linear.modeling_kimi_linear import KimiLinearTopkRouter
from gptqmodel.models.ports.native.solar_open.modeling_solar_open import SolarOpenTopkRouter
from gptqmodel_torch.axk2 import StandaloneAXK2
from gptqmodel_torch.deepseek import StandaloneDeepseekV3
from gptqmodel_torch.deepseek_v32 import StandaloneDeepseekV32
from gptqmodel_torch.glm4_moe import StandaloneSolarOpen
from gptqmodel_torch.kimi_linear import StandaloneKimiLinear
from gptqmodel_torch.mla import grouped_expert_indices
from gptqmodel_torch.nn import stable_expert_indices


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    return request.param


@pytest.mark.parametrize("native,packed", [
    (DeepseekV3TopkRouter, StandaloneDeepseekV3),
    (DeepseekV32TopkRouter, StandaloneDeepseekV32),
    (SolarOpenTopkRouter, StandaloneSolarOpen),
    (KimiLinearTopkRouter, StandaloneKimiLinear),
    (AXK2TopkRouter, StandaloneAXK2),
])
def test_group_mask_and_unbiased_weights(device, native, packed):
    cfg = SimpleNamespace(
        model_type=packed.family, hidden_size=2, moe_intermediate_size=2, n_routed_experts=4,
        n_shared_experts=0, n_group=2, expert_group=2, topk_group=1, experts_per_token=2,
        norm_topk_prob=True, moe_renormalize=True, routed_scaling_factor=2.5, kimi_release_layout=False,
    )
    gate = native(cfg).to(device)
    mlp = packed.layer_class.routed_mlp_class(vars(cfg), None).to(device)
    x = torch.eye(2, device=device)
    with torch.no_grad():
        gate.weight.copy_(x.new_tensor([[1, -1], [0, 0], [-1, 1], [-2, 0]]))
        gate.e_score_correction_bias.copy_(x.new_tensor([-1, -1.1, -1, -1.1]))
        mlp.router.load_state_dict(gate.state_dict())
    logits, weights, ids = gate(x)
    expected = torch.tensor([[0, 1], [2, 3]], device=device)
    if native is AXK2TopkRouter:
        # A.X-K2 uses zero for inactive groups even when retained scores are negative.
        expected = expected.flip(0)
    scores = logits.sigmoid().gather(1, expected)
    for actual, indices in ((weights, ids), mlp.route(logits)):
        ordered, order = indices.sort(stable=True)
        torch.testing.assert_close(ordered, expected)
        torch.testing.assert_close(actual.gather(1, order), 2.5 * scores / scores.sum(-1, keepdim=True))


@pytest.mark.parametrize("keep", [2, 4])
def test_stable_ties_keep_only_selected_storage(device, keep):
    scores = torch.ones(5, 64, device=device)
    grouped = grouped_expert_indices(scores, 4, keep, 3, stable=True)
    for ids in (grouped, stable_expert_indices(scores, 3)):
        torch.testing.assert_close(ids, torch.arange(3, device=device).expand(5, -1))
        assert ids.untyped_storage().nbytes() == ids.numel() * ids.element_size()


def test_kimi_release_uses_corrected_weights(device):
    config = {
        "model_type": "kimi_linear", "hidden_size": 2, "moe_intermediate_size": 2, "n_routed_experts": 4,
        "n_shared_experts": 0, "n_group": 2, "topk_group": 1, "experts_per_token": 2,
        "norm_topk_prob": False, "routed_scaling_factor": 1.0, "kimi_release_layout": True,
    }
    mlp = StandaloneKimiLinear.layer_class.routed_mlp_class(config, None).to(device)
    mlp.router.e_score_correction_bias.copy_(torch.tensor([-1., -1.1, -2., -2.1], device=device))
    weights, ids = mlp.route(torch.zeros(1, 4, device=device))
    ordered, order = ids.sort(stable=True)
    torch.testing.assert_close(ordered, torch.tensor([[2, 3]], device=device))
    torch.testing.assert_close(weights.gather(1, order), torch.tensor([[-1.5, -1.6]], device=device))
