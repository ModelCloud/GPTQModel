# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel.utils.model import simple_dispatch_model
from gptqmodel.weight_loader import Placement


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="split placement needs two devices")
@pytest.mark.parametrize("bias", [False, True])
def test_untied_head_weight_rule_aligns_hidden_state(bias):
    model = nn.Sequential(nn.Identity(), nn.Linear(8, 16, bias=bias, device="cuda:1"))
    plan = {"": "cuda:0", "1.weight": "cuda:1"}
    if bias:
        plan["1.bias"] = "cuda:1"
    simple_dispatch_model(model, Placement(plan))
    x = torch.randn(1, 3, 8, device="cuda:0")
    expected = nn.functional.linear(x.to("cuda:1"), model[1].weight, model[1].bias)
    actual = model(x)
    assert actual.device == x.device
    assert torch.equal(actual, expected.to(x.device))
    assert model.hf_device_map == plan
