# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The HF bridge refuses a model Accelerate dispatched (#6471, strict everywhere).

A plain-Transformers script that does not import GPT-QModel first passes
Transformers' ``device_map`` check before Optimum imports GPT-QModel, so
Accelerate dispatches the model. The bridge must fail clearly rather than
treat Accelerate's hooks as resident layers.
"""

import pytest
import torch
from torch import nn

from gptqmodel.utils.model import hf_gptqmodel_post_init
from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module


def _foreign_hook_class(module_name: str):
    cls = type("AlignDevicesHook", (), {"__module__": module_name})
    return cls


@pytest.mark.parametrize("owner", ["accelerate.hooks", "accelerate"])
def test_bridge_refuses_accelerate_hooks(owner):
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    model[1]._hf_hook = _foreign_hook_class(owner)()
    with pytest.raises(ValueError, match=r"dispatched by Accelerate.*placement="):
        hf_gptqmodel_post_init(model, use_act_order=False)


def test_bridge_accepts_gptqmodel_hooks_and_plain_models():
    plain = nn.Sequential(nn.Linear(2, 2))
    assert hf_gptqmodel_post_init(plain, use_act_order=False) is plain

    hooked = nn.Sequential(nn.Linear(2, 2))
    add_hook_to_module(hooked[0], AlignDevicesHook(execution_device=torch.device("cpu"), io_same_device=True))
    assert hf_gptqmodel_post_init(hooked, use_act_order=False) is hooked
