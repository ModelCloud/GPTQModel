# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.base import BaseQModel
from gptqmodel.models.fusion import FusionDecision
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def test_projection_snapshot_respects_aliases_and_does_not_run_meta_layers():
    root = nn.Module()
    root.block = nn.Module()
    root.block.q = nn.Linear(32, 64, bias=False, device="meta")
    root.alias = root.block.q
    root.block.k = nn.Linear(32, 64, device="meta", dtype=torch.bfloat16)
    root.norm = nn.LayerNorm(32, device="meta")
    wrapper = SimpleNamespace(model=root, _fusion_plan=None)
    original = BaseQModel.execution_plan(wrapper)
    assert set(original.to_dict()) == {"block.q", "block.k", "alias"}
    assert not original.explain("alias").bias
    assert original.explain("block.k").bias_dtype == "torch.bfloat16"
    with pytest.raises(KeyError):
        original.explain("block")

    wrapper._fusion_plan = SimpleNamespace(decisions=[
        FusionDecision("qkv", "block", ("block.q", "block.k"), "bias layouts differ"),
    ])
    assert BaseQModel.execution_plan(wrapper).explain("block.q").fusion_reason == "bias layouts differ"
    assert original.explain("block.q").fusion_reason is None


def test_quantized_snapshot_observes_real_first_forward_without_locking_dtype():
    linear = TorchLinear(bits=4, group_size=32, desc_act=False, sym=True,
                         in_features=32, out_features=32, bias=False, compile=False)
    wrapper = SimpleNamespace(model=nn.Sequential(linear), _fusion_plan=None)
    before = BaseQModel.execution_plan(wrapper)
    assert before.explain("0").activation_dtype is None
    assert before.explain("0").bits == "4"
    linear.post_init()
    linear(torch.ones(1, 32))
    after = BaseQModel.execution_plan(wrapper)
    assert after.explain("0").activation_dtype == "torch.float32"
    assert before.explain("0").activation_dtype is None
    assert json.loads(json.dumps(after.to_dict()))["0"]["kernel"] == "TorchLinear"
