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


def test_snapshot_reports_current_blockers_without_rebuilding_fusion():
    from tests.module_tree.test_llama_fusion import _wrapper

    model, _ = _wrapper()
    group = model.fuse().groups[0]
    path = group.decision.parent + "." + group.names[0]
    before = model.execution_plan().explain(path)
    assert before.fusion_blocker is None and before.fused_calls == 0
    group.execute(torch.ones(1, group.modules[0].in_features, dtype=torch.float16))
    group.parent.train()
    packed = group.packed
    blocked = model.execution_plan().explain(path)
    assert blocked.fusion_blocker == "parent is training" and blocked.fused_calls == 1
    assert group.packed is packed and before.fused_calls == 0
    group.parent.eval()
    assert model.execution_plan().explain(path).fusion_blocker is None


def test_weighted_projection_terms_and_precision_are_snapshot_values():
    from gptqmodel.adapter.manager import AdapterManager
    from tests.test_scoped_adapters import _linear, _lora

    root = nn.Sequential(_linear())
    wrapper = SimpleNamespace(model=root, _fusion_plan=None)
    manager = AdapterManager(root)
    for name in ("a", "b"):
        manager.register(name, {"0": _lora(1)}, dtype=torch.float16)
    with manager.use({"b": -0.5, "a": 0.25}):
        assert BaseQModel.execution_plan(wrapper).explain("0").output_dtype is None
        result = root(torch.ones(1, 32, dtype=torch.float16))
        snapshot = BaseQModel.execution_plan(wrapper)
    entry = snapshot.explain("0")
    assert entry.adapter_terms == ((1, 0.25), (1, -0.5))
    assert entry.reduced_base_dtype == "torch.float32"
    assert entry.output_dtype == str(result.dtype) == "torch.float16"
    assert BaseQModel.execution_plan(wrapper).explain("0").adapter_terms == ()
    assert json.loads(json.dumps(snapshot.to_dict()))["0"]["adapter_terms"][1] == [1, -0.5]
