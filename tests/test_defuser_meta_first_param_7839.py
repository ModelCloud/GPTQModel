# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Defusing must handle a meta first projection with materialized siblings (#7839).

The quantized Aria export shell parks fused expert projections on meta before
Defuser builds per-expert linears. Device selection used the first projection
only, so a meta first parameter chose the literal string ``"cpu"``. Defusing a
later materialized projection then read ``target_device.type`` and failed with
``AttributeError: 'str' object has no attribute 'type'``. These CPU-only tests
pin the mixed materialized/meta case.
"""

import torch
from torch import nn

from gptqmodel_torch.defusing.modeling import moe_experts_interface as moe
from gptqmodel_torch.expert_storage import ExpertStorageTraits


class _Experts(nn.Module):
    pass


def _experts(**projections) -> _Experts:
    module = _Experts()
    for name, device in projections.items():
        module.register_parameter(name, nn.Parameter(torch.empty(2, 8, 4, device=device)))
    return module


def test_meta_first_parameter_defuses_materialized_projection():
    """A meta ``gate_proj`` must not poison the device used for ``down_proj``."""

    module = _experts(gate_proj="meta", down_proj="cpu")

    assert moe._unfuse_experts_weights_inplace(
        module,
        storage=ExpertStorageTraits(),
        projection_names=["gate_proj", "down_proj"],
    )

    expert = module.get_submodule("0")
    assert expert.gate.weight.device.type == "meta"
    assert expert.down.weight.device.type == "cpu"
    assert expert.down.weight.numel() > 0


def test_meta_first_parameter_defuses_after_gate_up_split():
    """The split path must also survive a materialized sibling projection."""

    module = _experts(gate_up_proj="meta", down_proj="cpu")

    assert moe._unfuse_experts_weights_inplace(
        module,
        storage=ExpertStorageTraits(),
        projection_names=["gate_up_proj", "down_proj"],
    )

    expert = module.get_submodule("0")
    assert expert.gate.weight.device.type == "meta"
    assert expert.up.weight.device.type == "meta"
    assert expert.down.weight.device.type == "cpu"
