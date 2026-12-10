# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
from gptqmodel.models.ports.native.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions


@pytest.mark.parametrize("config_class", [DeepseekV2Config, DeepseekV3Config])
def test_typed_and_packed_routing(config_class):
    wire = {"n_group": 2, "topk_group": 1, "num_experts_per_tok": 2, "norm_topk_prob": False, "routed_scaling_factor": 1.25}
    group = {"groups": 2, "selected_groups": 1, "experts_per_token": 2, "normalize_weights": False, "scale": 1.25}
    original = config_class(**wire)
    modern = config_class(expert_selection=group)
    assert modern.expert_selection == original.expert_selection
    assert modern.to_dict() == original.to_dict()
    assert modern.to_diff_dict() == original.to_diff_dict()
    assert wire.keys().isdisjoint(vars(modern))
    modern.expert_selection = {**group, "scale": 1.75}
    assert modern.to_dict()["routed_scaling_factor"] == 1.75
    source = {"model_type": original.model_type, **wire}
    packed = model_dimensions(source)
    assert vars(packed["expert_selection"]) == group
    assert checkpoint_dimensions(packed, source=source) == source
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions(dict(source, expert_selection={"selected_groups": 2}))


@pytest.mark.parametrize("family,defaults", [
    ("deepseek_v2", (None, None, 6, False, 1.0)),
    ("deepseek_v3", (8, 4, 8, True, 2.5)),
    ("kimi_k2", (8, 4, 8, True, 2.5)),
])
def test_packed_routing_omissions(family, defaults):
    source = {"model_type": family}
    packed = model_dimensions(source)
    assert packed["expert_selection"].routing_args() == defaults
    assert checkpoint_dimensions(packed, source=source) == source
