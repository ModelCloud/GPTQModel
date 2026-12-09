# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native.deepseek_v2.configuration_deepseek_v2 import DeepseekV2Config
from gptqmodel.models.ports.native.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from gptqmodel.models.ports.native.glm4_moe.configuration_glm4_moe import Glm4MoeConfig


@pytest.mark.parametrize("config_cls", [DeepseekV2Config, DeepseekV3Config, Glm4MoeConfig])
def test_dense_prefix_and_explicit_schedule_round_trip(config_cls, tmp_path):
    raw = {"num_hidden_layers": 4, "first_k_dense_replace": 1}
    config, unused = config_cls.from_dict(raw, first_k_dense_replace=2, return_unused_kwargs=True)
    assert config.mlp_layer_types == ["dense", "dense", "sparse", "sparse"]
    assert raw["first_k_dense_replace"] == 1
    assert unused == {}
    config.save_pretrained(tmp_path)
    assert config_cls.from_pretrained(tmp_path).mlp_layer_types == config.mlp_layer_types
    explicit = ["sparse", "dense", "sparse", "dense"]
    assert config_cls.from_dict(raw, mlp_layer_types=explicit).mlp_layer_types == explicit
