# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.mimo_v2.configuration_mimo_v2 import MiMoV2Config
from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
from gptqmodel_torch.mimo_projection import MiMoProjectionConfig


def test_mimo_independent_projection_widths():
    geometry = MiMoProjectionConfig(8, 2, 16, 24)
    wire = geometry.to_checkpoint()
    modern = MiMoV2Config(sliding_attention=geometry)
    original = MiMoV2Config(**wire)
    assert modern.sliding_attention == original.sliding_attention == geometry
    assert wire.keys().isdisjoint(vars(modern))
    assert modern.to_dict() == original.to_dict()
    assert modern.to_diff_dict() == original.to_diff_dict()
    modern.swa_v_head_dim = 32
    assert modern.sliding_attention.value_dim == modern.to_dict()["swa_v_head_dim"] == 32


@pytest.mark.parametrize("family,heads,kv_heads", [("mimo_v2", 128, 8), ("mimo_v2_flash", 64, 4)])
def test_packed_defaults_and_source_omission(family, heads, kv_heads):
    source = {"model_type": family, "v_head_dim": 64, "swa_head_dim": 96}
    config = model_dimensions(source)
    assert config["sliding_attention"] == MiMoProjectionConfig(heads, kv_heads, 96, 64)
    assert checkpoint_dimensions(config, source=source) == source
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({**source, "sliding_attention": {"head_dim": 12}})


def test_typed_value_dimension_inherits_sliding_head_dimension():
    config = MiMoV2Config(v_head_dim=64, swa_head_dim=96)
    assert config.sliding_attention.value_dim == 96
