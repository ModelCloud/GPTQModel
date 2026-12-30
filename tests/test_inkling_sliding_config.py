# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions


@pytest.mark.parametrize("family", ["inkling_text", "inkling2_text", "inkling2_loop_text"])
def test_independent_projection_geometry(family):
    source = {"model_type": family, "num_attention_heads": 8, "num_key_value_heads": 4,
              "swa_num_attention_heads": 4, "swa_num_key_value_heads": 1, "swa_head_dim": 16}
    config = model_dimensions(source)
    geometry = config["sliding_attention"]
    assert (geometry.attn_heads, geometry.key_value_heads, geometry.head_dim) == (4, 1, 16)
    assert set(geometry.wire_fields).isdisjoint(config)
    assert checkpoint_dimensions(config, source=source) == source
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({**source, "sliding_attention": {"key_value_heads": 2}})


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_derived_geometry_preserves_null_and_omission(family):
    source = {"model_type": family, "num_attention_heads": 4, "num_key_value_heads": 2,
              "hidden_size": 96, "head_dim": None, "swa_head_dim": None}
    config = model_dimensions(source)
    geometry = config["sliding_attention"]
    assert (geometry.attn_heads, geometry.key_value_heads, geometry.head_dim) == (4, 2, 24)
    assert checkpoint_dimensions(config, source=source) == source


def test_legacy_head_counts_normalize_before_sliding_geometry():
    legacy = {"model_type": "inkling2_text", "attention_heads": 4, "num_key_value_heads": 2,
              "hidden_size": 96, "head_dim": None, "swa_head_dim": None}
    geometry = model_dimensions(legacy)["sliding_attention"]
    assert (geometry.attn_heads, geometry.head_dim) == (4, 24)
    nested = {"attention_heads": 2, "key_value_heads": 1}
    config = model_dimensions({**legacy, "sliding_attention": nested})
    assert config["sliding_attention"].attn_heads == 2
    assert nested == {"attention_heads": 2, "key_value_heads": 1}
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({**legacy, "sliding_attention": {**nested, "attn_heads": 8}})
