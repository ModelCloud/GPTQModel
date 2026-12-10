# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.hy_v4_vl.configuration import HYV4VLVisionConfig
from gptqmodel.models.ports.native.hunyuan_vl.configuration_hunyuan_vl import HunYuanVLVisionConfig
from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
from gptqmodel_torch.hunyuan_patch_grid import PatchGridConfig


@pytest.mark.parametrize("family", [HunYuanVLVisionConfig, HYV4VLVisionConfig])
def test_patch_grid_constructor_and_wire(family):
    grid = PatchGridConfig(patch_edge=4, merge_edge=3, max_image_edge=48)
    original = family(**grid.to_checkpoint())
    modern = family(patch_grid=grid)
    assert modern.patch_grid == original.patch_grid == grid
    assert grid.wire_fields.keys().isdisjoint(vars(modern))
    assert modern.to_dict() == original.to_dict()
    assert modern.to_diff_dict() == original.to_diff_dict()
    assert modern.patch_grid.patches_per_edge == 12
    modern.spatial_merge_size = 2
    assert modern.patch_grid.merge_edge == modern.to_dict()["spatial_merge_size"] == 2


@pytest.mark.parametrize("family", ["hunyuan_vl", "hy_v4_vl"])
def test_vision_grid_round_trip_without_tower_type(family):
    source = {"model_type": family, "vision_config": {"max_image_size": 128, "patch_size": 8}}
    config = model_dimensions(source)
    assert config["vision_config"]["patch_grid"] == PatchGridConfig(patch_edge=8, max_image_edge=128)
    assert checkpoint_dimensions(config, source=source) == source
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({"model_type": family, "vision_config": {"patch_size": 8, "patch_grid": {"patch_edge": 4}}})
