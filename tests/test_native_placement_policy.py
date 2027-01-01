# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.placement_policy import PlacementPolicy, checkpoint_fp32_patterns


def test_child_placement_declarations_stay_local_to_parent_instance():
    class Parent(PlacementPolicy):
        no_split_modules = ("Decoder",)
        fp32_patterns = ("rotary",)

    class Child(PlacementPolicy):
        no_split_modules = ("Encoder",)
        placement_skip_keys = "cache"
        strict_fp32_patterns = ("router",)

    parent = Parent()
    parent.bind_placement_policy([Child()])
    assert parent.no_split_modules == {"Encoder", "Decoder"}
    assert parent.placement_skip_keys == {"cache"}
    assert Parent().no_split_modules == ("Decoder",)
    assert Parent().placement_skip_keys == ()
    assert set(checkpoint_fp32_patterns(parent, torch.float16)) == {"router", "rotary"}
    assert checkpoint_fp32_patterns(parent, torch.bfloat16) == ("router",)
    assert checkpoint_fp32_patterns(parent, torch.float32) == ()
