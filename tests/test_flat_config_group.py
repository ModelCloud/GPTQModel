# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel_torch.gemma3n_altup_config import AltUpConfig


def test_nested_and_flat_altup_settings_share_a_checkpoint_schema():
    group = AltUpConfig(inputs=3, active_index=1, coefficient_clip=None)
    wire = group.to_checkpoint()
    assert wire == {
        "altup_num_inputs": 3, "altup_active_idx": 1, "altup_coef_clip": None, "altup_correct_scale": True,
    }
    assert AltUpConfig.from_config(wire, "altup") == group
    nested = {"active_index": 1}
    assert AltUpConfig.from_config({**wire, "altup": nested}, "altup") == group
    assert nested == {"active_index": 1}
    assert AltUpConfig.from_config({**wire, "altup": group}, "altup") is group


@pytest.mark.parametrize("nested", [{"inputs": 2}, AltUpConfig(inputs=2)])
def test_conflicting_group_fields_identify_both_spellings(nested):
    with pytest.raises(ValueError, match=r"altup_num_inputs and altup\.inputs"):
        AltUpConfig.from_config({"altup": nested, "altup_num_inputs": 3}, "altup")


def test_export_preserves_omitted_defaults_and_subsequent_changes():
    source = {"altup_active_idx": 1, "unrelated": "kept"}
    options = source.copy()
    AltUpConfig.translate(options, "altup", checkpoint=False)
    assert options == {"altup": AltUpConfig(active_index=1), "unrelated": "kept"}
    options["altup"].inputs = 3
    AltUpConfig.translate(options, "altup", checkpoint=True, source=source)
    assert options == {**source, "altup_num_inputs": 3}


def test_partial_nested_config_exports_only_declared_members():
    source = {"altup": {"active_index": 0}}
    options = source.copy()
    AltUpConfig.translate(options, "altup", checkpoint=False)
    AltUpConfig.translate(options, "altup", checkpoint=True, source=source)
    assert options == {"altup_active_idx": 0}
