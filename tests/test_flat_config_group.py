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


def test_gemma3n_altup_runtime_and_checkpoint_round_trip(tmp_path):
    import json

    from gptqmodel.models.ports.native.gemma3n.configuration_gemma3n import Gemma3nTextConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    feature = Gemma3nTextConfig.AltUpConfig(inputs=3, active_index=1, coefficient_clip=0.5, correct_scale=False)
    old = Gemma3nTextConfig(**feature.to_checkpoint())
    modern = Gemma3nTextConfig(altup=feature)
    assert old.to_dict() == modern.to_dict()
    assert modern.altup == feature
    assert feature.wire_fields.keys().isdisjoint(vars(modern))
    combined = Gemma3nTextConfig(ple={"vocab": 128, "embed_dim": 8}, altup=feature)
    assert combined.ple.vocab == 128 and combined.ple.embed_dim == 8
    assert combined.altup == feature
    assert combined.to_dict()["hidden_size_per_layer_input"] == 8
    modern.altup_active_idx = 2
    assert modern.altup.active_index == 2
    modern.save_pretrained(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text())
    assert "altup" not in data and data["altup_active_idx"] == 2
    assert Gemma3nTextConfig.from_pretrained(tmp_path).altup == modern.altup

    partial = {"model_type": "gemma3n_text", "altup_active_idx": 1}
    normalized = model_dimensions(partial)
    assert normalized["altup"] == AltUpConfig(active_index=1)
    assert normalized.keys().isdisjoint(feature.wire_fields)
    assert checkpoint_dimensions(normalized, source=partial) == partial
