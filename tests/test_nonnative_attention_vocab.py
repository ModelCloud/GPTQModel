# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Calibration plans must address the canonical runtime attention container."""


def test_exaone_nested_attention_uses_canonical_block_container():
    from gptqmodel_torch.calibration import _CALIBRATION_PLANS

    groups = _CALIBRATION_PLANS["exaone"].groups
    assert groups[:2] == (
        (
            "self_attn.attention.q",
            "self_attn.attention.k",
            "self_attn.attention.v",
        ),
        ("self_attn.attention.out",),
    )


def test_gpt_neo_nested_attention_uses_canonical_block_container():
    from gptqmodel_torch.calibration import _CALIBRATION_PLANS

    groups = _CALIBRATION_PLANS["gpt_neo"].groups
    assert groups[:2] == (
        (
            "self_attn.attention.q",
            "self_attn.attention.k",
            "self_attn.attention.v",
        ),
        ("self_attn.attention.out",),
    )


def test_calibration_plans_do_not_name_noncanonical_block_containers():
    from gptqmodel_torch.calibration import _CALIBRATION_PLANS

    forbidden = ("attn.", "attention.", "self_attention.", "multi_head_attention.")
    stale = {
        model_type: path
        for model_type, plan in _CALIBRATION_PLANS.items()
        if plan is not None
        for group in plan.groups
        for path in group
        if path.startswith(forbidden)
    }
    assert not stale, stale
