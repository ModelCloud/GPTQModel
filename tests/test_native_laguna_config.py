# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native.laguna.configuration_laguna import LagunaConfig


@pytest.mark.parametrize(("overrides", "final_eps"), [
    ({"rms_norm_eps": 0.02}, 0.02),
    ({"rms_norm_eps": 0.02, "norm_eps": 0.03}, 0.03),
])
def test_final_norm_epsilon_round_trip(overrides, final_eps, tmp_path):
    config = LagunaConfig.from_dict({}, **overrides)
    config.save_pretrained(tmp_path)
    restored = LagunaConfig.from_pretrained(tmp_path)
    assert restored.rms_norm_eps == 0.02
    assert restored.norm_eps == final_eps
