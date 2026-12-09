# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.models.ports.native.zamba2.configuration_zamba2 import Zamba2Config


def test_zamba2_mixer_load_overrides_and_explicit_width(tmp_path):
    raw = {"hidden_size": 64, "mamba_expand": 2, "n_mamba_heads": 8}
    inferred = Zamba2Config.from_dict(raw, hidden_size=128, mamba_expand=3)
    assert inferred.mamba_inner_size == 384
    assert inferred.mamba_headdim == 48
    explicit = Zamba2Config.from_dict(raw, mamba_inner_size=96, hidden_mamba_act="relu")
    explicit.save_pretrained(tmp_path)
    restored = Zamba2Config.from_pretrained(tmp_path)
    assert (restored.mamba_inner_size, restored.hidden_mamba_act) == (96, "relu")
