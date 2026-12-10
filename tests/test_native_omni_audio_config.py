# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest

from gptqmodel.models.ports.native._qwen_omni_audio import OmniAudioAttention
from gptqmodel.models.ports.native.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniAudioEncoderConfig
from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig


@pytest.mark.parametrize(("config_cls", "extra", "spatial"), [
    (Qwen2_5OmniAudioEncoderConfig, {}, False),
    (Qwen2_5OmniAudioEncoderConfig, {"conv_chunksize": 64}, True),
    (Qwen3OmniMoeAudioEncoderConfig, {}, True),
])
def test_audio_frontend_preserves_key_projection_shape(config_cls, extra, spatial, tmp_path):
    config = config_cls.from_dict({"d_model": 16, "encoder_attention_heads": 2, **extra})
    config.save_pretrained(tmp_path)
    restored = config_cls.from_pretrained(tmp_path)
    assert restored.spatial_convolution is spatial
    attention = OmniAudioAttention(restored)
    assert ("k_proj.bias" in attention.state_dict()) is spatial


def test_omni_merge_size_survives_nested_overrides_and_reload(tmp_path):
    from gptqmodel.models.ports.native.configuration_omni_geometry import generation_spatial_merge_size
    from gptqmodel.models.ports.native.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniTalkerConfig,
        Qwen2_5OmniThinkerConfig,
    )
    from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeThinkerConfig

    talker = Qwen2_5OmniTalkerConfig.from_dict({}, spatial_merge_size=3)
    assert generation_spatial_merge_size(talker) == 3
    for config_class in (Qwen2_5OmniThinkerConfig, Qwen3OmniMoeThinkerConfig):
        config = config_class.from_dict({}, vision_config={"spatial_merge_size": 3})
        assert generation_spatial_merge_size(config) == 3
        config.vision_config.spatial_merge_size = 4
        config.save_pretrained(tmp_path)
        assert generation_spatial_merge_size(config_class.from_pretrained(tmp_path)) == 4
