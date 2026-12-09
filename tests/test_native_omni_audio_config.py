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
