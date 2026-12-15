# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native._qwen_omni_audio import OmniAudioAttention
from gptqmodel.models.ports.native.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniAudioEncoderConfig
from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping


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
    assert ("k.bias" in attention.state_dict()) is spatial


@pytest.mark.parametrize("lengths", [(799,), (805,), (47, 805)])
@torch.inference_mode()
def test_qwen3_omni_audio_matches_transformers_at_published_window_boundary(lengths):
    from transformers import Qwen3OmniMoeAudioEncoderConfig as ReferenceConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder as Reference

    from gptqmodel.models.ports.native.qwen3_omni_moe.thinker import Qwen3OmniMoeAudioEncoder

    # Preserve the released 100-frame convolution chunks and 800-frame attention windows.
    settings = {
        "d_model": 16, "num_mel_bins": 8, "encoder_ffn_dim": 32, "encoder_attention_heads": 2,
        "encoder_layers": 2, "downsample_hidden_size": 8, "output_dim": 32,
        "n_window": 50, "n_window_infer": 800, "max_source_positions": 32,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(271)
        reference = Reference._from_config(ReferenceConfig(**settings), attn_implementation="eager").eval()
        features = torch.randn(8, sum(lengths))
    encoder = Qwen3OmniMoeAudioEncoder._from_config(
        Qwen3OmniMoeAudioEncoderConfig(**settings), attn_implementation="eager",
    ).eval()
    reference_state = reference.state_dict()
    runtime_keys = set(encoder.state_dict())
    mapping = native_checkpoint_key_mapping(runtime_keys, reference_state)
    canonical_state = {mapping.get(key, key): value for key, value in reference_state.items()}
    assert len(canonical_state) == len(reference_state)
    assert set(canonical_state) == runtime_keys
    encoder.load_state_dict(canonical_state)
    frame_lengths = torch.tensor(lengths)
    expected = reference(features, feature_lens=frame_lengths).last_hidden_state
    result = encoder(features, feature_lens=frame_lengths).last_hidden_state
    torch.testing.assert_close(result, expected, atol=2e-7, rtol=1e-5)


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
