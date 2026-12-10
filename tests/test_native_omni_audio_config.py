# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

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
    encoder.load_state_dict(reference.state_dict())
    frame_lengths = torch.tensor(lengths)
    expected = reference(features, feature_lens=frame_lengths).last_hidden_state
    result = encoder(features, feature_lens=frame_lengths).last_hidden_state
    torch.testing.assert_close(result, expected, atol=2e-7, rtol=1e-5)
