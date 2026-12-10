# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from gptqmodel_torch.minicpmo_audio import MiniCPMOWaveformProcessor


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_minicpmo_pcm_matches_whisper_chunks_and_prompt_rows(tmp_path, device):
    from transformers import WhisperFeatureExtractor

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "minicpmo", "audio_config": {"num_mel_bins": 8},
    }))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "audio_processor": {"feature_extractor_type": "MiniCPMAAudioProcessor", "chunk_length": 1},
    }))
    processor = MiniCPMOWaveformProcessor.from_checkpoint(tmp_path)
    reference = WhisperFeatureExtractor(chunk_length=1, feature_size=8)
    long = torch.sin(torch.arange(16321) / 13)
    first = (torch.arange(650) * 73 - 9000).to(torch.int16)
    second = torch.linspace(-0.8, 0.6, 935)
    third = torch.linspace(0.2, -0.1, 640)
    fourth = torch.sin(torch.arange(321) / 29)

    expected_inputs = (long[:16000], long[16000:], torch.cat((first.float() / 32768, second)), third, fourth)
    expected = reference(
        [record.numpy() for record in expected_inputs],
        sampling_rate=16000, return_attention_mask=True, return_tensors="pt", device=device,
    )
    lengths = expected.attention_mask.sum(dim=1)
    actual = processor(
        [[long.to(device)], [], [record.to(device) for record in (first, second, third, fourth)]],
        sampling_rate=16000, audio_parts=[[0], [], [1, 1, 2, 1]],
    )
    expected_features = pad_sequence(
        [spectrogram[:, :length].T for spectrogram, length in zip(expected.input_features, lengths, strict=True)],
        batch_first=True,
    ).transpose(1, 2)
    torch.testing.assert_close(actual["audio_features"].cpu(), expected_features, atol=1e-5, rtol=1e-5)
    assert [row.tolist() for row in actual["audio_feature_lens"]] == [[100, 3], [], [10, 4, 3]]


def test_minicpmo_pcm_accepts_single_recording_and_empty_prompts(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "minicpmo"}))
    processor = MiniCPMOWaveformProcessor.from_checkpoint(tmp_path)
    single = processor(torch.zeros(321), sampling_rate=16000)
    assert single["audio_features"].shape == (1, 80, 3)
    assert single["audio_feature_lens"][0].tolist() == [3]
    empty = processor([[], []], sampling_rate=16000)
    assert empty["audio_features"] == []
    assert [row.tolist() for row in empty["audio_feature_lens"]] == [[], []]
    with pytest.raises(ValueError, match="16000 Hz"):
        processor(torch.zeros(321), sampling_rate=8000)
