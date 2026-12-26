# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.cohere_asr_v2.processing import CohereAsrV2Processor


@pytest.fixture
def processor():
    vocab = {"▁": 13764, "<|verbatim|>": 221, "<|clean|>": 222, "<|en|>": 62, "<|unklang|>": 21}
    return CohereAsrV2Processor(SimpleNamespace(get_vocab=lambda: vocab), {
        "feature_extractor": {"feature_size": 128, "sampling_rate": 16000, "n_fft": 512, "win_length": 400,
                                  "hop_length": 160, "preemphasis": 0.97, "max_audio_clip_s": 35},
        "prompt_template": ["▁", "<|{transcript_mode}|>", "<|{language}|>"],
        "prompt_slots": {
            "language": {"values": ["en"], "auto": "unklang", "default": None},
            "transcript_mode": {"values": ["verbatim", "clean"], "default": "verbatim"},
        },
    })


def test_clip_batch(processor):
    assert processor.prompt_ids() == [13764, 221, 21]
    audio = torch.randn(1600, generator=torch.Generator().manual_seed(12))
    batch = processor.apply_transcription_request([audio, audio[:825]], "en", "clean")
    assert batch.decoder_input_ids.tolist() == [[13764, 222, 62]] * 2
    assert batch.attention_mask.sum(-1).tolist() == [10, 5]
    assert batch.input_features.shape == (2, 11, 128)
    assert torch.isfinite(batch.input_features).all()
    assert not batch.input_features[~batch.attention_mask.bool()].any()
    # Narrow-band inputs amplify small batched FFT differences in near-silent bins.
    tone = torch.arange(1600).float().sin()
    tones = processor.apply_transcription_request([tone, tone[:825]])
    torch.testing.assert_close(processor.apply_transcription_request(tone).input_features[0],
                               tones.input_features[0], atol=2e-4, rtol=2e-4)
    single = processor.apply_transcription_request(audio)
    torch.testing.assert_close(single.input_features[0], batch.input_features[0])


@pytest.mark.parametrize("audio", [[], [0.] * 319, torch.zeros(560001)])
def test_invalid_duration(processor, audio):
    with pytest.raises(ValueError):
        processor.apply_transcription_request(audio)


def test_invalid_options(processor):
    with pytest.raises(ValueError, match="language"):
        processor.prompt_ids("invalid")
    with pytest.raises(ValueError, match="transcript_mode"):
        processor.prompt_ids(transcript_mode="invalid")
    with pytest.raises(ValueError, match="16000"):
        processor.apply_transcription_request(torch.zeros(800), sampling_rate=8000)
