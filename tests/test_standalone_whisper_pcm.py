# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel_torch.whisper_audio import WhisperWaveformProcessor


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@pytest.mark.parametrize("bins,seconds", [(80, 30), (128, 1)])
def test_whisper_pcm_against_processor(tmp_path, device, bins, seconds):
    from transformers import WhisperFeatureExtractor

    reference = WhisperFeatureExtractor(feature_size=bins, chunk_length=seconds)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(reference.to_dict()))
    processor = WhisperWaveformProcessor.from_checkpoint(tmp_path)
    length = 16000 * seconds
    tone = (torch.sin(torch.arange(length + 227) * 0.17) * 20000).short()
    rows = [torch.zeros(17), tone[:321], tone[:length], tone]
    for batch in (rows, torch.stack([tone[:321], tone[321:642]])):
        normalized = [(row.float() / 32768 if row.dtype == torch.int16 else row).numpy() for row in batch]
        expected = reference(
            normalized, sampling_rate=16000, return_attention_mask=True, return_tensors="pt", device=device
        )
        data = [row.to(device) for row in batch] if isinstance(batch, list) else batch.to(device)
        actual = processor(data, sampling_rate=16000)
        for name, value in actual.items():
            torch.testing.assert_close(value.cpu(), expected[name], atol=1e-5, rtol=1e-5)


def test_whisper_pcm_rejects_mismatched_sample_rate():
    processor = WhisperWaveformProcessor({"feature_extractor_type": "WhisperFeatureExtractor"})
    with pytest.raises(ValueError, match="16000 Hz"):
        processor(torch.zeros(10), sampling_rate=8000)


def test_native_whisper_feature_kernel():
    from transformers import WhisperFeatureExtractor

    from gptqmodel.models.ports.native.whisper.feature_extraction_whisper import (
        WhisperFeatureExtractor as NativeExtractor,
    )

    samples = torch.linspace(-1.0, 1.0, 4073).numpy()
    kwargs = {"sampling_rate": 16000, "return_attention_mask": True, "return_tensors": "pt"}
    actual = NativeExtractor(chunk_length=1)(samples, **kwargs)
    expected = WhisperFeatureExtractor(chunk_length=1)(samples, **kwargs)
    torch.testing.assert_close(actual.input_features, expected.input_features)
    torch.testing.assert_close(actual.attention_mask, expected.attention_mask)
