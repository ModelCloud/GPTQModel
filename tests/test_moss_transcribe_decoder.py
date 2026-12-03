# SPDX-License-Identifier: Apache-2.0
import torch
import transformers

from gptqmodel.models.ports.moss_transcribe_diarize import (
    MossTranscribeDiarizeConfig,
    MossTranscribeDiarizeForConditionalGeneration,
)


def test_asr_features_padding_logits_and_cached_decode():
    audio = {"num_mel_bins": 8, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
             "intermediate_size": 32, "max_source_positions": 12}
    text = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "intermediate_size": 64, "head_dim": 8, "vocab_size": 64}
    args = {"audio_config": audio, "text_config": text, "audio_merge_size": 2, "audio_token_id": 55,
            "attn_implementation": "eager"}
    ref = transformers.MossTranscribeDiarizeForConditionalGeneration(transformers.MossTranscribeDiarizeConfig(**args)).eval()
    model = MossTranscribeDiarizeForConditionalGeneration(MossTranscribeDiarizeConfig(**args)).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    data = torch.randn(2, 8, 24)
    mask = torch.arange(24)[None, :] < torch.tensor([[24], [11]])
    ids = torch.tensor([[1, 55, 55, 55, 55, 55, 55, 4], [0, 0, 0, 1, 55, 55, 55, 5]])
    outputs = []
    for m in (ref, model):
        o = m(ids, input_features=data, input_features_mask=mask, use_cache=True)
        next_token = m(ids[:, -1:], cache=o.cache)
        features = m.get_audio_features(data, mask, padding_mask=None)
        outputs.append((features.last_hidden_state, features.pooler_output, o.logits, next_token.logits))
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b)


def test_waveform_chunking_and_padding_match_audio_reference():
    import numpy as np

    from gptqmodel.models.ports.moss_transcribe_diarize.processing import MossTranscribeDiarizeFeatureExtractor

    params = {"feature_size": 8, "chunk_length": 1, "sampling_rate": 16000, "hop_length": 160}
    waves = [np.random.default_rng(15).normal(size=n).astype(np.float32) for n in (161, 17001)]
    ref = transformers.MossTranscribeDiarizeFeatureExtractor(**params)(waves, sampling_rate=16000, return_tensors="pt")
    local = MossTranscribeDiarizeFeatureExtractor(**params)(waves, sampling_rate=16000, return_tensors="pt")
    for key in ref:
        torch.testing.assert_close(local[key], ref[key])
