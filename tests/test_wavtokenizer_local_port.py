# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import WavTokenizerConfig as ReferenceConfig
from transformers import WavTokenizerModel as ReferenceCodec

from gptqmodel.models.ports.wavtokenizer import WavTokenizerEncoderModel, WavTokenizerModel
from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map


@pytest.mark.parametrize("ratios", [[4, 2], [3, 3]])
def test_codec_checkpoint_matches_reference(tmp_path, ratios):
    with torch.random.fork_rng():
        torch.manual_seed(735)
        source = ReferenceCodec(ReferenceConfig(
            upsampling_ratios=ratios, hidden_size=16, codebook_dim=16, codebook_size=23,
            num_filters=4, decoder_hidden_size=12, decoder_intermediate_size=24,
            decoder_attention_num_groups=4, decoder_num_layers=2,
        )).eval()
        codebook = source.encoder_model.quantizer.codebook
        codebook.embed.normal_()
        source.save_pretrained(tmp_path)
        waveform = torch.randn(2, 1, 103)

    codec = WavTokenizerModel.from_pretrained(tmp_path).eval()
    encoder = WavTokenizerEncoderModel.from_pretrained(tmp_path).eval()
    released = source.state_dict()
    state = codec.state_dict()
    mapping = runtime_checkpoint_key_map(codec, released)
    assert set(mapping) == set(released)
    assert set(mapping.values()) == set(state)
    mask = torch.ones(2, 103, dtype=torch.bool)
    mask[0, 66:] = False
    with torch.inference_mode():
        expected = source(waveform, padding_mask=mask)
        actual = codec(waveform, padding_mask=mask)
        torch.testing.assert_close(actual.audio_codes, expected.audio_codes, rtol=0, atol=0)
        torch.testing.assert_close(actual.audio_codes_mask, expected.audio_codes_mask)
        torch.testing.assert_close(actual.audio_values, expected.audio_values, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(encoder(waveform).audio_codes, expected.audio_codes)
        codes = torch.arange(20).reshape(2, 10)
        for bandwidth in [0, 2]:
            decoded = codec.decode(codes, bandwidth_id=bandwidth, return_dict=False)[0]
            torch.testing.assert_close(decoded, source.decode(codes, bandwidth_id=bandwidth).audio_values,
                                       rtol=1e-5, atol=2e-6)
        assert len(codec(waveform, return_dict=False)) == 2
