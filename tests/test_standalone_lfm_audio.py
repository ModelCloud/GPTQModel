# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.lfm_audio import LfmAudioEncoder


@pytest.fixture
def fp32_convolution():
    # Compare packet boundaries at full precision across cuDNN convolution shapes.
    with torch.backends.cudnn.flags(allow_tf32=False):
        yield


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")),
])
@torch.inference_mode()
def test_lfm_audio_padded_inputs_and_interleaved_streams(device, fp32_convolution):
    from gptqmodel.models.ports.lfm3_omni.configuration_lfm3_omni import Lfm3OmniEncoderConfig
    from gptqmodel.models.ports.lfm3_omni.modeling_lfm3_omni import Lfm3OmniEncoder

    config = Lfm3OmniEncoderConfig(
        num_mel_bins=8, conv_channels=8, hidden_size=16, sliding_window=3,
        text_config={
            "vocab_size": 2, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 3,
            "num_attention_heads": 2, "num_key_value_heads": 1, "layer_types": ["conv", "full_attention", "conv"],
            "block_auto_adjust_ff_dim": False, "conv_L_cache": 3, "attn_implementation": "eager",
        },
    )
    generator = torch.Generator().manual_seed(49)
    first = torch.randn(1, 8, 71, generator=generator).to(device)
    second = torch.randn(1, 8, 49, generator=generator).to(device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(107)
        oracle = Lfm3OmniEncoder(config).eval().to(device)
    candidate = LfmAudioEncoder(config.to_dict()).eval().to(device)
    candidate.load_state_dict(oracle.state_dict(), strict=True)

    # Padding is nonzero to expose leakage at the downsampler's intermediate boundaries.
    padded = torch.cat((first, torch.nn.functional.pad(second, (0, 22), value=19)), dim=0)
    lengths = torch.tensor([71, 49], device=device)
    expected, expected_lengths = oracle(padded, lengths)
    actual, actual_lengths = candidate(padded, lengths)
    torch.testing.assert_close(actual_lengths, expected_lengths, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    active = [None, None]
    pieces = [[], []]
    for index, start, end, final in ((0, 0, 7, False), (1, 0, 28, False), (0, 7, 57, False),
                                      (1, 28, 49, False), (0, 57, 71, True), (1, 49, 49, True)):
        samples = (first, second)[index]
        result, active[index] = candidate.stream(samples[..., start:end], active[index], is_final=final)
        pieces[index].append(result)

    for index, samples in enumerate((first, second)):
        stored = active[index].backbone_cache.layers[1][0]
        assert stored.size(2) == config.sliding_window - 1
        oracle_result, _ = oracle(samples, lengths[index:index + 1])
        torch.testing.assert_close(torch.cat(pieces[index], dim=1), oracle_result, atol=2e-6, rtol=2e-5)
        with pytest.raises(ValueError, match="finalized"):
            candidate.stream(samples[..., :1], active[index])
