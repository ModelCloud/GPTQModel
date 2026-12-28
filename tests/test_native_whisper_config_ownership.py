# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.whisper.configuration_whisper import WhisperConfig
from gptqmodel.models.ports.native.whisper.modeling_whisper import WhisperForCausalLM, WhisperForConditionalGeneration


def _config(d_model=16, **kwargs):
    return WhisperConfig(vocab_size=32, d_model=d_model, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=32,
                           decoder_ffn_dim=32, max_source_positions=8, max_target_positions=8,
                           num_mel_bins=4, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1, **kwargs)


@pytest.mark.parametrize("causal_first", [False, True])
@torch.inference_mode()
def test_whisper_audio_generation_after_construction_of_shared_config_heads(causal_first):
    config = _config()
    torch.manual_seed(70)
    audio = torch.randn(1, 4, 16)
    args = {"max_new_tokens": 2, "suppress_tokens": [], "begin_suppress_tokens": []}
    if causal_first:
        causal = WhisperForCausalLM(config).eval()
    speech = WhisperForConditionalGeneration(config).eval()
    if not causal_first:
        before = speech.generate(audio, **args)
        causal = WhisperForCausalLM(config).eval()
        assert torch.equal(speech.generate(audio, **args), before)
    else:
        assert speech.generate(audio, **args).size(0) == 1
    assert config.is_encoder_decoder and speech.config.is_encoder_decoder
    assert not causal.config.is_encoder_decoder
    generated = causal.generate(torch.tensor([[1, 3]]), max_new_tokens=1)
    assert generated.size(1) == 3



@torch.no_grad()
def test_whisper_decoder_causality_does_not_change_encoder_states():
    config = _config(attn_implementation="sdpa")
    speech = WhisperForConditionalGeneration(config).eval()
    audio = torch.randn(1, 4, 16)
    ids = torch.tensor([[1, 3, 5]])
    expected = speech(input_features=audio, decoder_input_ids=ids, use_cache=False)
    actual = speech(input_features=audio, decoder_input_ids=ids, is_causal=True, use_cache=False)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    torch.testing.assert_close(actual.logits, expected.logits)


@torch.no_grad()
def test_whisper_half_query_scaling_and_positional_attention_request():
    config = _config(d_model=24, attn_implementation="eager")
    attention = WhisperForConditionalGeneration(config).eval().half().model.decoder.layers[0].cross_attn
    assert attention.k.bias is None
    target = torch.randn(2, 3, 24, dtype=torch.float16)
    source = torch.randn(2, 7, 24, dtype=torch.float16)

    def heads(x):
        return x.view(2, -1, 4, 6).transpose(1, 2)

    # Whisper scales Q before the half-precision product, rounding before softmax.
    query = heads(attention.q(target) * (6 ** -0.5))
    scores = query @ heads(attention.k(source)).transpose(-1, -2)
    expected = scores.softmax(-1)
    output, weights = attention(target, source, None, None, True)
    torch.testing.assert_close(weights, expected, atol=0, rtol=0)
    context = (expected @ heads(attention.v(source))).transpose(1, 2).flatten(2)
    torch.testing.assert_close(output, attention.out(context))
