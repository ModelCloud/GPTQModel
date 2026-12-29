# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.musicgen.composite import (
    MusicgenConfig,
    MusicgenForConditionalGeneration,
)
from gptqmodel.models.ports.musicgen.text_encoder import TextAttention


def _text_config(**overrides):
    return {
        "d_model": 32,
        "d_kv": 8,
        "d_ff": 48,
        "num_heads": 4,
        "num_layers": 1,
        "vocab_size": 64,
        "dropout_rate": 0.0,
        "layer_norm_epsilon": 1e-6,
        "relative_attention_num_buckets": 8,
        "relative_attention_max_distance": 16,
        "feed_forward_proj": "relu",
        **overrides,
    }


def _tiny_composite_config(attn_implementation):
    options = {
        "text_encoder": _text_config(),
        "decoder": {
            "hidden_size": 16,
            "ffn_dim": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_codebooks": 1,
            "vocab_size": 32,
            "cross_attention_hidden_size": 16,
        },
        "audio_encoder": {
            "hidden_size": 16,
            "codebook_size": 32,
            "codebook_dim": 8,
            "num_filters": 8,
            "kernel_size": 3,
            "last_kernel_size": 3,
            "upsampling_ratios": [2],
            "sampling_rate": 32000,
            "target_bandwidths": [1.0],
        },
    }
    if attn_implementation is not None:
        options["attn_implementation"] = attn_implementation
    return MusicgenConfig(**options)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, "sdpa"), ("eager", "eager"), ("sdpa", "sdpa")],
)
def test_composite_attention_backend_reaches_text_encoder(requested, expected):
    model = MusicgenForConditionalGeneration(_tiny_composite_config(requested))

    assert model.config._attn_implementation == expected
    assert model.decoder.config._attn_implementation == expected
    assert model.text_encoder.attn_implementation == expected
    assert all(layer.self_attn.attn_implementation == expected for layer in model.text_encoder.layers)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_switching_composite_backend_updates_text_encoder(attn_implementation):
    model = MusicgenForConditionalGeneration(_tiny_composite_config(attn_implementation))
    other = "eager" if attn_implementation == "sdpa" else "sdpa"

    model.set_attn_implementation(other)

    assert model.config._attn_implementation == other
    assert model.decoder.config._attn_implementation == other
    assert model.text_encoder.attn_implementation == other
    assert all(layer.self_attn.attn_implementation == other for layer in model.text_encoder.layers)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_text_attention_matches_t5_reference(attn_implementation, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.t5.modeling_t5 import T5Attention

    config = _text_config()
    t5_config = transformers.T5Config(**config, is_decoder=False, has_relative_attention_bias=True)
    t5_config._attn_implementation = attn_implementation

    torch.manual_seed(41)
    reference = T5Attention(t5_config, has_relative_attention_bias=True, layer_idx=0).to(dtype).eval()
    local = TextAttention(config, attn_implementation=attn_implementation).to(dtype).eval()
    local.load_state_dict(
        {
            "q.weight": reference.q.weight,
            "k.weight": reference.k.weight,
            "v.weight": reference.v.weight,
            "out.weight": reference.o.weight,
        },
        strict=True,
    )

    hidden = torch.randn(2, 7, 32, dtype=dtype)
    bias = torch.randn(1, 4, 7, 7, dtype=dtype) * 0.5
    with torch.no_grad():
        expected = reference(hidden, position_bias=bias, mask=None)[0]
        actual = local(hidden, bias)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_text_attention_training_dropout_matches_t5_reference(attn_implementation):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.t5.modeling_t5 import T5Attention

    config = _text_config(dropout_rate=0.5)
    t5_config = transformers.T5Config(**config, is_decoder=False, has_relative_attention_bias=True)
    t5_config._attn_implementation = attn_implementation

    torch.manual_seed(1)
    reference = T5Attention(t5_config, has_relative_attention_bias=True, layer_idx=0).train()
    local = TextAttention(config, attn_implementation=attn_implementation).train()
    local.load_state_dict(
        {
            "q.weight": reference.q.weight,
            "k.weight": reference.k.weight,
            "v.weight": reference.v.weight,
            "out.weight": reference.o.weight,
        },
        strict=True,
    )

    hidden = torch.randn(2, 9, 32)
    bias = torch.randn(1, 4, 9, 9) * 0.5
    with torch.no_grad():
        torch.manual_seed(11)
        expected = reference(hidden, position_bias=bias, mask=None)[0]
        torch.manual_seed(11)
        actual = local(hidden, bias)
        torch.manual_seed(12)
        different = local(hidden, bias)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.equal(actual, different)
