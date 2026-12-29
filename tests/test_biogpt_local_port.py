# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BioGpt and OPT attention scaling parity with Transformers."""

import pytest
import torch


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]


def _biogpt_options():
    return {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "scale_embedding": True,
        "tie_word_embeddings": True,
        "hidden_dropout_prob": 0.0,
        "activation_dropout": 0.0,
        "attention_probs_dropout_prob": 0.0,
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_biogpt_decoder_layer_matches_reference(device, implementation, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.biogpt import BioGptConfig, BioGptDecoderLayer

    options = _biogpt_options()
    local_config = BioGptConfig(**options)
    reference_config = transformers.BioGptConfig(**options)
    local_config._attn_implementation = implementation
    reference_config._attn_implementation = implementation

    torch.manual_seed(123)
    local = BioGptDecoderLayer(local_config, 0)
    reference = transformers.models.biogpt.modeling_biogpt.BioGptDecoderLayer(reference_config, 0)
    mapping = {
        "self_attn.q_proj.": "self_attn.q.",
        "self_attn.k_proj.": "self_attn.k.",
        "self_attn.v_proj.": "self_attn.v.",
        "self_attn.out_proj.": "self_attn.out.",
        "fc1.": "up.",
        "fc2.": "down.",
        "final_layer_norm.": "final_layernorm.",
    }
    state = {}
    for name, tensor in reference.state_dict().items():
        for source, target in mapping.items():
            if name.startswith(source):
                name = target + name[len(source) :]
                break
        state[name] = tensor
    local.load_state_dict(state, strict=True)
    local = local.to(device=device, dtype=dtype).eval()
    reference = reference.to(device=device, dtype=dtype).eval()

    generator = torch.Generator().manual_seed(4321)
    hidden = torch.randn(2, 7, 32, generator=generator).to(device=device, dtype=dtype)
    mask = torch.zeros(1, 1, 7, 7, dtype=dtype)
    mask.masked_fill_(torch.ones(7, 7, dtype=torch.bool).triu(1), torch.finfo(dtype).min)
    mask = mask.to(device=device)

    actual = local(hidden, attention_mask=mask)
    expected = reference(hidden, attention_mask=mask)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_opt_attention_default_preserves_query_prescale(device, implementation, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.native.opt.configuration_opt import OPTConfig
    from gptqmodel.models.ports.native.opt.modeling_opt import OPTAttention

    options = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "ffn_dim": 64,
        "max_position_embeddings": 64,
        "attention_dropout": 0.0,
    }
    local_config = OPTConfig(**options)
    reference_config = transformers.OPTConfig(**options)
    local_config._attn_implementation = implementation
    reference_config._attn_implementation = implementation

    torch.manual_seed(123)
    local = OPTAttention(local_config, 0)
    reference = transformers.models.opt.modeling_opt.OPTAttention(reference_config, 0)
    with torch.no_grad():
        for source, target in (
            ("q_proj", "q"),
            ("k_proj", "k"),
            ("v_proj", "v"),
            ("out_proj", "out"),
        ):
            getattr(reference, source).weight.copy_(getattr(local, target).weight)
            getattr(reference, source).bias.copy_(getattr(local, target).bias)
    local = local.to(device=device, dtype=dtype).eval()
    reference = reference.to(device=device, dtype=dtype).eval()

    generator = torch.Generator().manual_seed(4321)
    hidden = torch.randn(2, 7, 32, generator=generator).to(device=device, dtype=dtype)
    mask = torch.zeros(1, 1, 7, 7, dtype=dtype)
    mask.masked_fill_(torch.ones(7, 7, dtype=torch.bool).triu(1), torch.finfo(dtype).min)
    mask = mask.to(device=device)

    actual, actual_weights = local(hidden, attention_mask=mask)
    expected, expected_weights = reference(hidden, attention_mask=mask)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if implementation == "eager":
        torch.testing.assert_close(actual_weights, expected_weights, atol=0, rtol=0)
    else:
        assert actual_weights is None
        assert expected_weights is None
