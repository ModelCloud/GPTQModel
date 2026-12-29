# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import XGLMConfig as OracleConfig
from transformers import XGLMForCausalLM as Oracle

from gptqmodel.models.ports.xglm import XGLMConfig, XGLMForCausalLM


@pytest.mark.parametrize("cross", [False, True])
def test_decoder_prefill_cache_and_padding(cross):
    options = {"vocab_size": 64, "d_model": 32, "num_layers": 2, "attention_heads": 4, "ffn_dim": 64,
                   "max_position_embeddings": 16, "add_cross_attention": cross, "attn_implementation": "eager"}
    torch.manual_seed(194)
    reference = Oracle(OracleConfig(**options)).eval()
    local = XGLMForCausalLM(XGLMConfig(**options)).eval()
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    local.load_state_dict(
        {canonicalize_checkpoint_key(name): value for name, value in reference.state_dict().items()},
        strict=True,
    )
    ids = torch.tensor([[1, 3, 4, 5], [9, 8, 7, 6]])
    mask = ids.ne(1)
    extra = {"encoder_hidden_states": torch.randn(2, 3, 32),
             "encoder_attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]])} if cross else {}
    with torch.no_grad():
        a = reference(ids, attention_mask=mask, labels=ids, output_hidden_states=True, use_cache=True, **extra)
        b = local(ids, attention_mask=mask, labels=ids, output_hidden_states=True, use_cache=True, **extra)
        torch.testing.assert_close(b.logits, a.logits)
        torch.testing.assert_close(b.loss, a.loss)
        for h, ref_h in zip(b.hidden_states, a.hidden_states, strict=True):
            torch.testing.assert_close(h, ref_h)
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
        a = reference(ids[:, -1:], attention_mask=mask, cache=a.cache, **extra)
        b = local(ids[:, -1:], attention_mask=mask, cache=b.cache, **extra)
        torch.testing.assert_close(b.logits, a.logits)


def _attention_config():
    return {
        "vocab_size": 32,
        "d_model": 32,
        "ffn_dim": 64,
        "num_layers": 1,
        "attention_heads": 4,
        "max_position_embeddings": 32,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
        "layerdrop": 0.0,
        "scale_embedding": False,
        "use_cache": False,
        "attn_implementation": "eager",
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_attention_scaling_matches_reference(dtype):
    from transformers.models.xglm.modeling_xglm import XGLMAttention as ReferenceAttention

    torch.manual_seed(11)
    reference = ReferenceAttention(
        embed_dim=32, num_heads=4, dropout=0.0, is_decoder=True, bias=True, layer_idx=0,
    ).to(dtype).eval()
    local = XGLMForCausalLM(XGLMConfig(**_attention_config())).to(dtype).eval().model.layers[0].self_attn
    local.load_state_dict(
        {
            "q.weight": reference.q_proj.weight,
            "q.bias": reference.q_proj.bias,
            "k.weight": reference.k_proj.weight,
            "k.bias": reference.k_proj.bias,
            "v.weight": reference.v_proj.weight,
            "v.bias": reference.v_proj.bias,
            "out.weight": reference.out_proj.weight,
            "out.bias": reference.out_proj.bias,
        },
        strict=True,
    )

    hidden = torch.randn(2, 8, 32, dtype=dtype)
    expected, expected_weights = reference(hidden)
    actual, actual_weights = local(hidden)

    tolerance = 1e-6 if dtype is torch.float32 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_weights, expected_weights, atol=tolerance, rtol=tolerance)


@torch.no_grad()
def test_causal_lm_outputs_match_reference():
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    options = _attention_config()
    torch.manual_seed(7)
    reference = Oracle(OracleConfig(**options)).eval()
    local = XGLMForCausalLM(XGLMConfig(**options)).eval()
    local.load_state_dict(
        {canonicalize_checkpoint_key(name): value for name, value in reference.state_dict().items()},
        strict=True,
    )

    input_ids = torch.tensor([[1, 5, 7, 9, 11, 13, 2, 4], [3, 6, 8, 10, 12, 14, 16, 2]])
    attention_mask = torch.tensor([[1] * 8, [1] * 6 + [0] * 2])
    actual = local(input_ids, attention_mask=attention_mask, output_attentions=True)
    expected = reference(input_ids, attention_mask=attention_mask, output_attentions=True)

    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual.attentions[0], expected.attentions[0], atol=1e-6, rtol=1e-6)


@torch.no_grad()
def test_position_table_is_cached_and_grows_with_reference():
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    options = _attention_config()
    options["max_position_embeddings"] = 8
    torch.manual_seed(17)
    reference = Oracle(OracleConfig(**options)).eval()
    local = XGLMForCausalLM(XGLMConfig(**options)).eval()
    local.load_state_dict(
        {canonicalize_checkpoint_key(name): value for name, value in reference.state_dict().items()},
        strict=True,
    )

    assert "model.embed_positions.weights" not in local.state_dict()
    positions = torch.arange(16).unsqueeze(0)
    expected = reference.model.embed_positions(positions, 0)
    actual = local.model.embed_positions(positions, 0)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert local.model.embed_positions.weights.shape[0] == reference.model.embed_positions.weights.shape[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA sinusoidal rounding check")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_long_sequence_logits_match_reference_on_cuda(dtype):
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    options = _attention_config()
    options["max_position_embeddings"] = 2048
    torch.manual_seed(7)
    reference = Oracle(OracleConfig(**options)).to(device="cuda", dtype=dtype).eval()
    local = XGLMForCausalLM(XGLMConfig(**options)).to(device="cuda", dtype=dtype).eval()
    local.load_state_dict(
        {canonicalize_checkpoint_key(name): value for name, value in reference.state_dict().items()},
        strict=True,
    )

    input_ids = torch.tensor([[1, 5, 7, 9, 11, 13, 2, 4] * 64], device="cuda")
    actual = local(input_ids).logits
    expected = reference(input_ids).logits

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
