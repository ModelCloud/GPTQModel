# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OpenAI GPT attention backend and reference parity."""

import pytest
import torch


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
]


def _options():
    return {
        "vocab_size": 32,
        "n_positions": 16,
        "n_embd": 32,
        "n_head": 4,
        "n_layer": 1,
        "embd_pdrop": 0.0,
        "resid_pdrop": 0.0,
        "attn_pdrop": 0.0,
        "afn": "gelu",
    }


def _local_state_from_reference(reference):
    renames = {
        "transformer.h.0.attn.c_attn.": "transformer.h.0.self_attn.fused_qkv.",
        "transformer.h.0.attn.c_proj.": "transformer.h.0.self_attn.out.",
        "transformer.h.0.mlp.c_fc.": "transformer.h.0.mlp.up.",
        "transformer.h.0.mlp.c_proj.": "transformer.h.0.mlp.down.",
        "transformer.h.0.ln_1.": "transformer.h.0.input_layernorm.",
        "transformer.h.0.ln_2.": "transformer.h.0.post_attention_layernorm.",
    }
    state = {}
    for name, tensor in reference.state_dict().items():
        for source, target in renames.items():
            if name.startswith(source):
                name = target + name[len(source) :]
                break
        state[name] = tensor
    return state


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_openai_gpt_matches_reference_with_attention_outputs(device, dtype):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.openai_gpt import OpenAIGPTConfig, OpenAIGPTLMHeadModel

    options = _options()
    local_config = OpenAIGPTConfig(**options)
    reference_config = transformers.OpenAIGPTConfig(**options)
    torch.manual_seed(17)
    local = OpenAIGPTLMHeadModel(local_config)
    reference = transformers.OpenAIGPTLMHeadModel(reference_config)
    assert local.config._attn_implementation == "eager"
    assert reference.config._attn_implementation == "eager"
    local.load_state_dict(_local_state_from_reference(reference), strict=True)
    local = local.to(device=device, dtype=dtype).eval()
    reference = reference.to(device=device, dtype=dtype).eval()

    input_ids = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]], device=device
    )
    attention_mask = torch.ones((2, 8), dtype=torch.long, device=device)
    attention_mask[0, 6:] = 0
    actual = local(input_ids, attention_mask=attention_mask, output_attentions=True)
    expected = reference(input_ids, attention_mask=attention_mask, output_attentions=True)

    tolerance = {torch.float32: 1e-6, torch.float16: 2e-4, torch.bfloat16: 2e-3}[dtype]
    torch.testing.assert_close(actual.logits, expected.logits, atol=tolerance, rtol=0)
    assert len(actual.attentions) == len(expected.attentions) == 1
    torch.testing.assert_close(actual.attentions[0], expected.attentions[0], atol=tolerance, rtol=0)


@pytest.mark.parametrize("implementation", ["sdpa", "flash_attention_2", "flex_attention"])
def test_openai_gpt_rejects_unsupported_attention_backends(implementation):
    pytest.importorskip("transformers", minversion="5.26.0")
    from gptqmodel.models.ports.openai_gpt import OpenAIGPTConfig, OpenAIGPTLMHeadModel

    with pytest.raises(ValueError, match="does not support"):
        OpenAIGPTLMHeadModel(OpenAIGPTConfig(**_options(), attn_implementation=implementation))
