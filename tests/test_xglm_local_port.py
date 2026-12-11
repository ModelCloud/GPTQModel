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
