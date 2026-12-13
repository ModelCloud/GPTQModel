# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM


def test_mpt_embedding_fraction_changes_only_input_embedding_gradients():
    torch.manual_seed(42)
    options = {
        "d_model": 32, "n_heads": 4, "n_layers": 2, "vocab_size": 37, "max_seq_len": 64,
        "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": False,
    }
    reference = MptForCausalLM(MptConfig(**options)).train()
    actual = MptForCausalLM(MptConfig(**options, embedding_fraction=0.25)).train()
    actual.load_state_dict(reference.state_dict())
    tokens = torch.tensor([[1, 3, 4, 5, 6, 7]])
    before = reference(tokens, use_cache=False).logits
    after = actual(tokens, use_cache=False).logits
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    base_grads = torch.autograd.grad(before.square().mean(), (
        reference.transformer.token_embedding.weight, reference.lm_head.weight,
    ))
    scaled_grads = torch.autograd.grad(after.square().mean(), (
        actual.transformer.token_embedding.weight, actual.lm_head.weight,
    ))
    torch.testing.assert_close(scaled_grads[0], base_grads[0] * 0.25, rtol=0, atol=0)
    torch.testing.assert_close(scaled_grads[1], base_grads[1], rtol=0, atol=0)
    provided = actual.transformer.token_embedding(tokens).detach().requires_grad_()
    from_provided = actual(inputs_embeds=provided, use_cache=False).logits
    direct = reference(inputs_embeds=provided, use_cache=False).logits
    torch.testing.assert_close(torch.autograd.grad(from_provided.square().mean(), provided)[0],
                               torch.autograd.grad(direct.square().mean(), provided)[0], rtol=0, atol=0)
