# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.ports.native.gpt_bigcode.configuration_gpt_bigcode import GPTBigCodeConfig
from gptqmodel.models.ports.native.gpt_bigcode.modeling_gpt_bigcode import GPTBigCodeForCausalLM


def test_gpt_bigcode_causal_mask_has_no_context_squared_buffer():
    config = GPTBigCodeConfig(
        vocab_size=37, n_positions=256, n_embd=32, n_head=4, n_layer=2,
        bos_token_id=1, eos_token_id=2, attn_implementation="eager",
    )
    model = GPTBigCodeForCausalLM(config).eval()
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    with torch.inference_mode():
        full = model(ids, use_cache=False).logits
        prefill = model(ids[:, :-1], use_cache=True)
        cached = model(ids[:, -1:], cache=prefill.cache, use_cache=True).logits
    torch.testing.assert_close(cached, full[:, -1:], atol=1e-6, rtol=1e-6)
    assert not any(buffer.shape[-2:] == (256, 256) for _, buffer in model.named_buffers())
