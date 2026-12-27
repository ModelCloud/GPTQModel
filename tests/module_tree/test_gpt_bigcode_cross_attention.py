# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.definitions.gpt_bigcode import GptBigCodeQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.gpt_bigcode.configuration_gpt_bigcode import GPTBigCodeConfig
from gptqmodel.models.ports.native.gpt_bigcode.modeling_gpt_bigcode import GPTBigCodeForCausalLM


def test_gpt_bigcode_cross_attention_weights_are_explicit_dense_owners():
    config = GPTBigCodeConfig(
        vocab_size=37, n_positions=32, n_embd=32, n_head=4, n_layer=1,
        bos_token_id=1, eos_token_id=2, add_cross_attention=True, multi_query=False,
        attn_implementation="eager",
    )
    model = GPTBigCodeForCausalLM(config).eval()
    plan = ModulePlan.from_tree(GptBigCodeQModel.module_tree)
    block = model.transformer.h[0]
    owned_leaves = {
        name.rsplit(".", 1)[0] for name in block.state_dict()
        if name.startswith(("crossattention.", "ln_cross_attn."))
    }
    assert owned_leaves == {"crossattention.q", "crossattention.fused_qkv", "crossattention.out", "ln_cross_attn"}

    ids = torch.tensor([[1, 3, 4, 5]])
    encoder = torch.randn(1, 7, config.n_embd)
    with torch.inference_mode():
        enabled = model(ids, encoder_hidden_states=encoder, use_cache=False).logits
        disabled = model(ids, use_cache=False).logits
    assert not torch.equal(enabled, disabled)

    for leaf in owned_leaves:
        spec = plan.find(leaf)
        assert spec is not None, leaf
        assert "!" in spec.flags
        assert not spec.quantize
