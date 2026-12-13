# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization.rotation.rotation import fuse_layer_norms
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
])
def test_declared_norm_fold_rejects_unrepresentable_source_weights_before_mutation(device):
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=4, hidden_size=4, intermediate_size=12, num_hidden_layers=2,
        num_attention_heads=1, num_key_value_heads=1, tie_word_embeddings=True,
    )).to(device=device, dtype=torch.float16).eval()
    first, failing = model.model.layers
    assert model.lm_head.weight is model.get_input_embeddings().weight
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1)
            layer.post_attention_layernorm.weight.fill_(1)
        model.model.norm.weight.fill_(1)
        first.post_attention_layernorm.weight[0] = 2
        first.mlp.up.weight[0, 0] = 2
        failing.post_attention_layernorm.weight[0] = 2
        failing.mlp.gate.weight[0, 1] = 0.25
        failing.mlp.up.weight[0, 0] = 65504
        failing.mlp.down.weight[0, 0] = 1
        model.lm_head.weight.copy_(torch.eye(4, device=device))
        x = torch.tensor([[[2.0**-10, 1, 2.0**-10, 1]]], device=device, dtype=torch.float16)
        original = model(inputs_embeds=x, use_cache=False).logits

    assert torch.isfinite(original).all()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    plan = ModulePlan.from_tree(LlamaQModel.module_tree)
    with pytest.raises(ValueError, match="norm fold.*not representable"):
        fuse_layer_norms(model, "model.norm", "model.layers", "lm_head", plan=plan, untie_output_head=True)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert model.config.tie_word_embeddings
    assert model.lm_head.weight is model.get_input_embeddings().weight

    with torch.no_grad():
        failing.mlp.up.weight[0, 0] = 128
        # The largest weight is in a column with unit gain and still fits.
        failing.mlp.up.weight[1, 2] = 65504
        expected = model(inputs_embeds=x, use_cache=False).logits
        fuse_layer_norms(model, "model.norm", "model.layers", "lm_head", plan=plan, untie_output_head=True)
        actual = model(inputs_embeds=x, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert failing.mlp.up.weight[0, 0] == 256
    assert failing.mlp.up.weight[1, 2] == 65504
    assert not model.config.tie_word_embeddings
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    assert torch.equal(failing.post_attention_layernorm.weight, torch.ones_like(failing.post_attention_layernorm.weight))
