# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""An offloaded block receives its own inputs on its execution device.

``cpu>`` / ``disk>`` targets get per-tensor offload hooks on the leaves that
own weights. A decoder layer also consumes inputs outside any leaf (Llama's
``position_embeddings`` kwarg feeds ``apply_rotary_pos_emb``), so a layer
offloaded to another accelerator than the one before it failed with "Expected
all tensors to be on the same device" until the block itself moved its inputs.
"""

import pytest
import torch
import transformers

from gptqmodel.weight_loader import AlignDevicesHook, Placement, WeightLoader


def _tiny_llama():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator")
def test_offloaded_container_block_gets_an_input_hook():
    model = _tiny_llama()
    WeightLoader(Placement({"": "cpu", "model.layers.[2:]": "cpu>cuda:0"})).place(model)
    block = model.model.layers[2]
    assert isinstance(getattr(block, "_placement_hook", None), AlignDevicesHook)
    assert not block._placement_hook.offload  # moves inputs only; the leaves offload
    assert model.model.layers[2].self_attn.q_proj._placement_hook.offload


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two accelerators")
def test_layers_offloaded_to_another_accelerator_match_the_reference():
    reference = _tiny_llama()
    ids = torch.tensor([[1, 5, 9, 13, 2, 7]])
    with torch.no_grad():
        expected = reference(ids).logits

    model = _tiny_llama()
    placement = Placement(
        {"": "cuda:0", "model.layers.[2:]": "cpu>cuda:1", "model.norm": "cuda:1", "lm_head": "cuda:1"}
    )
    WeightLoader(placement).place(model)
    with torch.no_grad():
        got = model(ids.to("cuda:0")).logits
    torch.testing.assert_close(got.float().cpu(), expected, rtol=1e-4, atol=1e-4)
