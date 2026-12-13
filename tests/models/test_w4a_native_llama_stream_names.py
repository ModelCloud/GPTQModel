# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear
from gptqmodel.nn_modules.qlinear.w4a_llama_stream import install_w4a_llama_stream
from tests.w4a_hardware_marks import FP8_HARDWARE, GLUON_FP8


@FP8_HARDWARE
@GLUON_FP8
@pytest.mark.parametrize("implementation", ["native", "stock"])
@torch.inference_mode()
def test_w4a_stream_consumes_packed_llama_projections(implementation):
    if implementation == "stock":
        from transformers import LlamaConfig as Config
        from transformers import LlamaForCausalLM as Model
    else:
        Config, Model = LlamaConfig, LlamaForCausalLM

    torch.manual_seed(8234)
    model = Model(Config(
        vocab_size=32, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4,
    )).to(device="cuda", dtype=torch.bfloat16).eval()
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, dense in list(parent.named_children()):
                if not isinstance(dense, torch.nn.Linear):
                    continue
                packed = W4AFP8Linear(
                    bits=4, group_size=128, sym=True, desc_act=False,
                    in_features=dense.in_features, out_features=dense.out_features,
                ).cuda()
                packed.qweight.random_(-(2**31), 2**31 - 1)
                packed.qzeros.fill_(0x77777777)
                packed.scales.fill_(0.002)
                packed.post_init()
                setattr(parent, name, packed)
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    install_w4a_llama_stream(model, "w4afp8")
    received = []
    handle = model.model.layers[1].register_forward_pre_hook(lambda _m, args: received.append(args[0]))
    try:
        output = model(torch.tensor([[1, 2, 3]], device="cuda"), use_cache=False).logits
    finally:
        handle.remove()
    assert len(received) == 1 and isinstance(received[0], W4AActivation)
    assert output.shape == (1, 3, 32)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output)
    assert model.state_dict().keys() == before.keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
